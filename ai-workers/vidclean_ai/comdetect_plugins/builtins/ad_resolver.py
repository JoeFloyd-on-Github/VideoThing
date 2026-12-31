"""
Built-in Resolver Plugin: `ad_resolver@1.0.0`

Combines `DetectorReport` evidence from all active detector plugins (`ad_gpu_scan`,
`ad_logo`, `ad_fade_audio`, `ad_fingerprint`, and any future drop-in detectors):
  1. Associates overlapping `"ad"` intervals into candidate break clusters.
  2. Pins start/end boundaries using the most precise agreeing reports (`edge_error_sec <= 1.0`,
     e.g., `ad_fingerprint` and `ad_fade_audio` edges) rather than coarse logo gaps.
  3. Weights each detector using historical accuracy on `reviewed=1` recordings in SQLite
     (falling back to plugin defaults when no reviewed baseline exists).
  4. Flags edge disagreements (`> 4.0s`) or low-agreement breaks with `needs_review=True`
     for `ad_review`.
  5. Guarantees identical baseline output when resolving `ad_gpu_scan@1.0.0` reports!
"""

from __future__ import annotations

from typing import Any

from vidclean_ai.comdetect_plugins.api import (
    BaseResolverPlugin,
    DetectorContext,
    DetectorReport,
    PluginDescriptor,
)


def _overlap_or_near(a_s: float, a_e: float, b_s: float, b_e: float, gap_tol: float = 8.0) -> bool:
    return (a_s <= b_e + gap_tol) and (b_s <= a_e + gap_tol)


class AdResolverPlugin(BaseResolverPlugin):
    @classmethod
    def describe(cls) -> PluginDescriptor:
        return PluginDescriptor(
            id="ad_resolver",
            version="1.0.0",
            kind="resolver",
            name="Precision- & History-Weighted Break Resolver",
            description="Associates multi-detector reports, pins edges with high-precision fingerprint/fade reports, weights detectors by reviewed accuracy, and flags disagreements for review.",
            default_enabled=True,
            default_weight=1.0,
            params_schema=[
                {"name": "disagreement_sec", "type": "float", "default": 4.0, "description": "Flag edge for review when detectors disagree by more than this many seconds"},
                {"name": "merge_gap_sec", "type": "float", "default": 8.0, "description": "Maximum gap to associate overlapping ad intervals from different detectors"},
            ],
        )

    def resolve(
        self,
        reports: list[DetectorReport],
        ctx: DetectorContext,
    ) -> dict[str, Any]:
        desc = self.describe()
        duration = float(ctx.duration_sec or 0.0)
        disagree_tol = float(ctx.params.get("disagreement_sec", 4.0))
        merge_gap = float(ctx.params.get("merge_gap_sec", 8.0))

        # Load reviewed historical weights from SQLite if available (overrideable via ctx.shared["detector_weights"])
        weights: dict[str, float] = {
            "ad_gpu_scan": 1.0,
            "ad_logo": 1.0,
            "ad_fade_audio": 0.85,
            "ad_fingerprint": 1.15,
        }
        if ctx.db is not None and hasattr(ctx.db, "compute_detector_weights_from_reviewed"):
            try:
                learned = ctx.db.compute_detector_weights_from_reviewed()
                if learned:
                    weights.update(learned)
            except Exception:
                pass
        if isinstance(ctx.shared.get("detector_weights"), dict):
            weights.update({str(k): float(v) for k, v in ctx.shared["detector_weights"].items()})

        ad_intervals = [r for r in reports if r.kind == "interval" and r.says == "ad" and r.end_sec > r.start_sec]
        edge_reports = [r for r in reports if r.kind == "edge"]

        # 1. Cluster overlapping ad intervals across detectors
        ad_intervals.sort(key=lambda r: (r.start_sec, r.end_sec))
        clusters: list[list[DetectorReport]] = []
        for rep in ad_intervals:
            placed = False
            for cl in clusters:
                cs = min(x.start_sec for x in cl)
                ce = max(x.end_sec for x in cl)
                if _overlap_or_near(cs, ce, rep.start_sec, rep.end_sec, gap_tol=merge_gap):
                    cl.append(rep)
                    placed = True
                    break
            if not placed:
                clusters.append([rep])

        commercials: list[dict[str, Any]] = []
        difficult_judgments: list[dict[str, Any]] = []

        for idx, cl in enumerate(clusters, start=1):
            # Primary anchor: ad_gpu_scan if present, else highest weighted confidence report
            primary = next((r for r in cl if r.detector == "ad_gpu_scan"), None)
            if primary is None:
                primary = max(cl, key=lambda r: r.confidence * weights.get(r.detector, 1.0))

            ev0 = dict(primary.evidence or {})
            s_sec = float(primary.start_sec)
            e_sec = float(primary.end_sec)

            # 2. Pin start/end edges using more precise reports (`edge_error_sec < primary.edge_error_sec`)
            fp_reps = [r for r in cl if r.detector == "ad_fingerprint"]
            start_pinned_by = primary.detector
            end_pinned_by = primary.detector

            if fp_reps:
                fp_s = min(r.start_sec for r in fp_reps)
                fp_e = max(r.end_sec for r in fp_reps)
                # Fingerprint pins boundary when within 12s of the primary break edge
                if abs(fp_s - s_sec) <= 12.0 and 0.5 < primary.edge_error_sec:
                    s_sec = fp_s
                    start_pinned_by = "ad_fingerprint"
                if abs(fp_e - e_sec) <= 12.0 and 0.5 < primary.edge_error_sec:
                    e_sec = fp_e
                    end_pinned_by = "ad_fingerprint"

            # Check precise fade/audio edge reports near start/end
            for er in edge_reports:
                if er.edge_error_sec < primary.edge_error_sec and er.confidence >= 0.75:
                    role = str((er.evidence or {}).get("role", ""))
                    if role == "break_start" and abs(er.start_sec - s_sec) <= 3.0 and start_pinned_by != "ad_fingerprint":
                        s_sec = er.start_sec
                        start_pinned_by = er.detector
                    elif role == "break_end" and abs(er.start_sec - e_sec) <= 3.0 and end_pinned_by != "ad_fingerprint":
                        e_sec = er.start_sec
                        end_pinned_by = er.detector

            if e_sec <= s_sec + 1.0:
                continue

            # 3. Measure detector agreement & edge disagreements
            detectors_agreed = sorted({r.detector for r in cl})
            start_spread = max(r.start_sec for r in cl) - min(r.start_sec for r in cl)
            end_spread = max(r.end_sec for r in cl) - min(r.end_sec for r in cl)

            w_num = sum(r.confidence * weights.get(r.detector, 1.0) for r in cl)
            w_den = sum(weights.get(r.detector, 1.0) for r in cl)
            combined_conf = round(min(0.99, max(0.05, w_num / max(1e-6, w_den))), 4)

            disagreement_reasons: list[str] = []
            if len(detectors_agreed) >= 2 and start_spread > disagree_tol:
                disagreement_reasons.append(f"start edge disagreement ({start_spread:.1f}s)")
            if len(detectors_agreed) >= 2 and end_spread > disagree_tol:
                disagreement_reasons.append(f"end edge disagreement ({end_spread:.1f}s)")

            needs_review = bool(ev0.get("needs_review", False)) or bool(disagreement_reasons) or combined_conf < 0.70

            bid = str(ev0.get("break_id") or f"ad_{idx}")
            item = {
                "id": bid,
                "start_sec": round(s_sec, 3),
                "end_sec": round(e_sec, 3),
                "duration_sec": round(e_sec - s_sec, 3),
                "confidence": combined_conf,
                "needs_review": needs_review,
                "origin": "auto",
                "detectors_agreed": detectors_agreed,
                "pinned_by": {"start": start_pinned_by, "end": end_pinned_by},
                "disagreements": disagreement_reasons,
                "reasoning": str(ev0.get("reasoning") or f"Agreed by {', '.join(detectors_agreed)}"),
                "signals": {
                    "total_score": ev0.get("total_score", 0.0),
                    "start_score": ev0.get("start_score", 0.0),
                    "end_score": ev0.get("end_score", 0.0),
                    "bug_drop_delta": ev0.get("bug_drop_delta", 0.0),
                    "bug_return_delta": ev0.get("bug_return_delta", 0.0),
                    "loudness_delta_db": ev0.get("loudness_delta_db", 0.0),
                    "cut_rate_per_min": ev0.get("cut_rate_per_min", 0.0),
                    "snapped_start_black_silence": bool(ev0.get("snapped_start_black_silence", False)),
                    "snapped_end_black_silence": bool(ev0.get("snapped_end_black_silence", False)),
                    "start_fade_score": ev0.get("start_fade_score", 0.0),
                    "end_fade_score": ev0.get("end_fade_score", 0.0),
                    "deep_inspected_end": bool(ev0.get("deep_inspected_end", False)),
                },
            }
            commercials.append(item)
            if needs_review:
                difficult_judgments.append({
                    "break_id": bid,
                    "start_sec": item["start_sec"],
                    "end_sec": item["end_sec"],
                    "confidence": combined_conf,
                    "reason": "; ".join(disagreement_reasons) if disagreement_reasons else item["reasoning"],
                    "detectors_agreed": detectors_agreed,
                })

        if ctx.conservative_mode and commercials:
            from vidclean_ai.commercial_detector import apply_conservative_commercial_shrink
            commercials = apply_conservative_commercial_shrink(commercials, duration)

        # Build contiguous kept show segments
        show_segments: list[dict[str, Any]] = []
        cursor = 0.0
        for c in commercials:
            if c["start_sec"] > cursor + 0.25:
                show_segments.append({
                    "act": len(show_segments) + 1,
                    "start_sec": round(cursor, 3),
                    "end_sec": round(c["start_sec"], 3),
                    "duration_sec": round(c["start_sec"] - cursor, 3),
                })
            cursor = max(cursor, float(c["end_sec"]))
        if duration > cursor + 0.25:
            show_segments.append({
                "act": len(show_segments) + 1,
                "start_sec": round(cursor, 3),
                "end_sec": round(duration, 3),
                "duration_sec": round(duration - cursor, 3),
            })

        return {
            "program_boundaries": {
                "program_start_sec": 0.0,
                "program_end_sec": round(duration, 3),
                "lead_in_trim": None,
                "post_roll_trim": None,
            },
            "commercials": commercials,
            "show_segments": show_segments,
            "difficult_judgments": difficult_judgments,
            "resolver_meta": {
                "resolver": f"{desc.id}@{desc.version}",
                "detector_weights": weights,
                "total_reports_in": len(reports),
            },
        }


PLUGIN_CLASS = AdResolverPlugin
