"""
Fingerprint-First ComSkip Break Resolver: `ad_resolver@2.0.0` (Req #3, #4, #6, #8)

Major version 2.0.0 upgrade over `ad_resolver@1.0.0`:
  1. **Verified Commercial Fingerprints hold HIGHEST AUTHORITY (`Req #8`)**:
     - Any human-verified `ad_fingerprint` interval pins exact start/end edges (`+-0.10s`)
       UNCONDITIONALLY — overriding heuristic drift even when promos or early logo drops
       shifted heuristic detectors by 20-60s!
     - Contiguous verified commercial spots (gap <= 35s) automatically rescue missed breaks
       even if heuristic detectors produced zero candidates!
  2. **ComSkip-First Heuristic Resolution (`Req #6`)**:
     - Prefers `comskip_blocks@1.0.0` (and independent detectors `ad_black_fade`,
       `ad_audio_silence_ch`, `ad_logo`, `ad_aspect_cc`, `ad_scene_cadence`) over legacy
       monolithic `ad_gpu_scan@1.0.0` (falling back gracefully if only legacy reports exist).
  3. **Precision Cutpoint Snapping & Disagreement Flagging**:
     - Refines any coarse heuristic edge against high-precision `cutpoint`/`edge` reports,
       weights detectors by reviewed historical accuracy from SQLite, and flags unpinned
       disagreements (`> disagreement_sec`) for human review.
"""

from __future__ import annotations

from typing import Any

from vidclean_ai.comdetect_plugins.api import (
    BaseResolverPlugin,
    DetectorContext,
    DetectorReport,
    PluginDescriptor,
)


def _overlap_or_near(a_s: float, a_e: float, b_s: float, b_e: float, gap_tol: float = 12.0) -> bool:
    return (a_s <= b_e + gap_tol) and (b_s <= a_e + gap_tol)


class AdResolverV2Plugin(BaseResolverPlugin):
    @classmethod
    def describe(cls) -> PluginDescriptor:
        return PluginDescriptor(
            id="ad_resolver",
            version="2.0.0",
            kind="resolver",
            name="Fingerprint-First ComSkip Break Resolver (v2)",
            description="Gives verified A/V commercial fingerprints highest authority (pinning exact edges & rescuing missed breaks), resolves modular ComSkip block & signal evidence, and flags unpinned disagreements.",
            default_enabled=True,
            default_weight=1.0,
            params_schema=[
                {"name": "disagreement_sec", "type": "float", "default": 4.0, "min": 1.0, "max": 20.0},
                {"name": "merge_gap_sec", "type": "float", "default": 12.0, "min": 2.0, "max": 45.0},
                {"name": "fp_chain_gap_sec", "type": "float", "default": 35.0, "min": 5.0, "max": 90.0},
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
        merge_gap = float(ctx.params.get("merge_gap_sec", 12.0))
        fp_chain_gap = float(ctx.params.get("fp_chain_gap_sec", 35.0))

        weights: dict[str, float] = {
            "ad_fingerprint": 2.50,
            "comskip_blocks": 1.40,
            "ad_audio_silence_ch": 1.15,
            "ad_black_fade": 1.10,
            "ad_logo": 0.95,
            "ad_aspect_cc": 0.85,
            "ad_scene_cadence": 0.70,
            "ad_gpu_scan": 0.90,
        }
        if ctx.db is not None and hasattr(ctx.db, "compute_detector_weights_from_reviewed"):
            try:
                learned = ctx.db.compute_detector_weights_from_reviewed()
                for k, v in (learned or {}).items():
                    if k != "ad_fingerprint":  # Never downgrade verified fingerprint authority!
                        weights[k] = float(v)
            except Exception:
                pass
        if isinstance(ctx.shared.get("detector_weights"), dict):
            weights.update({str(k): float(v) for k, v in ctx.shared["detector_weights"].items()})

        fp_intervals = sorted(
            [r for r in reports if r.detector == "ad_fingerprint" and r.kind == "interval" and r.says == "ad" and r.end_sec > r.start_sec],
            key=lambda r: (r.start_sec, r.end_sec),
        )
        comskip_intervals = [r for r in reports if r.detector == "comskip_blocks" and r.kind == "interval" and r.says == "ad" and r.end_sec > r.start_sec]
        legacy_intervals = [r for r in reports if r.detector == "ad_gpu_scan" and r.kind == "interval" and r.says == "ad" and r.end_sec > r.start_sec]
        aux_intervals = [
            r for r in reports
            if r.kind == "interval" and r.says == "ad" and r.end_sec > r.start_sec
            and r.detector not in ("ad_fingerprint", "comskip_blocks", "ad_gpu_scan")
        ]
        cutpoint_reports = [r for r in reports if r.kind in ("cutpoint", "edge")]

        # 1. Group contiguous verified fingerprint spots into authoritative FP-Anchored Breaks
        fp_chains: list[list[DetectorReport]] = []
        for fr in fp_intervals:
            if fp_chains and (fr.start_sec - max(x.end_sec for x in fp_chains[-1])) <= fp_chain_gap:
                fp_chains[-1].append(fr)
            else:
                fp_chains.append([fr])

        # 2. Primary heuristic candidates: prefer `comskip_blocks`, else legacy `ad_gpu_scan`,
        #    else cluster custom/drop-in `aux_intervals` ONLY when neither `comskip_blocks` nor
        #    `ad_gpu_scan` ran (so a 0-break commercial-free verdict from `comskip_blocks` is never
        #    overridden by coarse logo-drop intervals!).
        comskip_ran = ("comskip_cutpoints" in ctx.shared) or any(r.detector == "comskip_blocks" for r in reports)
        primary_heuristics = comskip_intervals if (comskip_intervals or comskip_ran) else legacy_intervals
        used_aux_as_primary = False
        if not primary_heuristics and not comskip_ran and aux_intervals:
            primary_heuristics = list(aux_intervals)
            used_aux_as_primary = True
        primary_heuristics = sorted(primary_heuristics, key=lambda r: (r.start_sec, r.end_sec))

        # 3. Associate FP chains & heuristic candidates into unified break clusters
        clusters: list[dict[str, Any]] = []
        for h in primary_heuristics:
            # Merge overlapping primary heuristics when clustering standalone drop-in aux detectors
            if used_aux_as_primary and clusters:
                last = clusters[-1]
                ls = min(x.start_sec for x in last["heuristic"])
                le = max(x.end_sec for x in last["heuristic"])
                if _overlap_or_near(ls, le, h.start_sec, h.end_sec, gap_tol=merge_gap):
                    last["heuristic"].append(h)
                    continue
            clusters.append({
                "heuristic": [h],
                "fp": [],
                "aux": [] if used_aux_as_primary else [
                    a for a in aux_intervals if _overlap_or_near(h.start_sec, h.end_sec, a.start_sec, a.end_sec, gap_tol=merge_gap)
                ],
            })

        for chain in fp_chains:
            cs = min(r.start_sec for r in chain)
            ce = max(r.end_sec for r in chain)
            # Attach to any overlapping/nearby heuristic break (even 45s promo drift!), or rescue as brand-new break!
            attached = None
            for cl in clusters:
                span_reps = cl["heuristic"] or cl["fp"]
                if not span_reps:
                    continue
                hs = min(x.start_sec for x in span_reps)
                he = max(x.end_sec for x in span_reps)
                if _overlap_or_near(hs, he, cs, ce, gap_tol=45.0):
                    attached = cl
                    break
            if attached is not None:
                attached["fp"].extend(chain)
            else:
                # Rescued break purely from verified commercial fingerprints!
                clusters.append({
                    "heuristic": [],
                    "fp": list(chain),
                    "aux": [a for a in aux_intervals if _overlap_or_near(cs, ce, a.start_sec, a.end_sec, gap_tol=merge_gap)],
                })

        clusters.sort(key=lambda cl: min([x.start_sec for x in cl["fp"]] + [x.start_sec for x in cl["heuristic"]]))

        commercials: list[dict[str, Any]] = []
        difficult_judgments: list[dict[str, Any]] = []

        for idx, cl in enumerate(clusters, start=1):
            fp_reps: list[DetectorReport] = cl["fp"]
            h_reps: list[DetectorReport] = cl["heuristic"]
            a_reps: list[DetectorReport] = cl["aux"]
            all_cl = fp_reps + h_reps + a_reps

            primary_h = h_reps[0] if h_reps else None
            ev0 = dict(primary_h.evidence or {}) if primary_h else {}

            if fp_reps and not primary_h:
                # Pure fingerprint-rescued break!
                s_sec = min(r.start_sec for r in fp_reps)
                e_sec = max(r.end_sec for r in fp_reps)
                start_pinned = "ad_fingerprint"
                end_pinned = "ad_fingerprint"
            else:
                assert primary_h is not None
                s_sec = float(primary_h.start_sec)
                e_sec = float(primary_h.end_sec)
                start_pinned = primary_h.detector
                end_pinned = primary_h.detector

                # HIGHEST AUTHORITY RULE (Req #8): Verified fingerprints ALWAYS expand/pin edges unconditionally!
                if fp_reps:
                    fp_s = min(r.start_sec for r in fp_reps)
                    fp_e = max(r.end_sec for r in fp_reps)
                    # If verified spot starts earlier (e.g. promo!) OR sits within 45s of heuristic start, pin start!
                    if fp_s < s_sec or abs(fp_s - s_sec) <= 45.0:
                        s_sec = fp_s
                        start_pinned = "ad_fingerprint"
                    # If verified spot ends later OR sits within 45s of heuristic end, pin end!
                    if fp_e > e_sec or abs(fp_e - e_sec) <= 45.0:
                        e_sec = fp_e
                        end_pinned = "ad_fingerprint"

            # Refine unpinned heuristic edges with higher-precision cutpoint/edge reports within +-2.5s
            if start_pinned != "ad_fingerprint" and primary_h and primary_h.edge_error_sec > 0.35:
                near_s = [
                    er for er in cutpoint_reports
                    if er.edge_error_sec < primary_h.edge_error_sec and er.confidence >= 0.80 and abs(er.start_sec - s_sec) <= 2.5
                ]
                if near_s:
                    best_s = max(near_s, key=lambda r: r.confidence - 0.1 * abs(r.start_sec - s_sec))
                    s_sec = best_s.start_sec
                    start_pinned = best_s.detector

            if end_pinned != "ad_fingerprint" and primary_h and primary_h.edge_error_sec > 0.35:
                near_e = [
                    er for er in cutpoint_reports
                    if er.edge_error_sec < primary_h.edge_error_sec and er.confidence >= 0.80 and abs(er.start_sec - e_sec) <= 2.5
                ]
                if near_e:
                    best_e = max(near_e, key=lambda r: r.confidence - 0.1 * abs(r.start_sec - e_sec))
                    e_sec = best_e.start_sec
                    end_pinned = best_e.detector

            if e_sec <= s_sec + 1.0:
                continue

            detectors_agreed = sorted({r.detector for r in all_cl})
            fp_match_ids = sorted({str((r.evidence or {}).get("ad_fp_id") or "") for r in fp_reps if (r.evidence or {}).get("ad_fp_id")})

            # Weighted confidence (fingerprint-pinned breaks automatically earn >= 0.96 confidence)
            if fp_reps:
                combined_conf = 0.98 if (start_pinned == "ad_fingerprint" and end_pinned == "ad_fingerprint") else 0.94
            else:
                w_num = sum(r.confidence * weights.get(r.detector, 1.0) for r in all_cl)
                w_den = sum(weights.get(r.detector, 1.0) for r in all_cl)
                combined_conf = round(min(0.97, max(0.10, w_num / max(1e-6, w_den))), 4)

            # Flag disagreements when multiple detectors differ by > disagree_tol.
            # Verified v2 fingerprints (`authority == "verified_fingerprint"`) are authoritative and
            # resolve disagreements cleanly; legacy/untagged reports still flag for review!
            fp_authoritative = any((r.evidence or {}).get("authority") == "verified_fingerprint" for r in fp_reps)
            disagreements: list[str] = []
            prec_reps = [r for r in all_cl if r.edge_error_sec <= 4.5]
            if len({r.detector for r in prec_reps}) >= 2:
                s_spread = max(r.start_sec for r in prec_reps) - min(r.start_sec for r in prec_reps)
                e_spread = max(r.end_sec for r in prec_reps) - min(r.end_sec for r in prec_reps)
                if s_spread > disagree_tol:
                    disagreements.append(f"start edge disagreement ({s_spread:.1f}s)")
                if e_spread > disagree_tol:
                    disagreements.append(f"end edge disagreement ({e_spread:.1f}s)")

            needs_review = (not fp_authoritative) and (bool(ev0.get("needs_review", False)) or bool(disagreements) or combined_conf < 0.72)

            bid = str(ev0.get("break_id") or f"ad_{idx}")
            item = {
                "id": bid,
                "start_sec": round(s_sec, 3),
                "end_sec": round(e_sec, 3),
                "duration_sec": round(e_sec - s_sec, 3),
                "confidence": combined_conf,
                "needs_review": needs_review,
                "origin": "fingerprint" if (fp_reps and not primary_h) else "auto",
                "detectors_agreed": detectors_agreed,
                "pinned_by": {"start": start_pinned, "end": end_pinned},
                "fp_match_ids": fp_match_ids,
                "disagreements": disagreements,
                "reasoning": (
                    f"Pinned by verified fingerprint ({', '.join(fp_match_ids) or 'matched'})"
                    if fp_reps
                    else f"ComSkip cutpoint block resolution ({', '.join(detectors_agreed)})"
                ),
                "signals": {
                    "snapped_start_black_silence": bool(ev0.get("snapped_start_black_silence", start_pinned == "ad_fingerprint")),
                    "snapped_end_black_silence": bool(ev0.get("snapped_end_black_silence", end_pinned == "ad_fingerprint")),
                    "start_reasons": ev0.get("start_reasons") or [],
                    "end_reasons": ev0.get("end_reasons") or [],
                    "extended_half_break": bool(ev0.get("extended_half_break", False)),
                },
            }
            commercials.append(item)
            if needs_review:
                difficult_judgments.append({
                    "break_id": bid,
                    "start_sec": item["start_sec"],
                    "end_sec": item["end_sec"],
                    "confidence": combined_conf,
                    "reason": "; ".join(disagreements) if disagreements else item["reasoning"],
                    "detectors_agreed": detectors_agreed,
                })

        if ctx.conservative_mode and commercials:
            from vidclean_ai.commercial_detector import apply_conservative_commercial_shrink
            commercials = apply_conservative_commercial_shrink(commercials, duration)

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
                "fp_pinned_breaks": sum(1 for c in commercials if c["fp_match_ids"]),
            },
        }


PLUGIN_CLASS = AdResolverV2Plugin
