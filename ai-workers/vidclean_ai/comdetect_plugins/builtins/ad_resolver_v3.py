"""
3-Tier Multi-Detector Commercial Break Adjudicator: `ad_resolver@3.0.0`

Combines proposals from MULTIPLE independent commercial detector plugins running in parallel
(e.g. `comskip_blocks@1.0.0` || `ad_dp_solver@2.0.0` || `ad_fingerprint@2.0.0` || optional
`ad_gpu_scan@1.0.0` || any custom drop-in detectors) into a single higher-accuracy break list.

3-Tier Adjudication Hierarchy:
  1. **Tier 1 — Verified Ad Fingerprints (`fingerprint_authority`)**:
     Human-verified commercial fingerprints (`authority == "verified_fingerprint"`) hold highest
     authority: they unconditionally pin exact break edges (+-0.10s), resolve any heuristic
     detector disagreement, and rescue missed breaks even when all heuristic detectors miss them.
  2. **Tier 2 — Automated Multi-Detector Ambiguity Resolution**:
     - **Unanimous Consensus (`consensus_auto`)**: All participating break detectors agree on the
       break and within `disagreement_sec` on both edges -> fuse using precision-weighted /
       cutpoint-snapped selection with boosted confidence.
     - **Edge Disagreement Resolution (`auto_ambiguity_resolved`)**: When detectors agree a break
       exists but disagree on start or end by `> disagreement_sec`, evaluates each competing edge
       against an objective **Boundary Evidence Rubric** (exact black/deep-silence/AC3 cutpoint
       alignment, disputed-slice network BUG presence, TV-rating resumption badge, audio loudness /
       internal ad-spot splice cadence, plus SQLite-learned historical detector accuracy weights).
     - **Existence Disagreement Resolution (`auto_ambiguity_resolved` / `rejected_false_positive`)**:
       When only a subset of detectors proposes a break, evaluates an objective **Existence Evidence
       Rubric** (weighted detector vote, cutpoint bookends, BUG absence consistency, audio loudness
       & internal 15s/30s spot splices, duration realism) to either accept a true break missed by
       a sibling detector, reject a false-positive phantom (logging it in `adjudication_audit`!),
       or escalate genuinely ambiguous cases to Tier 3.
  3. **Tier 3 — Human Action Escalation (`human_review_required`)**:
     Any break whose ambiguity rubric margin falls below `auto_resolve_margin` (or whose competing
     detectors have a large unresolved discrepancy) is explicitly marked `human_action_required=True`
     with ALL competing detector proposals attached side-by-side so a human can adjudicate with
     one click (which then updates detector weights in SQLite and indexes verified fingerprints).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from vidclean_ai.comdetect_plugins.api import (
    BaseResolverPlugin,
    DetectorContext,
    DetectorReport,
    PluginDescriptor,
)

# Signal-only tracks (not full break-level commercial detectors unless NO break detector ran)
_SIGNAL_ONLY_DETECTORS = {
    "bug_scanner",
    "ad_black_fade",
    "ad_audio_silence_ch",
    "ad_logo",
    "ad_aspect_cc",
    "ad_scene_cadence",
    "ad_fade_audio",
}


def _overlap_or_near(a_s: float, a_e: float, b_s: float, b_e: float, gap_tol: float = 18.0) -> bool:
    return (a_s <= b_e + gap_tol) and (b_s <= a_e + gap_tol)


def _overlap_amount(a_s: float, a_e: float, b_s: float, b_e: float) -> float:
    return max(0.0, min(a_e, b_e) - max(a_s, b_s))


class _StreamRubricEvaluator:
    """
    Objective multi-signal evidence rubric operating on shared `StreamFeatures` + Stage-1
    cutpoint/edge reports to adjudicate competing detector edges and single-detector proposals.
    """

    def __init__(self, sf: Any, cutpoint_reports: list[DetectorReport]) -> None:
        self.sf = sf
        self.cutpoints = cutpoint_reports
        self.has_sf = sf is not None and len(getattr(sf, "v_pts", [])) >= 10
        self.dom_corner = -1
        self.med_bug = 0.0
        self.has_bug = False
        self.med_rms = -30.0
        self.med_crest = 15.0
        self.floor_p02 = 16.0
        self.luma_range = 40.0
        self.rating_onsets: list[float] = []

        if self.has_sf:
            if len(sf.a_rms_db) > 0:
                self.med_rms = float(np.median(sf.a_rms_db))
            if len(sf.a_crest_db) > 0:
                self.med_crest = float(np.median(sf.a_crest_db))
            if len(sf.luma_mean) > 0:
                self.floor_p02 = float(np.percentile(sf.luma_mean, 2))
                self.luma_range = max(25.0, float(np.median(sf.luma_mean)) - self.floor_p02)

            # Pick dominant persistent corner BUG (matching comskip/dp logic)
            best_c, best_sc, best_mc = -1, -1.0, 0.0
            for c in range(4):
                tr = sf.corner_bug_corr[c]
                mc = float(np.median(tr))
                if mc < 0.25:
                    continue
                pers = float(np.mean(tr >= 0.45 * mc))
                if pers < (0.55 if c == 0 else 0.45):
                    continue
                sc = (0.85 if c == 0 else 1.0) * pers * mc
                if sc > best_sc:
                    best_sc, best_c, best_mc = sc, c, mc
            if best_c >= 0:
                self.dom_corner = best_c
                self.med_bug = best_mc
                self.has_bug = True

            # Detect TV-rating badges (top-left static overlay lasting 3.5..28s)
            if not (self.has_bug and self.dom_corner == 0) and len(sf.top_left_edge_density) == len(sf.v_pts):
                med_tl = float(np.median(sf.top_left_edge_density))
                nv = len(sf.v_pts)
                i = 0
                while i < nv:
                    if sf.top_left_edge_density[i] > med_tl + 0.035 and sf.top_left_static[i] >= 0.45:
                        j = i
                        while j < nv and sf.top_left_edge_density[j] > med_tl + 0.020:
                            j += 1
                        dur_box = float(sf.v_pts[j - 1] - sf.v_pts[i])
                        if 3.5 <= dur_box <= 28.0:
                            self.rating_onsets.append(float(sf.v_pts[i]))
                        i = j
                    else:
                        i += 1

    def best_cutpoint_score(self, t: float, tol: float = 1.5) -> tuple[float, str]:
        """Measure strength of hard black/silence/AC3 cutpoints near timestamp `t`."""
        best = 0.0
        why = ""
        for cp in self.cutpoints:
            d = abs(cp.start_sec - t)
            if d > tol:
                continue
            prox = max(0.25, 1.0 - d / max(0.5, tol))
            ev = cp.evidence or {}
            base = float(cp.confidence) * 2.4
            if ev.get("digital_zero") or ev.get("kind") == "digital_zero":
                base += 1.4
            elif ev.get("deep_silence") or cp.detector == "ad_audio_silence_ch":
                base += 0.9
            if cp.detector == "ad_black_fade":
                base += 0.8
            if ev.get("channel_switch") or ev.get("role") == "channel_switch":
                base += 1.2
            sc = base * prox
            if sc > best:
                best = sc
                why = f"{cp.detector}@{cp.start_sec:.1f}s"

        # Also inspect raw StreamFeatures audio deep silence & dark frame directly if available
        if self.has_sf:
            sf = self.sf
            i0, i1 = sf.audio_slice_bounds(t - tol, t + tol)
            has_deep = bool(i1 > i0 and np.sum(sf.a_is_deep_silence[i0:i1]) >= 2)
            has_sil = bool(i1 > i0 and np.sum(sf.a_is_silence[i0:i1]) >= 2)
            vm = sf.video_slice_mask(t - max(2.2, tol), t + max(2.2, tol))
            dark = 0.0
            if np.any(vm):
                min_luma = float(np.min(sf.luma_mean[vm]))
                norm = (min_luma - self.floor_p02) / self.luma_range
                dark = float(np.clip((0.28 - norm) / 0.20, 0.0, 1.0))
            # Raw video darkness only earns full splice credit when corroborated by audio silence
            # (dark night-scene movie shots without silence are NOT commercial cutpoints!)
            if has_deep:
                sf_sc = 1.9 + 1.8 * dark
            elif has_sil:
                sf_sc = 0.9 + 1.5 * dark
            else:
                sf_sc = 0.35 * dark
            if sf_sc > best:
                best = sf_sc
                parts = []
                if has_deep:
                    parts.append("deep_sil")
                elif has_sil:
                    parts.append("sil")
                if dark >= 0.35:
                    parts.append(f"dark={dark:.2f}")
                why = "+".join(parts) or "raw_signal"
        return round(best, 3), why

    def count_internal_spot_splices(self, t0: float, t1: float) -> int:
        """Count distinct deep-silence splice clusters strictly inside [t0+6, t1-6]."""
        if not self.has_sf or (t1 - t0) < 18.0:
            return 0
        sf = self.sf
        i0, i1 = sf.audio_slice_bounds(t0 + 6.0, t1 - 6.0)
        if i1 <= i0:
            return 0
        arr = sf.a_is_deep_silence[i0:i1]
        count = 0
        last_b = -100
        b = 0
        n = len(arr)
        while b < n:
            if arr[b]:
                j = b
                while j < n and (arr[j] or (j + 1 < n and arr[j + 1])):
                    j += 1
                if (j - b) >= 2 and (b - last_b) >= int(8.0 * sf.audio_hz):
                    count += 1
                    last_b = b
                b = j + 1
            else:
                b += 1
        return count

    def slice_stats(self, t0: float, t1: float) -> dict[str, Any]:
        """Summarize BUG, loudness, crest, darkness, TV-rating, and spot splices on [t0, t1]."""
        if not self.has_sf or t1 <= t0 + 0.5:
            return {"available": False}
        sf = self.sf
        vm = sf.video_slice_mask(t0, t1)
        logo_norm = None
        if self.has_bug and np.any(vm):
            # Take max across any persistent corner so swapped BUGs don't look absent
            vals = sf.corner_bug_corr[self.dom_corner][vm]
            logo_norm = float(np.median(vals)) / max(0.15, self.med_bug)
        i0, i1 = sf.audio_slice_bounds(t0, t1)
        rms_delta = float(np.median(sf.a_rms_db[i0:i1]) - self.med_rms) if i1 > i0 else 0.0
        crest_delta = float(self.med_crest - np.median(sf.a_crest_db[i0:i1])) if i1 > i0 else 0.0
        has_rating = any((t0 - 1.0) <= tr <= (t1 + 12.0) for tr in self.rating_onsets)
        splices = self.count_internal_spot_splices(t0, t1)
        return {
            "available": True,
            "dur": round(t1 - t0, 2),
            "logo_norm": round(logo_norm, 3) if logo_norm is not None else None,
            "rms_delta_db": round(rms_delta, 2),
            "crest_delta_db": round(crest_delta, 2),
            "has_tv_rating": has_rating,
            "internal_splices": splices,
        }

    def score_edge_candidates(
        self,
        proposals: list[DetectorReport],
        side: str,
        weights: dict[str, float],
    ) -> tuple[DetectorReport, float, list[dict[str, Any]], str]:
        """
        Evaluate competing `start` or `end` edges across multiple detectors using objective
        boundary & disputed-slice signal evidence. Returns (winner_report, margin, scoreboard, rationale).
        """
        times = [r.start_sec if side == "start" else r.end_sec for r in proposals]
        t_lo = min(times)
        t_hi = max(times)
        disputed = self.slice_stats(t_lo, t_hi) if (t_hi - t_lo) >= 2.0 else {"available": False}

        # Determine whether the disputed slice [t_lo, t_hi] looks like SHOW or AD
        slice_says = "neutral"
        slice_reason = ""
        outer_t = t_lo if side == "start" else t_hi
        inner_t = t_hi if side == "start" else t_lo
        outer_cp_sc, _ = self.best_cutpoint_score(outer_t, tol=1.5)
        inner_cp_sc, _ = self.best_cutpoint_score(inner_t, tol=1.5)
        if disputed.get("available"):
            ln = disputed.get("logo_norm")
            rms_d = float(disputed.get("rms_delta_db") or 0.0)
            splices = int(disputed.get("internal_splices") or 0)
            dur = float(disputed.get("dur") or 0.0)
            if rms_d <= -4.0:
                # Very quiet scene (e.g. -18 dB late-BUG show return): quiet dialogue pauses
                # create silence dips, NEVER a commercial! Prefer the inner edge!
                slice_says = "show"
                slice_reason = f"disputed [{t_lo:.1f}..{t_hi:.1f}s] quiet show audio ({rms_d:+.1f}dB)"
            elif side == "end" and rms_d < 0.0 and splices == 0 and inner_cp_sc >= outer_cp_sc + 0.5:
                # Classic delayed-BUG return: show already resumed at a stronger black+silence
                # inner fade-in, followed by quiet continuous show dialogue with 0 ad splices!
                slice_says = "show"
                slice_reason = f"disputed [{t_lo:.1f}..{t_hi:.1f}s] delayed-BUG return after strong inner fade-in (rms={rms_d:+.1f}dB, splices=0)"
            elif ln is not None:
                if ln >= 0.55 and not (14.0 <= dur <= 44.0 and outer_cp_sc >= 1.8 and rms_d >= 0.0):
                    slice_says = "show"
                    slice_reason = f"disputed [{t_lo:.1f}..{t_hi:.1f}s] has active BUG (norm={ln:.2f}, rms={rms_d:+.1f}dB)"
                elif ln <= 0.28 and rms_d >= -2.0 and (
                    (side == "start" and (outer_cp_sc >= 0.90 or splices >= 1))
                    or (side == "end" and (splices >= 1 or (outer_cp_sc >= 1.5 and rms_d >= 0.0)))
                ):
                    slice_says = "ad"
                    slice_reason = f"disputed [{t_lo:.1f}..{t_hi:.1f}s] has NO BUG + splice (norm={ln:.2f}, rms={rms_d:+.1f}dB, splices={splices})"
            elif rms_d <= -2.0 and splices == 0:
                slice_says = "show"
                slice_reason = f"disputed [{t_lo:.1f}..{t_hi:.1f}s] quiet continuous audio ({rms_d:+.1f}dB)"
            elif rms_d >= 2.0 and (outer_cp_sc >= 1.5 or splices >= 1):
                slice_says = "ad"
                slice_reason = f"disputed [{t_lo:.1f}..{t_hi:.1f}s] loud ad audio ({rms_d:+.1f}dB, splices={splices})"

        scoreboard: list[dict[str, Any]] = []
        for r in proposals:
            t_cand = r.start_sec if side == "start" else r.end_sec
            ev = r.evidence or {}
            cp_sc, cp_why = self.best_cutpoint_score(t_cand, tol=1.5)
            w_det = float(weights.get(r.detector, 1.0))
            prec_bonus = (1.6 * w_det) / (1.0 + 0.5 * float(r.edge_error_sec))
            snap_flag = bool(ev.get("snapped_start_black_silence" if side == "start" else "snapped_end_black_silence", False))
            snap_bonus = 1.2 if snap_flag else 0.0

            # Disputed-slice direction bonus:
            #   - For START: "show" -> prefer LATER (inner) edge; "ad" -> prefer EARLIER (outer) edge!
            #   - For END:   "show" -> prefer EARLIER (inner) edge; "ad" -> prefer LATER (outer) edge!
            slice_bonus = 0.0
            span = max(1.0, t_hi - t_lo)
            frac_hi = (t_cand - t_lo) / span  # 0 at t_lo, 1 at t_hi
            if slice_says == "show":
                slice_bonus = 3.2 * (frac_hi if side == "start" else (1.0 - frac_hi))
            elif slice_says == "ad":
                slice_bonus = 3.2 * ((1.0 - frac_hi) if side == "start" else frac_hi)

            # TV-rating resumption badge strongly pins END just before the badge appears!
            rating_bonus = 0.0
            if side == "end" and self.rating_onsets:
                if any((t_cand - 1.5) <= tr <= (t_cand + 16.0) for tr in self.rating_onsets):
                    rating_bonus = 3.0

            total = round(cp_sc + prec_bonus + snap_bonus + slice_bonus + rating_bonus + 0.8 * float(r.confidence), 3)
            scoreboard.append({
                "detector": r.detector,
                "t": round(t_cand, 3),
                "score": total,
                "cutpoint_score": cp_sc,
                "cutpoint_why": cp_why,
                "slice_bonus": round(slice_bonus, 2),
                "rating_bonus": round(rating_bonus, 2),
                "prec_bonus": round(prec_bonus, 2),
                "_report": r,
            })

        scoreboard.sort(key=lambda x: x["score"], reverse=True)
        winner = scoreboard[0]
        runner_up = scoreboard[1] if len(scoreboard) > 1 else None
        margin = round(winner["score"] - (runner_up["score"] if runner_up else 0.0), 3)

        rationale_parts = [
            f"{side}->{winner['detector']}@{winner['t']:.2f}s (score={winner['score']:.2f}"
            + (f" vs {runner_up['detector']}@{runner_up['t']:.2f}s={runner_up['score']:.2f}" if runner_up else "")
            + ")"
        ]
        if winner["cutpoint_why"]:
            rationale_parts.append(f"cutpoint={winner['cutpoint_why']}")
        if slice_reason:
            rationale_parts.append(slice_reason)
        if winner["rating_bonus"] > 0:
            rationale_parts.append("TV-rating resumption confirmed")

        clean_board = [{k: v for k, v in row.items() if k != "_report"} for row in scoreboard]
        return winner["_report"], margin, clean_board, "; ".join(rationale_parts)

    def score_existence(
        self,
        s_sec: float,
        e_sec: float,
        voted_ad: list[DetectorReport],
        voted_no_ad: list[str],
        weights: dict[str, float],
    ) -> tuple[float, dict[str, Any], str]:
        """
        Objective Existence Evidence Rubric when only a subset of detectors proposed a break.
        Positive net score favors AD; negative net score favors SHOW (reject false positive).
        """
        dur = max(0.0, e_sec - s_sec)
        is_lead_in = (s_sec <= 1.0 and 6.0 <= dur <= 65.0)
        # Detectors with a structural min_ad_dur >= 25s (e.g. DP solver) cannot emit short DVR lead-in tails
        effective_no_ad = [
            d for d in voted_no_ad
            if not (is_lead_in and dur < 25.0 and d in ("ad_dp_solver", "ad_gpu_scan"))
        ]
        w_yes = sum(float(weights.get(r.detector, 1.0)) * float(r.confidence) for r in voted_ad)
        w_no = sum(float(weights.get(d, 1.0)) for d in effective_no_ad)
        vote_term = 2.0 * (w_yes - 0.85 * w_no)

        cp_s, why_s = (2.2, "file_start_lead_in") if is_lead_in else self.best_cutpoint_score(s_sec, tol=2.0)
        cp_e, why_e = self.best_cutpoint_score(e_sec, tol=2.0)
        bookend_term = 0.0
        if cp_s >= 1.5 and cp_e >= 1.5:
            bookend_term = 2.4
        elif cp_s >= 1.5 or cp_e >= 1.5:
            bookend_term = 0.3
        else:
            bookend_term = -2.8

        # Inspect interior [s+pad, e-pad]
        pad = min(8.0, dur * 0.20)
        st = self.slice_stats(s_sec + pad, e_sec - pad) if dur > 4.0 else {"available": False}
        bug_term = 0.0
        audio_term = 0.0
        if st.get("available"):
            ln = st.get("logo_norm")
            if ln is not None:
                if ln <= 0.30:
                    bug_term = 2.6
                elif ln >= 0.55:
                    bug_term = -4.5  # Network BUG clearly visible inside proposed ad -> strong SHOW signal!
                else:
                    bug_term = -0.8
            rms_d = float(st.get("rms_delta_db") or 0.0)
            splices = int(st.get("internal_splices") or 0)
            if splices >= 2:
                audio_term += 2.2
            elif splices == 1:
                audio_term += 0.9
            if rms_d >= 1.0:
                audio_term += 1.2
            elif rms_d <= -1.5 and splices == 0 and not is_lead_in:
                audio_term -= 2.8

        if is_lead_in:
            dur_term = 1.0
        else:
            dur_term = 0.8 if (40.0 <= dur <= 360.0) else (-2.2 if (dur < 22.0 or dur > 420.0) else 0.0)
        net = round(vote_term + bookend_term + bug_term + audio_term + dur_term, 3)

        details = {
            "net_score": net,
            "vote_term": round(vote_term, 2),
            "bookend_term": round(bookend_term, 2),
            "bug_term": round(bug_term, 2),
            "audio_term": round(audio_term, 2),
            "dur_term": round(dur_term, 2),
            "start_cutpoint": why_s,
            "end_cutpoint": why_e,
            "interior_stats": st,
        }
        rationale = (
            f"Existence rubric net={net:+.2f} (vote={vote_term:+.2f}, bookends={bookend_term:+.2f}, "
            f"bug={bug_term:+.2f}, audio={audio_term:+.2f}, dur={dur_term:+.2f})"
        )
        return net, details, rationale


class AdResolverV3Adjudicator(BaseResolverPlugin):
    """
    3-Tier Multi-Detector Adjudicator (`ad_resolver@3.0.0`):
    Combines parallel outputs of `comskip_blocks`, `ad_dp_solver`, `ad_fingerprint`,
    and any custom drop-in detectors into a single higher-accuracy, fully auditable break list.
    """

    @classmethod
    def describe(cls) -> PluginDescriptor:
        return PluginDescriptor(
            id="ad_resolver",
            version="3.0.0",
            kind="resolver",
            name="3-Tier Multi-Detector Adjudicator (Fingerprints -> Auto Rubric -> Human)",
            description=(
                "Combines multiple independent parallel commercial detectors (ComSkip, Decomposed DP Solver, "
                "Verified Fingerprints, and custom drop-ins) via 3-tier adjudication: "
                "(1) Verified Ad Fingerprints, (2) Automated Multi-Signal Ambiguity Resolution, and "
                "(3) Human Review Queue with side-by-side competing proposals."
            ),
            default_enabled=True,
            default_weight=1.0,
            params_schema=[
                {"name": "disagreement_sec", "type": "float", "default": 4.0, "min": 1.0, "max": 20.0},
                {"name": "cluster_gap_sec", "type": "float", "default": 28.0, "min": 5.0, "max": 60.0},
                {"name": "fp_chain_gap_sec", "type": "float", "default": 35.0, "min": 5.0, "max": 90.0},
                {"name": "edge_auto_margin", "type": "float", "default": 1.25, "min": 0.25, "max": 6.0},
                {"name": "existence_accept_score", "type": "float", "default": 1.5, "min": 0.0, "max": 6.0},
                {"name": "existence_reject_score", "type": "float", "default": -0.5, "min": -6.0, "max": 1.0},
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
        cluster_gap = float(ctx.params.get("cluster_gap_sec", 28.0))
        fp_chain_gap = float(ctx.params.get("fp_chain_gap_sec", 35.0))
        edge_auto_margin = float(ctx.params.get("edge_auto_margin", 1.25))
        exist_accept = float(ctx.params.get("existence_accept_score", 1.5))
        exist_reject = float(ctx.params.get("existence_reject_score", -0.5))

        weights: dict[str, float] = {
            "ad_fingerprint": 2.60,
            "comskip_blocks": 1.45,
            "ad_dp_solver": 1.10,
            "ad_gpu_scan": 1.00,
            "ad_audio_silence_ch": 1.15,
            "ad_black_fade": 1.10,
            "ad_logo": 0.95,
            "ad_aspect_cc": 0.85,
            "ad_scene_cadence": 0.70,
        }
        if ctx.db is not None and hasattr(ctx.db, "compute_detector_weights_from_reviewed"):
            try:
                learned = ctx.db.compute_detector_weights_from_reviewed()
                for k, v in (learned or {}).items():
                    if k != "ad_fingerprint":
                        weights[k] = float(v)
            except Exception:
                pass
        if isinstance(ctx.shared.get("detector_weights"), dict):
            weights.update({str(k): float(v) for k, v in ctx.shared["detector_weights"].items()})

        fp_intervals = sorted(
            [r for r in reports if r.detector == "ad_fingerprint" and r.kind == "interval" and r.says == "ad" and r.end_sec > r.start_sec],
            key=lambda r: (r.start_sec, r.end_sec),
        )
        cutpoint_reports = [r for r in reports if r.kind in ("cutpoint", "edge")]

        # Identify ALL independent break-level commercial detectors participating in this ensemble
        break_intervals = [
            r for r in reports
            if r.kind == "interval" and r.says == "ad" and r.end_sec > r.start_sec
            and r.detector != "ad_fingerprint"
            and r.detector not in _SIGNAL_ONLY_DETECTORS
        ]
        signal_intervals = [
            r for r in reports
            if r.kind == "interval" and r.says == "ad" and r.end_sec > r.start_sec
            and r.detector in _SIGNAL_ONLY_DETECTORS
        ]

        participating_from_ctx = [
            str(d) for d in (ctx.shared.get("participating_break_detectors") or [])
            if str(d) not in _SIGNAL_ONLY_DETECTORS and str(d) != "ad_fingerprint"
        ]
        if "comskip_cutpoints" in ctx.shared and "comskip_blocks" not in participating_from_ctx:
            participating_from_ctx.append("comskip_blocks")
        if ctx.shared.get("ad_dp_solver_ran") and "ad_dp_solver" not in participating_from_ctx:
            participating_from_ctx.append("ad_dp_solver")

        participating_detectors: list[str] = list(dict.fromkeys(
            participating_from_ctx + [r.detector for r in break_intervals]
        ))

        # Backwards-compatible fallback when NO break-level detector ran (e.g. unit test with only `ad_logo`)
        used_signal_as_primary = False
        if not participating_detectors and signal_intervals:
            break_intervals = list(signal_intervals)
            participating_detectors = list(dict.fromkeys(r.detector for r in break_intervals))
            used_signal_as_primary = True

        sf = ctx.shared.get("stream_features")
        rubric = _StreamRubricEvaluator(sf, cutpoint_reports)

        # 1. Group contiguous verified fingerprint spots into authoritative FP chains
        fp_chains: list[list[DetectorReport]] = []
        for fr in fp_intervals:
            if fp_chains and (fr.start_sec - max(x.end_sec for x in fp_chains[-1])) <= fp_chain_gap:
                fp_chains[-1].append(fr)
            else:
                fp_chains.append([fr])

        # 2. Cluster break proposals across all independent participating detectors
        #    Keep 1 best proposal per detector per cluster (never let a single giant merged proposal
        #    from a weak detector collapse two distinct well-separated breaks from ComSkip!).
        ordered_dets = sorted(participating_detectors, key=lambda d: weights.get(d, 1.0), reverse=True)
        clusters: list[dict[str, Any]] = []

        for det_id in ordered_dets:
            det_reps = sorted(
                [r for r in break_intervals if r.detector == det_id],
                key=lambda r: (r.start_sec, r.end_sec),
            )
            for rep in det_reps:
                # Find best overlapping or nearby existing cluster that does NOT already have this detector
                best_cl = None
                best_ov = -1.0
                for cl in clusters:
                    if not used_signal_as_primary and any(x.detector == det_id for x in cl["proposals"]):
                        continue
                    cs = min(x.start_sec for x in cl["proposals"])
                    ce = max(x.end_sec for x in cl["proposals"])
                    if _overlap_or_near(cs, ce, rep.start_sec, rep.end_sec, gap_tol=cluster_gap):
                        ov = _overlap_amount(cs, ce, rep.start_sec, rep.end_sec)
                        # Prefer true overlap over mere proximity
                        score_match = ov + (1.0 if ov > 0 else 0.01 / (1.0 + max(0.0, max(cs - rep.end_sec, rep.start_sec - ce))))
                        if score_match > best_ov:
                            best_ov = score_match
                            best_cl = cl
                if best_cl is not None:
                    best_cl["proposals"].append(rep)
                else:
                    clusters.append({
                        "proposals": [rep],
                        "fp": [],
                        "aux": [] if used_signal_as_primary else [
                            a for a in signal_intervals
                            if _overlap_or_near(rep.start_sec, rep.end_sec, a.start_sec, a.end_sec, gap_tol=12.0)
                        ],
                    })

        # 3. Attach verified fingerprint chains (or create rescued breaks!)
        for chain in fp_chains:
            cs = min(r.start_sec for r in chain)
            ce = max(r.end_sec for r in chain)
            best_cl = None
            best_dist = 1e9
            for cl in clusters:
                span_reps = cl["proposals"] or cl["fp"]
                if not span_reps:
                    continue
                hs = min(x.start_sec for x in span_reps)
                he = max(x.end_sec for x in span_reps)
                if _overlap_or_near(hs, he, cs, ce, gap_tol=45.0):
                    dist = abs(0.5 * (hs + he) - 0.5 * (cs + ce))
                    if dist < best_dist:
                        best_dist = dist
                        best_cl = cl
            if best_cl is not None:
                best_cl["fp"].extend(chain)
            else:
                clusters.append({
                    "proposals": [],
                    "fp": list(chain),
                    "aux": [a for a in signal_intervals if _overlap_or_near(cs, ce, a.start_sec, a.end_sec, gap_tol=12.0)],
                })

        clusters.sort(key=lambda cl: min([x.start_sec for x in cl["fp"]] + [x.start_sec for x in cl["proposals"]]))

        # 4. Run 3-Tier Adjudication on every cluster!
        commercials: list[dict[str, Any]] = []
        difficult_judgments: list[dict[str, Any]] = []
        adjudication_audit: list[dict[str, Any]] = []
        pending_candidates: list[dict[str, Any]] = []
        method_counts: dict[str, int] = {
            "fingerprint_authority": 0,
            "consensus_auto": 0,
            "auto_ambiguity_resolved": 0,
            "rejected_false_positive": 0,
            "human_review_required": 0,
        }

        for cl in clusters:
            fp_reps: list[DetectorReport] = cl["fp"]
            prop_reps: list[DetectorReport] = cl["proposals"]
            aux_reps: list[DetectorReport] = cl["aux"]
            all_cl = fp_reps + prop_reps + aux_reps

            voted_ad_ids = list(dict.fromkeys(r.detector for r in prop_reps))
            voted_no_ad_ids = [d for d in participating_detectors if d not in voted_ad_ids]
            fp_authoritative = any((r.evidence or {}).get("authority") == "verified_fingerprint" for r in fp_reps)
            fp_match_ids = sorted({
                str((r.evidence or {}).get("ad_fp_id") or "")
                for r in fp_reps if (r.evidence or {}).get("ad_fp_id")
            })

            competing_proposals = [
                {
                    "detector": r.detector,
                    "version": r.version,
                    "start_sec": round(r.start_sec, 3),
                    "end_sec": round(r.end_sec, 3),
                    "duration_sec": round(r.end_sec - r.start_sec, 3),
                    "confidence": round(r.confidence, 4),
                    "edge_error_sec": round(r.edge_error_sec, 3),
                    "snapped_start": bool((r.evidence or {}).get("snapped_start_black_silence", False)),
                    "snapped_end": bool((r.evidence or {}).get("snapped_end_black_silence", False)),
                }
                for r in (fp_reps + prop_reps)
            ]

            ambiguity_reasons: list[str] = []
            disagreements: list[str] = []
            adjudication_rationale = ""
            rubric_detail: dict[str, Any] = {}
            rubric_margin = 0.0
            human_action_required = False
            adjudication_method = "consensus_auto"

            # --- TIER 1: Verified Fingerprint Authority (or Fingerprint-Rescued Break) ---
            if fp_reps and not prop_reps:
                s_sec = min(r.start_sec for r in fp_reps)
                e_sec = max(r.end_sec for r in fp_reps)
                start_pinned = "ad_fingerprint"
                end_pinned = "ad_fingerprint"
                adjudication_method = "fingerprint_authority"
                adjudication_rationale = f"Rescued & pinned by verified fingerprint ({', '.join(fp_match_ids) or 'matched'})"
                ev0 = dict(fp_reps[0].evidence or {})
            else:
                assert prop_reps
                # Resolve competing start & end edges across participating detectors
                if len(prop_reps) == 1:
                    s_win = prop_reps[0]
                    e_win = prop_reps[0]
                    s_margin = 5.0
                    e_margin = 5.0
                    s_spread = 0.0
                    e_spread = 0.0
                else:
                    s_spread = max(r.start_sec for r in prop_reps) - min(r.start_sec for r in prop_reps)
                    e_spread = max(r.end_sec for r in prop_reps) - min(r.end_sec for r in prop_reps)
                    s_win, s_margin, s_board, s_why = rubric.score_edge_candidates(prop_reps, "start", weights)
                    e_win, e_margin, e_board, e_why = rubric.score_edge_candidates(prop_reps, "end", weights)
                    rubric_detail["start_scoreboard"] = s_board
                    rubric_detail["end_scoreboard"] = e_board
                    if s_spread > disagree_tol:
                        ambiguity_reasons.append(f"start_edge_disagreement({s_spread:.1f}s)")
                        disagreements.append(f"start edge disagreement ({s_spread:.1f}s)")
                    if e_spread > disagree_tol:
                        ambiguity_reasons.append(f"end_edge_disagreement({e_spread:.1f}s)")
                        disagreements.append(f"end edge disagreement ({e_spread:.1f}s)")
                    adjudication_rationale = f"{s_why} | {e_why}"

                s_sec = float(s_win.start_sec)
                e_sec = float(e_win.end_sec)
                start_pinned = s_win.detector
                end_pinned = e_win.detector
                ev0 = dict(s_win.evidence or {})
                ev_end = dict(e_win.evidence or {})
                if "snapped_end_black_silence" in ev_end:
                    ev0["snapped_end_black_silence"] = ev_end["snapped_end_black_silence"]
                if "end_reasons" in ev_end:
                    ev0["end_reasons"] = ev_end["end_reasons"]

                # No-logo / premium-movie guard: when a recording has NO persistent network logo
                # AND no verified fingerprint hits AND no AC3 5.1<->2.0 switch, do NOT accept
                # loudness-only correlated false positives from quiet/loud movie scenes!
                # Require BOTH start and end boundaries to sit on hard broadcast splice cutpoints.
                if not fp_reps and not rubric.has_bug and rubric.has_sf:
                    has_ch = any(
                        bool((r.evidence or {}).get("channel_switch")) or r.detector == "ad_aspect_cc"
                        for r in all_cl
                    )
                    ev_s_snap = bool((s_win.evidence or {}).get("snapped_start_black_silence", False))
                    ev_e_snap = bool((e_win.evidence or {}).get("snapped_end_black_silence", False))
                    cp_s_nl, _ = rubric.best_cutpoint_score(s_sec, tol=2.0)
                    cp_e_nl, _ = rubric.best_cutpoint_score(e_sec, tol=2.0)
                    is_lead_in = (s_sec <= 1.0)
                    is_lead_out = (duration > 0 and e_sec >= duration - 2.0)
                    # Interior breaks on logo-less recordings require paired hard splice bookends.
                    # Stream-edge DVR lead-in/lead-out bookends only require a strong hard splice
                    # (digital_zero / deep_sil + dark, score >= 2.2) on their interior boundary.
                    bookends_ok = (
                        (is_lead_in and not is_lead_out and (ev_e_snap or cp_e_nl >= 2.2))
                        or (is_lead_out and not is_lead_in and (ev_s_snap or cp_s_nl >= 2.2))
                        or ((not is_lead_in and not is_lead_out) and ((ev_s_snap and ev_e_snap) or (cp_s_nl >= 2.2 and cp_e_nl >= 2.2)))
                    )
                    if (not has_ch) and (not bookends_ok):
                        method_counts["rejected_false_positive"] += 1
                        adjudication_audit.append({
                            "verdict": "rejected_false_positive",
                            "method": "auto_ambiguity_resolved",
                            "start_sec": round(s_sec, 3),
                            "end_sec": round(e_sec, 3),
                            "duration_sec": round(e_sec - s_sec, 3),
                            "voted_ad": voted_ad_ids,
                            "voted_no_ad": voted_no_ad_ids,
                            "proposals": competing_proposals,
                            "ambiguity_reasons": ambiguity_reasons + ["no_logo_missing_hard_splice_bookends"],
                            "rubric_margin": 0.0,
                            "rubric_detail": {"no_logo_cp_s": cp_s_nl, "no_logo_cp_e": cp_e_nl, "ev_s_snap": ev_s_snap, "ev_e_snap": ev_e_snap},
                            "rationale": f"Rejected no-logo candidate lacking paired hard broadcast splice bookends (cp_s={cp_s_nl:.2f}, cp_e={cp_e_nl:.2f})",
                        })
                        continue

                # Check existence disagreement when >= 2 independent break detectors participated!
                if not fp_reps and len(participating_detectors) >= 2 and voted_no_ad_ids:
                    ambiguity_reasons.append(
                        f"existence_disagreement(ad={','.join(voted_ad_ids)};no_ad={','.join(voted_no_ad_ids)})"
                    )
                    net_exist, exist_det, exist_why = rubric.score_existence(
                        s_sec, e_sec, prop_reps, voted_no_ad_ids, weights
                    )
                    rubric_detail["existence"] = exist_det
                    rubric_margin = net_exist
                    adjudication_rationale = exist_why

                    if net_exist <= exist_reject:
                        # Automated Ambiguity Rejection (false positive suppressed, preserved in audit!)
                        method_counts["rejected_false_positive"] += 1
                        adjudication_audit.append({
                            "verdict": "rejected_false_positive",
                            "method": "auto_ambiguity_resolved",
                            "start_sec": round(s_sec, 3),
                            "end_sec": round(e_sec, 3),
                            "duration_sec": round(e_sec - s_sec, 3),
                            "voted_ad": voted_ad_ids,
                            "voted_no_ad": voted_no_ad_ids,
                            "proposals": competing_proposals,
                            "ambiguity_reasons": ambiguity_reasons,
                            "rubric_margin": net_exist,
                            "rubric_detail": rubric_detail,
                            "rationale": exist_why,
                        })
                        continue
                    elif net_exist < exist_accept:
                        # Borderline existence ambiguity -> Tier 3 Human Action!
                        adjudication_method = "human_review_required"
                        human_action_required = True
                        disagreements.append(
                            f"detector split ({', '.join(voted_ad_ids)} vs {', '.join(voted_no_ad_ids)}; rubric={net_exist:+.1f})"
                        )
                        # Weak minority detector borderline proposal goes to pending_candidates (do not cut show!)
                        if sum(weights.get(d, 1.0) for d in voted_ad_ids) < sum(weights.get(d, 1.0) for d in voted_no_ad_ids):
                            cand_rec = {
                                "verdict": "pending_human_action",
                                "method": "human_review_required",
                                "start_sec": round(s_sec, 3),
                                "end_sec": round(e_sec, 3),
                                "duration_sec": round(e_sec - s_sec, 3),
                                "voted_ad": voted_ad_ids,
                                "voted_no_ad": voted_no_ad_ids,
                                "proposals": competing_proposals,
                                "ambiguity_reasons": ambiguity_reasons,
                                "rubric_margin": net_exist,
                                "rubric_detail": rubric_detail,
                                "rationale": exist_why,
                            }
                            pending_candidates.append(cand_rec)
                            adjudication_audit.append(cand_rec)
                            method_counts["human_review_required"] += 1
                            continue
                    else:
                        adjudication_method = "auto_ambiguity_resolved"
                        # Single-detector accepted break with moderate rubric margin still invites human review
                        if net_exist < exist_accept + 2.0:
                            human_action_required = True
                elif not fp_reps and len(prop_reps) >= 2:
                    # Multiple detectors agreed break exists -> check edge agreement!
                    min_edge_margin = min(s_margin, e_margin)
                    rubric_margin = min_edge_margin
                    if s_spread <= disagree_tol and e_spread <= disagree_tol:
                        adjudication_method = "consensus_auto"
                        adjudication_rationale = (
                            f"Unanimous consensus across {', '.join(voted_ad_ids)} "
                            f"(start spread {s_spread:.1f}s, end spread {e_spread:.1f}s)"
                        )
                    elif min_edge_margin >= edge_auto_margin:
                        adjudication_method = "auto_ambiguity_resolved"
                        if max(s_spread, e_spread) > 15.0 and min_edge_margin < edge_auto_margin + 1.2:
                            human_action_required = True
                    else:
                        adjudication_method = "human_review_required"
                        human_action_required = True
                elif not fp_reps:
                    # Only 1 break detector was configured in the pipeline
                    adjudication_method = "consensus_auto"
                    adjudication_rationale = f"Single-detector resolution ({prop_reps[0].detector})"

                # TIER 1 OVERRIDE: Verified fingerprints ALWAYS pin edges unconditionally!
                if fp_reps:
                    fp_s = min(r.start_sec for r in fp_reps)
                    fp_e = max(r.end_sec for r in fp_reps)
                    if fp_s < s_sec or abs(fp_s - s_sec) <= 45.0:
                        s_sec = fp_s
                        start_pinned = "ad_fingerprint"
                    if fp_e > e_sec or abs(fp_e - e_sec) <= 45.0:
                        e_sec = fp_e
                        end_pinned = "ad_fingerprint"

                    # Legacy untagged `ad_fingerprint@1.0.0` keeps disagreement flagging for backwards compatibility
                    if fp_authoritative:
                        adjudication_method = "fingerprint_authority"
                        human_action_required = False
                        adjudication_rationale = (
                            f"Tier-1 verified fingerprint authority pinned edges ({', '.join(fp_match_ids) or 'matched'})"
                            + (f", overriding {', '.join(ambiguity_reasons)}" if ambiguity_reasons else "")
                        )
                    else:
                        prec_reps = [r for r in all_cl if r.edge_error_sec <= 4.5]
                        if len({r.detector for r in prec_reps}) >= 2:
                            sp_s = max(r.start_sec for r in prec_reps) - min(r.start_sec for r in prec_reps)
                            sp_e = max(r.end_sec for r in prec_reps) - min(r.end_sec for r in prec_reps)
                            if sp_s > disagree_tol and not any("start edge disagreement" in d for d in disagreements):
                                disagreements.append(f"start edge disagreement ({sp_s:.1f}s)")
                            if sp_e > disagree_tol and not any("end edge disagreement" in d for d in disagreements):
                                disagreements.append(f"end edge disagreement ({sp_e:.1f}s)")
                        adjudication_method = "fingerprint_authority"
                        human_action_required = bool(disagreements)

            # Refine any coarse unpinned heuristic edge against high-precision Stage-1 cutpoints (+-2.5s)
            if start_pinned != "ad_fingerprint" and prop_reps:
                win_err_s = min((r.edge_error_sec for r in prop_reps if r.detector == start_pinned), default=99.0)
                if win_err_s > 0.35:
                    near_s = [
                        er for er in cutpoint_reports
                        if er.edge_error_sec < win_err_s and er.confidence >= 0.80 and abs(er.start_sec - s_sec) <= 2.5
                    ]
                    if near_s:
                        best_s = max(near_s, key=lambda r: r.confidence - 0.1 * abs(r.start_sec - s_sec))
                        s_sec = best_s.start_sec
                        start_pinned = best_s.detector

            if end_pinned != "ad_fingerprint" and prop_reps:
                win_err_e = min((r.edge_error_sec for r in prop_reps if r.detector == end_pinned), default=99.0)
                if win_err_e > 0.35:
                    near_e = [
                        er for er in cutpoint_reports
                        if er.edge_error_sec < win_err_e and er.confidence >= 0.80 and abs(er.start_sec - e_sec) <= 2.5
                    ]
                    if near_e:
                        best_e = max(near_e, key=lambda r: r.confidence - 0.1 * abs(r.start_sec - e_sec))
                        e_sec = best_e.start_sec
                        end_pinned = best_e.detector

            if e_sec <= s_sec + 1.0:
                continue

            detectors_agreed = sorted({r.detector for r in all_cl})
            if fp_reps:
                combined_conf = 0.98 if (start_pinned == "ad_fingerprint" and end_pinned == "ad_fingerprint") else 0.94
            else:
                w_num = sum(r.confidence * weights.get(r.detector, 1.0) for r in all_cl)
                w_den = sum(weights.get(r.detector, 1.0) for r in all_cl)
                base_conf = w_num / max(1e-6, w_den)
                if adjudication_method == "consensus_auto" and len(voted_ad_ids) >= 2:
                    base_conf += 0.05
                combined_conf = round(min(0.98, max(0.15, base_conf)), 4)

            if adjudication_method == "consensus_auto" and len(voted_ad_ids) >= 2:
                needs_review = False
            elif fp_authoritative:
                needs_review = False
            else:
                needs_review = bool(
                    human_action_required
                    or (bool(disagreements) and adjudication_method != "auto_ambiguity_resolved")
                    or (combined_conf < 0.72)
                    or (len(prop_reps) == 1 and bool(ev0.get("needs_review", False)) and not voted_no_ad_ids)
                )

            if needs_review and adjudication_method != "fingerprint_authority" and human_action_required:
                method_counts["human_review_required"] += 1
            else:
                method_counts[adjudication_method] = method_counts.get(adjudication_method, 0) + 1

            idx = len(commercials) + 1
            bid = f"ad_{idx}"
            adj_payload = {
                "method": adjudication_method,
                "verdict": "accepted",
                "participating_detectors": participating_detectors,
                "detectors_voted_ad": voted_ad_ids,
                "detectors_voted_no_ad": voted_no_ad_ids,
                "proposals": competing_proposals,
                "ambiguity_reasons": ambiguity_reasons,
                "resolution_rationale": adjudication_rationale,
                "rubric_margin": round(rubric_margin, 3),
                "rubric_detail": rubric_detail,
                "human_action_required": bool(needs_review),
            }

            item = {
                "id": bid,
                "start_sec": round(s_sec, 3),
                "end_sec": round(e_sec, 3),
                "duration_sec": round(e_sec - s_sec, 3),
                "confidence": combined_conf,
                "needs_review": needs_review,
                "origin": "fingerprint" if (fp_reps and not prop_reps) else "adjudicated",
                "detectors_agreed": detectors_agreed,
                "pinned_by": {"start": start_pinned, "end": end_pinned},
                "fp_match_ids": fp_match_ids,
                "disagreements": disagreements,
                "adjudication": adj_payload,
                "reasoning": adjudication_rationale or f"Adjudicated ({adjudication_method}: {', '.join(detectors_agreed)})",
                "signals": {
                    "snapped_start_black_silence": bool(ev0.get("snapped_start_black_silence", start_pinned == "ad_fingerprint")),
                    "snapped_end_black_silence": bool(ev0.get("snapped_end_black_silence", end_pinned == "ad_fingerprint")),
                    "start_reasons": ev0.get("start_reasons") or [],
                    "end_reasons": ev0.get("end_reasons") or [],
                    "extended_half_break": bool(ev0.get("extended_half_break", False)),
                },
            }
            commercials.append(item)
            adjudication_audit.append({
                "break_id": bid,
                "start_sec": item["start_sec"],
                "end_sec": item["end_sec"],
                **adj_payload,
            })
            if needs_review:
                difficult_judgments.append({
                    "break_id": bid,
                    "start_sec": item["start_sec"],
                    "end_sec": item["end_sec"],
                    "confidence": combined_conf,
                    "reason": "; ".join(disagreements) if disagreements else adjudication_rationale,
                    "detectors_agreed": detectors_agreed,
                    "adjudication_method": adjudication_method,
                    "proposals": competing_proposals,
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
            "adjudication_audit": adjudication_audit,
            "pending_candidates": pending_candidates,
            "resolver_meta": {
                "resolver": f"{desc.id}@{desc.version}",
                "participating_detectors": participating_detectors,
                "detector_weights": weights,
                "total_reports_in": len(reports),
                "fp_pinned_breaks": sum(1 for c in commercials if c["fp_match_ids"]),
                "adjudication_counts": method_counts,
                "rejected_false_positives": method_counts["rejected_false_positive"],
                "human_review_required": sum(1 for c in commercials if c["needs_review"]) + len(pending_candidates),
            },
        }


PLUGIN_CLASS = AdResolverV3Adjudicator
