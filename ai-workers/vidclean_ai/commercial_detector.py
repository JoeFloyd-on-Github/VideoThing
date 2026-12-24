"""
Hybrid Tier-1 (C++ telemetry) + Tier-2 (Ollama VLM) Commercial Detector.
Produces commercial intervals, kept show segments, and an explicit Difficult Judgments queue.
"""

from __future__ import annotations

from typing import Any
import numpy as np

from .ollama_judge import OllamaJudge


CORNER_MAP = {"top_left": 0, "top_right": 1, "bottom_left": 2, "bottom_right": 3}


def _find_black_gates(timeline: list[dict[str, Any]]) -> list[tuple[float, float]]:
    """Find contiguous black/fade-to-black intervals (typical commercial bookends)."""
    gates: list[tuple[float, float]] = []
    in_blk = False
    s = 0.0
    e = 0.0
    for fr in timeline:
        if fr["blk"] > 0.55:
            if not in_blk:
                in_blk = True
                s = fr["t"]
            e = fr["t"]
        else:
            if in_blk and (e - s) >= 0.12:
                gates.append((s, e))
            in_blk = False
    if in_blk and (e - s) >= 0.12:
        gates.append((s, e))
    return gates


def _nearest_keyframe_distance(keyframes: list[float], t: float) -> float:
    if not keyframes:
        return 0.0
    return float(min(abs(kf - t) for kf in keyframes))


def apply_conservative_commercial_shrink(
    commercials: list[dict[str, Any]],
    duration_sec: float,
) -> list[dict[str, Any]]:
    """
    Mode 1 (Fully Automatic Conservative Batch):
    Whenever a commercial boundary has uncertainty (needs_review, low confidence, missing fade ramp,
    or unsnapped black/silence gate), shrink the removal window INWARD so original program content
    is never accidentally cut. Very low-confidence or over-shrunk breaks (< 20s) are skipped.
    """
    safe_breaks: list[dict[str, Any]] = []
    for c in commercials:
        sig = c.get("signals") or {}
        conf = float(c.get("confidence", 0.8))
        if conf < 0.65:
            continue  # Too uncertain for unattended auto-cut; preserve original content
        s_t = float(c["start_sec"])
        e_t = float(c["end_sec"])
        s_uncertain = (not sig.get("snapped_start_black_silence", True)) or float(sig.get("start_fade_score", 0.5)) < 0.25 or conf < 0.85
        e_uncertain = (not sig.get("snapped_end_black_silence", True)) or float(sig.get("end_fade_score", 0.5)) < 0.20 or bool(sig.get("deep_inspected_end")) or conf < 0.85

        shrink_s = 3.0 if s_uncertain else 0.0
        shrink_e = 3.5 if e_uncertain else 0.0
        new_s = min(duration_sec, s_t + shrink_s)
        new_e = max(0.0, e_t - shrink_e)
        if new_e - new_s < 20.0:
            continue
        item = dict(c)
        item["start_sec"] = round(new_s, 3)
        item["end_sec"] = round(new_e, 3)
        item["duration_sec"] = round(new_e - new_s, 3)
        item["origin"] = "conservative_shrunk" if (shrink_s > 0.0 or shrink_e > 0.0) else "auto"
        item["conservative_shrink_sec"] = {"start": shrink_s, "end": shrink_e}
        safe_breaks.append(item)
    return safe_breaks


def detect_commercials(
    analysis: dict[str, Any],
    judge: OllamaJudge | None = None,
    min_ad_sec: float = 4.0,
    max_ad_sec: float = 360.0,
    progress_cb: Any = None,
    cancel_check: Any = None,
    conservative_mode: bool = False,
    stream_progress_cb: Any = None,
    dump_features_path: str | None = None,
) -> dict[str, Any]:
    """
    Detect commercial breaks using black-frame/silence gates, loudness shifts,
    static BUG drop-outs, brightness/cut density, and Ollama VLM boundary adjudication.
    """
    judge = judge or OllamaJudge()
    timeline = analysis["timeline"]
    keyframes = analysis.get("keyframe_pts", [])
    duration = analysis["stream"]["duration_sec"]
    video_path = analysis["stream"]["path"]

    # Primary Engine for real broadcasts (>= 3 min):
    # Custom C++20 + CUDA sm_61 Audio+Video Signal Processing & Logically Consistent DP Break Solver
    # (`vidclean-core comdetect`): auto-learns corner BUG watermark templates on GPU, extracts 10 Hz
    # audio loudness/compression/silence + keyframe video signals on GPU, solves globally optimal
    # asymmetric Start/End breaks with soft sub-30s alignment, and snaps to exact black/silence frames!
    if duration >= 180.0:
        import json as _json
        import os as _os
        import subprocess as _sub
        from pathlib import Path as _Path
        from .gpu_store import GpuVideoStore

        cd: dict[str, Any] | None = None
        store = GpuVideoStore.instance()
        if store.available:
            if progress_cb:
                progress_cb(1, 3, "Ingesting source into 3-Tier GPU VRAM Store & running zero-copy NVDEC CUDA comdetect...")
            if cancel_check:
                cancel_check()
            try:
                cd = store.comdetect_from_vram(
                    video_path,
                    compute_gpu=0,
                    prefer_storage_gpu=-1,
                    progress_cb=stream_progress_cb,
                    dump_features_path=dump_features_path,
                )
            except Exception:
                cd = None

        if cd is None:
            repo_root = _Path(_os.environ.get("VIDCLEAN_ROOT", _Path(__file__).resolve().parents[2]))
            core_bin = repo_root / "core-cpp" / "build" / "vidclean-core"
            if core_bin.exists():
                if progress_cb:
                    progress_cb(1, 3, "Running CUDA sm_61 Audio+Video Signal Processing & DP Break Solver...")
                if cancel_check:
                    cancel_check()
                cmd = [str(core_bin), "comdetect", video_path, "--gpu", "0"]
                if dump_features_path:
                    cmd.extend(["--dump-features", str(dump_features_path)])
                res_p = _sub.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if res_p.returncode == 0 and res_p.stdout.strip():
                    try:
                        cd = _json.loads(res_p.stdout)
                    except Exception:
                        cd = None

        if cd is not None:
            if True:
                try:
                    breaks = cd.get("breaks") or []
                    tier_tag = cd.get("storage_tier", "disk")
                    if progress_cb:
                        progress_cb(3, 3, f"CUDA Signal DP ({tier_tag}) found {len(breaks)} commercial breaks in {cd.get('elapsed_sec', 0.0):.1f}s")
                    commercials_out: list[dict[str, Any]] = []
                    djs_out: list[dict[str, Any]] = []
                    for idx_b, b in enumerate(breaks, start=1):
                        s_t = float(b["start_sec"])
                        e_t = float(b["end_sec"])
                        conf = float(b.get("confidence", 0.8))
                        needs_rev = bool(b.get("needs_review", True))
                        reason = str(b.get("reasoning", ""))
                        eng = f"cuda_signal_dp ({cd.get('dominant_bug_name', 'none')} BUG, {tier_tag})"
                        commercials_out.append({
                            "id": f"ad_{idx_b}",
                            "start_sec": s_t,
                            "end_sec": e_t,
                            "duration_sec": round(e_t - s_t, 3),
                            "confidence": conf,
                            "is_difficult_judgment": needs_rev,
                            "requires_smart_cut_boundary": False,
                            "nearest_kf_dist_end_sec": 0.0,
                            "signals": b,
                            "vlm_start": {"classification": "commercial_start", "confidence": conf, "reasoning": reason, "engine": eng, "is_difficult_judgment": needs_rev},
                            "vlm_end": {"classification": "commercial_end", "confidence": conf, "reasoning": reason, "engine": eng, "is_difficult_judgment": needs_rev},
                        })
                        # Surface BOTH Start and End cuts for every break in the Cut Inspector UI
                        djs_out.append({
                            "id": f"dj_ad_{idx_b}_start",
                            "category": "commercial_boundary",
                            "timestamp_sec": s_t,
                            "end_sec": e_t,
                            "severity": "medium" if not b.get("snapped_start_black_silence") else "low",
                            "title": f"Break #{idx_b} — START ({'Needs Review' if needs_rev else 'Snapped Black/Sil'})",
                            "reasoning": reason,
                            "engine": eng,
                            "confidence": conf,
                            "status": "pending" if needs_rev else "approved",
                            "recommended_action": "cut_commercial",
                        })
                        no_end_fade = float(b.get("end_fade_score", 0.0)) < 0.20
                        end_title = (
                            f"Break #{idx_b} — END (No Fade-In — Deep Inspected)"
                            if (b.get("deep_inspected_end") and no_end_fade)
                            else f"Break #{idx_b} — END ({'Needs Review' if needs_rev else 'Snapped Fade-In'})"
                        )
                        djs_out.append({
                            "id": f"dj_ad_{idx_b}_end",
                            "category": "commercial_boundary",
                            "timestamp_sec": e_t,
                            "end_sec": e_t,
                            "severity": "high" if no_end_fade else ("medium" if not b.get("snapped_end_black_silence") else "low"),
                            "title": end_title,
                            "reasoning": reason,
                            "engine": eng,
                            "confidence": conf,
                            "status": "pending" if (needs_rev or no_end_fade) else "approved",
                            "recommended_action": "cut_commercial",
                        })
                    if conservative_mode:
                        commercials_out = apply_conservative_commercial_shrink(commercials_out, duration)
                    show_segs_out: list[dict[str, Any]] = []
                    cur_t = 0.0
                    for idx_c, ad in enumerate(commercials_out):
                        if ad["start_sec"] - cur_t > 0.5:
                            show_segs_out.append({
                                "act": len(show_segs_out) + 1,
                                "start_sec": round(cur_t, 3),
                                "end_sec": ad["start_sec"],
                                "duration_sec": round(ad["start_sec"] - cur_t, 3),
                            })
                        cur_t = max(cur_t, ad["end_sec"])
                    if duration - cur_t > 0.5:
                        show_segs_out.append({
                            "act": len(show_segs_out) + 1,
                            "start_sec": round(cur_t, 3),
                            "end_sec": round(duration, 3),
                            "duration_sec": round(duration - cur_t, 3),
                        })
                    return {
                        "program_boundaries": {
                            "program_start_sec": 0.0,
                            "program_end_sec": round(duration, 3),
                            "lead_in_trim": None,
                            "post_roll_trim": None,
                        },
                        "commercials": commercials_out,
                        "show_segments": show_segs_out,
                        "difficult_judgments": djs_out,
                        "detector_engine": "cuda_signal_dp",
                    }
                except Exception:
                    pass

    if not timeline:
        return {"commercials": [], "show_segments": [], "difficult_judgments": []}

    # Determine dominant static corner BUG (if any)
    bug_idx = None
    if analysis.get("static_bugs"):
        best_bug = max(analysis["static_bugs"], key=lambda b: b["persistence_ratio"])
        bug_idx = CORNER_MAP.get(best_bug["corner"])

    # Baseline show metrics (median across non-black frames)
    non_blk = [f for f in timeline if f["blk"] < 0.5]
    base_adb = float(np.median([f["adb"] for f in non_blk])) if non_blk else -24.0
    base_luma = float(np.median([f["lm"] for f in non_blk])) if non_blk else 80.0
    base_bug_e = float(np.median([f["ce"][bug_idx] for f in non_blk])) if (bug_idx is not None and non_blk) else 0.0

    gates = _find_black_gates(timeline)

    # Detect Pre-Roll Start-of-Program Lead-In & Post-Roll Outro trims
    program_start_sec = 0.0
    program_end_sec = duration
    lead_in_trim: dict[str, Any] | None = None
    post_roll_trim: dict[str, Any] | None = None
    interior_gates = list(gates)

    if interior_gates:
        g0_s, g0_e = interior_gates[0]
        # Lead-in: short pre-roll (< 12.5s) ending in a studio-black/silence transition
        if 0.6 <= g0_s <= 12.5:
            g0_frames = [f for f in timeline if g0_s <= f["t"] <= g0_e]
            g0_sil = any(f["adb"] < -34.0 for f in g0_frames)
            if g0_sil:
                program_start_sec = round(g0_e, 3)
                lead_in_trim = {
                    "start_sec": 0.0,
                    "end_sec": program_start_sec,
                    "duration_sec": program_start_sec,
                    "reason": "Pre-roll lead-in / previous program outro before opening black-silence gate",
                }
                interior_gates = interior_gates[1:]

    if interior_gates:
        gl_s, gl_e = interior_gates[-1]
        tail_dur = duration - gl_s
        # Post-roll: trailing promo/outro (< 10.5s) preceded by a studio-black/silence gate
        if 0.6 <= tail_dur <= 10.5 and gl_s > program_start_sec + 10.0:
            gl_frames = [f for f in timeline if gl_s <= f["t"] <= gl_e]
            gl_sil = any(f["adb"] < -34.0 for f in gl_frames)
            if gl_sil:
                program_end_sec = round(gl_s, 3)
                post_roll_trim = {
                    "start_sec": program_end_sec,
                    "end_sec": round(duration, 3),
                    "duration_sec": round(duration - program_end_sec, 3),
                    "reason": "Trailing post-roll station promo after closing black-silence gate",
                }
                interior_gates = interior_gates[:-1]

    # Candidate commercial intervals between pairs of interior black gates
    raw_candidates: list[dict[str, Any]] = []
    i = 0
    while i < len(interior_gates) - 1:
        g1_s, g1_e = interior_gates[i]
        best_j = None
        best_score = 0.0
        best_meta: dict[str, Any] = {}

        for j in range(i + 1, len(interior_gates)):
            g2_s, g2_e = interior_gates[j]
            span = g2_e - g1_s
            if span < min_ad_sec:
                continue
            if span > max_ad_sec:
                break

            seg_frames = [f for f in timeline if g1_e <= f["t"] <= g2_s and f["blk"] < 0.5]
            if len(seg_frames) < 10:
                continue

            seg_adb = float(np.mean([f["adb"] for f in seg_frames]))
            seg_luma = float(np.mean([f["lm"] for f in seg_frames]))
            loud_delta = seg_adb - base_adb
            luma_delta = seg_luma - base_luma

            # Check if static network BUG vanished during this interval
            bug_dropped = False
            if bug_idx is not None and base_bug_e > 4.0:
                seg_bug_e = float(np.mean([f["ce"][bug_idx] for f in seg_frames]))
                if seg_bug_e < base_bug_e * 0.58:
                    bug_dropped = True

            # Check silence at both gates
            g1_frames = [f for f in timeline if g1_s <= f["t"] <= g1_e]
            g2_frames = [f for f in timeline if g2_s <= f["t"] <= g2_e]
            g1_sil = any(f["adb"] < -34.0 for f in g1_frames)
            g2_sil = any(f["adb"] < -34.0 for f in g2_frames)

            # Check for internal dark bumper (e.g., "WE'LL BE RIGHT BACK" card at start of break)
            first_2s = [f for f in seg_frames if f["t"] < g1_e + 1.8]
            rest_seg = [f for f in seg_frames if f["t"] >= g1_e + 1.8]
            bumper_cue = False
            if first_2s and rest_seg:
                l_first = float(np.mean([f["lm"] for f in first_2s]))
                l_rest = float(np.mean([f["lm"] for f in rest_seg]))
                if l_first < 65.0 and (l_rest - l_first) > 55.0:
                    bumper_cue = True

            # Score likelihood that [g1_s, g2_e] is a commercial break
            score = 0.0
            if loud_delta > 2.2:
                score += 0.35
            if luma_delta > 25.0:
                score += 0.28
            if bug_dropped:
                score += 0.25
            if g1_sil and g2_sil:
                score += 0.18
            if score > best_score and score >= 0.55:
                best_score = score
                best_j = j
                best_meta = {
                    "start_sec": round(g1_s, 3),
                    "end_sec": round(g2_e, 3),
                    "loudness_delta_db": round(loud_delta, 2),
                    "luma_delta": round(luma_delta, 1),
                    "bug_dropped": bug_dropped,
                    "g1_silence": g1_sil,
                    "g2_silence": g2_sil,
                    "bumper_cue": bumper_cue,
                    "heuristic_score": round(min(0.99, score), 3),
                }
                break  # Take earliest closing gate for this commercial break

        if best_j is not None:
            raw_candidates.append(best_meta)
            i = best_j + 1
        else:
            i += 1

    # Tier 2: Adjudicate each commercial break with Ollama VLM & populate Difficult Judgments
    commercials: list[dict[str, Any]] = []
    difficult_judgments: list[dict[str, Any]] = []

    total_vlm_calls = max(1, len(raw_candidates) * 2)
    done_vlm_calls = 0
    for idx, cand in enumerate(raw_candidates):
        if cancel_check:
            cancel_check()
        s_t = cand["start_sec"]
        e_t = cand["end_sec"]
        kf_dist_s = _nearest_keyframe_distance(keyframes, s_t)
        kf_dist_e = _nearest_keyframe_distance(keyframes, e_t)

        if progress_cb:
            progress_cb(done_vlm_calls, total_vlm_calls, f"VLM judging break {idx + 1}/{len(raw_candidates)} start @ {s_t:.1f}s")
        vlm_start = judge.adjudicate_commercial_boundary(
            video_path, s_t, "start",
            {
                "black_fade": True,
                "audio_silence": cand["g1_silence"],
                "bug_dropped": cand["bug_dropped"],
                "loudness_delta_db": cand["loudness_delta_db"],
                "bumper_cue": cand["bumper_cue"],
                "mid_gop_cut": kf_dist_s > 0.12,
                "nearest_kf_dist_sec": round(kf_dist_s, 3),
            },
        )
        done_vlm_calls += 1
        if cancel_check:
            cancel_check()
        if progress_cb:
            progress_cb(done_vlm_calls, total_vlm_calls, f"VLM judging break {idx + 1}/{len(raw_candidates)} end @ {e_t:.1f}s")
        vlm_end = judge.adjudicate_commercial_boundary(
            video_path, e_t, "end",
            {
                "black_fade": True,
                "audio_silence": cand["g2_silence"],
                "bug_dropped": cand["bug_dropped"],
                "loudness_delta_db": cand["loudness_delta_db"],
                "bumper_cue": False,
                "mid_gop_cut": kf_dist_e > 0.12,
                "nearest_kf_dist_sec": round(kf_dist_e, 3),
            },
        )
        done_vlm_calls += 1
        if progress_cb:
            progress_cb(done_vlm_calls, total_vlm_calls, f"Completed break {idx + 1}/{len(raw_candidates)} VLM checks")

        # Apply converged bisecting cut-point refinement whenever VLM converged cleanly!
        if (
            isinstance(vlm_start.get("refined_timestamp_sec"), (int, float))
            and not vlm_start.get("is_difficult_judgment", True)
            and abs(float(vlm_start["refined_timestamp_sec"]) - s_t) <= 10.0
        ):
            s_t = round(float(vlm_start["refined_timestamp_sec"]), 3)
            kf_dist_s = _nearest_keyframe_distance(keyframes, s_t)
        if (
            isinstance(vlm_end.get("refined_timestamp_sec"), (int, float))
            and not vlm_end.get("is_difficult_judgment", True)
            and abs(float(vlm_end["refined_timestamp_sec"]) - e_t) <= 10.0
            and float(vlm_end["refined_timestamp_sec"]) > s_t + 3.0
        ):
            e_t = round(float(vlm_end["refined_timestamp_sec"]), 3)
            kf_dist_e = _nearest_keyframe_distance(keyframes, e_t)

        combined_conf = round(0.5 * (vlm_start["confidence"] + vlm_end["confidence"]), 3)
        is_diff = bool(vlm_start["is_difficult_judgment"] or vlm_end["is_difficult_judgment"] or combined_conf < 0.82)

        entry = {
            "id": f"ad_{idx + 1}",
            "start_sec": s_t,
            "end_sec": e_t,
            "duration_sec": round(e_t - s_t, 3),
            "confidence": combined_conf,
            "is_difficult_judgment": is_diff,
            "requires_smart_cut_boundary": kf_dist_e > 0.12 or kf_dist_s > 0.12,
            "nearest_kf_dist_end_sec": round(kf_dist_e, 3),
            "signals": cand,
            "vlm_start": vlm_start,
            "vlm_end": vlm_end,
        }
        commercials.append(entry)

        if vlm_start["is_difficult_judgment"]:
            difficult_judgments.append({
                "id": f"dj_ad_{idx + 1}_start",
                "category": "commercial_boundary",
                "timestamp_sec": s_t,
                "end_sec": e_t,
                "severity": "medium" if not cand["bumper_cue"] else "high",
                "title": f"Commercial Break #{idx + 1} Start ({'Network Bumper Detected' if cand['bumper_cue'] else 'Boundary Review'})",
                "reasoning": vlm_start["reasoning"],
                "engine": vlm_start["engine"],
                "confidence": vlm_start["confidence"],
                "status": "pending",
                "recommended_action": "cut_commercial",
            })
        if vlm_end["is_difficult_judgment"]:
            difficult_judgments.append({
                "id": f"dj_ad_{idx + 1}_end",
                "category": "smart_cut_boundary" if kf_dist_e > 0.12 else "commercial_boundary",
                "timestamp_sec": e_t,
                "end_sec": e_t,
                "severity": "medium",
                "title": f"Commercial Break #{idx + 1} End (Mid-GOP Smart-Cut Boundary)",
                "reasoning": vlm_end["reasoning"],
                "engine": vlm_end["engine"],
                "confidence": vlm_end["confidence"],
                "status": "pending",
                "recommended_action": "smart_cut_boundary",
            })

    # Compute inverse kept show segments strictly within [program_start_sec, program_end_sec]
    show_segments: list[dict[str, Any]] = []
    cursor = program_start_sec
    for idx, ad in enumerate(commercials):
        if ad["start_sec"] - cursor > 0.5:
            show_segments.append({
                "act": idx + 1,
                "start_sec": round(cursor, 3),
                "end_sec": round(ad["start_sec"], 3),
                "duration_sec": round(ad["start_sec"] - cursor, 3),
            })
        cursor = ad["end_sec"]
    if program_end_sec - cursor > 0.5:
        show_segments.append({
            "act": len(show_segments) + 1,
            "start_sec": round(cursor, 3),
            "end_sec": round(program_end_sec, 3),
            "duration_sec": round(program_end_sec - cursor, 3),
        })

    return {
        "program_boundaries": {
            "program_start_sec": program_start_sec,
            "program_end_sec": program_end_sec,
            "lead_in_trim": lead_in_trim,
            "post_roll_trim": post_roll_trim,
        },
        "commercials": commercials,
        "show_segments": show_segments,
        "difficult_judgments": difficult_judgments,
    }
