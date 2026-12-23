"""
Multi-Version Temporal Aligner & Best-Master Cross-Version Splice Planner.
Aligns commercial-free content timelines across multiple recordings of the same movie/show
using 64-bit perceptual dHash correlation, then builds an optimal Master EDL that rescues
defects (baked dropouts, freezes, animated promo banners) from cleaner alternate airings.
"""

from __future__ import annotations

from typing import Any
import numpy as np


def _hamming64(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def _build_content_index(analysis: dict[str, Any], show_segments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Build a commercial-free canonical content timeline sampled at ~2 fps:
    each entry maps {show_t, rec_t, dhash, comb, block, chr, ban, defect_penalty}.
    """
    timeline = analysis["timeline"]
    defects = analysis.get("defects", [])
    entries: list[dict[str, Any]] = []
    show_cursor = 0.0

    for seg in show_segments:
        s0, s1 = seg["start_sec"], seg["end_sec"]
        seg_frames = [f for f in timeline if s0 <= f["t"] <= s1]
        if not seg_frames:
            continue
        last_kept = -1.0
        for f in seg_frames:
            local_t = f["t"] - s0
            if last_kept >= 0.0 and (local_t - last_kept) < 0.25:
                continue
            last_kept = local_t
            st = show_cursor + local_t
            # Sum defect penalties active at this recording timestamp
            pen = 0.0
            active_defects = []
            for d in defects:
                if d["start_sec"] - 0.15 <= f["t"] <= d["end_sec"] + 0.15:
                    w = {"baked_dropout": 100.0, "freeze_frame": 75.0, "transient_banner": 55.0, "combing_burst": 65.0}.get(
                        d["type"], 30.0
                    )
                    pen += w * max(0.4, float(d.get("severity", 0.7)))
                    active_defects.append(d["type"])
            entries.append({
                "show_t": round(st, 3),
                "rec_t": round(f["t"], 3),
                "dhash": int(f["dh"], 16),
                "comb": float(f["comb"]),
                "block": float(f["block"]),
                "chr": float(f["chr"]),
                "ban": float(f["ban"]),
                "corner_max": float(max(f.get("ce", [0.0]))),
                "penalty": round(pen, 2),
                "active_defects": active_defects,
            })
        show_cursor += (s1 - s0)
    return entries


def align_versions(
    base_idx: list[dict[str, Any]],
    alt_idx: list[dict[str, Any]],
) -> dict[str, Any]:
    """
    Align alt_idx to base_idx via 64-bit dHash Hamming similarity across +/-25s candidate offsets
    (handles arbitrary start-of-program lead-in differences + verifies frame-level match confidence).
    """
    if not base_idx or not alt_idx:
        return {"aligned": False, "offset_sec": 0.0, "mean_hamming": 64.0, "similarity_pct": 0.0}

    alt_map = {round(e["show_t"] * 4): e for e in alt_idx}
    best_off = 0.0
    best_ham = 64.0
    for shift_steps in range(-100, 101):  # +/- 25.0 seconds search window
        hams = []
        for e in base_idx[::2]:
            k = round(e["show_t"] * 4) + shift_steps
            ae = alt_map.get(k)
            if ae is not None:
                hams.append(_hamming64(e["dhash"], ae["dhash"]))
        if len(hams) >= max(8, len(base_idx) // 6):
            m = float(np.mean(hams))
            if m < best_ham:
                best_ham = m
                best_off = shift_steps * 0.25

    sim_pct = round(max(0.0, 100.0 * (1.0 - best_ham / 64.0)), 2)
    return {
        "aligned": best_ham < 16.0,
        "offset_sec": round(best_off, 3),
        "mean_hamming": round(best_ham, 2),
        "similarity_pct": sim_pct,
    }


def _map_show_interval_to_rec(
    show_segments: list[dict[str, Any]],
    show_start: float,
    show_end: float,
) -> list[tuple[float, float]]:
    """Convert a show-timeline interval [show_start, show_end] into recording timestamps."""
    out: list[tuple[float, float]] = []
    cursor = 0.0
    for seg in show_segments:
        dur = seg["end_sec"] - seg["start_sec"]
        seg_s0, seg_s1 = cursor, cursor + dur
        ov0 = max(show_start, seg_s0)
        ov1 = min(show_end, seg_s1)
        if ov1 - ov0 > 0.08:
            rec0 = seg["start_sec"] + (ov0 - seg_s0)
            rec1 = seg["start_sec"] + (ov1 - seg_s0)
            out.append((round(rec0, 3), round(rec1, 3)))
        cursor += dur
    return out


def plan_best_master_splice(
    versions: list[dict[str, Any]],
    splice_padding_sec: float = 0.5,
) -> dict[str, Any]:
    """
    Given a list of version dicts:
      {"version_id": str, "label": str, "path": str, "analysis": dict, "commercials": dict}
    1. Ranks all versions objectively by overall quality, BUG cleanliness, deinterlace health, & completeness.
    2. Selects the highest-scoring complete version as Base (strongly favoring BUG-free clean broadcasts!).
    3. Aligns all other versions to Base's commercial-free timeline.
    4. Identifies every defect/banner window on Base and proposes a clean Cross-Version Rescue Splice
       from the cleanest, lowest-BUG aligned donor version!
    5. Emits a ready-to-execute SmartCut EDL + GUI splice rationale + Difficult Judgments for any splice.
    """
    if not versions:
        raise ValueError("No versions supplied to splice planner")

    enriched = []
    max_content_dur = max(
        sum(s["duration_sec"] for s in v["commercials"]["show_segments"]) or 1.0
        for v in versions
    )

    for v in versions:
        c_idx = _build_content_index(v["analysis"], v["commercials"]["show_segments"])
        show_segs = v["commercials"]["show_segments"]
        content_dur = sum(s["duration_sec"] for s in show_segs)
        completeness = min(1.0, content_dur / max_content_dur)
        q = v["analysis"]["quality"]
        deint = v["analysis"]["deinterlace"]

        # Count only defects that overlap kept show segments (ignore glitches inside cut commercials!)
        in_show_dropouts = 0
        in_show_freezes = 0
        in_show_banners = 0
        for d in v["analysis"].get("defects", []):
            overlaps_show = any(
                min(d["end_sec"], s["end_sec"]) - max(d["start_sec"], s["start_sec"]) > 0.05
                for s in show_segs
            )
            if not overlaps_show:
                continue
            if d["type"] == "baked_dropout":
                in_show_dropouts += 1
            elif d["type"] == "freeze_frame":
                in_show_freezes += 1
            elif d["type"] == "transient_banner":
                in_show_banners += 1

        # Strong anti-BUG bonus when a recording has ZERO static network BUGs and ZERO promo banners!
        static_bugs = v["analysis"].get("static_bugs", [])
        bug_clean = q["bug_cleanliness_score"]
        if len(static_bugs) == 0 and in_show_banners == 0:
            bug_clean = 100.0
        else:
            bug_clean = max(0.0, bug_clean - len(static_bugs) * 14.0)

        show_integrity = max(0.0, 100.0 - in_show_dropouts * 14.0 - in_show_freezes * 10.0)
        show_overall = (
            0.28 * show_integrity
            + 0.22 * q["compression_score"]
            + 0.24 * q["deinterlace_score"]
            + 0.26 * bug_clean
        )
        # Penalize incomplete captures & baked-in combing strongly when picking base
        rank_score = show_overall * (0.65 + 0.35 * completeness)
        if deint["classification"] == "still_interlaced_combed":
            rank_score -= 28.0
        enriched.append({
            **v,
            "content_index": c_idx,
            "content_duration_sec": round(content_dur, 3),
            "completeness_ratio": round(completeness, 3),
            "rank_score": round(rank_score, 2),
            "in_show_dropouts": in_show_dropouts,
            "in_show_freezes": in_show_freezes,
            "in_show_banners": in_show_banners,
            "static_bug_count": len(static_bugs),
        })

    enriched.sort(key=lambda x: x["rank_score"], reverse=True)
    base = enriched[0]
    base_stream = base["analysis"]["stream"]
    base_dur = base["content_duration_sec"]

    alignments: list[dict[str, Any]] = []
    donors = []
    for alt in enriched[1:]:
        al = align_versions(base["content_index"], alt["content_index"])
        alt_stream = alt["analysis"]["stream"]
        codec_compatible = (
            alt_stream["video_codec"] == base_stream["video_codec"]
            and alt_stream["width"] == base_stream["width"]
            and alt_stream["height"] == base_stream["height"]
            and abs(alt_stream["fps"] - base_stream["fps"]) < 0.2
            and alt["analysis"]["deinterlace"]["classification"] != "still_interlaced_combed"
        )
        al_entry = {
            "version_id": alt["version_id"],
            "label": alt["label"],
            **al,
            "lossless_splice_compatible": codec_compatible,
        }
        alignments.append(al_entry)
        if al["aligned"] and codec_compatible:
            donors.append((alt, al["offset_sec"]))

    # Find defect/banner windows on Base in canonical show-time
    base_defect_windows: list[dict[str, Any]] = []
    cursor = 0.0
    for seg in base["commercials"]["show_segments"]:
        s0, s1 = seg["start_sec"], seg["end_sec"]
        for d in base["analysis"].get("defects", []):
            ov0 = max(s0, d["start_sec"])
            ov1 = min(s1, d["end_sec"])
            if ov1 - ov0 > 0.05 and d["type"] in ("baked_dropout", "freeze_frame", "transient_banner", "combing_burst"):
                show_s = max(0.0, cursor + (ov0 - s0) - splice_padding_sec)
                show_e = min(base_dur, cursor + (ov1 - s0) + splice_padding_sec)
                base_defect_windows.append({
                    "show_start": round(show_s, 3),
                    "show_end": round(show_e, 3),
                    "defect_type": d["type"],
                    "details": d["details"],
                    "severity": d["severity"],
                })
        cursor += (s1 - s0)

    # Merge overlapping base defect windows
    base_defect_windows.sort(key=lambda w: w["show_start"])
    merged_windows: list[dict[str, Any]] = []
    for w in base_defect_windows:
        if merged_windows and w["show_start"] <= merged_windows[-1]["show_end"] + 0.4:
            merged_windows[-1]["show_end"] = max(merged_windows[-1]["show_end"], w["show_end"])
            merged_windows[-1]["defect_type"] += f"+{w['defect_type']}"
        else:
            merged_windows.append(dict(w))

    # For each defect window on Base, pick the cleanest, lowest-BUG donor version!
    rescue_splices: list[dict[str, Any]] = []
    difficult_judgments: list[dict[str, Any]] = []

    for idx, w in enumerate(merged_windows):
        best_donor = None
        best_donor_cost = 1e9
        best_donor_off = 0.0

        for donor, off in donors:
            donor_pts = [
                e for e in donor["content_index"]
                if (w["show_start"] + off) <= e["show_t"] <= (w["show_end"] + off)
            ]
            if not donor_pts:
                continue
            max_p = max(e["penalty"] for e in donor_pts)
            if max_p >= 5.0:
                continue
            mean_p = float(np.mean([e["penalty"] for e in donor_pts]))
            # Prefer a donor whose corners are BUG-free inside THIS exact segment window!
            mean_corner = float(np.mean([e["corner_max"] for e in donor_pts]))
            mean_block = float(np.mean([e["block"] for e in donor_pts]))
            seg_cost = mean_p + mean_corner * 1.4 + mean_block * 20.0
            if seg_cost < best_donor_cost:
                best_donor = donor
                best_donor_cost = seg_cost
                best_donor_off = off

        if best_donor is not None:
            rescue_splices.append({
                "id": f"splice_{idx + 1}",
                "show_start": w["show_start"],
                "show_end": w["show_end"],
                "donor_version_id": best_donor["version_id"],
                "donor_label": best_donor["label"],
                "donor_path": best_donor["path"],
                "donor_offset_sec": best_donor_off,
                "reason": f"Rescues Base '{w['defect_type']}' using clean aligned segment from {best_donor['label']}",
                "defect_replaced": w["defect_type"],
            })
            difficult_judgments.append({
                "id": f"dj_splice_{idx + 1}",
                "category": "cross_version_splice",
                "timestamp_sec": w["show_start"],
                "end_sec": w["show_end"],
                "severity": "medium",
                "title": f"Cross-Version Rescue Splice #{idx + 1} ({w['defect_type']})",
                "reasoning": (
                    f"Base ({base['label']}) has '{w['defect_type']}' at show {w['show_start']:.1f}s-{w['show_end']:.1f}s. "
                    f"Aligned {best_donor['label']} is verified clean here; verify color/BUG transition before signing off."
                ),
                "engine": "multi_version_aligner",
                "confidence": 0.91,
                "status": "pending",
                "recommended_action": f"splice_from_{best_donor['version_id']}",
            })

    # Build final Master SmartCut EDL in show order!
    edl_segments: list[dict[str, Any]] = []
    show_cur = 0.0
    for sp in rescue_splices:
        if sp["show_start"] - show_cur > 0.15:
            for r0, r1 in _map_show_interval_to_rec(base["commercials"]["show_segments"], show_cur, sp["show_start"]):
                edl_segments.append({
                    "source_path": base["path"],
                    "version_id": base["version_id"],
                    "version_label": base["label"],
                    "start_sec": r0,
                    "end_sec": r1,
                    "show_start": round(show_cur, 3),
                    "show_end": round(sp["show_start"], 3),
                    "label": f"base_{base['version_id']}",
                    "is_rescue_splice": False,
                })
        donor_obj = next(v for v in enriched if v["version_id"] == sp["donor_version_id"])
        for r0, r1 in _map_show_interval_to_rec(
            donor_obj["commercials"]["show_segments"],
            sp["show_start"] + sp["donor_offset_sec"],
            sp["show_end"] + sp["donor_offset_sec"],
        ):
            edl_segments.append({
                "source_path": donor_obj["path"],
                "version_id": donor_obj["version_id"],
                "version_label": donor_obj["label"],
                "start_sec": r0,
                "end_sec": r1,
                "show_start": round(sp["show_start"], 3),
                "show_end": round(sp["show_end"], 3),
                "label": f"rescue_{sp['defect_replaced']}_from_{donor_obj['version_id']}",
                "is_rescue_splice": True,
            })
        show_cur = sp["show_end"]

    if base_dur - show_cur > 0.15:
        for r0, r1 in _map_show_interval_to_rec(base["commercials"]["show_segments"], show_cur, base_dur):
            edl_segments.append({
                "source_path": base["path"],
                "version_id": base["version_id"],
                "version_label": base["label"],
                "start_sec": r0,
                "end_sec": r1,
                "show_start": round(show_cur, 3),
                "show_end": round(base_dur, 3),
                "label": f"base_{base['version_id']}",
                "is_rescue_splice": False,
            })

    # Estimate expected master quality improvement
    projected_overall = min(99.0, round(base["analysis"]["quality"]["overall_score"] + len(rescue_splices) * 8.5, 1))

    return {
        "base_version_id": base["version_id"],
        "base_label": base["label"],
        "version_rankings": [
            {
                "version_id": v["version_id"],
                "label": v["label"],
                "rank_score": v["rank_score"],
                "overall_quality": round(v["analysis"]["quality"]["overall_score"], 1),
                "integrity_score": round(v["analysis"]["quality"]["integrity_score"], 1),
                "compression_score": round(v["analysis"]["quality"]["compression_score"], 1),
                "deinterlace_score": round(v["analysis"]["quality"]["deinterlace_score"], 1),
                "bug_cleanliness_score": round(v["analysis"]["quality"]["bug_cleanliness_score"], 1),
                "deinterlace_class": v["analysis"]["deinterlace"]["classification"],
                "baked_dropouts": v["in_show_dropouts"],
                "freezes": v["in_show_freezes"],
                "transient_banners": v["in_show_banners"],
                "completeness_ratio": v["completeness_ratio"],
            }
            for v in enriched
        ],
        "alignments": alignments,
        "rescue_splices": rescue_splices,
        "projected_master_score": projected_overall,
        "edl": {
            "mode": "smart_boundary",
            "keyframe_snap_tolerance_sec": 0.12,
            "segments": edl_segments,
        },
        "difficult_judgments": difficult_judgments,
    }
