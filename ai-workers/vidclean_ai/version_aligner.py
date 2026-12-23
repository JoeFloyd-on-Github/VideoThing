"""
Multi-Version Temporal Aligner & Best-Master Cross-Version Splice Planner.
Aligns commercial-free content timelines across multiple recordings of the same movie/show
using 64-bit perceptual dHash correlation, then builds an optimal Master EDL that rescues
defects (baked dropouts, freezes, animated promo banners) from cleaner alternate airings.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any
import numpy as np


def _hamming64(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def _probe_video_basic(path: Path) -> dict[str, Any]:
    """Fast ffprobe check for duration, resolution, fps, and codec."""
    cmd = [
        "ffprobe", "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=codec_name,width,height,r_frame_rate:format=duration",
        "-of", "json",
        str(path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
    if res.returncode != 0:
        raise RuntimeError(res.stderr.strip() or "ffprobe failed to read video stream")
    data = json.loads(res.stdout or "{}")
    streams = data.get("streams") or []
    if not streams:
        raise RuntimeError("No video stream found in file")
    st = streams[0]
    dur = float((data.get("format") or {}).get("duration") or 0.0)
    if dur <= 0.1:
        raise RuntimeError("Video duration is zero or unreadable")
    return {
        "duration_sec": round(dur, 2),
        "width": int(st.get("width") or 0),
        "height": int(st.get("height") or 0),
        "codec": str(st.get("codec_name") or "unknown"),
    }


def _dhash_from_gray9x8(buf: bytes) -> int:
    """Compute 64-bit horizontal difference hash from 72-byte (9x8) grayscale frame."""
    h = 0
    bit = 0
    for r in range(8):
        row_off = r * 9
        for c in range(8):
            if buf[row_off + c] > buf[row_off + c + 1]:
                h |= (1 << bit)
            bit += 1
    return h


def _sample_video_fingerprints(path: Path, duration_sec: float, step_sec: float) -> list[tuple[int, np.ndarray] | None]:
    """
    Sample a uniform-time-grid sequence of (64-bit luma dHash, 9x8x3 RGB float vector)
    across [4%, 96%] of a recording. None marks solid black / uniform fade frames.
    Uniform `step_sec` across files enables true temporal-shift correlation.
    """
    start = duration_sec * 0.04
    span = max(1.0, duration_sec * 0.92)
    fps = 1.0 / max(step_sec, 0.25)
    frames: list[tuple[int, np.ndarray] | None] = []

    if duration_sec <= 180.0:
        cmd = [
            "ffmpeg", "-v", "error",
            "-ss", f"{start:.2f}", "-t", f"{span:.2f}",
            "-i", str(path),
            "-vf", f"fps={fps:.5f},scale=9:8:flags=area,format=rgb24",
            "-f", "rawvideo", "pipe:1",
        ]
        res = subprocess.run(cmd, capture_output=True, timeout=30)
        raw = res.stdout
        stride = 9 * 8 * 3
        for off in range(0, len(raw) - stride + 1, stride):
            rgb = np.frombuffer(raw[off:off + stride], dtype=np.uint8).reshape(8, 9, 3).astype(np.float32)
            gray = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
            if float(gray.max() - gray.min()) < 12.0:
                frames.append(None)
                continue
            h = _dhash_from_gray9x8(gray.astype(np.uint8).tobytes())
            bc = h.bit_count()
            if 4 <= bc <= 60:
                frames.append((h, rgb))
            else:
                frames.append(None)
    else:
        n_steps = max(12, min(48, int(span / step_sec)))
        for i in range(n_steps):
            ts = start + i * step_sec
            if ts >= duration_sec - 0.2:
                break
            cmd = [
                "ffmpeg", "-v", "error",
                "-ss", f"{ts:.2f}", "-i", str(path),
                "-frames:v", "1",
                "-vf", "scale=9:8:flags=area,format=rgb24",
                "-f", "rawvideo", "pipe:1",
            ]
            res = subprocess.run(cmd, capture_output=True, timeout=15)
            stride = 9 * 8 * 3
            if len(res.stdout) >= stride:
                rgb = np.frombuffer(res.stdout[:stride], dtype=np.uint8).reshape(8, 9, 3).astype(np.float32)
                gray = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
                if float(gray.max() - gray.min()) < 12.0:
                    frames.append(None)
                    continue
                h = _dhash_from_gray9x8(gray.astype(np.uint8).tobytes())
                bc = h.bit_count()
                frames.append((h, rgb) if 4 <= bc <= 60 else None)
            else:
                frames.append(None)
    return frames


def _pairwise_visual_distance(
    frames_a: list[tuple[int, np.ndarray] | None],
    frames_b: list[tuple[int, np.ndarray] | None],
) -> tuple[float, float]:
    """
    Temporal-shift-consistent visual comparison (luma dHash + RGB chroma MAE).
    Searches candidate time offsets so recordings of the same show/movie align
    in temporal order (tolerating lead-in offsets and commercial breaks via 30th-percentile
    aligned distance), while unrelated programs fail both temporal dHash and color match.
    Returns (combined_distance_0_to_64, best_dhash_hamming).
    """
    na, nb = len(frames_a), len(frames_b)
    valid_a = sum(1 for x in frames_a if x is not None)
    valid_b = sum(1 for x in frames_b if x is not None)
    if valid_a < 4 or valid_b < 4:
        return 64.0, 64.0

    min_overlap = max(5, min(valid_a, valid_b) // 3)
    best_combined = 64.0
    best_ham = 64.0

    for shift in range(-nb + min_overlap, na - min_overlap + 1):
        hams: list[float] = []
        rgbs: list[float] = []
        for i in range(na):
            j = i - shift
            if 0 <= j < nb:
                fa = frames_a[i]
                fb = frames_b[j]
                if fa is not None and fb is not None:
                    hams.append(float(_hamming64(fa[0], fb[0])))
                    # Mean absolute RGB difference normalized to 0..64 scale
                    rgb_mae = float(np.mean(np.abs(fa[1] - fb[1])))
                    rgbs.append(min(64.0, (rgb_mae / 255.0) * 160.0))
        if len(hams) >= min_overlap:
            # 30th percentile handles up to ~35% differing commercial breaks cleanly
            h_p30 = float(np.percentile(hams, 30))
            r_p30 = float(np.percentile(rgbs, 30))
            combined = 0.60 * h_p30 + 0.40 * r_p30
            if combined < best_combined:
                best_combined = combined
                best_ham = h_p30

    return round(best_combined, 2), round(best_ham, 2)


def validate_recording_set(
    recording_paths: list[str],
    max_distance_threshold: float = 11.5,
    max_hamming_threshold: float = 9.0,
) -> dict[str, Any]:
    """
    Fast pre-flight set-coherence check before full pipeline ingestion.
    Detects:
      - Missing / unreadable / non-video files ('invalid')
      - Files that do not visually match the rest of the recording set ('mismatch')
    Returns per-file verdicts, similarity %, duration, resolution, and overall `all_matched`.
    """
    items: list[dict[str, Any]] = []
    # Pass 1: ffprobe all files first so we can choose a shared uniform time step
    for raw_path in recording_paths:
        p = Path(raw_path)
        entry: dict[str, Any] = {
            "path": str(p),
            "filename": p.name,
            "status": "invalid",
            "in_set": False,
            "similarity_pct": 0.0,
            "mean_hamming": 64.0,
            "duration_sec": 0.0,
            "resolution": "",
            "codec": "",
            "reason": "",
            "_frames": [],
        }
        if not p.exists() or not p.is_file():
            entry["reason"] = "File does not exist on disk"
            items.append(entry)
            continue
        try:
            meta = _probe_video_basic(p)
            entry["duration_sec"] = meta["duration_sec"]
            entry["resolution"] = f"{meta['width']}x{meta['height']}"
            entry["codec"] = meta["codec"]
            entry["status"] = "probed"
        except Exception as exc:
            entry["reason"] = f"Unreadable video file: {exc}"
        items.append(entry)

    probed_durs = [it["duration_sec"] for it in items if it["status"] == "probed"]
    ref_dur = float(np.median(probed_durs)) if probed_durs else 60.0
    # Shared uniform time step (~36 samples across the median duration)
    step_sec = max(0.75, min(60.0, (ref_dur * 0.92) / 36.0))

    # Pass 2: sample uniform-grid (dHash, RGB) fingerprints
    for it in items:
        if it["status"] != "probed":
            continue
        try:
            frames = _sample_video_fingerprints(Path(it["path"]), it["duration_sec"], step_sec)
            non_black = sum(1 for f in frames if f is not None)
            if non_black < 4:
                it["status"] = "invalid"
                it["reason"] = "Could not extract enough non-black video frames to fingerprint"
            else:
                it["_frames"] = frames
                it["status"] = "pending"
        except Exception as exc:
            it["status"] = "invalid"
            it["reason"] = f"Failed to fingerprint video: {exc}"

    valid_idxs = [i for i, it in enumerate(items) if it["status"] == "pending"]

    if len(valid_idxs) == 1:
        it = items[valid_idxs[0]]
        it["status"] = "match"
        it["in_set"] = True
        it["similarity_pct"] = 100.0
        it["mean_hamming"] = 0.0
        it["reason"] = "Single valid recording (ready for commercial removal & restoration)"
    elif len(valid_idxs) >= 2:
        # Compute pairwise temporal visual distance & duration compatibility
        adj: dict[int, list[int]] = {i: [] for i in valid_idxs}
        pair_dist: dict[tuple[int, int], float] = {}
        pair_ham: dict[tuple[int, int], float] = {}
        for pos_a, ia in enumerate(valid_idxs):
            for ib in valid_idxs[pos_a + 1:]:
                dist, ham = _pairwise_visual_distance(items[ia]["_frames"], items[ib]["_frames"])
                pair_dist[(ia, ib)] = dist
                pair_dist[(ib, ia)] = dist
                pair_ham[(ia, ib)] = ham
                pair_ham[(ib, ia)] = ham
                dur_a = items[ia]["duration_sec"]
                dur_b = items[ib]["duration_sec"]
                dur_ratio = min(dur_a, dur_b) / max(dur_a, dur_b, 0.01)
                is_match = (
                    (dist <= max_distance_threshold and ham <= max_hamming_threshold and dur_ratio >= 0.45)
                    or (dist <= 6.0 and ham <= 6.0)
                )
                if is_match:
                    adj[ia].append(ib)
                    adj[ib].append(ia)

        # Find largest connected component (the core set of matching recordings)
        visited: set[int] = set()
        clusters: list[list[int]] = []
        for i in valid_idxs:
            if i in visited:
                continue
            comp: list[int] = []
            stack = [i]
            while stack:
                cur = stack.pop()
                if cur in visited:
                    continue
                visited.add(cur)
                comp.append(cur)
                stack.extend(adj[cur])
            clusters.append(comp)
        clusters.sort(key=len, reverse=True)
        core_cluster = set(clusters[0]) if clusters and len(clusters[0]) >= 2 else set()

        for i in valid_idxs:
            it = items[i]
            peers = [j for j in (core_cluster if core_cluster else valid_idxs) if j != i]
            best_peer = min(peers, key=lambda j: pair_dist[(i, j)]) if peers else None
            best_dist = pair_dist[(i, best_peer)] if best_peer is not None else 64.0
            best_ham = pair_ham[(i, best_peer)] if best_peer is not None else 64.0
            sim_pct = round(max(0.0, 100.0 * (1.0 - best_dist / 64.0)), 1)
            it["mean_hamming"] = round(best_ham, 2)
            it["similarity_pct"] = sim_pct

            if core_cluster and i in core_cluster:
                it["status"] = "match"
                it["in_set"] = True
                it["reason"] = f"Visual & temporal match with set ({sim_pct}% similarity, Hamming {best_ham:.1f})"
            else:
                it["status"] = "mismatch"
                it["in_set"] = False
                if not core_cluster:
                    it["reason"] = (
                        f"Not part of a matching set — visual/temporal similarity is only {sim_pct}% "
                        f"(distance {best_dist:.1f} > {max_distance_threshold:.0f}); files appear to be different programs"
                    )
                else:
                    core_durs = [items[j]["duration_sec"] for j in core_cluster]
                    med_dur = float(np.median(core_durs))
                    dur_ratio = min(it["duration_sec"], med_dur) / max(it["duration_sec"], med_dur, 0.01)
                    if dur_ratio < 0.45:
                        it["reason"] = (
                            f"Not part of set — duration ({it['duration_sec']:.1f}s vs. set ~{med_dur:.1f}s) "
                            f"and visual fingerprint ({sim_pct}%, distance {best_dist:.1f}) do not match"
                        )
                    else:
                        it["reason"] = (
                            f"Not part of set — visual/temporal fingerprint mismatch ({sim_pct}% similarity, "
                            f"Hamming {best_ham:.1f} vs. limit {max_hamming_threshold:.1f}); appears to be a different show/episode"
                        )

    # Strip private _frames before returning
    clean_files = [{k: v for k, v in it.items() if not k.startswith("_")} for it in items]
    mismatched = [f for f in clean_files if not f["in_set"]]
    return {
        "all_matched": len(mismatched) == 0 and len(clean_files) >= 1,
        "matched_count": sum(1 for f in clean_files if f["in_set"]),
        "mismatched_count": len(mismatched),
        "files": clean_files,
        "summary": (
            f"All {len(clean_files)} file(s) verified as part of the same recording set."
            if len(mismatched) == 0 and len(clean_files) >= 1
            else f"{len(mismatched)} of {len(clean_files)} file(s) do not belong to this set."
        ),
    }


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
    mismatched_versions: list[dict[str, Any]] = []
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
        if not al["aligned"]:
            mismatched_versions.append({
                "version_id": alt["version_id"],
                "label": alt["label"],
                "path": alt["path"],
                "similarity_pct": al["similarity_pct"],
                "mean_hamming": al["mean_hamming"],
                "reason": (
                    f"{alt['label']} failed perceptual dHash alignment against base {base['label']} "
                    f"(similarity {al['similarity_pct']}%, Hamming {al['mean_hamming']} >= 16.0) — "
                    "does not appear to belong to this recording set."
                ),
            })
        elif codec_compatible:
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

    # Emit high-severity Difficult Judgments for any file that did not match the set
    for m_idx, mv in enumerate(mismatched_versions):
        difficult_judgments.append({
            "id": f"dj_mismatch_{m_idx + 1}",
            "category": "set_mismatch",
            "version_id": mv["version_id"],
            "version_label": mv["label"],
            "timestamp_sec": 0.0,
            "end_sec": 0.0,
            "severity": "high",
            "title": f"File Not Part of Set: {mv['label']}",
            "reasoning": mv["reason"],
            "engine": "multi_version_aligner",
            "confidence": 0.96,
            "status": "pending",
            "recommended_action": f"exclude_{mv['version_id']}",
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
        "mismatched_versions": mismatched_versions,
        "rescue_splices": rescue_splices,
        "projected_master_score": projected_overall,
        "edl": {
            "mode": "smart_boundary",
            "keyframe_snap_tolerance_sec": 0.12,
            "segments": edl_segments,
        },
        "difficult_judgments": difficult_judgments,
    }
