"""
Known Commercial Audio Fingerprint Database & Intra-Break Spot Segmenter.

Workflow:
1. When a human reviews and saves/approves commercial breaks for a movie,
   `index_verified_commercials()` extracts 8 kHz mono audio (from GPU VRAM when resident),
   uses Dynamic Programming + audio silence-dip detection with standard broadcast durations
   (10s, 15s, 20s, 30s, 45s, 60s) to segment each human-verified break into individual
   commercial spots (anchored strictly to the exact human start & end), and stores compact
   Shazam-style spectral-peak constellation hashes (tagged by `start` / `mid` / `end` zone)
   in SQLite (`commercial_fingerprints` + `commercial_fp_hashes`).

2. On future movies (or when rechecking commercials), `match_known_commercials_in_video()`
   fingerprints the movie's 8 kHz audio (~1s for an 84-min film), matches against the SQLite
   commercial library with ~100ms temporal-offset voting, and `apply_commercial_fingerprint_matches()`
   snaps break start/end times to the exact known commercial boundaries and rescues missed breaks.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import re
import shutil
import subprocess
import time
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any

import numpy as np

from .db import VidCleanDB

PORTABLE_PACK_SCHEMA = "vidclean_ad_fp_v1"

SAMPLE_RATE = 8000
N_FFT = 512
HOP_LENGTH = 256  # 32 ms per STFT frame at 8 kHz
FRAME_SEC = HOP_LENGTH / float(SAMPLE_RATE)
VIDEO_DHASH_FPS = 2.0  # 2 fps border-cropped 64-bit perceptual dHash (~1 KB per 30s spot)

# Precomputed 8-bit popcount LUT for fast vectorized 64-bit Hamming distance
_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)

# 4 log-spaced frequency bands inside [156 Hz .. 3812 Hz] (bins 10..244 of 257-bin rfft)
BAND_EDGES = [(10, 26), (26, 64), (64, 140), (140, 244)]

# Standard broadcast commercial spot durations (seconds) and prior weights
# Includes 90s and 120s long-form spots (e.g. ASPCA, direct-response, pharma)
STANDARD_SPOT_DURS: list[tuple[float, float]] = [
    (30.0, 2.2),
    (15.0, 1.9),
    (60.0, 1.55),
    (90.0, 1.45),
    (120.0, 1.42),
    (20.0, 1.0),
    (45.0, 0.9),
    (10.0, 0.8),
]


def extract_audio_8k(
    video_path: str,
    start_sec: float = 0.0,
    duration_sec: float = 10800.0,
) -> np.ndarray | None:
    """Extract 8 kHz mono float32 audio from GPU VRAM first (zero disk reads), with FFmpeg fallback."""
    try:
        from .gpu_store import GpuVideoStore

        store = GpuVideoStore.instance()
        if store.available:
            info = store.ingest_file(video_path)
            handle = int(info["handle"])
            pcm = store.extract_audio_f32(handle, max(0.0, float(start_sec)), float(duration_sec), sample_rate=SAMPLE_RATE)
            if pcm is not None and len(pcm) >= SAMPLE_RATE // 2:
                return np.asarray(pcm, dtype=np.float32)
    except Exception:
        pass

    # Fallback: direct FFmpeg decode to float32 mono 8 kHz
    try:
        cmd = [
            "ffmpeg", "-v", "error",
            "-ss", f"{max(0.0, float(start_sec)):.3f}",
            "-t", f"{max(0.5, float(duration_sec)):.3f}",
            "-i", str(video_path),
            "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE),
            "-f", "f32le", "-",
        ]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=120)
        if res.returncode == 0 and len(res.stdout) >= 4 * (SAMPLE_RATE // 2):
            return np.frombuffer(res.stdout, dtype=np.float32).copy()
    except Exception:
        pass
    return None


def _find_audio_silence_dips(pcm_8k: np.ndarray, hop_ms: float = 20.0) -> list[tuple[float, float]]:
    """
    Find audio silence/dip valleys inside a commercial break audio slice.
    Returns list of (time_sec_relative_to_slice, dip_strength_db).
    """
    hop = max(1, int(round(SAMPLE_RATE * hop_ms / 1000.0)))
    n_frames = len(pcm_8k) // hop
    if n_frames < 10:
        return []
    blocks = pcm_8k[: n_frames * hop].reshape(n_frames, hop)
    rms = np.sqrt(np.mean(blocks * blocks, axis=1) + 1e-10)
    db = 20.0 * np.log10(rms + 1e-8)

    # Local 2-second rolling median baseline (ensure odd window so sliding_window_view matches n_frames)
    win = max(5, int(round(2000.0 / hop_ms))) | 1
    pad = win // 2
    padded = np.pad(db, (pad, pad), mode="edge")
    # Fast strided median via quantile-like percentile on sliding window
    windows = np.lib.stride_tricks.sliding_window_view(padded, win)
    local_med = np.median(windows, axis=1)
    dip_db = local_med - db

    # A valid ad-transition audio dip is either absolute quiet (<-38 dBFS) or >=12 dB below local median
    is_dip = (db < -38.0) | (dip_db >= 12.0)

    valleys: list[tuple[float, float]] = []
    i = 0
    while i < n_frames:
        if is_dip[i]:
            j = i
            while j < n_frames and is_dip[j]:
                j += 1
            if (j - i) >= 2:  # >= 40 ms dip
                best_k = i + int(np.argmin(db[i:j]))
                t_sec = (best_k + 0.5) * (hop / float(SAMPLE_RATE))
                strength = float(max(dip_db[best_k], -38.0 - db[best_k] + 10.0))
                valleys.append((t_sec, strength))
            i = j
        else:
            i += 1
    return valleys


def segment_break_into_spots(
    break_start_sec: float,
    break_end_sec: float,
    break_pcm_8k: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """
    Segment a human-verified commercial break `[break_start_sec, break_end_sec]` into
    individual commercial spots using Dynamic Programming over standard broadcast lengths
    (10, 15, 20, 30, 45, 60s) snapped to detected audio silence dips.

    Strictly anchors the first spot to `break_start_sec` and the last spot to `break_end_sec`.
    """
    dur = float(break_end_sec) - float(break_start_sec)
    if dur < 4.0:
        return []

    valleys = _find_audio_silence_dips(break_pcm_8k) if (break_pcm_8k is not None and len(break_pcm_8k) > 0) else []

    # Very short breaks (<= 18s) are always a single spot
    if dur <= 18.0:
        return [{
            "start_sec": round(break_start_sec, 3),
            "end_sec": round(break_end_sec, 3),
            "duration_sec": round(dur, 3),
            "boundary_kind": "single_spot",
            "snapped_silence": False,
        }]

    # Build discrete candidate boundary grid: 0.5s grid + exact silence valley timestamps + exact end
    grid_pts: list[tuple[float, float]] = [(0.0, 0.0)]  # (t_rel, dip_bonus)
    # Add silence valleys that are at least 7s from start and 7s from end.
    # Only strong broadcast-splice silence valleys (vstr >= 16 dB) receive full split bonus so
    # gentle dramatic pauses inside 90s/120s single spots (e.g., ASPCA) do not chop the spot in half.
    for vt, vstr in valleys:
        if 7.0 <= vt <= dur - 7.0:
            bonus = min(2.4, 0.65 + vstr * 0.06) if vstr >= 16.0 else min(0.55, 0.25 + vstr * 0.02)
            grid_pts.append((vt, bonus))
    # Also add coarse 1.0s grid points so DP always finds a valid path even without silence dips
    for sec in range(8, int(dur) - 6):
        t_c = float(sec)
        # Skip if a silence valley is already within 0.75s
        if not any(abs(t_c - pt[0]) <= 0.75 for pt in grid_pts):
            grid_pts.append((t_c, 0.0))
    grid_pts.append((dur, 0.0))
    grid_pts.sort(key=lambda x: x[0])

    # Merge any candidate points closer than 0.6s (keeping the higher dip_bonus)
    merged_pts: list[tuple[float, float]] = []
    for t_c, b_c in grid_pts:
        if merged_pts and abs(t_c - merged_pts[-1][0]) < 0.6 and t_c < dur - 0.1 and merged_pts[-1][0] > 0.1:
            if b_c > merged_pts[-1][1]:
                merged_pts[-1] = (t_c, b_c)
        else:
            merged_pts.append((t_c, b_c))
    if merged_pts[-1][0] != dur:
        merged_pts.append((dur, 0.0))

    n = len(merged_pts)
    neg_inf = -1e9
    dp = [neg_inf] * n
    prev_idx = [-1] * n
    dp[0] = 0.0

    for j in range(1, n):
        tj, dip_bonus = merged_pts[j]
        for i in range(j):
            if dp[i] <= neg_inf * 0.5:
                continue
            seg_d = tj - merged_pts[i][0]
            if seg_d < 7.5 or seg_d > 126.0:
                continue
            # Score closeness to standard broadcast spot durations (10, 15, 20, 30, 45, 60, 90, 120s),
            # scaled by segment duration so splitting 30s into 3x10s or 120s into 2x60s/4x30s does not
            # earn extra prior bonus without genuine broadcast silence boundaries.
            best_dur_score = -2.5 * (seg_d / 30.0)
            for std_d, prior_w in STANDARD_SPOT_DURS:
                err = abs(seg_d - std_d)
                tol = 3.5 if std_d >= 90.0 else 2.2
                if err <= tol:
                    sc = (prior_w - (err * 0.85)) * (seg_d / 30.0)
                    if sc > best_dur_score:
                        best_dur_score = sc
            # Per-split cost (-2.4) ensures DP only splits at strong silence valleys into standard 15/30/60/90/120s spots
            split_cost = 2.4 if j < n - 1 else 0.0
            cand = dp[i] + best_dur_score + (dip_bonus if j < n - 1 else 0.0) - split_cost
            if cand > dp[j]:
                dp[j] = cand
                prev_idx[j] = i

    # Backtrack optimal spot boundaries
    boundaries: list[tuple[float, bool]] = []
    if prev_idx[n - 1] < 0:
        # Fallback: uniform 30s chunks
        t_cur = 0.0
        while t_cur < dur - 1.0:
            t_nxt = dur if (dur - t_cur) <= 40.0 else (t_cur + 30.0)
            boundaries.append((t_cur, False))
            t_cur = t_nxt
        boundaries.append((dur, False))
    else:
        cur = n - 1
        while cur >= 0:
            boundaries.append((merged_pts[cur][0], merged_pts[cur][1] > 0.0))
            cur = prev_idx[cur]
        boundaries.reverse()

    spots: list[dict[str, Any]] = []
    num_spots = max(0, len(boundaries) - 1)
    for k in range(num_spots):
        s_rel = boundaries[k][0]
        e_rel = boundaries[k + 1][0]
        if num_spots == 1:
            bkind = "single_spot"
        elif k == 0:
            bkind = "first_in_break"
        elif k == num_spots - 1:
            bkind = "last_in_break"
        else:
            bkind = "middle"
        spots.append({
            "start_sec": round(break_start_sec + s_rel, 3),
            "end_sec": round(break_start_sec + e_rel, 3),
            "duration_sec": round(e_rel - s_rel, 3),
            "boundary_kind": bkind,
            "snapped_silence": bool(boundaries[k][1] or boundaries[k + 1][1]),
        })
    return spots


def extract_audio_landmarks(
    pcm_8k: np.ndarray,
    *,
    spot_duration_sec: float | None = None,
    fan_out: int = 3,
) -> list[tuple[int, int, str]]:
    """
    Extract Shazam-style spectral-peak constellation landmark hashes from 8 kHz mono audio.
    Returns list of `(hash_int, frame_offset_bin, zone)` where `frame_offset_bin` is in 32 ms units
    and `zone` is `'start'` (<=5.5s), `'end'` (within 5.5s of end), or `'mid'`.
    """
    if pcm_8k is None or len(pcm_8k) < N_FFT * 4:
        return []

    # RMS gain normalization so spectral peak thresholds are invariant to audio level differences (-24..0 dBFS)
    pcm_work = pcm_8k.astype(np.float32, copy=False)
    rms = float(np.sqrt(np.mean(pcm_work * pcm_work) + 1e-12))
    if rms > 1e-4:
        gain = min(50.0, 0.10 / rms)
        pcm_work = np.clip(pcm_work * gain, -1.0, 1.0)

    n_frames = 1 + (len(pcm_work) - N_FFT) // HOP_LENGTH
    if n_frames < 6:
        return []

    # Vectorized Hann-windowed STFT (fast pure NumPy: ~0.7s for 84-min movie!)
    win = np.hanning(N_FFT).astype(np.float32)
    frames = np.lib.stride_tricks.sliding_window_view(pcm_work, N_FFT)[::HOP_LENGTH]
    spec = np.abs(np.fft.rfft(frames * win[None, :], axis=1))
    log_spec = 20.0 * np.log10(spec + 1e-6)  # shape (n_frames, 257)

    # Pick strongest 2D local time-frequency peak in each of the 4 log-spaced sub-bands
    peaks_per_frame: list[list[int]] = [[] for _ in range(n_frames)]
    for b_lo, b_hi in BAND_EDGES:
        sub = log_spec[:, b_lo:b_hi]
        best_rel = np.argmax(sub, axis=1)
        best_val = sub[np.arange(n_frames), best_rel]
        band_mean = np.mean(sub, axis=1)
        # Strict local temporal maximum over [t-2..t+2] AND clearly above band noise floor
        padded_v = np.pad(best_val, (2, 2), mode="constant", constant_values=-120.0)
        win_v = np.lib.stride_tricks.sliding_window_view(padded_v, 5)
        is_local_max = (best_val >= np.max(win_v, axis=1)) & (best_val > win_v[:, 3])
        valid = is_local_max & (best_val > band_mean + 8.0) & (best_val > -40.0)
        valid_frames = np.nonzero(valid)[0]
        for fi in valid_frames:
            f_bin = b_lo + int(best_rel[fi])
            peaks_per_frame[int(fi)].append(f_bin)

    # Flatten peaks sorted by (frame_idx, freq_bin)
    all_peaks: list[tuple[int, int]] = []
    for fi, fbins in enumerate(peaks_per_frame):
        for fb in fbins:
            all_peaks.append((fi, fb))

    dur_sec = float(spot_duration_sec) if spot_duration_sec is not None else (n_frames * FRAME_SEC)
    start_edge_frames = int(round(5.5 / FRAME_SEC))
    end_edge_start = max(0, int(round((dur_sec - 5.5) / FRAME_SEC)))

    hashes: list[tuple[int, int, str]] = []
    n_p = len(all_peaks)
    for i in range(n_p):
        t1, f1 = all_peaks[i]
        f1_u = f1 & 0xFF
        zone = "start" if t1 <= start_edge_frames else ("end" if t1 >= end_edge_start else "mid")
        paired = 0
        for j in range(i + 1, n_p):
            t2, f2 = all_peaks[j]
            dt = t2 - t1
            if dt < 2:
                continue
            if dt > 28:
                break
            f2_u = f2 & 0xFF
            h_int = (f1_u << 14) | (f2_u << 6) | (dt & 0x3F)
            hashes.append((h_int, t1, zone))
            paired += 1
            if paired >= fan_out:
                break
    return hashes


def extract_video_dhashes_2fps(
    video_path: str,
    start_sec: float = 0.0,
    duration_sec: float | None = None,
    fps: float = VIDEO_DHASH_FPS,
) -> np.ndarray:
    """
    Extract border-cropped (inner 88% to ignore network BUGs / overscan) 64-bit perceptual
    difference hashes (dHash) at exact `fps` (default 2.0 fps) as a `uint64` NumPy array.
    Uses exact frame timestamps (no keyframe-skipping) so hashes match accurately across
    different encoders, GOP sizes, resolutions, brightness/contrast/gamma/color shifts.
    """
    vf = f"fps={fps:.3f},crop=iw*0.88:ih*0.88:iw*0.06:ih*0.06,scale=9:8:flags=area,format=gray"
    for hw_flags in (["-hwaccel", "cuda"], []):
        cmd = [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin",
            *hw_flags,
            "-ss", f"{max(0.0, float(start_sec)):.3f}",
            "-i", str(video_path),
        ]
        if duration_sec is not None and duration_sec > 0.0:
            cmd += ["-t", f"{float(duration_sec):.3f}"]
        cmd += ["-an", "-sn", "-vf", vf, "-f", "rawvideo", "-pix_fmt", "gray", "pipe:1"]
        try:
            res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=120, check=False)
            if res.returncode == 0 and len(res.stdout) >= 72:
                n_frames = len(res.stdout) // 72
                buf = np.frombuffer(res.stdout[: n_frames * 72], dtype=np.uint8).reshape(n_frames, 8, 9)
                diff = (buf[:, :, 1:] > buf[:, :, :-1]).reshape(n_frames, 64)
                weights = (np.uint64(1) << np.arange(64, dtype=np.uint64))
                return (diff.astype(np.uint64) * weights[None, :]).sum(axis=1, dtype=np.uint64)
        except Exception:
            continue
    return np.empty(0, dtype=np.uint64)


def _dhashes_to_hex(arr: np.ndarray) -> list[str]:
    return [f"{int(v):016x}" for v in arr]


def _hex_to_dhashes(hex_list: list[str] | str | None) -> np.ndarray:
    if not hex_list:
        return np.empty(0, dtype=np.uint64)
    if isinstance(hex_list, str):
        try:
            hex_list = json.loads(hex_list)
        except Exception:
            return np.empty(0, dtype=np.uint64)
    if not isinstance(hex_list, list) or not hex_list:
        return np.empty(0, dtype=np.uint64)
    try:
        return np.array([int(x, 16) for x in hex_list], dtype=np.uint64)
    except Exception:
        return np.empty(0, dtype=np.uint64)


def _mean_hamming_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Fast vectorized mean 64-bit Hamming distance between two equal-length uint64 arrays."""
    n = min(len(a), len(b))
    if n <= 0:
        return 64.0
    xor_bytes = np.bitwise_xor(a[:n], b[:n]).view(np.uint8).reshape(n, 8)
    bits = _POPCOUNT_LUT[xor_bytes].sum(axis=1)
    return float(np.mean(bits))


def _verify_video_dhash_at(
    movie_vhashes: np.ndarray,
    spot_vhashes: np.ndarray,
    start_sec: float,
    fps: float = VIDEO_DHASH_FPS,
    max_shift_frames: int = 2,
) -> float:
    """
    Compare a spot's 2 fps dHash sequence against the movie's 2 fps dHashes around `start_sec`
    (allowing ±`max_shift_frames` half-second jitter). Returns best mean Hamming distance (0..64).
    """
    n_m = len(movie_vhashes)
    n_s = len(spot_vhashes)
    if n_m < 6 or n_s < 6:
        return -1.0
    center_idx = int(round(start_sec * fps))
    best = 64.0
    for shift in range(-max_shift_frames, max_shift_frames + 1):
        i0 = center_idx + shift
        if i0 < 0 or i0 + n_s > n_m:
            continue
        d = _mean_hamming_distance(movie_vhashes[i0 : i0 + n_s], spot_vhashes)
        if d < best:
            best = d
    return best


def _find_video_only_matches(
    movie_vhashes: np.ndarray,
    meta_map: dict[str, dict[str, Any]],
    already_matched_ranges: list[tuple[float, float]],
    fps: float = VIDEO_DHASH_FPS,
    max_mean_hamming: float = 8.5,
) -> list[dict[str, Any]]:
    """
    Fast vectorized sliding-window Hamming scan across `movie_vhashes` for spots with stored
    2 fps video dHashes. Catches silent ads and regional/local voiceover variants!
    """
    n_m = len(movie_vhashes)
    if n_m < 20:
        return []
    out: list[dict[str, Any]] = []
    # Pre-unpack movie hashes into (n_m, 8) uint8 for ultra-fast XOR+LUT
    m_bytes = movie_vhashes.view(np.uint8).reshape(n_m, 8)
    for ad_id, meta in meta_map.items():
        sv = _hex_to_dhashes(meta.get("video_hashes_json"))
        n_s = len(sv)
        if n_s < 16 or n_s >= n_m:
            continue
        # Subsample every 2nd frame (1 fps) for rapid coarse scan, then verify all frames at candidate peaks
        s_sub = sv[::2].view(np.uint8).reshape(-1, 8)
        n_sub = len(s_sub)
        if n_sub < 8:
            continue
        n_pos = n_m - (n_sub - 1) * 2
        if n_pos <= 0:
            continue
        acc = np.zeros(n_pos, dtype=np.float32)
        for k in range(n_sub):
            xor_k = np.bitwise_xor(m_bytes[k * 2 : k * 2 + n_pos], s_sub[k][None, :])
            acc += _POPCOUNT_LUT[xor_k].sum(axis=1)
        mean_h = acc / float(n_sub)
        cand_indices = np.nonzero(mean_h <= (max_mean_hamming + 2.0))[0]
        if len(cand_indices) == 0:
            continue
        i = 0
        while i < len(cand_indices):
            j = i
            while j + 1 < len(cand_indices) and cand_indices[j + 1] - cand_indices[j] <= 6:
                j += 1
            seg = cand_indices[i : j + 1]
            best_idx = int(seg[int(np.argmin(mean_h[seg]))])
            i = j + 1
            if best_idx + n_s > n_m:
                continue
            full_h = _mean_hamming_distance(movie_vhashes[best_idx : best_idx + n_s], sv)
            if full_h > max_mean_hamming:
                continue
            start_s = best_idx / float(fps)
            ad_dur = float(meta.get("duration_sec") or (n_s / float(fps)))
            end_s = start_s + ad_dur
            if any(
                min(end_s, r1) - max(start_s, r0) > 0.35 * min(ad_dur, r1 - r0)
                for r0, r1 in already_matched_ranges
            ):
                continue
            conf = min(0.98, round(0.78 + 0.20 * max(0.0, (max_mean_hamming - full_h) / max_mean_hamming), 3))
            out.append({
                "ad_fp_id": ad_id,
                "start_sec": round(start_s, 3),
                "end_sec": round(end_s, 3),
                "duration_sec": round(ad_dur, 3),
                "votes": int(n_s),
                "start_zone_votes": 0,
                "end_zone_votes": 0,
                "video_hamming": round(full_h, 2),
                "video_verified": True,
                "match_mode": "video_only",
                "confidence": conf,
                "boundary_kind": str(meta.get("boundary_kind") or "middle"),
                "label": str(meta.get("label") or ""),
            })
    return out


def _find_duplicate_spot_in_db(
    spot_hashes: list[tuple[int, int, str]],
    db: VidCleanDB,
    meta_map: dict[str, dict[str, Any]],
    *,
    spot_duration_sec: float | None = None,
) -> str | None:
    """
    Check if a newly segmented commercial spot already exists in SQLite.
    Sums ±1 adjacent 96 ms offset buckets (preventing bucket-edge vote splits),
    uses the same 11% proportional landmark threshold as full-movie matching,
    and requires compatible duration so 15s cutdowns stay distinct from 30s full spots.
    """
    if len(spot_hashes) < 20 or not meta_map:
        return None
    q_by_hash: dict[int, list[int]] = defaultdict(list)
    for h_int, off_b, _ in spot_hashes:
        q_by_hash[h_int].append(off_b)

    db_hits = db.query_commercial_fp_hashes(list(q_by_hash.keys()))
    if not db_hits:
        return None

    votes: dict[tuple[str, int], int] = defaultdict(int)
    for h_int, ad_id, db_off, _ in db_hits:
        for q_off in q_by_hash.get(h_int, ()):
            delta_b = (q_off - db_off) // 3
            votes[(ad_id, delta_b)] += 1

    if not votes:
        return None

    best_ad: str | None = None
    best_v = 0
    for (ad_id, b), v in votes.items():
        comb = v + votes.get((ad_id, b - 1), 0) + votes.get((ad_id, b + 1), 0)
        if comb <= best_v:
            continue
        meta = meta_map.get(ad_id) or {}
        ref_dur = float(meta.get("duration_sec") or 0.0)
        if spot_duration_sec is not None and ref_dur > 0.0:
            if abs(float(spot_duration_sec) - ref_dur) > max(4.0, 0.25 * max(float(spot_duration_sec), ref_dur)):
                continue
        best_v = comb
        best_ad = ad_id

    if not best_ad:
        return None
    ref_cnt = int((meta_map.get(best_ad) or {}).get("landmark_count") or len(spot_hashes))
    min_req = max(20, int(0.11 * min(len(spot_hashes), ref_cnt)))
    if best_v >= min_req:
        return best_ad
    return None


def _infer_broadcast_date(text: str) -> str:
    """Extract YYYY-MM-DD or YYYY broadcast date hint from a group title or filename."""
    s = str(text or "")
    m = re.search(r"(20\d{2}-\d{2}-\d{2})", s)
    if m:
        return m.group(1)
    m2 = re.search(r"\b(19\d{2}|20\d{2})\b", s)
    return m2.group(1) if m2 else ""


def index_verified_commercials(
    group_id: str,
    video_path: str,
    commercials: list[dict[str, Any]],
    db: VidCleanDB,
    *,
    show_title: str = "",
    network: str = "",
    broadcast_date: str = "",
    stream_uid: str = "",
    enqueue_ai: bool = False,
    cuts_reviewed: bool = False,
    require_human_verified: bool = True,
    skip_if_source_indexed: bool = False,
) -> dict[str, Any]:
    """
    Segment human-verified commercial breaks for `group_id` into individual commercial
    spots (10/15/20/30/45/60/90/120s + silence-dip snapping), extract start/mid/end spectral-peak
    audio fingerprints + 2 fps video dHashes, deduplicate against existing spots, record
    each airing in `commercial_airings`, and optionally enqueue new spots for idle AI summary.

    POLICY: When `require_human_verified=True` (default), ONLY breaks explicitly verified by a
    human (`cuts_reviewed=True` or `br.get("human_verified") is True`) are indexed.
    When `skip_if_source_indexed=True`, skips indexing if this exact source file already has
    recorded commercial airings in the database.
    """
    t0 = time.perf_counter()
    if skip_if_source_indexed and hasattr(db, "has_commercial_airings_for_source"):
        try:
            if db.has_commercial_airings_for_source(video_path):
                return {
                    "group_id": group_id,
                    "breaks_indexed": 0,
                    "spots_segmented": 0,
                    "new_spots_added": 0,
                    "deduplicated_spots": 0,
                    "total_hashes_added": 0,
                    "queued_for_ai": 0,
                    "skipped_already_indexed": True,
                    "elapsed_sec": 0.0,
                    "spots": [],
                }
        except Exception:
            pass
    eff_date = str(broadcast_date or "").strip() or _infer_broadcast_date(show_title) or _infer_broadcast_date(video_path)
    if require_human_verified and not cuts_reviewed:
        eligible_comms = [br for br in (commercials or []) if isinstance(br, dict) and bool(br.get("human_verified"))]
    else:
        eligible_comms = list(commercials or [])

    if not eligible_comms:
        return {
            "group_id": group_id,
            "breaks_indexed": 0,
            "spots_segmented": 0,
            "new_spots_added": 0,
            "deduplicated_spots": 0,
            "total_hashes_added": 0,
            "queued_for_ai": 0,
            "skipped_unverified": bool(commercials) and require_human_verified and not cuts_reviewed,
            "elapsed_sec": 0.0,
            "spots": [],
        }

    is_verified_batch = bool(cuts_reviewed or require_human_verified)
    meta_map = db.get_commercial_fp_metadata_map()
    breaks_indexed = 0
    spots_segmented = 0
    new_spots = 0
    queued_for_ai = 0
    dedup_spots = 0
    total_hashes = 0
    indexed_spots_out: list[dict[str, Any]] = []

    for b_idx, br in enumerate(eligible_comms):
        b_start = float(br.get("start_sec") or 0.0)
        b_end = float(br.get("end_sec") or 0.0)
        b_dur = b_end - b_start
        if b_dur < 5.0:
            continue

        br_pcm = extract_audio_8k(video_path, start_sec=b_start, duration_sec=b_dur)
        if br_pcm is None or len(br_pcm) < SAMPLE_RATE * 3:
            continue
        br_vhashes = extract_video_dhashes_2fps(video_path, start_sec=b_start, duration_sec=b_dur)
        breaks_indexed += 1

        spots = segment_break_into_spots(b_start, b_end, br_pcm)
        for s_idx, sp in enumerate(spots):
            s_rel0 = max(0.0, float(sp["start_sec"]) - b_start)
            s_rel1 = min(b_dur, float(sp["end_sec"]) - b_start)
            i0 = int(round(s_rel0 * SAMPLE_RATE))
            i1 = min(len(br_pcm), int(round(s_rel1 * SAMPLE_RATE)))
            if i1 - i0 < SAMPLE_RATE * 3:
                continue

            sp_pcm = br_pcm[i0:i1]
            sp_dur = (i1 - i0) / float(SAMPLE_RATE)
            landmarks = extract_audio_landmarks(sp_pcm, spot_duration_sec=sp_dur)
            if len(landmarks) < 15:
                continue
            spots_segmented += 1

            dup_id = _find_duplicate_spot_in_db(landmarks, db, meta_map, spot_duration_sec=sp_dur)
            if dup_id is not None:
                db.increment_commercial_fp_seen(dup_id)
                db.record_commercial_airing(
                    dup_id,
                    group_id=group_id,
                    show_title=show_title,
                    network=network,
                    broadcast_date=eff_date,
                    stream_uid=stream_uid,
                    break_idx=b_idx,
                    start_sec=float(sp["start_sec"]),
                    end_sec=float(sp["end_sec"]),
                    duration_sec=round(sp_dur, 3),
                    match_mode="indexed_dedup",
                    confidence=1.0,
                    reviewed=is_verified_batch,
                )
                dedup_spots += 1
                indexed_spots_out.append({
                    **sp,
                    "ad_fp_id": dup_id,
                    "status": "deduplicated",
                    "landmark_count": len(landmarks),
                })
                continue

            # Extract matching 2 fps video dHash slice for this spot
            vi0 = int(round(s_rel0 * VIDEO_DHASH_FPS))
            vi1 = min(len(br_vhashes), max(vi0, int(round(s_rel1 * VIDEO_DHASH_FPS))))
            sp_vhashes_hex = _dhashes_to_hex(br_vhashes[vi0:vi1]) if vi1 > vi0 else []

            # Content-based ID from sorted landmarks + duration so identical spots across machines share an ID
            sig_sample = ",".join(f"{h}:{ob}" for h, ob, _ in landmarks[:64])
            h_key = hashlib.sha256(f"{sp_dur:.1f}|{len(landmarks)}|{sig_sample}".encode("utf-8")).hexdigest()[:14]
            ad_fp_id = f"ad_{h_key}"
            label = f"{int(round(sp_dur))}s spot ({sp['boundary_kind'].replace('_', ' ')})"
            cprint = compute_chromaprint(sp_pcm)
            db.save_commercial_fingerprint(
                ad_fp_id=ad_fp_id,
                source_group_id=group_id,
                source_break_idx=b_idx,
                duration_sec=round(sp_dur, 3),
                start_in_source_sec=float(sp["start_sec"]),
                end_in_source_sec=float(sp["end_sec"]),
                boundary_kind=str(sp["boundary_kind"]),
                hashes=landmarks,
                label=label,
                chromaprint=cprint,
                video_hashes=sp_vhashes_hex,
                reviewed=is_verified_batch,
            )
            db.record_commercial_airing(
                ad_fp_id,
                group_id=group_id,
                show_title=show_title,
                network=network,
                broadcast_date=eff_date,
                stream_uid=stream_uid,
                break_idx=b_idx,
                start_sec=float(sp["start_sec"]),
                end_sec=float(sp["end_sec"]),
                duration_sec=round(sp_dur, 3),
                match_mode="indexed",
                confidence=1.0,
                reviewed=is_verified_batch,
            )
            if enqueue_ai:
                try:
                    from .commercial_ai_worker import enqueue_spot_clip_for_ai
                    if enqueue_spot_clip_for_ai(
                        ad_fp_id, video_path, float(sp["start_sec"]), float(sp["end_sec"]), db
                    ):
                        queued_for_ai += 1
                except Exception:
                    pass
            meta_map[ad_fp_id] = {
                "ad_fp_id": ad_fp_id,
                "duration_sec": round(sp_dur, 3),
                "landmark_count": len(landmarks),
                "boundary_kind": sp["boundary_kind"],
                "video_hashes_json": json.dumps(sp_vhashes_hex, separators=(",", ":")),
            }
            new_spots += 1
            total_hashes += len(landmarks)
            indexed_spots_out.append({
                **sp,
                "ad_fp_id": ad_fp_id,
                "status": "indexed",
                "landmark_count": len(landmarks),
            })

    sync_review = getattr(db, "sync_reviewed_flags", None)
    if sync_review:
        sync_review(group_id)

    return {
        "group_id": group_id,
        "breaks_indexed": breaks_indexed,
        "spots_segmented": spots_segmented,
        "new_spots_added": new_spots,
        "queued_for_ai": queued_for_ai,
        "deduplicated_spots": dedup_spots,
        "total_hashes_added": total_hashes,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "spots": indexed_spots_out,
        "db_stats": db.get_commercial_fp_stats(),
    }


def match_known_commercials_in_video(
    video_path: str,
    db: VidCleanDB,
    *,
    duration_sec: float = 10800.0,
    record_stats: bool = True,
    verified_only: bool = True,
) -> dict[str, Any]:
    """
    Scan a video's 8 kHz audio track against the SQLite Known Commercial Audio Fingerprint DB.
    When `verified_only=True` (default), restricts matching strictly to human-verified spots (`reviewed=1`).
    Returns exact `[start_sec, end_sec]` matches for every recognized commercial spot (~100 ms precision).
    """
    t0 = time.perf_counter()
    all_meta = db.get_commercial_fp_metadata_map()
    if verified_only:
        meta_map = {k: v for k, v in all_meta.items() if bool(v.get("reviewed", 0))}
    else:
        meta_map = all_meta
    if not meta_map:
        return {"matched_spots": [], "elapsed_sec": 0.0, "db_spots_checked": 0}

    pcm = extract_audio_8k(video_path, start_sec=0.0, duration_sec=min(float(duration_sec or 10800.0), 10800.0))
    if pcm is None or len(pcm) < SAMPLE_RATE * 5:
        return {"matched_spots": [], "elapsed_sec": round(time.perf_counter() - t0, 3), "db_spots_checked": len(meta_map)}

    movie_dur = len(pcm) / float(SAMPLE_RATE)
    movie_landmarks = extract_audio_landmarks(pcm, spot_duration_sec=movie_dur)
    if not movie_landmarks:
        return {"matched_spots": [], "elapsed_sec": round(time.perf_counter() - t0, 3), "db_spots_checked": len(meta_map)}

    # Build lookup map: hash_int -> list of movie frame offsets
    m_by_hash: dict[int, list[int]] = defaultdict(list)
    for h_int, m_off, _ in movie_landmarks:
        m_by_hash[h_int].append(m_off)

    db_hits = db.query_commercial_fp_hashes(list(m_by_hash.keys()))
    if not db_hits:
        return {"matched_spots": [], "elapsed_sec": round(time.perf_counter() - t0, 3), "db_spots_checked": len(meta_map)}

    # Vote in 3-frame (~96 ms) temporal-offset buckets per ad_fp_id, tracking total, start-zone & end-zone votes
    bucket_votes: dict[tuple[str, int], list[int]] = {}  # (ad_id, bucket) -> [total, start_v, end_v, exact_sum]
    for h_int, ad_id, db_off, zone in db_hits:
        m_offs = m_by_hash.get(h_int)
        if not m_offs:
            continue
        is_s = 1 if zone == "start" else 0
        is_e = 1 if zone == "end" else 0
        for m_off in m_offs:
            delta = m_off - db_off
            b = delta // 3
            key = (ad_id, b)
            rec = bucket_votes.get(key)
            if rec is None:
                bucket_votes[key] = [1, is_s, is_e, delta]
            else:
                rec[0] += 1
                rec[1] += is_s
                rec[2] += is_e
                rec[3] += delta

    raw_matches: list[dict[str, Any]] = []
    for (ad_id, b), rec in bucket_votes.items():
        # Combine neighboring ±1 bucket (covers slight boundary rounding across 96ms bucket edge)
        tot = rec[0]
        sv = rec[1]
        ev = rec[2]
        esum = rec[3]
        cnt = rec[0]
        for nb in (b - 1, b + 1):
            nrec = bucket_votes.get((ad_id, nb))
            if nrec is not None:
                tot += nrec[0]
                sv += nrec[1]
                ev += nrec[2]
                esum += nrec[3]
                cnt += nrec[0]

        meta = meta_map.get(ad_id)
        if not meta:
            continue
        lm_cnt = max(20, int(meta.get("landmark_count") or 100))
        ad_dur = float(meta.get("duration_sec") or 30.0)
        # Confirmed match: proportional full-spot alignment OR strong proportional start+end alignment
        min_votes = max(22, int(0.11 * lm_cnt))
        min_edge_v = max(14, int(0.035 * lm_cnt))
        if tot < min_votes and not (sv >= min_edge_v and ev >= min_edge_v and tot >= max(30, int(0.075 * lm_cnt))):
            continue

        avg_delta_frames = esum / float(max(1, cnt))
        start_s = max(0.0, avg_delta_frames * FRAME_SEC)
        end_s = min(movie_dur, start_s + ad_dur)
        if end_s - start_s < 4.0:
            continue

        conf = min(0.99, round(0.65 + 0.34 * min(1.0, tot / float(max(24, lm_cnt * 0.35))), 3))
        raw_matches.append({
            "ad_fp_id": ad_id,
            "start_sec": round(start_s, 3),
            "end_sec": round(end_s, 3),
            "duration_sec": round(end_s - start_s, 3),
            "votes": int(tot),
            "start_zone_votes": int(sv),
            "end_zone_votes": int(ev),
            "video_hamming": None,
            "video_verified": False,
            "match_mode": "audio",
            "confidence": conf,
            "boundary_kind": str(meta.get("boundary_kind") or "middle"),
            "label": str(meta.get("label") or ""),
            "reviewed": bool(meta.get("reviewed", 0)),
            "is_promo": bool(meta.get("is_promo", 0)),
            "brand": str(meta.get("brand") or ""),
            "product": str(meta.get("product") or ""),
            "_lm_cnt": lm_cnt,
        })

    # Non-maximum suppression: keep highest-vote non-overlapping matches
    raw_matches.sort(key=lambda m: (m["votes"], m["confidence"]), reverse=True)
    kept: list[dict[str, Any]] = []
    for m in raw_matches:
        overlaps = False
        for k in kept:
            inter = min(m["end_sec"], k["end_sec"]) - max(m["start_sec"], k["start_sec"])
            if inter > 0.35 * min(m["duration_sec"], k["duration_sec"]):
                overlaps = True
                break
        if not overlaps:
            kept.append(m)

    # Targeted on-demand 2 fps video dHash verification on merged candidate windows (~1-4s total,
    # instead of decoding all 450,000 frames of a 2-hour movie!)
    if kept:
        kept.sort(key=lambda m: m["start_sec"])
        cand_windows: list[list[float]] = []
        for m in kept:
            meta = meta_map.get(m["ad_fp_id"]) or {}
            if len(_hex_to_dhashes(meta.get("video_hashes_json"))) < 8:
                continue
            w0 = max(0.0, float(m["start_sec"]) - 2.0)
            w1 = min(movie_dur, float(m["end_sec"]) + 2.0)
            if cand_windows and w0 <= cand_windows[-1][1] + 20.0:
                cand_windows[-1][1] = max(cand_windows[-1][1], w1)
            else:
                cand_windows.append([w0, w1])

        win_vhashes: list[tuple[float, np.ndarray]] = []
        for w0, w1 in cand_windows:
            vh = extract_video_dhashes_2fps(video_path, start_sec=w0, duration_sec=max(4.0, w1 - w0))
            if len(vh) >= 6:
                win_vhashes.append((w0, vh))

        verified_kept: list[dict[str, Any]] = []
        for m in kept:
            lm_cnt = int(m.pop("_lm_cnt", 100))
            meta = meta_map.get(m["ad_fp_id"]) or {}
            sp_vh = _hex_to_dhashes(meta.get("video_hashes_json"))
            if len(sp_vh) >= 8 and win_vhashes:
                # Find covering window
                for w0, vh in win_vhashes:
                    w_end = w0 + len(vh) / float(VIDEO_DHASH_FPS)
                    if m["start_sec"] >= w0 - 1.0 and m["end_sec"] <= w_end + 1.5:
                        v_hamm = _verify_video_dhash_at(vh, sp_vh, m["start_sec"] - w0)
                        if v_hamm >= 0.0:
                            m["video_hamming"] = round(v_hamm, 2)
                            if v_hamm <= 16.0:
                                m["video_verified"] = True
                                m["match_mode"] = "audio+video"
                                m["confidence"] = max(float(m["confidence"]), 0.98)
                            elif v_hamm > 24.0:
                                m = None  # Video is completely unrelated (~32/64 random): reject shared-music/credits false positive!
                            elif v_hamm > 20.0 and int(m["votes"]) < int(0.30 * lm_cnt):
                                m = None  # Weak audio + poor video agreement -> reject
                        break
            if m is not None:
                verified_kept.append(m)
        kept = verified_kept

    kept.sort(key=lambda m: m["start_sec"])
    if record_stats and kept:
        for m in kept:
            try:
                db.increment_commercial_fp_match(m["ad_fp_id"], 1)
            except Exception:
                pass

    return {
        "matched_spots": kept,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "db_spots_checked": len(meta_map),
    }


def scan_video_for_known_commercials(
    video_path: str,
    db: VidCleanDB,
    *,
    duration_sec: float = 10800.0,
    compute_gpu: int = 0,
    verified_only: bool = True,
) -> list[dict[str, Any]]:
    """Plugin-facing helper used by `ad_fingerprint@2.0.0`: returns verified matched spots."""
    _ = compute_gpu
    res = match_known_commercials_in_video(
        video_path,
        db,
        duration_sec=duration_sec,
        record_stats=True,
        verified_only=verified_only,
    )
    return list(res.get("matched_spots") or [])


def apply_commercial_fingerprint_matches(
    detected_breaks: list[dict[str, Any]],
    matched_spots: list[dict[str, Any]],
    *,
    snap_tolerance_sec: float = 20.0,
    pod_merge_gap_sec: float = 35.0,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """
    Use matched known commercial spots to:
      1. Snap start_sec / end_sec of overlapping detected breaks to exact known commercial boundaries
      2. Rescue completely missed commercial pods when strong known commercial sequences are found
    """
    if not matched_spots:
        return list(detected_breaks), {"snapped_breaks": 0, "rescued_breaks": 0, "matched_spots": 0}

    # 1. Cluster adjacent matched spots (gap <= pod_merge_gap_sec) into contiguous known-ad pods
    pods: list[dict[str, Any]] = []
    for sp in sorted(matched_spots, key=lambda x: x["start_sec"]):
        if pods and sp["start_sec"] <= pods[-1]["end_sec"] + pod_merge_gap_sec:
            pods[-1]["end_sec"] = max(pods[-1]["end_sec"], sp["end_sec"])
            pods[-1]["spots"].append(sp)
        else:
            pods.append({
                "start_sec": sp["start_sec"],
                "end_sec": sp["end_sec"],
                "spots": [sp],
            })

    out_breaks = [dict(b) for b in detected_breaks]
    used_pods: set[int] = set()
    snapped_count = 0

    for b in out_breaks:
        bs = float(b.get("start_sec") or 0.0)
        be = float(b.get("end_sec") or 0.0)
        matching_pods = []
        for pi, pod in enumerate(pods):
            # Overlaps or sits within snap_tolerance_sec of this break
            if pod["end_sec"] >= bs - snap_tolerance_sec and pod["start_sec"] <= be + snap_tolerance_sec:
                matching_pods.append((pi, pod))
        if not matching_pods:
            continue

        all_sp = []
        pod_s = min(p["start_sec"] for _, p in matching_pods)
        pod_e = max(p["end_sec"] for _, p in matching_pods)
        for pi, p in matching_pods:
            used_pods.add(pi)
            all_sp.extend(p["spots"])

        first_sp = min(all_sp, key=lambda s: float(s["start_sec"]))
        last_sp = max(all_sp, key=lambda s: float(s["end_sec"]))
        strong_start_anchor = str(first_sp.get("boundary_kind") or "") in ("first_in_break", "single_spot") or len(all_sp) >= 4
        strong_end_anchor = str(last_sp.get("boundary_kind") or "") in ("last_in_break", "single_spot") or len(all_sp) >= 4

        # Snap start/end cleanly: always expand to cover known ads, and tighten overshot GPU boundaries
        # up to ±snap_tolerance_sec (or up to 240s when anchored by a strong known-ad boundary pod!)
        new_s = bs
        new_e = be
        if pod_s < bs or abs(pod_s - bs) <= snap_tolerance_sec or (strong_start_anchor and abs(pod_s - bs) <= 240.0):
            new_s = pod_s
        if pod_e > be or abs(pod_e - be) <= snap_tolerance_sec or (strong_end_anchor and abs(pod_e - be) <= 240.0):
            new_e = pod_e

        b["start_sec"] = round(new_s, 3)
        b["end_sec"] = round(new_e, 3)
        b["duration_sec"] = round(max(0.1, new_e - new_s), 3)
        b["confidence"] = round(max(float(b.get("confidence") or 0.75), 0.96), 3)
        b["fingerprint_matched"] = True
        b["matched_ad_spots"] = [
            {"ad_fp_id": s["ad_fp_id"], "start_sec": s["start_sec"], "end_sec": s["end_sec"], "votes": s["votes"]}
            for s in all_sp
        ]
        snapped_count += 1

    # 2. Rescue completely missed pods (high-confidence spot >= 24 votes OR >= 2 consecutive known commercials!)
    rescued_count = 0
    for pi, pod in enumerate(pods):
        if pi in used_pods:
            continue
        sp_list = pod["spots"]
        max_votes = max(int(s["votes"]) for s in sp_list)
        pod_dur = pod["end_sec"] - pod["start_sec"]
        if len(sp_list) >= 2 or (max_votes >= 24 and pod_dur >= 12.0):
            out_breaks.append({
                "id": f"ad_fp_{pi + 1}",
                "start_sec": round(pod["start_sec"], 3),
                "end_sec": round(pod["end_sec"], 3),
                "duration_sec": round(pod_dur, 3),
                "confidence": round(max(float(s["confidence"]) for s in sp_list), 3),
                "source": "audio_fingerprint_db",
                "fingerprint_matched": True,
                "matched_ad_spots": [
                    {"ad_fp_id": s["ad_fp_id"], "start_sec": s["start_sec"], "end_sec": s["end_sec"], "votes": s["votes"]}
                    for s in sp_list
                ],
                "reason": f"Matched {len(sp_list)} known commercial spot(s) from Audio Fingerprint DB",
            })
            rescued_count += 1

    out_breaks.sort(key=lambda b: float(b.get("start_sec") or 0.0))
    return out_breaks, {
        "snapped_breaks": snapped_count,
        "rescued_breaks": rescued_count,
        "matched_spots": len(matched_spots),
    }


def compute_chromaprint(pcm_8k: np.ndarray) -> str:
    """
    Compute an optional standard Chromaprint (AcoustID) signature via `fpcalc` if installed.
    Returns empty string if `fpcalc` is not available on the host.
    """
    fpcalc_bin = shutil.which("fpcalc")
    if not fpcalc_bin or pcm_8k is None or len(pcm_8k) < SAMPLE_RATE:
        return ""
    try:
        pcm_s16 = np.clip(pcm_8k * 32767.0, -32768.0, 32767.0).astype("<i2").tobytes()
        res = subprocess.run(
            [fpcalc_bin, "-rate", str(SAMPLE_RATE), "-channels", "1", "-format", "s16le", "-json", "-"],
            input=pcm_s16,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=10,
            check=False,
        )
        if res.returncode == 0 and res.stdout:
            data = json.loads(res.stdout.decode("utf-8", errors="ignore"))
            return str(data.get("fingerprint") or "")
    except Exception:
        pass
    return ""


def export_commercial_fingerprint_pack(db: VidCleanDB) -> dict[str, Any]:
    """
    Export the local commercial fingerprint library into a self-contained, privacy-preserving
    portable pack (`vidclean_ad_fp_v1`). Contains only non-reversible audio hashes, optional
    Chromaprint signatures, durations, and boundary tags — zero audio/video or local file paths.
    """
    raw_spots = db.export_all_commercial_fingerprints()
    portable_spots: list[dict[str, Any]] = []
    total_hashes = 0
    for sp in raw_spots:
        hashes = sp.get("hashes") or []
        total_hashes += len(hashes)
        vh_list: list[str] = []
        try:
            parsed_vh = json.loads(str(sp.get("video_hashes_json") or "[]"))
            if isinstance(parsed_vh, list):
                vh_list = [str(x) for x in parsed_vh]
        except Exception:
            vh_list = []
        portable_spots.append({
            "ad_fp_id": str(sp["ad_fp_id"]),
            "duration_sec": round(float(sp.get("duration_sec") or 0.0), 3),
            "boundary_kind": str(sp.get("boundary_kind") or "middle"),
            "label": str(sp.get("label") or ""),
            "brand": str(sp.get("brand") or ""),
            "product": str(sp.get("product") or ""),
            "category": str(sp.get("category") or ""),
            "tagline": str(sp.get("tagline") or ""),
            "summary": str(sp.get("summary") or ""),
            "transcript": str(sp.get("transcript") or ""),
            "visual_notes": str(sp.get("visual_notes") or ""),
            "network": str(sp.get("network") or ""),
            "first_aired_date": str(sp.get("first_aired_date") or ""),
            "last_aired_date": str(sp.get("last_aired_date") or ""),
            "is_promo": bool(sp.get("is_promo", 0)),
            "is_local_ad": bool(sp.get("is_local_ad", 0)),
            "ai_status": str(sp.get("ai_status") or "unprocessed"),
            "ai_model": str(sp.get("ai_model") or ""),
            "seen_count": int(sp.get("seen_count") or 1),
            "chromaprint": str(sp.get("chromaprint") or ""),
            "video_hashes": vh_list,  # 2 fps border-cropped 64-bit dHash hex strings
            "airings": sp.get("airings") or [],
            "hashes": hashes,  # list of [hash_int, offset_bin, zone]
        })

    return {
        "schema": PORTABLE_PACK_SCHEMA,
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "fingerprint_spec": {
            "sample_rate": SAMPLE_RATE,
            "n_fft": N_FFT,
            "hop_length": HOP_LENGTH,
            "band_edges": [list(b) for b in BAND_EDGES],
            "boundary_zone_sec": 5.5,
        },
        "spot_count": len(portable_spots),
        "hash_count": total_hashes,
        "spots": portable_spots,
    }


def export_commercial_fingerprint_pack_bytes(db: VidCleanDB, compress: bool = True) -> bytes:
    """Serialize portable commercial fingerprint pack to UTF-8 JSON or gzipped JSON bytes."""
    pack = export_commercial_fingerprint_pack(db)
    raw = json.dumps(pack, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return gzip.compress(raw, compresslevel=6) if compress else raw


def import_commercial_fingerprint_pack(
    payload: dict[str, Any] | bytes | str,
    db: VidCleanDB,
    source_tag: str = "imported_pack",
) -> dict[str, Any]:
    """
    Import and merge a portable commercial fingerprint pack (`.vidclean-ads.json.gz` or `.json`)
    into the local SQLite database with full ID + acoustic-hash deduplication.
    """
    t0 = time.time()
    if isinstance(payload, (bytes, bytearray)):
        raw_bytes = bytes(payload)
        if len(raw_bytes) >= 2 and raw_bytes[:2] == b"\x1f\x8b":
            raw_bytes = gzip.decompress(raw_bytes)
        data = json.loads(raw_bytes.decode("utf-8"))
    elif isinstance(payload, str):
        data = json.loads(payload)
    elif isinstance(payload, dict):
        data = payload
    else:
        raise ValueError("Unsupported fingerprint pack payload type")

    schema = str(data.get("schema") or "")
    if schema != PORTABLE_PACK_SCHEMA:
        raise ValueError(f"Unsupported commercial fingerprint pack schema: {schema!r} (expected {PORTABLE_PACK_SCHEMA!r})")

    spots = data.get("spots")
    if not isinstance(spots, list):
        raise ValueError("Invalid commercial fingerprint pack: 'spots' must be a list")

    meta_map = db.get_commercial_fp_metadata_map()
    imported_new = 0
    deduplicated = 0
    skipped = 0
    hashes_added = 0

    for idx, sp in enumerate(spots):
        if not isinstance(sp, dict):
            skipped += 1
            continue
        raw_hashes = sp.get("hashes") or []
        if not isinstance(raw_hashes, list) or len(raw_hashes) < 10:
            skipped += 1
            continue

        landmarks: list[tuple[int, int, str]] = []
        for item in raw_hashes:
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                z = str(item[2]) if len(item) >= 3 and str(item[2]) in ("start", "mid", "end") else "mid"
                landmarks.append((int(item[0]), int(item[1]), z))
        if len(landmarks) < 10:
            skipped += 1
            continue

        ad_fp_id = str(sp.get("ad_fp_id") or "").strip()
        dur_sec = float(sp.get("duration_sec") or 0.0)
        if dur_sec < 3.0:
            skipped += 1
            continue

        # 1. Exact ID deduplication
        if ad_fp_id and ad_fp_id in meta_map:
            db.increment_commercial_fp_seen(ad_fp_id)
            deduplicated += 1
            continue

        # 2. Acoustic hash deduplication (merges identical spots created on other machines)
        dup_id = _find_duplicate_spot_in_db(landmarks, db, meta_map, spot_duration_sec=dur_sec)
        if dup_id is not None:
            db.increment_commercial_fp_seen(dup_id)
            deduplicated += 1
            continue

        if not ad_fp_id:
            sig_sample = ",".join(f"{h}:{ob}" for h, ob, _ in landmarks[:64])
            ad_fp_id = f"ad_{hashlib.sha256(f'{dur_sec:.1f}|{len(landmarks)}|{sig_sample}'.encode('utf-8')).hexdigest()[:14]}"

        boundary_kind = str(sp.get("boundary_kind") or "middle")
        label = str(sp.get("label") or f"{int(round(dur_sec))}s imported spot")
        cprint = str(sp.get("chromaprint") or "")
        seen_cnt = max(1, int(sp.get("seen_count") or 1))
        raw_vh = sp.get("video_hashes")
        vh_list = [str(x) for x in raw_vh] if isinstance(raw_vh, list) else []

        db.save_commercial_fingerprint(
            ad_fp_id=ad_fp_id,
            source_group_id=source_tag,
            source_break_idx=idx,
            duration_sec=round(dur_sec, 3),
            start_in_source_sec=0.0,
            end_in_source_sec=round(dur_sec, 3),
            boundary_kind=boundary_kind,
            hashes=landmarks,
            label=label,
            chromaprint=cprint,
            seen_count=seen_cnt,
            video_hashes=vh_list,
        )
        # Restore rich research metadata & airings if present in portable pack
        meta_fields = {
            k: sp[k] for k in (
                "brand", "product", "category", "tagline", "summary", "transcript",
                "visual_notes", "network", "first_aired_date", "last_aired_date",
                "is_promo", "is_local_ad", "ai_status", "ai_model",
            )
            if k in sp and sp[k] not in (None, "")
        }
        if meta_fields:
            db.update_commercial_metadata(ad_fp_id, **meta_fields)
        for ar in (sp.get("airings") or []):
            if isinstance(ar, dict):
                db.record_commercial_airing(
                    ad_fp_id,
                    group_id=source_tag,
                    show_title=str(ar.get("show_title") or ""),
                    network=str(ar.get("network") or ""),
                    broadcast_date=str(ar.get("broadcast_date") or ""),
                    break_idx=int(ar.get("break_idx") or 0),
                    start_sec=float(ar.get("start_sec") or 0.0),
                    end_sec=float(ar.get("end_sec") or 0.0),
                    duration_sec=float(ar.get("duration_sec") or dur_sec),
                    match_mode=str(ar.get("match_mode") or "imported"),
                    confidence=float(ar.get("confidence") or 1.0),
                )
        meta_map[ad_fp_id] = {
            "ad_fp_id": ad_fp_id,
            "duration_sec": round(dur_sec, 3),
            "landmark_count": len(landmarks),
            "boundary_kind": boundary_kind,
            "video_hashes_json": json.dumps(vh_list, separators=(",", ":")),
        }
        imported_new += 1
        hashes_added += len(landmarks)

    return {
        "ok": True,
        "schema": PORTABLE_PACK_SCHEMA,
        "imported_new": imported_new,
        "deduplicated": deduplicated,
        "skipped": skipped,
        "hashes_added": hashes_added,
        "elapsed_sec": round(time.time() - t0, 3),
        "db_stats": db.get_commercial_fp_stats(),
    }
