#!/usr/bin/env python3
"""
Multi-Frame Temporal + Sparse-AI Animated Banner Remover (Video Prototype).

Handles ALL 3 temporal phases of a real animated lower-third / 1/3-screen banner:
  1. Slide-in / Fade-in:  Dynamic per-frame mask M(t) + real pre-banner clean-frame
                          homography-warped temporal propagation (0 AI calls!).
  2. Static + Animated:   Shot-boundary segmentation on clean upper 65% of frame ->
                          1 sparse wide-context AI keyframe per unrecoverable shot
                          (qwen3.5:9b scene prompt + Z-Image-Turbo + verifier) ->
                          clean-region LK/affine camera-motion warping + per-frame
                          rim illumination matching across every frame of the shot!
  3. Slide-out / Fade-out: Dynamic per-frame mask M(t) + real post-banner clean-frame
                          homography-warped temporal propagation (0 AI calls!).
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path("/home/jfloyd/GitHub/VideoThing")
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "ai-workers"))

from vidclean_ai.ai_touchup_host import AiTouchupHost


def decode_progressive_frames(video_path: str) -> tuple[list[np.ndarray], float]:
    """Decode clip to progressive 1080p BGR frames via yadif."""
    # Probe fps
    fps_s = subprocess.check_output(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=r_frame_rate", "-of", "default=nw=1:nk=1", video_path],
        text=True,
    ).strip()
    if "/" in fps_s:
        num, den = fps_s.split("/")
        fps = float(num) / max(1.0, float(den))
    else:
        fps = float(fps_s) if fps_s else 29.97

    cmd = [
        "ffmpeg", "-v", "error", "-i", video_path,
        "-vf", "yadif=0:-1:0",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    assert proc.stdout is not None
    frame_bytes = 1920 * 1080 * 3
    frames: list[np.ndarray] = []
    while True:
        buf = proc.stdout.read(frame_bytes)
        if len(buf) < frame_bytes:
            break
        frames.append(np.frombuffer(buf, dtype=np.uint8).reshape(1080, 1920, 3).copy())
    proc.wait()
    return frames, fps


def build_base_tight_mask() -> np.ndarray:
    """Tight silhouette mask for the 1/3-screen 'Merry Matrimony' banner + pop-up actor cutout."""
    m = np.zeros((1080, 1920), dtype=np.uint8)
    m[822:938, 0:1920] = 255       # Red sparkling bar
    m[745:825, 900:1020] = 255     # White crown
    m[936:986, 725:1195] = 255     # Subtitle line
    m[705:1080, 1275:1665] = 255   # Pop-up actor torso
    m[660:730, 1410:1575] = 255    # Pop-up actor head
    return m


def compute_dynamic_frame_mask(frame: np.ndarray, base_mask: np.ndarray) -> tuple[np.ndarray, float]:
    """
    Compute per-frame dynamic banner mask M(t) and presence strength [0..1].
    During slide-in/slide-out, only masks columns where the red/bright banner has actually arrived!
    When banner is absent (presence == 0), returns an all-zero mask (100% bit-exact passthrough).
    """
    bar = frame[835:925, :, :].astype(np.float32)
    redness = bar[:, :, 2] - 0.5 * (bar[:, :, 1] + bar[:, :, 0])
    # Per-column average redness smoothed horizontally
    col_red = np.mean(redness, axis=0)
    col_red_s = cv2.blur(col_red.reshape(1, -1), (41, 1)).reshape(-1)
    overall_red = float(np.mean(col_red_s[100:1820]))

    if overall_red < 24.0:
        return np.zeros((1080, 1920), dtype=np.uint8), 0.0

    # Active columns where banner bar is present (plus 24px horizontal margin for leading edge)
    active_cols = (col_red_s > 22.0).astype(np.uint8).reshape(1, -1)
    active_cols = cv2.dilate(active_cols, np.ones((1, 49), dtype=np.uint8)).reshape(-1)
    cov = float(np.mean(active_cols))
    if cov < 0.08:
        return np.zeros((1080, 1920), dtype=np.uint8), 0.0

    dyn = base_mask.copy()
    if cov < 0.92:
        # Slide-in / slide-out phase: clip mask strictly to active columns!
        dyn[:, active_cols == 0] = 0
    presence = min(1.0, max(0.0, (overall_red - 24.0) / 30.0))
    return dyn, presence


def segment_shots(frames: list[np.ndarray]) -> list[tuple[int, int]]:
    """Detect shot boundaries using upper 60% of frame (100% immune to bottom banner animation!)."""
    n = len(frames)
    cuts = [0]
    prev_u = cv2.cvtColor(cv2.resize(frames[0][40:640, 80:1840], (440, 150)), cv2.COLOR_BGR2GRAY).astype(np.float32)
    for i in range(1, n):
        u = cv2.cvtColor(cv2.resize(frames[i][40:640, 80:1840], (440, 150)), cv2.COLOR_BGR2GRAY).astype(np.float32)
        sad = float(np.mean(np.abs(u - prev_u)))
        # Histogram correlation check prevents fast camera motion from falsely splitting a shot
        h1 = cv2.calcHist([prev_u.astype(np.uint8)], [0], None, [32], [0, 256])
        h2 = cv2.calcHist([u.astype(np.uint8)], [0], None, [32], [0, 256])
        cv2.normalize(h1, h1)
        cv2.normalize(h2, h2)
        h_corr = float(cv2.compareHist(h1, h2, cv2.HISTCMP_CORREL))
        if (sad > 22.0 and h_corr < 0.92) or sad > 34.0:
            if (i - cuts[-1]) >= 12:
                cuts.append(i)
        prev_u = u
    cuts.append(n)
    return [(cuts[k], cuts[k + 1]) for k in range(len(cuts) - 1)]


def estimate_clean_affine(src_bgr: np.ndarray, dst_bgr: np.ndarray) -> np.ndarray:
    """Estimate 2x3 camera motion affine matrix strictly on the clean upper 60% of the frame."""
    h, w = src_bgr.shape[:2]
    s_g = cv2.cvtColor(cv2.resize(src_bgr[:640, :], (960, 320)), cv2.COLOR_BGR2GRAY)
    d_g = cv2.cvtColor(cv2.resize(dst_bgr[:640, :], (960, 320)), cv2.COLOR_BGR2GRAY)
    pts = cv2.goodFeaturesToTrack(s_g, maxCorners=220, qualityLevel=0.01, minDistance=18)
    if pts is None or len(pts) < 12:
        return np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    nxt, status, _ = cv2.calcOpticalFlowPyrLK(s_g, d_g, pts, None, winSize=(21, 21), maxLevel=3)
    if nxt is None or status is None:
        return np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    good = status.reshape(-1) == 1
    if int(good.sum()) < 10:
        return np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    p0 = pts[good].reshape(-1, 2) * 2.0
    p1 = nxt[good].reshape(-1, 2) * 2.0
    M, inliers = cv2.estimateAffinePartial2D(p0, p1, method=cv2.RANSAC, ransacReprojThreshold=3.0)
    if M is None or inliers is None or int(inliers.sum()) < 8:
        return np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    # Clamp wild scale/rotation glitches
    scale = float(np.sqrt(M[0, 0] ** 2 + M[0, 1] ** 2))
    if not (0.94 <= scale <= 1.06):
        return np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    return M.astype(np.float32)


def composite_warped_patch(
    cur_bgr: np.ndarray,
    anchor_bgr: np.ndarray,
    dyn_mask: np.ndarray,
    affine_2x3: np.ndarray,
) -> np.ndarray:
    """Warp anchor_bgr into cur_bgr's camera pose, match rim illumination, and feather-blend inside dyn_mask."""
    h, w = cur_bgr.shape[:2]
    warped = cv2.warpAffine(anchor_bgr, affine_2x3, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    # Per-frame rim illumination matching so warped patch tracks lighting shifts cleanly!
    m_bin = (dyn_mask > 127).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    outer = (cv2.dilate(m_bin, k) > 0) & (m_bin == 0)
    if int(outer.sum()) >= 50:
        cur_lab = cv2.cvtColor(cur_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        wrp_lab = cv2.cvtColor(warped, cv2.COLOR_BGR2LAB).astype(np.float32)
        for c in range(3):
            delta = float(np.median(cur_lab[:, :, c][outer]) - np.median(wrp_lab[:, :, c][outer]))
            delta = max(-14.0, min(14.0, delta))
            wrp_lab[:, :, c] = np.clip(wrp_lab[:, :, c] + delta, 0.0, 255.0)
        warped = cv2.cvtColor(wrp_lab.astype(np.uint8), cv2.COLOR_LAB2BGR)

    m_soft = cv2.GaussianBlur(m_bin.astype(np.float32), (25, 25), 0.0)[:, :, None]
    out = np.clip(cur_bgr.astype(np.float32) * (1.0 - m_soft) + warped.astype(np.float32) * m_soft, 0, 255).astype(np.uint8)
    return out


def process_banner_clip(video_path: str, out_dir: Path) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print(f"[VideoBanner] Decoding progressive frames from {Path(video_path).name}...", flush=True)
    frames, fps = decode_progressive_frames(video_path)
    n = len(frames)
    base_mask = build_base_tight_mask()

    # 1. Per-frame dynamic mask & presence
    dyn_masks: list[np.ndarray] = []
    presences: list[float] = []
    for fr in frames:
        dm, pr = compute_dynamic_frame_mask(fr, base_mask)
        dyn_masks.append(dm)
        presences.append(pr)

    # 2. Shot segmentation on clean upper 60%
    shots = segment_shots(frames)
    print(f"[VideoBanner] {n} frames @ {fps:.2f}fps -> {len(shots)} shots: {shots}", flush=True)

    host = AiTouchupHost(enable_vision_check=True)
    out_frames = [fr.copy() for fr in frames]
    stats: list[dict[str, Any]] = []
    ai_calls = 0
    temporal_shots = 0

    for si, (s0, s1) in enumerate(shots):
        banner_frames = [i for i in range(s0, s1) if presences[i] > 0.05]
        if not banner_frames:
            stats.append({"shot": si, "range": [s0, s1], "mode": "passthrough_clean"})
            continue

        clean_frames = [i for i in range(s0, s1) if presences[i] <= 0.01]
        if clean_frames:
            # REAL TEMPORAL ANCHOR EXISTS IN THIS SAME SHOT (Slide-In or Slide-Out)! ZERO AI NEEDED!
            temporal_shots += 1
            print(f"[Shot {si} f={s0}..{s1}] REAL TEMPORAL ANCHOR ({len(clean_frames)} clean frames, {len(banner_frames)} banner frames) -> 0 AI calls!", flush=True)
            for bi in banner_frames:
                # Pick nearest clean frame in the exact same shot
                ci = min(clean_frames, key=lambda c: abs(c - bi))
                M = estimate_clean_affine(frames[ci], frames[bi])
                out_frames[bi] = composite_warped_patch(frames[bi], frames[ci], dyn_masks[bi], M)
            stats.append({"shot": si, "range": [s0, s1], "mode": "real_temporal_anchor", "clean_n": len(clean_frames), "banner_n": len(banner_frames)})
        else:
            # NO UNOCCLUDED FRAME IN THIS SHOT -> 1 Sparse Wide-Context AI Keyframe + Clean-Region Camera Tracking!
            kf_idx = banner_frames[len(banner_frames) // 2]
            print(f"[Shot {si} f={s0}..{s1}] AI KEYFRAME at f={kf_idx} ({len(banner_frames)} frames tracked via affine warp)...", flush=True)
            res = host.repaint_banner_with_context(
                frames[kf_idx], dyn_masks[kf_idx], max_attempts=2, init_strength=0.68,
                debug_prefix=str(out_dir / f"shot{si}_kf{kf_idx}"),
            )
            ai_calls += 1
            anchor_bgr = res["out_bgr"]
            for bi in banner_frames:
                if bi == kf_idx:
                    out_frames[bi] = anchor_bgr
                else:
                    M = estimate_clean_affine(frames[kf_idx], frames[bi])
                    out_frames[bi] = composite_warped_patch(frames[bi], anchor_bgr, dyn_masks[bi], M)
            stats.append({
                "shot": si, "range": [s0, s1], "mode": "ai_keyframe_plus_gpu_warp",
                "kf_idx": kf_idx, "quality": res["quality_score"], "notes": res["notes"],
            })

    # 3. Render side-by-side Before/After MP4 (1920x540 = two 960x540 panels side-by-side)
    out_mp4 = out_dir / "good_witch_1173s_multiframe_banner_removal.mp4"
    enc_cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "1920x540", "-r", f"{fps:.3f}", "-i", "-",
        "-c:v", "libx264", "-preset", "fast", "-crf", "19", "-pix_fmt", "yuv420p",
        str(out_mp4),
    ]
    enc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE)
    assert enc.stdin is not None
    for i in range(n):
        left = cv2.resize(frames[i], (960, 540), interpolation=cv2.INTER_AREA)
        right = cv2.resize(out_frames[i], (960, 540), interpolation=cv2.INTER_AREA)
        cv2.rectangle(left, (0, 0), (340, 26), (18, 18, 22), -1)
        cv2.putText(left, f"ORIGINAL f={i:03d} ({i/fps:.2f}s)", (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.rectangle(right, (0, 0), (500, 26), (18, 18, 22), -1)
        phase = "CLEAN PASSTHROUGH" if presences[i] <= 0.05 else ("SLIDE/TRANSITION" if presences[i] < 0.85 else "REMOVED (TEMPORAL/AI TRACKED)")
        cv2.putText(right, f"PROCESSED: {phase}", (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (140, 255, 160), 1, cv2.LINE_AA)
        enc.stdin.write(np.hstack([left, right]).tobytes())
    enc.stdin.close()
    enc.wait()

    # 4. Build 6-frame temporal filmstrip (Slide-In -> Shot2 -> Shot3 -> Shot4 -> Shot5 -> Slide-Out)
    sample_fs = [108, 155, 240, 280, 330, 416]
    rows = []
    for fi in sample_fs:
        if fi >= n:
            continue
        l = cv2.resize(frames[fi], (640, 360), interpolation=cv2.INTER_AREA)
        r = cv2.resize(out_frames[fi], (640, 360), interpolation=cv2.INTER_AREA)
        cv2.rectangle(l, (0, 0), (260, 22), (18, 18, 22), -1)
        cv2.putText(l, f"ORIG f={fi} ({fi/fps:.2f}s)", (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1)
        cv2.rectangle(r, (0, 0), (300, 22), (18, 18, 22), -1)
        cv2.putText(r, f"OUT  f={fi} ({fi/fps:.2f}s)", (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (140, 255, 160), 1)
        rows.append(np.hstack([l, r]))
    filmstrip = np.vstack(rows)
    strip_path = out_dir / "good_witch_1173s_temporal_filmstrip.jpg"
    cv2.imwrite(str(strip_path), filmstrip, [cv2.IMWRITE_JPEG_QUALITY, 92])

    summary = {
        "frames": n,
        "fps": round(fps, 2),
        "elapsed_sec": round(time.time() - t0, 1),
        "ai_keyframes_used": ai_calls,
        "temporal_clean_shots": temporal_shots,
        "out_mp4": str(out_mp4),
        "filmstrip": str(strip_path),
        "shots": stats,
    }
    (out_dir / "multiframe_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\n[DONE] {n} frames in {summary['elapsed_sec']}s | AI keyframes={ai_calls} | Real temporal shots={temporal_shots}")
    print(f"  MP4:       {out_mp4}")
    print(f"  Filmstrip: {strip_path}")
    return summary


if __name__ == "__main__":
    clip = sys.argv[1] if len(sys.argv) > 1 else "/home/jfloyd/GitHub/VideoThing/research/testbench/clips/good_witchs_gift_2015_one_third_actor_banner_1173s.mp4"
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("/home/jfloyd/.gemini/antigravity/brain/c0d14106-1455-4964-8e7e-86512729dad6/plugin_examples/ai_banners_video")
    process_banner_clip(clip, out)
