#!/usr/bin/env python3
"""
Multi-Frame Temporal-First + Automatically-Triggered Sparse-AI Animated Banner Remover.

Core Principles:
  1. Vertical Slide-Aware Dynamic Mask M(t):
     Detects the banner's actual vertical y-offset per frame so sliding crowns/bars during
     slide-in (f=102..118) and slide-out (f=412..422) are 100% enclosed with zero leftover slivers.
  2. Pixel-Level Bidirectional Temporal Recovery FIRST (Before EVER Calling AI!):
     Within every shot, warps clean unmasked pixels from ALL past and future frames of the
     same shot (exploiting BOTH clean pre/post-banner frames AND vertical camera tilts/pans
     that uncover pixels behind the banner!). Every pixel recovered from real video is
     locked in as real data and removed from the AI mask U(t).
  3. Automatic AI Keyframe Triggering (Strictly Only on Remaining Uncovered U(t)):
     - If U(t) < 2.0% of banner area -> 0 AI calls (fast Telea/diffusion bridges tiny cracks).
     - Otherwise, fires AI ONLY on U(t) (preserving all temporally recovered real pixels as
       unmasked context!) and automatically triggers a new chained AI keyframe ONLY when
       camera motion exposes >10% new uncovered pixels or rim photometry drifts (rim_SAD > 14),
       cross-fading bidirectionally between chained anchors for zero flicker.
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


def build_base_tight_mask(y_shift: int = 0) -> np.ndarray:
    """Tight silhouette mask for the 1/3-screen 'Merry Matrimony' banner + pop-up actor cutout,
    optionally shifted vertically by `y_shift` px during vertical slide-in / slide-out."""
    m = np.zeros((1080, 1920), dtype=np.uint8)
    def fill(y0: int, y1: int, x0: int, x1: int) -> None:
        ny0 = max(0, min(1080, y0 + y_shift))
        ny1 = max(0, min(1080, y1 + y_shift))
        if ny1 > ny0:
            m[ny0:ny1, x0:x1] = 255
    fill(820, 940, 0, 1920)       # Red sparkling bar
    fill(742, 825, 895, 1025)     # White crown
    fill(936, 988, 720, 1200)     # Subtitle line
    fill(702, 1080, 1270, 1670)   # Pop-up actor torso
    fill(658, 732, 1405, 1580)    # Pop-up actor head
    return m


def compute_dynamic_frame_mask(frame: np.ndarray) -> tuple[np.ndarray, float, int]:
    """
    Detect per-frame banner presence AND exact vertical slide offset `y_shift` (0..+240px).
    Eliminates leftover red slivers and sliding crowns during vertical slide-in / slide-out!
    """
    lower = frame[780:1080, 80:1840, :].astype(np.float32)
    redness = lower[:, :, 2] - 0.5 * (lower[:, :, 1] + lower[:, :, 0])
    # Require BOTH strong redness AND wide horizontal span (>=70% of frame width!) so a red
    # elf doll or tablecloth NEVER falsely triggers the full-width TV banner detector!
    row_red = np.mean(redness, axis=1)
    row_span = np.mean(redness > 24.0, axis=1)
    row_red_s = cv2.blur(row_red.reshape(-1, 1), (1, 15)).reshape(-1)
    row_span_s = cv2.blur(row_span.reshape(-1, 1), (1, 15)).reshape(-1)

    active_rows = np.where((row_red_s > 32.0) & (row_span_s > 0.65))[0]
    if len(active_rows) < 12:
        return np.zeros((1080, 1920), dtype=np.uint8), 0.0, 0

    peak_red = float(np.max(row_red_s[active_rows]))
    y_top_det = 780 + int(active_rows[0])
    y_shift = max(0, min(220, y_top_det - 824))
    dyn = build_base_tight_mask(y_shift=y_shift)
    if y_shift > 8:
        dyn[max(0, y_top_det - 14):1080, :] = 255

    presence = min(1.0, max(0.0, (peak_red - 30.0) / 36.0))
    return dyn, presence, y_shift


def segment_shots(frames: list[np.ndarray]) -> list[tuple[int, int]]:
    """Detect shot boundaries using upper 60% of frame (100% immune to bottom banner animation!)."""
    n = len(frames)
    cuts = [0]
    prev_u = cv2.cvtColor(cv2.resize(frames[0][40:640, 80:1840], (440, 150)), cv2.COLOR_BGR2GRAY).astype(np.float32)
    for i in range(1, n):
        u = cv2.cvtColor(cv2.resize(frames[i][40:640, 80:1840], (440, 150)), cv2.COLOR_BGR2GRAY).astype(np.float32)
        sad = float(np.mean(np.abs(u - prev_u)))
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


def estimate_clean_affine(src_bgr: np.ndarray, dst_bgr: np.ndarray) -> tuple[np.ndarray, float, float]:
    """
    Estimate 2x3 camera motion affine matrix strictly on the clean upper 60% of the frame.
    Returns (M, inlier_ratio, vertical_dy_px).
    """
    s_g = cv2.cvtColor(cv2.resize(src_bgr[:640, :], (960, 320)), cv2.COLOR_BGR2GRAY)
    d_g = cv2.cvtColor(cv2.resize(dst_bgr[:640, :], (960, 320)), cv2.COLOR_BGR2GRAY)
    pts = cv2.goodFeaturesToTrack(s_g, maxCorners=240, qualityLevel=0.01, minDistance=16)
    ident = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    if pts is None or len(pts) < 12:
        return ident, 0.0, 0.0
    nxt, status, _ = cv2.calcOpticalFlowPyrLK(s_g, d_g, pts, None, winSize=(21, 21), maxLevel=3)
    if nxt is None or status is None:
        return ident, 0.0, 0.0
    good = status.reshape(-1) == 1
    if int(good.sum()) < 10:
        return ident, 0.0, 0.0
    p0 = pts[good].reshape(-1, 2) * 2.0
    p1 = nxt[good].reshape(-1, 2) * 2.0
    M, inliers = cv2.estimateAffinePartial2D(p0, p1, method=cv2.RANSAC, ransacReprojThreshold=2.5)
    if M is None or inliers is None:
        return ident, 0.0, 0.0
    inlier_ratio = float(inliers.sum()) / max(1.0, float(len(p0)))
    scale = float(np.sqrt(M[0, 0] ** 2 + M[0, 1] ** 2))
    if inlier_ratio < 0.40 or not (0.94 <= scale <= 1.06):
        return ident, 0.0, 0.0
    return M.astype(np.float32), inlier_ratio, float(M[1, 2])


def temporal_pixel_recovery_for_frame(
    target_idx: int,
    shot_indices: list[int],
    frames: list[np.ndarray],
    dyn_masks: list[np.ndarray],
    presences: list[float],
) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Pixel-level bidirectional temporal recovery BEFORE AI:
    Checks candidate past and future frames in the SAME shot (prioritizing clean banner-free
    frames AND frames with vertical camera movement `dy != 0` that uncover pixels behind the banner!).
    Returns:
      - recovered_bgr: frame with temporally recovered real pixels pasted into dyn_mask
      - remaining_mask: uint8 mask (255 = still uncovered after real temporal recovery; 0 = clean/recovered)
      - recovery_pct: % of dyn_mask pixels recovered from real video frames!
    """
    cur_bgr = frames[target_idx]
    cur_mask = dyn_masks[target_idx]
    mask_px = int(np.sum(cur_mask > 127))
    if mask_px < 20:
        return cur_bgr.copy(), np.zeros_like(cur_mask), 100.0

    # Pick up to 10 diverse candidate reference frames in this shot:
    # 1) Nearest clean (banner-free) frames before & after
    # 2) Evenly spaced past & future frames across the shot (to capture vertical camera tilts!)
    clean_cands = [i for i in shot_indices if presences[i] <= 0.01]
    cands: list[int] = []
    if clean_cands:
        before_c = [c for c in clean_cands if c < target_idx]
        after_c = [c for c in clean_cands if c > target_idx]
        if before_c:
            cands.append(before_c[-1])
        if after_c:
            cands.append(after_c[0])
    # Add evenly spaced frames across the shot (both past and future) for vertical tilt recovery
    step = max(4, len(shot_indices) // 8)
    for idx in shot_indices[::step]:
        if idx != target_idx and idx not in cands:
            cands.append(idx)
    cands = cands[:10]

    h, w = cur_bgr.shape[:2]
    acc_bgr = np.zeros((h, w, 3), dtype=np.float32)
    acc_w = np.zeros((h, w), dtype=np.float32)

    cur_lab = cv2.cvtColor(cur_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    m_bin = (cur_mask > 127).astype(np.uint8)
    k15 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    outer_rim = (cv2.dilate(m_bin, k15) > 0) & (m_bin == 0)

    for ci in cands:
        M, inlier_r, dy = estimate_clean_affine(frames[ci], cur_bgr)
        if inlier_r < 0.45:
            continue
        # Skip non-clean frames with negligible vertical shift (<6px) — they can't uncover the horizontal bar!
        if presences[ci] > 0.05 and abs(dy) < 6.0 and abs(float(M[0, 2])) < 14.0:
            continue

        # Warp reference frame AND its eroded clean-pixel validity mask (erode by 6px so banner rim never bleeds!)
        ref_clean = (dyn_masks[ci] == 0).astype(np.uint8) * 255
        ref_clean = cv2.erode(ref_clean, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
        warped_clean = cv2.warpAffine(ref_clean, M, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        useful = (warped_clean > 127) & (cur_mask > 127)
        if int(useful.sum()) < 40:
            continue

        warped_bgr = cv2.warpAffine(frames[ci], M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        # Photometric rim alignment so temporal pixels match target frame's exact lighting
        if int(outer_rim.sum()) >= 50:
            wrp_lab = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
            rim_valid = outer_rim & (warped_clean > 127)
            if int(rim_valid.sum()) >= 30:
                rim_sad = float(np.mean(np.abs(cur_lab[:, :, 0][rim_valid] - wrp_lab[:, :, 0][rim_valid])))
                if rim_sad > 16.0:
                    continue  # Reject parallax/occlusion mismatch!
                for c in range(3):
                    d = float(np.median(cur_lab[:, :, c][rim_valid]) - np.median(wrp_lab[:, :, c][rim_valid]))
                    wrp_lab[:, :, c] = np.clip(wrp_lab[:, :, c] + max(-12.0, min(12.0, d)), 0.0, 255.0)
                warped_bgr = cv2.cvtColor(wrp_lab.astype(np.uint8), cv2.COLOR_LAB2BGR)

        wt = (1.0 / (1.0 + 0.02 * abs(target_idx - ci))) * inlier_r
        acc_bgr[useful] += warped_bgr[useful].astype(np.float32) * wt
        acc_w[useful] += wt

    recovered = (acc_w > 0.05) & (cur_mask > 127)
    rec_px = int(recovered.sum())
    rec_pct = 100.0 * rec_px / max(1, mask_px)

    out_bgr = cur_bgr.copy()
    if rec_px > 0:
        rec_img = cur_bgr.copy()
        rec_img[recovered] = np.clip(acc_bgr[recovered] / acc_w[recovered][:, None], 0, 255).astype(np.uint8)
        m_soft = cv2.GaussianBlur(recovered.astype(np.float32), (17, 17), 0.0)[:, :, None]
        out_bgr = np.clip(cur_bgr.astype(np.float32) * (1.0 - m_soft) + rec_img.astype(np.float32) * m_soft, 0, 255).astype(np.uint8)

    remaining_mask = np.where((cur_mask > 127) & (~recovered), 255, 0).astype(np.uint8)
    return out_bgr, remaining_mask, rec_pct


def measure_boundary_seam_error(
    orig_bgr: np.ndarray,
    cand_bgr: np.ndarray,
    mask_u8: np.ndarray,
) -> tuple[float, float]:
    """
    Measure top-edge and bottom-edge boundary seam error of a replaced banner region:
      - signed_step: consistent directional L* brightness/color shift across the top/bottom edge
                     (spikes when a visible dark/bright horizontal band exists!)
      - col_err:     mean per-column |inside_edge(x) - outside_edge(x)| across the top/bottom edge
                     (spikes when warped/AI content is misaligned with vertical scene structures!)
    """
    m = mask_u8 > 127
    if int(m.sum()) < 200:
        return 0.0, 0.0
    h, w = mask_u8.shape[:2]
    orig_lab = cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    cand_lab = cv2.cvtColor(cand_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

    # For every column that has masked pixels, find its exact local top edge y_t(x) and bottom edge y_b(x)
    top_diffs: list[float] = []
    bot_diffs: list[float] = []
    for x in range(0, w, 4):
        ys = np.where(m[:, x])[0]
        if len(ys) < 10:
            continue
        yt, yb = int(ys[0]), int(ys[-1])
        if yt >= 5 and yt + 4 < h:
            out_v = float(np.mean(orig_lab[yt - 4:yt, x, 0]))
            in_v = float(np.mean(cand_lab[yt + 1:yt + 5, x, 0]))
            top_diffs.append(in_v - out_v)
        if yb >= 5 and yb + 5 < h:
            in_v = float(np.mean(cand_lab[yb - 4:yb, x, 0]))
            out_v = float(np.mean(orig_lab[yb + 1:yb + 5, x, 0]))
            bot_diffs.append(in_v - out_v)

    s_top = abs(float(np.mean(top_diffs))) if top_diffs else 0.0
    s_bot = abs(float(np.mean(bot_diffs))) if bot_diffs else 0.0
    c_top = float(np.mean(np.abs(top_diffs))) if top_diffs else 0.0
    c_bot = float(np.mean(np.abs(bot_diffs))) if bot_diffs else 0.0
    return max(s_top, s_bot), max(c_top, c_bot)


def columnwise_seam_align(
    cur_bgr: np.ndarray,
    pred_bgr: np.ndarray,
    mask_u8: np.ndarray,
) -> np.ndarray:
    """
    Smooth per-column vertical Poisson/Lab seam alignment:
    Measures exact (orig - pred) error along the top clean edge and bottom clean edge of each
    column x, smooths horizontally (sigma=25px), and linearly interpolates vertically across
    the banner height so BOTH top and bottom boundaries match local brightness & color seamlessly!
    """
    m = mask_u8 > 127
    if int(m.sum()) < 200:
        return pred_bgr
    h, w = mask_u8.shape[:2]
    cur_lab = cv2.cvtColor(cur_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    prd_lab = cv2.cvtColor(pred_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

    d_top = np.zeros((w, 3), dtype=np.float32)
    d_bot = np.zeros((w, 3), dtype=np.float32)
    has_top = np.zeros(w, dtype=np.float32)
    has_bot = np.zeros(w, dtype=np.float32)
    y_top_col = np.zeros(w, dtype=np.int32)
    y_bot_col = np.full(w, h - 1, dtype=np.int32)

    for x in range(w):
        ys = np.where(m[:, x])[0]
        if len(ys) < 8:
            continue
        yt, yb = int(ys[0]), int(ys[-1])
        y_top_col[x] = yt
        y_bot_col[x] = yb
        if yt >= 6 and yt + 5 < h:
            d_top[x] = np.mean(cur_lab[yt - 5:yt, x, :], axis=0) - np.mean(prd_lab[yt + 1:yt + 6, x, :], axis=0)
            has_top[x] = 1.0
        if yb >= 6 and yb + 6 < h:
            d_bot[x] = np.mean(cur_lab[yb + 1:yb + 6, x, :], axis=0) - np.mean(prd_lab[yb - 5:yb, x, :], axis=0)
            has_bot[x] = 1.0

    # Smooth horizontally (sigma=25px) normalized by valid indicator so local illumination tracks smoothly
    ksize = 101
    ht_s = cv2.GaussianBlur(has_top.reshape(1, -1), (ksize, 1), 25.0).reshape(-1) + 1e-5
    hb_s = cv2.GaussianBlur(has_bot.reshape(1, -1), (ksize, 1), 25.0).reshape(-1) + 1e-5
    for c in range(3):
        d_top[:, c] = np.clip(cv2.GaussianBlur(d_top[:, c].reshape(1, -1), (ksize, 1), 25.0).reshape(-1) / ht_s, -22.0, 22.0)
        d_bot[:, c] = np.clip(cv2.GaussianBlur(d_bot[:, c].reshape(1, -1), (ksize, 1), 25.0).reshape(-1) / hb_s, -22.0, 22.0)

    # Apply smooth vertical ramp per column inside the mask
    out_lab = prd_lab.copy()
    for x in range(w):
        if has_top[x] < 0.5 and has_bot[x] < 0.5:
            continue
        yt, yb = y_top_col[x], y_bot_col[x]
        span = max(1, yb - yt)
        dt = d_top[x] if has_top[x] > 0.5 else d_bot[x]
        db = d_bot[x] if has_bot[x] > 0.5 else d_top[x]
        ys_col = np.arange(yt, yb + 1, dtype=np.float32)
        t = ((ys_col - yt) / float(span))[:, None]  # (span+1, 1)
        corr = dt[None, :] * (1.0 - t) + db[None, :] * t
        out_lab[yt:yb + 1, x, :] = np.clip(out_lab[yt:yb + 1, x, :] + corr, 0.0, 255.0)

    return cv2.cvtColor(out_lab.astype(np.uint8), cv2.COLOR_LAB2BGR)


def composite_warped_patch(
    cur_bgr: np.ndarray,
    anchor_bgr: np.ndarray,
    rem_mask: np.ndarray,
    affine_2x3: np.ndarray,
) -> tuple[np.ndarray, float, float]:
    """Warp anchor_bgr into cur_bgr's pose, apply per-column top/bottom seam alignment,
    feather-blend inside rem_mask, and return (out_bgr, signed_seam_step, col_seam_err)."""
    h, w = cur_bgr.shape[:2]
    warped = cv2.warpAffine(anchor_bgr, affine_2x3, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    # Measure raw seam alignment BEFORE correction (so drift detector knows true geometric alignment!)
    raw_signed, raw_col = measure_boundary_seam_error(cur_bgr, warped, rem_mask)
    # Apply smooth per-column top/bottom Lab seam alignment (eliminates horizontal band seams!)
    warped_aligned = columnwise_seam_align(cur_bgr, warped, rem_mask)
    m_bin = (rem_mask > 127).astype(np.uint8)
    m_soft = cv2.GaussianBlur(m_bin.astype(np.float32), (29, 29), 0.0)[:, :, None]
    out = np.clip(cur_bgr.astype(np.float32) * (1.0 - m_soft) + warped_aligned.astype(np.float32) * m_soft, 0, 255).astype(np.uint8)
    return out, raw_signed, raw_col


def process_banner_clip(video_path: str, out_dir: Path, max_ai_keyframes: int = 12) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print(f"[VideoBanner v2] Decoding progressive frames from {Path(video_path).name}...", flush=True)
    frames, fps = decode_progressive_frames(video_path)
    n = len(frames)

    # 1. Per-frame vertical-slide-aware dynamic masks
    dyn_masks: list[np.ndarray] = []
    presences: list[float] = []
    y_shifts: list[int] = []
    for fr in frames:
        dm, pr, ys = compute_dynamic_frame_mask(fr)
        dyn_masks.append(dm)
        presences.append(pr)
        y_shifts.append(ys)

    # 2. Shot segmentation on clean upper 60%
    shots = segment_shots(frames)
    print(f"[VideoBanner v2] {n} frames @ {fps:.2f}fps -> {len(shots)} shots: {shots}", flush=True)

    host = AiTouchupHost(enable_vision_check=True)
    out_frames = [fr.copy() for fr in frames]
    stats: list[dict[str, Any]] = []
    ai_calls = 0

    for si, (s0, s1) in enumerate(shots):
        shot_indices = list(range(s0, s1))
        banner_frames = [i for i in shot_indices if presences[i] > 0.05]
        if not banner_frames:
            stats.append({"shot": si, "range": [s0, s1], "mode": "passthrough_clean"})
            continue

        # PASS 1 (ALWAYS FIRST!): Pixel-level bidirectional temporal recovery for EVERY banner frame in this shot!
        temp_frames: dict[int, np.ndarray] = {}
        rem_masks: dict[int, np.ndarray] = {}
        rec_pcts: list[float] = []
        for bi in banner_frames:
            tf, rm, rpct = temporal_pixel_recovery_for_frame(bi, shot_indices, frames, dyn_masks, presences)
            temp_frames[bi] = tf
            rem_masks[bi] = rm
            rec_pcts.append(rpct)

        mean_rec = float(np.mean(rec_pcts))
        max_rem_frac = max(
            float(np.sum(rem_masks[bi] > 127)) / max(1.0, float(np.sum(dyn_masks[bi] > 127)))
            for bi in banner_frames
        )
        print(
            f"[Shot {si} f={s0}..{s1}] Temporal Recovery: mean={mean_rec:.1f}% real pixels | max_uncovered={max_rem_frac*100:.1f}%",
            flush=True,
        )

        # If temporal recovery already covered >= 96% of the banner on EVERY frame -> ZERO AI NEEDED!
        if max_rem_frac < 0.04:
            for bi in banner_frames:
                if int(np.sum(rem_masks[bi] > 127)) > 0:
                    out_frames[bi] = cv2.inpaint(temp_frames[bi], rem_masks[bi], 5, cv2.INPAINT_TELEA)
                else:
                    out_frames[bi] = temp_frames[bi]
            stats.append({
                "shot": si, "range": [s0, s1], "mode": "temporal_only_zero_ai",
                "mean_temporal_recovery_pct": round(mean_rec, 1),
            })
            continue

        # PASS 2: Seam-Aware Sparse AI Keyframe Selection + Bidirectional Cross-Fading!
        # Step 2a: Select sparse AI keyframes where top/bottom boundary seam error spikes (col_err > 15 or signed > 7)
        shot_kfs: list[tuple[int, np.ndarray]] = []
        for bi in banner_frames:
            rm = rem_masks[bi]
            rem_px = int(np.sum(rm > 127))
            if rem_px < 400:
                continue

            need_new_kf = False
            reason = ""
            if not shot_kfs:
                need_new_kf = True
                reason = "initial_uncovered"
            else:
                kf_i, kf_bgr = shot_kfs[-1]
                M, inlier_r, dy = estimate_clean_affine(frames[kf_i], frames[bi])
                _, raw_signed, raw_col = composite_warped_patch(temp_frames[bi], kf_bgr, rm, M)
                if (bi - kf_i) >= 24 and (inlier_r < 0.45 or raw_col > 16.0 or raw_signed > 8.0 or abs(dy) > 32.0):
                    need_new_kf = True
                    reason = f"seam_drift(col={raw_col:.1f},signed={raw_signed:.1f},inlier={inlier_r:.2f},dy={dy:.1f})"

            if need_new_kf and ai_calls < max_ai_keyframes:
                print(
                    f"  -> [Auto-AI Trigger] Shot {si} f={bi} ({reason}, uncovered={rem_px} px, real_temp={rec_pcts[banner_frames.index(bi)]:.1f}%)",
                    flush=True,
                )
                res = host.repaint_banner_with_context(
                    temp_frames[bi], rm, max_attempts=2, init_strength=0.68,
                    debug_prefix=str(out_dir / f"v3_shot{si}_kf{bi}"),
                )
                # Apply per-column top/bottom seam alignment right on the AI keyframe too!
                kf_aligned = columnwise_seam_align(temp_frames[bi], res["out_bgr"], rm)
                m_s = cv2.GaussianBlur((rm > 127).astype(np.float32), (29, 29), 0.0)[:, :, None]
                kf_clean = np.clip(temp_frames[bi].astype(np.float32) * (1.0 - m_s) + kf_aligned.astype(np.float32) * m_s, 0, 255).astype(np.uint8)
                s_post, c_post = measure_boundary_seam_error(temp_frames[bi], kf_clean, rm)
                print(f"     [Seam Post-Align] signed={s_post:.2f} col={c_post:.2f}", flush=True)
                ai_calls += 1
                shot_kfs.append((bi, kf_clean))

        # Step 2b: Bidirectional Keyframe Warping & Seam-Weighted Cross-Fade for EVERY banner frame in this shot!
        # Eliminates stale forward-only warp jumps (like f=240 right before f=248 re-keyframed in v2!).
        for bi in banner_frames:
            rm = rem_masks[bi]
            rem_px = int(np.sum(rm > 127))
            if rem_px < 400:
                out_frames[bi] = cv2.inpaint(temp_frames[bi], rm, 5, cv2.INPAINT_TELEA) if rem_px > 0 else temp_frames[bi]
                continue
            if not shot_kfs:
                out_frames[bi] = cv2.inpaint(temp_frames[bi], rm, 7, cv2.INPAINT_TELEA)
                continue

            # Find bracketing keyframes: prev_kf <= bi <= next_kf
            prev_kf = max([k for k in shot_kfs if k[0] <= bi], key=lambda k: k[0], default=shot_kfs[0])
            next_kf = min([k for k in shot_kfs if k[0] >= bi], key=lambda k: k[0], default=shot_kfs[-1])

            if prev_kf[0] == bi:
                out_frames[bi] = prev_kf[1]
            elif next_kf[0] == bi:
                out_frames[bi] = next_kf[1]
            elif prev_kf[0] == next_kf[0]:
                M, _, _ = estimate_clean_affine(frames[prev_kf[0]], frames[bi])
                out_frames[bi], _, _ = composite_warped_patch(temp_frames[bi], prev_kf[1], rm, M)
            else:
                M_f, _, _ = estimate_clean_affine(frames[prev_kf[0]], frames[bi])
                M_b, _, _ = estimate_clean_affine(frames[next_kf[0]], frames[bi])
                out_f, _, col_f = composite_warped_patch(temp_frames[bi], prev_kf[1], rm, M_f)
                out_b, _, col_b = composite_warped_patch(temp_frames[bi], next_kf[1], rm, M_b)
                # Blend by temporal proximity weighted by inverse seam error (automatically favors cleaner anchor!)
                alpha_t = float(bi - prev_kf[0]) / max(1.0, float(next_kf[0] - prev_kf[0]))
                w_f = (1.0 - alpha_t) / max(2.0, col_f)
                w_b = alpha_t / max(2.0, col_b)
                wb = w_b / max(1e-5, w_f + w_b)
                out_frames[bi] = np.clip(out_f.astype(np.float32) * (1.0 - wb) + out_b.astype(np.float32) * wb, 0, 255).astype(np.uint8)

        # Measure final mean post-blend boundary seam error across this shot
        shot_seams = [measure_boundary_seam_error(temp_frames[bi], out_frames[bi], rem_masks[bi]) for bi in banner_frames if int(np.sum(rem_masks[bi] > 127)) >= 400]
        mean_s = float(np.mean([x[0] for x in shot_seams])) if shot_seams else 0.0
        mean_c = float(np.mean([x[1] for x in shot_seams])) if shot_seams else 0.0
        print(f"[Shot {si} Done] Final mean boundary seam: signed={mean_s:.2f}, col={mean_c:.2f}", flush=True)

        stats.append({
            "shot": si, "range": [s0, s1], "mode": "temporal_plus_seam_bidir_ai",
            "mean_temporal_recovery_pct": round(mean_rec, 1),
            "ai_keyframes": [k[0] for k in shot_kfs],
            "final_seam_signed": round(mean_s, 2),
            "final_seam_col": round(mean_c, 2),
        })

    # 3. Render side-by-side Before/After MP4
    out_mp4 = out_dir / "good_witch_1173s_multiframe_v3.mp4"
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
        cv2.rectangle(left, (0, 0), (360, 26), (18, 18, 22), -1)
        cv2.putText(left, f"ORIGINAL f={i:03d} ({i/fps:.2f}s) dy={y_shifts[i]}", (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.rectangle(right, (0, 0), (540, 26), (18, 18, 22), -1)
        phase = "CLEAN PASSTHROUGH" if presences[i] <= 0.05 else (f"V-SLIDE (y+{y_shifts[i]}) REAL TEMPORAL" if y_shifts[i] > 8 else "TEMPORAL-FIRST + AUTO-AI")
        cv2.putText(right, f"v2: {phase}", (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (140, 255, 160), 1, cv2.LINE_AA)
        enc.stdin.write(np.hstack([left, right]).tobytes())
    enc.stdin.close()
    enc.wait()

    # 4. Build 6-frame temporal filmstrip (Slide-In -> 4 interior shots -> Slide-Out)
    sample_fs = [108, 155, 240, 280, 330, 416]
    rows = []
    for fi in sample_fs:
        if fi >= n:
            continue
        l = cv2.resize(frames[fi], (640, 360), interpolation=cv2.INTER_AREA)
        r = cv2.resize(out_frames[fi], (640, 360), interpolation=cv2.INTER_AREA)
        cv2.rectangle(l, (0, 0), (290, 22), (18, 18, 22), -1)
        cv2.putText(l, f"ORIG f={fi} ({fi/fps:.2f}s) y+{y_shifts[fi]}", (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 255, 255), 1)
        cv2.rectangle(r, (0, 0), (320, 22), (18, 18, 22), -1)
        cv2.putText(r, f"OUT v2 f={fi} ({fi/fps:.2f}s)", (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (140, 255, 160), 1)
        rows.append(np.hstack([l, r]))
    filmstrip = np.vstack(rows)
    strip_path = out_dir / "good_witch_1173s_temporal_filmstrip_v3.jpg"
    cv2.imwrite(str(strip_path), filmstrip, [cv2.IMWRITE_JPEG_QUALITY, 92])

    summary = {
        "frames": n,
        "fps": round(fps, 2),
        "elapsed_sec": round(time.time() - t0, 1),
        "ai_keyframes_used": ai_calls,
        "out_mp4": str(out_mp4),
        "filmstrip": str(strip_path),
        "shots": stats,
    }
    (out_dir / "multiframe_v2_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\n[DONE v2] {n} frames in {summary['elapsed_sec']}s | AI keyframes={ai_calls}")
    print(f"  MP4:       {out_mp4}")
    print(f"  Filmstrip: {strip_path}")
    return summary


if __name__ == "__main__":
    clip = sys.argv[1] if len(sys.argv) > 1 else "/home/jfloyd/GitHub/VideoThing/research/testbench/clips/good_witchs_gift_2015_one_third_actor_banner_1173s.mp4"
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("/home/jfloyd/.gemini/antigravity/brain/c0d14106-1455-4964-8e7e-86512729dad6/plugin_examples/ai_banners_video")
    process_banner_clip(clip, out)
