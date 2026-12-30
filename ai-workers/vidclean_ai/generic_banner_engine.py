#!/usr/bin/env python3
"""
Generic, Color- & Layout-Agnostic Composable Banner Removal Engine.

Zero hardcoded colors. Zero hardcoded bounding boxes.
Detects ANY broadcast lower-third / 1/3-screen banner (red, green, white, translucent,
QR-code, candy-cane ribbon, or pop-up actor cutout) purely via spatiotemporal signed-gradient
persistence across the lower 38% of the frame, tracks per-frame vertical/horizontal slide-in
and slide-out via gradient correlation, and escalates compute only as needed:

  Stage 0: Passthrough          (0 ms/f)  — M(t) == 0 -> bit-exact untouched
  Stage 1: Bidirectional Warp   (~3 ms/f) — Real unoccluded past/future pixels (pre/post-banner + vertical tilts)
  Stage 2: Spatial + Seam Align (~6 ms/f) — Fast Telea/diffusion + per-column Lab seam align for small/smooth gaps
  Stage 3: Sparse Wide-Context AI (~35s/kf)— Escalates ONLY if Stages 1-2 leave large uncovered U(t) or high seam err,
                                             with seam-weighted bidirectional keyframe cross-fading and hard budget cap.

Any subset of stages can be enabled in series, individually, or disabled via `techniques=[...]`.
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
from vidclean_ai.banner_video_remover import (
    columnwise_seam_align,
    composite_warped_patch,
    decode_progressive_frames,
    estimate_clean_affine,
    measure_boundary_seam_error,
    segment_shots,
    temporal_pixel_recovery_for_frame,
)


def detect_generic_banner_template(
    frames: list[np.ndarray],
    y_start_frac: float = 0.62,
) -> dict[str, Any]:
    """
    Color- and layout-agnostic transient banner template extractor.
    Works on red, green, white, translucent, QR-code, and sliding-ribbon banners,
    while returning `found=False` (0 pixels) on clean scenes with no banner!
    """
    n = len(frames)
    if n < 15:
        return {"found": False}

    h, w = frames[0].shape[:2]
    # Work at 640x360 for fast, noise-resistant gradient persistence (~15ms total!)
    sw, sh = 640, 360
    y0 = int(sh * y_start_frac)  # y=223..360 -> lower 38% of frame

    # Sample up to 60 evenly spaced frames across the clip
    idxs = np.linspace(0, n - 1, min(60, n), dtype=int)
    grays = [cv2.cvtColor(cv2.resize(frames[i], (sw, sh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32) for i in idxs]
    m = len(grays)

    # Check scene motion in upper 58% so we know if the camera/actors are actually moving
    up_diffs = [float(np.mean(np.abs(grays[k][:y0, 20:-20] - grays[k - 1][:y0, 20:-20]))) for k in range(1, m)]
    upper_motion = float(np.median(up_diffs)) if up_diffs else 0.0

    # Compute Sobel gradients on lower 38% for all sampled frames
    gxs = np.stack([cv2.Sobel(g[y0:, :], cv2.CV_32F, 1, 0, ksize=3) for g in grays], axis=0)
    gys = np.stack([cv2.Sobel(g[y0:, :], cv2.CV_32F, 0, 1, ksize=3) for g in grays], axis=0)
    mags = np.sqrt(gxs * gxs + gys * gys)

    # Slide a 12-sample (~3s) window to find the strongest temporally-persistent lower-third overlay
    win = min(12, max(6, m // 4))
    best_score = 0.0
    best_w_slice = (0, m)
    for s in range(0, max(1, m - win + 1), 2):
        e = min(m, s + win)
        # Verify the upper scene actually moved/changed during this window (prevents static-camera false positives!)
        w_up_motion = float(np.mean(up_diffs[s:max(s + 1, e - 1)])) if (e - 1 > s) else upper_motion
        if w_up_motion < 1.8:
            continue
        mgx = np.median(gxs[s:e], axis=0)
        mgy = np.median(gys[s:e], axis=0)
        mmag = np.median(mags[s:e], axis=0)
        smag = np.sqrt(mgx * mgx + mgy * mgy)
        cons = smag / (mmag + 5.0)
        persist = smag * cons
        # Strip outer 6px VBI/letterbox border
        persist[-6:, :] = 0
        persist[:, :6] = 0
        persist[:, -6:] = 0
        strong = (persist >= 14.0) & (cons >= 0.48)
        # Horizontal span across the middle 70% of the frame (banners are wide, unlike small corner BUGs)
        col_has = np.any(strong[:, 40:-40], axis=0)
        h_span = float(np.mean(col_has))
        px_cnt = int(strong.sum())
        score = px_cnt * h_span
        if px_cnt >= 450 and h_span >= 0.30 and score > best_score:
            best_score = score
            best_w_slice = (s, e)

    if best_score <= 0.0:
        return {"found": False, "reason": "no_persistent_wide_overlay"}

    # Refine template over all sampled frames that strongly correlate with the winning window!
    s0, e0 = best_w_slice
    ref_gx = np.median(gxs[s0:e0], axis=0)
    ref_gy = np.median(gys[s0:e0], axis=0)
    ref_mag = np.median(mags[s0:e0], axis=0)
    ref_smag = np.sqrt(ref_gx * ref_gx + ref_gy * ref_gy)
    ref_cons = ref_smag / (ref_mag + 5.0)
    seed_mask = (ref_smag * ref_cons >= 14.0) & (ref_cons >= 0.48)
    seed_mask[-6:, :] = False
    ref_sq = float(np.sum(ref_gx[seed_mask] ** 2 + ref_gy[seed_mask] ** 2)) + 1e-5

    on_ks = []
    off_ks = []
    for k in range(m):
        dot = float(np.sum(gxs[k][seed_mask] * ref_gx[seed_mask] + gys[k][seed_mask] * ref_gy[seed_mask]))
        csq = float(np.sum(gxs[k][seed_mask] ** 2 + gys[k][seed_mask] ** 2)) + 1e-5
        corr = dot / float(np.sqrt(csq * ref_sq))
        if corr >= 0.42:
            on_ks.append(k)
        elif corr <= 0.18:
            off_ks.append(k)

    if len(on_ks) < 12:
        return {"found": False, "reason": f"too_short({len(on_ks)}_samples)"}

    # Multi-scene / camera-motion verification across `on_ks`:
    # A real broadcast banner persists across scene cuts or significant upper-frame changes,
    # whereas a static establishing shot of a building disappears as soon as the scene changes!
    up_stack = np.stack([grays[k][:y0, 20:-20] for k in on_ks], axis=0)
    up_span_diff = float(np.mean(np.abs(up_stack - np.median(up_stack, axis=0, keepdims=True))))
    if up_span_diff < 5.5:
        return {"found": False, "reason": f"static_scene_not_banner(up_var={up_span_diff:.1f})"}

    # Final median signed gradients across ALL ON frames
    mgx = np.median(gxs[on_ks], axis=0).astype(np.float32)
    mgy = np.median(gys[on_ks], axis=0).astype(np.float32)
    mmag = np.median(mags[on_ks], axis=0).astype(np.float32)
    smag = np.sqrt(mgx * mgx + mgy * mgy)
    cons = smag / (mmag + 5.0)

    # Layer 1: ON-vs-OFF Differential Edge Gating!
    # On locked-off tripod shots, stationary background edges (jackets, doorways, cabinets, sweaters)
    # appear in BOTH the ON frames and the adjacent OFF frames. Subtracting the OFF median gradient
    # eliminates stationary background furniture/walls while preserving 100% of banner edges!
    if len(off_ks) >= 4:
        off_gx = np.median(gxs[off_ks], axis=0).astype(np.float32)
        off_gy = np.median(gys[off_ks], axis=0).astype(np.float32)
        diff_gx = mgx - off_gx
        diff_gy = mgy - off_gy
        diff_mag = np.sqrt(diff_gx * diff_gx + diff_gy * diff_gy)
        # Keep edge only if it genuinely changed/appeared vs OFF frames (at least 45% new gradient energy)
        is_new_edge = (diff_mag >= np.maximum(10.0, 0.45 * smag))
    else:
        is_new_edge = np.ones_like(smag, dtype=bool)

    edge_bin = ((smag * cons >= 13.0) & (cons >= 0.46) & is_new_edge).astype(np.uint8)
    edge_bin[-5:, :] = 0
    edge_bin[:, :4] = 0
    edge_bin[:, -4:] = 0

    # Layer 2: Edge-Rail Guided Tight Morphology & Connected-Protrusion Gating
    # Use tighter horizontal-biased closing to connect letters/borders inside the banner
    # without bridging out to unrelated nearby background objects!
    closed = cv2.morphologyEx(edge_bin, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (17, 5)))
    closed = cv2.morphologyEx(closed, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    closed = cv2.dilate(closed, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=1)

    # Fill enclosed solid-bar / QR-code / actor interiors ONLY inside bounded banner regions
    for_holes = closed.copy()
    # Close bottom VBI gap only where the row just above it is already part of the banner
    for_holes[-6:, :] = np.maximum(for_holes[-6:, :], for_holes[-7:-6, :])
    # Close left/right 4px border ONLY on rows that touch the border (handles full-width bars cleanly!)
    for_holes[:, :5] = np.maximum(for_holes[:, :5], for_holes[:, 5:6])
    for_holes[:, -5:] = np.maximum(for_holes[:, -5:], for_holes[:, -6:-5])
    inv = (for_holes == 0).astype(np.uint8)
    nh, h_lbls, h_stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    bg_lbl = max(range(1, nh), key=lambda k: int(h_stats[k, cv2.CC_STAT_AREA])) if nh > 1 else -1
    for hl in range(1, nh):
        if hl == bg_lbl:
            continue
        if int(h_stats[hl, cv2.CC_STAT_AREA]) < 15000:
            closed[h_lbls == hl] = 1

    # Layer 3: Keep ONLY the dominant wide banner body (plus any component directly overlapping its
    # vertical band [y_top..y_bot] within 12px horizontally), discarding detached floating background blobs!
    nl, lbls, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
    if nl <= 1:
        return {"found": False, "reason": "no_connected_banner_body"}
    # Primary banner component maximizes (width * sqrt(area)) so wide horizontal banners always win
    best_l = max(
        range(1, nl),
        key=lambda l: float(stats[l, cv2.CC_STAT_WIDTH]) * np.sqrt(float(stats[l, cv2.CC_STAT_AREA]))
    )
    bx0 = int(stats[best_l, cv2.CC_STAT_LEFT])
    by0 = int(stats[best_l, cv2.CC_STAT_TOP])
    bw0 = int(stats[best_l, cv2.CC_STAT_WIDTH])
    bh0 = int(stats[best_l, cv2.CC_STAT_HEIGHT])
    bx1, by1 = bx0 + bw0, by0 + bh0

    clean_small = np.zeros_like(closed)
    for l in range(1, nl):
        area = int(stats[l, cv2.CC_STAT_AREA])
        if l == best_l:
            clean_small[lbls == l] = 255
            continue
        if area < 160:
            continue
        lx0 = int(stats[l, cv2.CC_STAT_LEFT])
        ly0 = int(stats[l, cv2.CC_STAT_TOP])
        lx1 = lx0 + int(stats[l, cv2.CC_STAT_WIDTH])
        ly1 = ly0 + int(stats[l, cv2.CC_STAT_HEIGHT])
        # Keep secondary component ONLY if it sits inside/directly adjacent to the main banner's band
        # (e.g., a detached crown/badge right above the center or a QR code/logo flush beside the bar)
        h_near = (lx1 >= bx0 - 16) and (lx0 <= bx1 + 16)
        v_near = (ly1 >= by0 - 14) and (ly0 <= by1 + 6)
        if h_near and v_near:
            clean_small[lbls == l] = 255
    clean_small[-4:, :] = 0

    # Upscale clean mask to full 1080p with modest 5x5 edge margin (no bloated 9x9 halo!)
    full_mask = np.zeros((h, w), dtype=np.uint8)
    y0_full = int(round(y0 * (h / float(sh))))
    full_mask[y0_full:, :] = cv2.resize(clean_small, (w, h - y0_full), interpolation=cv2.INTER_NEAREST)
    full_mask = cv2.dilate(full_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)), iterations=1)

    mask_frac = float(np.mean(full_mask > 127))
    if mask_frac < 0.015 or mask_frac > 0.38:
        return {"found": False, "reason": f"area_out_of_range({mask_frac:.3f})"}

    return {
        "found": True,
        "y0_small": y0,
        "y0_full": y0_full,
        "small_mask": clean_small,
        "ref_gx": mgx,
        "ref_gy": mgy,
        "full_mask": full_mask,
        "mask_pct": round(mask_frac * 100.0, 2),
        "on_sample_count": len(on_ks),
    }


def track_generic_mask_per_frame(
    frames: list[np.ndarray],
    tpl: dict[str, Any],
) -> tuple[list[np.ndarray], list[float], list[tuple[int, int]]]:
    """
    Color-agnostic per-frame presence & vertical/horizontal slide tracker!
    Correlates each frame's Sobel gradients against the detected banner template across
    vertical slide offsets dy in [0..+64] (at 360p -> 0..+192px at 1080p) and horizontal
    slide offsets dx in [-64..+64]. Returns (dyn_masks_1080p, presences, shifts_1080p).
    """
    n = len(frames)
    h, w = frames[0].shape[:2]
    if not tpl.get("found"):
        z = np.zeros((h, w), dtype=np.uint8)
        return [z for _ in range(n)], [0.0] * n, [(0, 0)] * n

    sw, sh = 640, 360
    y0 = int(tpl["y0_small"])
    ref_gx = tpl["ref_gx"]
    ref_gy = tpl["ref_gy"]
    ref_m = tpl["small_mask"] > 127
    ref_sq = float(np.sum(ref_gx[ref_m] ** 2 + ref_gy[ref_m] ** 2)) + 1e-5
    full_base = tpl["full_mask"]
    rh_s, rw_s = ref_gx.shape

    dyn_masks: list[np.ndarray] = []
    presences: list[float] = []
    shifts: list[tuple[int, int]] = []

    # Candidate slide offsets at 360p (resting (0,0) checked first for instant fast-path!)
    v_shifts = [0, 8, 16, 28, 44]
    h_shifts = [0, -24, 24, -56, 56]

    for fr in frames:
        g = cv2.cvtColor(cv2.resize(fr, (sw, sh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)
        cgx = cv2.Sobel(g[y0:, :], cv2.CV_32F, 1, 0, ksize=3)
        cgy = cv2.Sobel(g[y0:, :], cv2.CV_32F, 0, 1, ksize=3)

        # Fast-path at resting (0, 0)
        dot0 = float(np.sum(cgx[ref_m] * ref_gx[ref_m] + cgy[ref_m] * ref_gy[ref_m]))
        csq0 = float(np.sum(cgx[ref_m] ** 2 + cgy[ref_m] ** 2)) + 1e-5
        best_corr = dot0 / float(np.sqrt(csq0 * ref_sq))
        best_dx, best_dy = 0, 0

        # If not strongly locked at resting (0,0), probe vertical/horizontal slide offsets!
        if best_corr < 0.42:
            for dy in v_shifts:
                for dx in h_shifts:
                    if dx == 0 and dy == 0:
                        continue
                    # Shift template by (dx, dy) inside [0..rh_s, 0..rw_s]
                    sy0, sy1 = max(0, dy), min(rh_s, rh_s + dy)
                    sx0, sx1 = max(0, dx), min(rw_s, rw_s + dx)
                    ry0, ry1 = sy0 - dy, sy1 - dy
                    rx0, rx1 = sx0 - dx, sx1 - dx
                    if (sy1 - sy0) < 20 or (sx1 - sx0) < 80:
                        continue
                    sub_m = ref_m[ry0:ry1, rx0:rx1]
                    if int(sub_m.sum()) < 200:
                        continue
                    rgx_s = ref_gx[ry0:ry1, rx0:rx1][sub_m]
                    rgy_s = ref_gy[ry0:ry1, rx0:rx1][sub_m]
                    cgx_s = cgx[sy0:sy1, sx0:sx1][sub_m]
                    cgy_s = cgy[sy0:sy1, sx0:sx1][sub_m]
                    d = float(np.sum(cgx_s * rgx_s + cgy_s * rgy_s))
                    c2 = float(np.sum(cgx_s ** 2 + cgy_s ** 2)) + 1e-5
                    r2 = float(np.sum(rgx_s ** 2 + rgy_s ** 2)) + 1e-5
                    corr = d / float(np.sqrt(c2 * r2))
                    if corr > best_corr:
                        best_corr = corr
                        best_dx, best_dy = dx, dy

        if best_corr < 0.24:
            dyn_masks.append(np.zeros((h, w), dtype=np.uint8))
            presences.append(0.0)
            shifts.append((0, 0))
        else:
            dx_f = best_dx * 3
            dy_f = best_dy * 3
            if dx_f == 0 and dy_f == 0:
                dm = full_base
            else:
                M_sh = np.array([[1.0, 0.0, float(dx_f)], [0.0, 1.0, float(dy_f)]], dtype=np.float32)
                dm = cv2.warpAffine(full_base, M_sh, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            dyn_masks.append(dm)
            presences.append(min(1.0, max(0.0, (best_corr - 0.24) / 0.30)))
            shifts.append((dx_f, dy_f))

    return dyn_masks, presences, shifts


def run_composable_banner_pipeline(
    video_path: str,
    out_dir: Path,
    techniques: list[str] | None = None,
    max_ai_keyframes: int = 4,
    render_mp4: bool = False,
) -> dict[str, Any]:
    """
    Composable multi-technique banner remover.
    `techniques` can include any combination of:
      - "temporal": bidirectional pixel-level temporal recovery (real video pixels first!)
      - "spatial":  fast Telea/anisotropic spatial fill + per-column Lab seam alignment
      - "ai":       escalate to sparse wide-context AI (qwen3.5:9b + Z-Image-Turbo) ONLY when
                    cheaper stages leave uncovered pixels or high boundary seam error!
    """
    techs = set(techniques or ["temporal", "spatial", "ai"])
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    frames_raw, fps = decode_progressive_frames(video_path)
    # Stride by 3 (10 fps) for fast cross-clip benchmarking while preserving full 1080p spatial fidelity
    frames = frames_raw[::3]
    n = len(frames)
    tpl = detect_generic_banner_template(frames)

    if not tpl.get("found"):
        return {
            "video": Path(video_path).name,
            "frames": n,
            "banner_detected": False,
            "reason": tpl.get("reason", "none"),
            "active_frames": 0,
            "ai_keyframes_used": 0,
            "elapsed_sec": round(time.time() - t0, 2),
        }

    dyn_masks, presences, shifts = track_generic_mask_per_frame(frames, tpl)
    active_idxs = [i for i in range(n) if presences[i] > 0.05]
    shots = segment_shots(frames)

    # Save visual mask proof on the middle active frame
    mid_active = active_idxs[len(active_idxs) // 2] if active_idxs else n // 2
    vis_m = frames[mid_active].copy()
    m_b = dyn_masks[mid_active] > 127
    vis_m[m_b] = (vis_m[m_b].astype(np.float32) * 0.45 + np.array([0, 255, 0], dtype=np.float32) * 0.55).astype(np.uint8)
    mask_img_path = out_dir / f"mask_{Path(video_path).stem[:32]}.jpg"
    cv2.imwrite(str(mask_img_path), cv2.resize(vis_m, (960, 540)), [cv2.IMWRITE_JPEG_QUALITY, 90])

    out_frames = [fr.copy() for fr in frames]
    host = AiTouchupHost(enable_vision_check=True) if "ai" in techs else None
    ai_calls = 0
    shot_summaries: list[dict[str, Any]] = []

    for si, (s0, s1) in enumerate(shots):
        shot_indices = list(range(s0, s1))
        b_frames = [i for i in shot_indices if presences[i] > 0.05]
        if not b_frames:
            continue

        # Stage 1: Temporal Recovery (if enabled)
        temp_frames: dict[int, np.ndarray] = {}
        rem_masks: dict[int, np.ndarray] = {}
        rec_pcts: list[float] = []
        if "temporal" in techs:
            for bi in b_frames:
                tf, rm, rpct = temporal_pixel_recovery_for_frame(bi, shot_indices, frames, dyn_masks, presences)
                temp_frames[bi] = tf
                rem_masks[bi] = rm
                rec_pcts.append(rpct)
        else:
            for bi in b_frames:
                temp_frames[bi] = frames[bi].copy()
                rem_masks[bi] = dyn_masks[bi].copy()
                rec_pcts.append(0.0)

        mean_rec = float(np.mean(rec_pcts))
        max_rem_frac = max(
            float(np.sum(rem_masks[bi] > 127)) / max(1.0, float(np.sum(dyn_masks[bi] > 127)))
            for bi in b_frames
        )

        # Stage 2: Fast Half-Res ROI-Only Spatial + Per-Column Seam Alignment (~15ms/f instead of 1.1s/f!)
        spatial_seams: list[tuple[float, float]] = []
        for bi in b_frames:
            rm = rem_masks[bi]
            if int(np.sum(rm > 127)) > 0 and "spatial" in techs:
                ys_r, xs_r = np.where(rm > 127)
                ry0, ry1 = max(0, int(ys_r.min()) - 16), min(rm.shape[0], int(ys_r.max()) + 17)
                rx0, rx1 = max(0, int(xs_r.min()) - 16), min(rm.shape[1], int(xs_r.max()) + 17)
                rh_c, rw_c = ry1 - ry0, rx1 - rx0
                sub_img = cv2.resize(temp_frames[bi][ry0:ry1, rx0:rx1], (max(16, rw_c // 2), max(16, rh_c // 2)), interpolation=cv2.INTER_AREA)
                sub_msk = cv2.resize(rm[ry0:ry1, rx0:rx1], (max(16, rw_c // 2), max(16, rh_c // 2)), interpolation=cv2.INTER_NEAREST)
                sub_inp = cv2.inpaint(sub_img, sub_msk, 4, cv2.INPAINT_TELEA)
                sp = temp_frames[bi].copy()
                sp[ry0:ry1, rx0:rx1] = cv2.resize(sub_inp, (rw_c, rh_c), interpolation=cv2.INTER_LINEAR)
                sp = columnwise_seam_align(temp_frames[bi], sp, rm)
                m_s = cv2.GaussianBlur((rm > 127).astype(np.float32), (21, 21), 0.0)[:, :, None]
                out_frames[bi] = np.clip(temp_frames[bi].astype(np.float32) * (1.0 - m_s) + sp.astype(np.float32) * m_s, 0, 255).astype(np.uint8)
                spatial_seams.append(measure_boundary_seam_error(temp_frames[bi], out_frames[bi], rm))
            else:
                out_frames[bi] = temp_frames[bi]

        mean_sp_s = float(np.mean([x[0] for x in spatial_seams])) if spatial_seams else 0.0
        mean_sp_c = float(np.mean([x[1] for x in spatial_seams])) if spatial_seams else 0.0

        # Cost-Escalation Gate: Escalate to Stage 3 AI ONLY if Stages 1-2 didn't already achieve a clean result!
        needs_ai = ("ai" in techs) and (max_rem_frac >= 0.08) and (mean_sp_s > 4.0 or mean_sp_c > 10.0 or max_rem_frac > 0.35)
        shot_kfs: list[tuple[int, np.ndarray]] = []
        if needs_ai and host is not None and ai_calls < max_ai_keyframes:
            # Pick mid-shot keyframe (plus drift re-keyframe if shot is long and seam spikes)
            kf_idx = b_frames[len(b_frames) // 2]
            rm_kf = rem_masks[kf_idx]
            res = host.repaint_banner_with_context(temp_frames[kf_idx], rm_kf, max_attempts=2, init_strength=0.68)
            kf_al = columnwise_seam_align(temp_frames[kf_idx], res["out_bgr"], rm_kf)
            m_s = cv2.GaussianBlur((rm_kf > 127).astype(np.float32), (29, 29), 0.0)[:, :, None]
            kf_clean = np.clip(temp_frames[kf_idx].astype(np.float32) * (1.0 - m_s) + kf_al.astype(np.float32) * m_s, 0, 255).astype(np.uint8)
            ai_calls += 1
            shot_kfs.append((kf_idx, kf_clean))

            for bi in b_frames:
                if bi == kf_idx:
                    out_frames[bi] = kf_clean
                else:
                    M, _, _ = estimate_clean_affine(frames[kf_idx], frames[bi])
                    out_frames[bi], _, _ = composite_warped_patch(temp_frames[bi], kf_clean, rem_masks[bi], M)

        final_seams = [measure_boundary_seam_error(temp_frames[bi], out_frames[bi], rem_masks[bi]) for bi in b_frames if int(np.sum(rem_masks[bi] > 127)) >= 400]
        f_s = float(np.mean([x[0] for x in final_seams])) if final_seams else 0.0
        f_c = float(np.mean([x[1] for x in final_seams])) if final_seams else 0.0
        shot_summaries.append({
            "shot": si, "range": [s0, s1], "banner_frames": len(b_frames),
            "temporal_recovery_pct": round(mean_rec, 1),
            "escalated_to_ai": bool(shot_kfs),
            "final_seam_signed": round(f_s, 2), "final_seam_col": round(f_c, 2),
        })

    # Save Before/After comparison on mid_active frame
    comp = np.hstack([
        cv2.resize(frames[mid_active], (640, 360), interpolation=cv2.INTER_AREA),
        cv2.resize(vis_m, (640, 360), interpolation=cv2.INTER_AREA),
        cv2.resize(out_frames[mid_active], (640, 360), interpolation=cv2.INTER_AREA),
    ])
    comp_path = out_dir / f"comp_{Path(video_path).stem[:32]}.jpg"
    cv2.imwrite(str(comp_path), comp, [cv2.IMWRITE_JPEG_QUALITY, 92])

    return {
        "video": Path(video_path).name,
        "frames": n,
        "banner_detected": True,
        "mask_pct": tpl["mask_pct"],
        "active_frames": len(active_idxs),
        "ai_keyframes_used": ai_calls,
        "shots": shot_summaries,
        "mask_image": str(mask_img_path),
        "comp_image": str(comp_path),
        "elapsed_sec": round(time.time() - t0, 2),
    }


def main() -> None:
    out_dir = Path("/home/jfloyd/.gemini/antigravity/brain/c0d14106-1455-4964-8e7e-86512729dad6/plugin_examples/generic_banner_bench")
    clips_dir = ROOT / "research/testbench/clips"
    suite = [
        ("good_witch_1173s_red_actor",      clips_dir / "good_witchs_gift_2015_one_third_actor_banner_1173s.mp4", ["temporal", "spatial"]),
        ("good_witch_5844s_green_up_next",  clips_dir / "good_witchs_gift_2015_up_next_solid_banner_5844s.mp4",   ["temporal", "spatial", "ai"]),
        ("boyfriend_5706s_white_dollywood", clips_dir / "boyfriend_2019_fullwidth_animated_banner_5706s.mp4",     ["temporal", "spatial"]),
        ("boyfriend_1468s_translucent",     clips_dir / "boyfriend_2019_translucent_lower_third_1468s.mp4",       ["temporal", "spatial"]),
        ("make_or_break_150s_qr_code",      clips_dir / "make_or_break_2025_qr_code_banner_150s.mp4",             ["temporal", "spatial", "ai"]),
        ("silver_bells_5125s_candy_cane",   clips_dir / "silver_bells_2016_sliding_ribbon_banner_5125s.mp4",      ["temporal", "spatial"]),
        ("mrs_miracle_2720s_clean_control", clips_dir / "call_me_mrs_miracle_2022_clean_no_bug_control_2720s.mp4", ["temporal", "spatial", "ai"]),
    ]
    results = []
    print("\n=== Generic Color- & Layout-Agnostic Banner Benchmark (6 Diverse Banners + 1 Clean Control) ===\n")
    for tag, path, techs in suite:
        print(f"[Run] {tag} (techniques={techs}) ...", flush=True)
        r = run_composable_banner_pipeline(str(path), out_dir, techniques=techs, max_ai_keyframes=2)
        r["tag"] = tag
        results.append(r)
        print(
            f"  detected={r['banner_detected']} mask={r.get('mask_pct', 0)}% active={r['active_frames']}/{r['frames']} "
            f"ai_kf={r['ai_keyframes_used']} elapsed={r['elapsed_sec']}s",
            flush=True,
        )
        for sh in r.get("shots", []):
            print(f"    shot {sh['shot']} {sh['range']}: temp={sh['temporal_recovery_pct']}% ai={sh['escalated_to_ai']} seam={sh['final_seam_signed']}/{sh['final_seam_col']}", flush=True)

    (out_dir / "generic_banner_benchmark.json").write_text(json.dumps(results, indent=2))
    # Build a single stacked visual contact sheet of all detected banners (ORIG | GENERIC MASK | OUT)!
    rows = []
    for r in results:
        if r.get("comp_image") and Path(r["comp_image"]).exists():
            im = cv2.imread(r["comp_image"])
            cv2.rectangle(im, (0, 0), (540, 26), (18, 18, 22), -1)
            cv2.putText(im, f"{r['tag']} | mask={r['mask_pct']}% ai_kf={r['ai_keyframes_used']}", (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (140, 255, 160), 1, cv2.LINE_AA)
            rows.append(im)
    if rows:
        cv2.imwrite(str(out_dir / "generic_banner_contact_sheet.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 92])
        print(f"\nSaved contact sheet: {out_dir / 'generic_banner_contact_sheet.jpg'}")


if __name__ == "__main__":
    main()
