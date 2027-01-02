"""
Logo templates, shared by the logo removal plugin and the commercial scan.

This learns what each corner graphic of a recording looks like; vidclean/logo_match.cuh matches the
templates frame by frame. Both users run the same two pieces and apply their own rules to the result.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .gpu_store import GpuVideoStore
from .template_store import (
    load_or_hydrate_stream_templates,
    make_stream_template_key,
    save_and_hydrate_stream_templates,
)

# Explicit version of the shared BUG detection library (kept in sync with vidclean/logo_match.cuh)
BUG_DETECT_LIB_VERSION = "1.2.0"


def prepare_bug_hints_for_video(
    video_path: str,
    bug_blueprint: dict[str, Any] | None = None,
    compute_gpu: int = 0,
    db: Any = None,
) -> list[dict[str, Any]]:
    """
    Build (and cache in SQLite `stream_templates` BLOBs + GPU VRAM + RAM memfd, ZERO `/tmp` disk I/O!)
    full-native-resolution pixel-exact stroke priors & signed-gradient templates purely from GPU VRAM.

    Approved BUGs from `bug_blueprint` act as hints (expanded slightly), AND all 4 perimeter
    corners are also checked so unhinted BUGs are caught automatically.
    """
    store = GpuVideoStore.instance()
    if not store.available:
        return []

    info = store.ingest_file(video_path)
    handle = int(info["handle"])
    size_bytes = int(info.get("size_bytes") or 0)

    # Pull approved hint boxes (if any) from bug_blueprint
    approved_boxes: list[tuple[int, int, int, int]] = []
    if isinstance(bug_blueprint, dict):
        for b in (bug_blueprint.get("bugs") or []):
            if str(b.get("review_status") or "pending") == "rejected":
                continue
            bb = b.get("bbox_px")
            if isinstance(bb, list) and len(bb) == 4:
                approved_boxes.append((int(bb[0]), int(bb[1]), int(bb[2]), int(bb[3])))

    stream_key = make_stream_template_key(
        video_path, size_bytes, approved_boxes=approved_boxes, lib_version=BUG_DETECT_LIB_VERSION
    )
    cached_hints = load_or_hydrate_stream_templates(
        stream_key,
        db=db,
        template_kind="corner_bug",
        detector_version=BUG_DETECT_LIB_VERSION,
        compute_gpu=compute_gpu,
    )
    if cached_hints:
        return cached_hints

    # Fast GPU CUDA Corner Template Learner (~1.5-3.0s on Tesla P40 vs 45-80s on CPU!)
    # Decodes native Y crops in a single NVDEC session, runs batched CUDA Sobel/Cosine/Median/Harmonic/Alpha,
    # populates VramBlobPool directly, and persists zlib-compressed BLOBs into SQLite `stream_templates`!
    try:
        gpu_res = store.learn_corner_templates_vram(
            handle,
            stream_key,
            approved_boxes=approved_boxes,
            compute_gpu=compute_gpu,
            num_samples=48,
        )
        if gpu_res.get("ok"):
            gpu_templates = gpu_res.get("templates") or []
            if not gpu_templates:
                return []
            raw_from_gpu: list[dict[str, Any]] = []
            for gt in gpu_templates:
                mb = store.vram_blob_read(str(gt.get("mask_vram_key") or ""), device_id=compute_gpu)
                gxb = store.vram_blob_read(str(gt.get("gx_vram_key") or ""), device_id=compute_gpu)
                gyb = store.vram_blob_read(str(gt.get("gy_vram_key") or ""), device_id=compute_gpu)
                sb = store.vram_blob_read(str(gt.get("s_vram_key") or ""), device_id=compute_gpu)
                cyb = store.vram_blob_read(str(gt.get("cy_vram_key") or ""), device_id=compute_gpu)
                if mb and gxb and gyb:
                    raw_from_gpu.append({
                        "x": int(gt["x"]),
                        "y": int(gt["y"]),
                        "w": int(gt["w"]),
                        "h": int(gt["h"]),
                        "alpha": float(gt.get("alpha", 0.65)),
                        "deblendable": int(gt.get("deblendable", 0)),
                        "lib_version": BUG_DETECT_LIB_VERSION,
                        "template_kind": "corner_bug",
                        "coverage_frac": float(gt.get("coverage_frac", 0.0)),
                        "mask_bytes": mb,
                        "gx_bytes": gxb,
                        "gy_bytes": gyb,
                        "s_bytes": sb,
                        "cy_bytes": cyb,
                    })
            if raw_from_gpu:
                return save_and_hydrate_stream_templates(
                    stream_key,
                    BUG_DETECT_LIB_VERSION,
                    raw_from_gpu,
                    db=db,
                    template_kind="corner_bug",
                    compute_gpu=compute_gpu,
                )
            return []
    except Exception:
        pass

    # Fallback CPU path (only if CUDA template learner is unavailable)
    syn = store.scan_syntax_from_vram(video_path)
    sinfo = syn.get("stream_info") or {}
    duration_sec = float(sinfo.get("duration_sec") or 0.0)
    src_w = int(sinfo.get("width") or 1920)
    src_h = int(sinfo.get("height") or 1080)
    if duration_sec < 2.0 or src_w < 64 or src_h < 64:
        return []

    # Sample 36 diverse native-resolution frames across the video using 4-way parallel NVDEC in VRAM
    from concurrent.futures import ThreadPoolExecutor

    margin = min(30.0, duration_sec * 0.04)
    sample_ts = [float(t) for t in np.linspace(margin, max(margin + 1.0, duration_sec - margin), 64)]

    def _grab_native(ts: float) -> np.ndarray | None:
        try:
            arr = store.extract_video_bgr24(
                handle, max(0.0, ts - 0.02), 0.12,
                target_fps=10.0, width=src_w, height=src_h, compute_gpu=compute_gpu,
            )
            if arr is not None and len(arr) > 0:
                fr = arr[0]
                if float(np.mean(fr)) >= 16.0:
                    return fr
        except Exception:
            pass
        return None

    frames: list[np.ndarray] = []
    with ThreadPoolExecutor(max_workers=4) as ex:
        for fr in ex.map(_grab_native, sample_ts):
            if fr is not None:
                frames.append(fr)

    if len(frames) < 8:
        return []

    # Candidate ROIs: approved hint boxes (padded) + 4 standard perimeter corners (deduplicated)
    cand_rois: list[tuple[int, int, int, int]] = []
    for bx, by, bw, bh in approved_boxes:
        x0 = max(0, bx - 24)
        y0 = max(0, by - 24)
        x1 = min(src_w, bx + bw + 24)
        y1 = min(src_h, by + bh + 24)
        if x1 - x0 >= 24 and y1 - y0 >= 16:
            cand_rois.append((x0, y0, x1 - x0, y1 - y0))

    cw = max(120, int(src_w * 0.30))
    ch = max(80, int(src_h * 0.24))
    corners = [
        (src_w - cw, src_h - ch, cw, ch),  # BR
        (0,          src_h - ch, cw, ch),  # BL
        (0,          0,          cw, ch),  # TL
        (src_w - cw, 0,          cw, ch),  # TR
    ]
    for cx, cy, crw, crh in corners:
        # Check if already mostly covered by an approved hint box
        covered = False
        for ax, ay, aw, ah in cand_rois:
            ox0, oy0 = max(cx, ax), max(cy, ay)
            ox1, oy1 = min(cx + crw, ax + aw), min(cy + crh, ay + ah)
            if ox1 > ox0 and oy1 > oy0 and (ox1 - ox0) * (oy1 - oy0) > (aw * ah) // 2:
                covered = True
                break
        if not covered:
            cand_rois.append((cx, cy, crw, crh))

    raw_templates: list[dict[str, Any]] = []
    n_fr = len(frames)

    for idx_r, (rx, ry, rw, rh) in enumerate(cand_rois):
        gx_stack: list[np.ndarray] = []
        gy_stack: list[np.ndarray] = []
        mag_stack: list[np.ndarray] = []
        grays: list[np.ndarray] = []

        for fr in frames:
            roi_g = cv2.cvtColor(fr[ry : ry + rh, rx : rx + rw], cv2.COLOR_BGR2GRAY).astype(np.float32)
            grays.append(roi_g)
            gx = cv2.Sobel(roi_g, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(roi_g, cv2.CV_32F, 0, 1, ksize=3)
            gx_stack.append(gx)
            gy_stack.append(gy)
            mag_stack.append(np.sqrt(gx * gx + gy * gy))

        gx_arr = np.stack(gx_stack, axis=0)   # (N, rh, rw)
        gy_arr = np.stack(gy_stack, axis=0)   # (N, rh, rw)
        mag_arr = np.stack(mag_stack, axis=0) # (N, rh, rw)

        # Iterative cosine-cluster peeling (up to 3 distinct overlays per corner!):
        # Clusters remaining frames by pairwise Sobel-gradient cosine similarity (sim >= 0.45)
        # across the full corner ROI so overlapping swapped promos (e.g. "Countdown to Christmas"
        # vs "4 Days Until When Calls the Heart") NEVER contaminate or swallow each other!
        rem_indices = list(range(n_fr))
        for pass_k in range(5):
            if len(rem_indices) < 3 or len(raw_templates) >= 10:
                break
            g_vecs = []
            for fi in rem_indices:
                gx_s = gx_arr[fi][::2, ::2].ravel()
                gy_s = gy_arr[fi][::2, ::2].ravel()
                v = np.concatenate([gx_s, gy_s])
                nrm = float(np.linalg.norm(v)) + 1e-6
                g_vecs.append(v / nrm)
            G = np.stack(g_vecs, axis=0)  # (M, D)
            sim = G @ G.T  # (M, M)
            np.fill_diagonal(sim, 0.0)
            best_cluster: list[int] = []
            # Pass 0 finds the dominant corner BUG; subsequent passes (pass_k >= 1) use a lower
            # full-corner cosine threshold (0.24) so swapped secondary BUGs (e.g. "Countdown to
            # Christmas" or "Great American Family") are reliably separated even over busy scenes!
            sim_thr = 0.42 if pass_k == 0 else 0.24
            for ci in range(len(rem_indices)):
                nbrs = [ci] + [cj for cj in range(len(rem_indices)) if sim[ci, cj] >= sim_thr]
                if len(nbrs) > len(best_cluster):
                    best_cluster = nbrs
            if len(best_cluster) < (4 if pass_k == 0 else 3):
                break
            work_indices = [rem_indices[ci] for ci in best_cluster]
            work_set = set(work_indices)

            sub_gx_a = gx_arr[work_indices]
            sub_gy_a = gy_arr[work_indices]
            sub_mag_a = mag_arr[work_indices]

            mgx = np.median(sub_gx_a, axis=0).astype(np.float32)
            mgy = np.median(sub_gy_a, axis=0).astype(np.float32)
            mmag = np.median(sub_mag_a, axis=0).astype(np.float32)
            smag = np.sqrt(mgx * mgx + mgy * mgy)
            cons = smag / (mmag + 6.0)
            persist = smag * cons

            dot_all = sub_gx_a * mgx[None, :, :] + sub_gy_a * mgy[None, :, :]
            agree_frac = np.mean(dot_all > (smag[None, :, :] * 5.0), axis=0)

            min_persist = 14.0 if pass_k == 0 else 13.0
            min_cons = 0.44 if pass_k == 0 else 0.42
            min_agree = 0.55 if pass_k == 0 else 0.50
            edge_bin = ((persist >= min_persist) & (cons >= min_cons) & (agree_frac >= min_agree)).astype(np.uint8)
            if ry == 0:
                edge_bin[:10, :] = 0
            if ry + rh >= src_h:
                edge_bin[-10:, :] = 0
            if rx == 0:
                edge_bin[:, :10] = 0
            if rx + rw >= src_w:
                edge_bin[:, -10:] = 0

            if int(edge_bin.sum()) < 60:
                # Dud/noisy cluster: remove its frames and keep searching remaining frames for swapped BUGs!
                rem_indices = [fi for fi in rem_indices if fi not in work_set]
                continue

            stroke = cv2.morphologyEx(edge_bin, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
            stroke = cv2.dilate(stroke, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)), iterations=1)
            # Temporarily close bottom border during hole-fill so bottom-touching solid graphics
            # (e.g. red stocking / gift boxes) still have their solid interiors detected as enclosed holes!
            stroke_for_holes = stroke.copy()
            if ry + rh >= src_h:
                stroke_for_holes[-11:, :] = np.maximum(stroke_for_holes[-11:, :], stroke_for_holes[-12:-11, :])
            inv = (stroke_for_holes == 0).astype(np.uint8)
            nh, h_lbls, h_stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
            # Identify largest background component so we never fill the open surround
            bg_lbl = max(range(1, nh), key=lambda k: int(h_stats[k, cv2.CC_STAT_AREA])) if nh > 1 else -1
            for hl in range(1, nh):
                if hl == bg_lbl:
                    continue
                hx = int(h_stats[hl, cv2.CC_STAT_LEFT])
                hy = int(h_stats[hl, cv2.CC_STAT_TOP])
                hw = int(h_stats[hl, cv2.CC_STAT_WIDTH])
                hh = int(h_stats[hl, cv2.CC_STAT_HEIGHT])
                h_area = int(h_stats[hl, cv2.CC_STAT_AREA])
                touches_outer = (hx <= 0 or hy <= 0 or (hx + hw) >= rw)
                if h_area < 140 or (not touches_outer and h_area < 4500):
                    stroke[h_lbls == hl] = 1
            n_lbl, lbls, stats, _ = cv2.connectedComponentsWithStats(stroke, connectivity=8)
            clean_mask = np.zeros_like(stroke)
            for l in range(1, n_lbl):
                if stats[l, cv2.CC_STAT_AREA] >= 55:
                    clean_mask[lbls == l] = 255
            # Prevent morphological dilation from bleeding back into VBI / letterbox border rows
            if ry + rh >= src_h:
                clean_mask[-8:, :] = 0
            if ry == 0:
                clean_mask[:8, :] = 0

            ys, xs = np.where(clean_mask > 0)
            if len(xs) < 120 or (pass_k > 0 and len(xs) > int(0.45 * rw * rh)):
                rem_indices = [fi for fi in rem_indices if fi not in work_set]
                continue

            tx0 = max(0, int(xs.min()) - 12)
            ty0 = max(0, int(ys.min()) - 12)
            tx1 = min(rw, int(xs.max()) + 13)
            ty1 = min(rh, int(ys.max()) + 13)
            tw, th = tx1 - tx0, ty1 - ty0

            sub_mask = np.ascontiguousarray(clean_mask[ty0:ty1, tx0:tx1], dtype=np.uint8)
            sub_gx = np.ascontiguousarray(mgx[ty0:ty1, tx0:tx1], dtype=np.float32)
            sub_gy = np.ascontiguousarray(mgy[ty0:ty1, tx0:tx1], dtype=np.float32)

            # Remove ONLY this cluster's frames (and frames matching this exact template at corr >= 0.48)
            # so overlapping secondary promos stay in `off_frames_k` for the next pass!
            m_bool = sub_mask > 32
            ref_sq = float(np.sum((sub_gx[m_bool] ** 2) + (sub_gy[m_bool] ** 2))) + 1e-5
            on_frames_k: list[int] = []
            off_frames_k: list[int] = []
            for fi in rem_indices:
                if fi in work_set:
                    on_frames_k.append(fi)
                    continue
                fgx = gx_arr[fi, ty0:ty1, tx0:tx1][m_bool]
                fgy = gy_arr[fi, ty0:ty1, tx0:tx1][m_bool]
                dot_f = float(np.sum(fgx * sub_gx[m_bool] + fgy * sub_gy[m_bool]))
                cur_sq = float(np.sum(fgx * fgx + fgy * fgy)) + 1e-5
                corr_f = dot_f / float(np.sqrt(cur_sq * ref_sq))
                if corr_f >= 0.48:
                    on_frames_k.append(fi)
                else:
                    off_frames_k.append(fi)

            if len(on_frames_k) < (5 if pass_k == 0 else 2):
                break

            # Fit exact per-pixel ON-frame linear alpha transmission s_y(x,y) = 1 - alpha(x,y)
            # and additive luma term C_y(x,y) = alpha*L_y using Telea clean-surround anchors!
            i_list, b_list = [], []
            for fi in on_frames_k:
                sg = grays[fi][ty0:ty1, tx0:tx1]
                b_hat = cv2.inpaint(np.clip(sg, 0, 255).astype(np.uint8), sub_mask, 3, cv2.INPAINT_TELEA).astype(np.float32)
                i_list.append(sg)
                b_list.append(b_hat)
            I_st = np.stack(i_list, axis=0)
            B_st = np.stack(b_list, axis=0)
            Ic = I_st - I_st.mean(axis=0, keepdims=True)
            Bc = B_st - B_st.mean(axis=0, keepdims=True)
            s_map = np.clip(np.sum(Ic * Bc, axis=0) / (np.sum(Bc * Bc, axis=0) + 1.0), 0.12, 1.0).astype(np.float32)
            s_map = np.where(sub_mask > 0, s_map, 1.0).astype(np.float32)
            cy_map = np.where(sub_mask > 0, I_st.mean(axis=0) - s_map * B_st.mean(axis=0), 0.0).astype(np.float32)

            alpha_vals = (1.0 - s_map)[sub_mask > 0]
            est_alpha = float(np.clip(np.percentile(alpha_vals, 85), 0.20, 0.98))
            p95_alpha = float(np.percentile(alpha_vals, 95))
            # Reject sparse disconnected noise dots (low fill ratio + minimal alpha + tiny frame count)
            fill_ratio = float(np.mean(sub_mask > 0))
            if (fill_ratio < 0.08 and len(on_frames_k) < 8) or (est_alpha <= 0.22 and len(on_frames_k) < 8):
                rem_indices = off_frames_k
                continue
            # Semi-transparent BUGs (like Hallmark, p95_alpha ~ 0.51) use exact inverse-alpha de-blending!
            deblendable = 1 if (p95_alpha <= 0.68 and est_alpha >= 0.22) else 0

            # v12: For opaque BUGs (deblendable == 0), detect any persistent translucent radial white/dark
            # glow halo around the hard strokes (e.g., Hallmark drop-shadow glow on Boyfriend for Christmas).
            # Encode halo pixels as sub_mask == 96 (hard opaque strokes stay 255) and fit (s_map, cy_map)
            # against outer clean anchors so bug_removal@3.1+ can inverse-alpha de-glow while keeping real texture!
            if deblendable == 0 and len(on_frames_k) >= 4:
                ex0 = max(0, tx0 - 36)
                ey0 = max(0, ty0 - 36)
                ex1 = min(rw, tx1 + 36)
                ey1 = min(rh, ty1 + 36)
                exp_mask = np.ascontiguousarray(clean_mask[ey0:ey1, ex0:ex1], dtype=np.uint8)
                full_dil = cv2.dilate(exp_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (65, 65)), iterations=1)
                halo_cand = (full_dil > 0) & (exp_mask == 0)
                if int(halo_cand.sum()) >= 200:
                    ie_list, be_list = [], []
                    for fi in on_frames_k:
                        sge = grays[fi][ey0:ey1, ex0:ex1]
                        b_out = cv2.inpaint(np.clip(sge, 0, 255).astype(np.uint8), full_dil, 5, cv2.INPAINT_TELEA).astype(np.float32)
                        ie_list.append(sge)
                        be_list.append(b_out)
                    Ie = np.stack(ie_list, axis=0)
                    Be = np.stack(be_list, axis=0)
                    diff_e = Ie - Be
                    med_lift = np.median(diff_e, axis=0)
                    p25_lift = np.percentile(diff_e, 25, axis=0)
                    p75_lift = np.percentile(diff_e, 75, axis=0)
                    # Detect either consistent bright radial glow (white) OR consistent dark drop-shadow
                    glow_bin = (halo_cand & (((med_lift > 9.0) & (p25_lift > 3.5)) | ((med_lift < -9.0) & (p75_lift < -3.5)))).astype(np.uint8)
                    glow_bin = cv2.morphologyEx(glow_bin, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
                    glow_bin = cv2.morphologyEx(glow_bin, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
                    glow_bin = cv2.dilate(glow_bin, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)), iterations=1)
                    glow_bin = (glow_bin > 0) & (exp_mask == 0)
                    if ry + ey1 >= src_h:
                        glow_bin[-8:, :] = False
                    if int(glow_bin.sum()) >= 300:
                        Iec = Ie - Ie.mean(axis=0, keepdims=True)
                        Bec = Be - Be.mean(axis=0, keepdims=True)
                        s_exp = np.clip(np.sum(Iec * Bec, axis=0) / (np.sum(Bec * Bec, axis=0) + 1.0), 0.25, 1.0).astype(np.float32)
                        cy_exp = (Ie.mean(axis=0) - s_exp * Be.mean(axis=0)).astype(np.float32)
                        active_exp = (exp_mask > 0) | glow_bin
                        s_map = np.where(active_exp, s_exp, 1.0).astype(np.float32)
                        cy_map = np.where(active_exp, cy_exp, 0.0).astype(np.float32)
                        sub_mask = np.where(exp_mask > 0, 255, np.where(glow_bin, 96, 0)).astype(np.uint8)
                        sub_gx = np.ascontiguousarray(mgx[ey0:ey1, ex0:ex1], dtype=np.float32)
                        sub_gy = np.ascontiguousarray(mgy[ey0:ey1, ex0:ex1], dtype=np.float32)
                        tx0, ty0, tx1, ty1 = ex0, ey0, ex1, ey1
                        tw, th = tx1 - tx0, ty1 - ty0

            raw_templates.append({
                "x": int(rx + tx0),
                "y": int(ry + ty0),
                "w": int(tw),
                "h": int(th),
                "alpha": round(est_alpha, 3),
                "deblendable": deblendable,
                "lib_version": BUG_DETECT_LIB_VERSION,
                "template_kind": "corner_bug",
                "coverage_frac": round(len(on_frames_k) / float(max(1, n_fr)), 3),
                "mask_bytes": sub_mask.tobytes(),
                "gx_bytes": sub_gx.tobytes(),
                "gy_bytes": sub_gy.tobytes(),
                "s_bytes": np.ascontiguousarray(s_map, dtype=np.float32).tobytes(),
                "cy_bytes": np.ascontiguousarray(cy_map, dtype=np.float32).tobytes(),
            })
            rem_indices = off_frames_k

    if not raw_templates:
        return []
    return save_and_hydrate_stream_templates(
        stream_key,
        BUG_DETECT_LIB_VERSION,
        raw_templates,
        db=db,
        template_kind="corner_bug",
        compute_gpu=compute_gpu,
    )


def prepare_full_movie_bug_and_banner_hints(
    video_path: str,
    *,
    keep_segments: list[tuple[float, float]] | list[list[float]] | None = None,
    bug_blueprint: dict[str, Any] | None = None,
    detect_banners: bool = False,
    compute_gpu: int = 0,
    max_banner_candidates: int = 12,
    db: Any = None,
) -> list[dict[str, Any]]:
    """
    Build (and cache in SQLite `stream_templates` + GPU VRAM, ZERO `/tmp` disk I/O for corner BUGs)
    the per-stream Known-BUG Table.
      - Corner BUGs (`bug_removal@5.0.0`): always learned via fast GPU CUDA learner (~1.5-3s).
      - Experimental wide banners (`banner_removal@0.1.0`): decoupled & OFF by default (`detect_banners=False`)
        so banner scans NEVER slow down or corrupt corner BUG removal.
    """
    hints = list(prepare_bug_hints_for_video(video_path, bug_blueprint=bug_blueprint, compute_gpu=compute_gpu, db=db))
    if not detect_banners:
        return hints

    store = GpuVideoStore.instance()
    if not store.available:
        return hints

    info = store.ingest_file(video_path)
    handle = int(info["handle"])
    size_bytes = int(info.get("size_bytes") or 0)
    stream_key = make_stream_template_key(video_path, size_bytes, lib_version=BUG_DETECT_LIB_VERSION)

    banner_hints = load_or_hydrate_stream_templates(
        stream_key,
        db=db,
        template_kind="banner_experimental",
        detector_version=BUG_DETECT_LIB_VERSION,
        compute_gpu=compute_gpu,
    )

    if not banner_hints:
        import tempfile
        with tempfile.TemporaryDirectory(prefix="vc_ban_stage_") as tmp_dir:
            b_res = store.scan_movie_banners_vram(
                handle, keep_segments, tmp_dir, compute_gpu=compute_gpu, max_candidates=max_banner_candidates
            )
            raw_banners: list[dict[str, Any]] = []
            for item in (b_res.get("banners") or []):
                h = item.get("hint")
                if not isinstance(h, dict) or not h.get("mask_path"):
                    continue
                mp, gxp, gyp = Path(h["mask_path"]), Path(h.get("gx_path") or ""), Path(h.get("gy_path") or "")
                if mp.exists() and gxp.exists() and gyp.exists():
                    raw_banners.append({
                        "x": int(h["x"]),
                        "y": int(h["y"]),
                        "w": int(h["w"]),
                        "h": int(h["h"]),
                        "alpha": float(h.get("alpha", 0.85)),
                        "deblendable": 0,
                        "lib_version": BUG_DETECT_LIB_VERSION,
                        "template_kind": "banner_experimental",
                        "role": "banner",
                        "peak_sec": item.get("peak_sec"),
                        "start_sec": item.get("start_sec"),
                        "end_sec": item.get("end_sec"),
                        "coverage_frac": float(h.get("coverage_frac", 0.0)),
                        "mask_bytes": mp.read_bytes(),
                        "gx_bytes": gxp.read_bytes(),
                        "gy_bytes": gyp.read_bytes(),
                    })
            if raw_banners:
                banner_hints = save_and_hydrate_stream_templates(
                    stream_key,
                    BUG_DETECT_LIB_VERSION,
                    raw_banners,
                    db=db,
                    template_kind="banner_experimental",
                    compute_gpu=compute_gpu,
                )

    for bh in banner_hints:
        if len(hints) >= 16:
            break
        bh_copy = dict(bh)
        bh_copy["role"] = "banner"
        hints.append(bh_copy)
    return hints
