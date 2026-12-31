#!/usr/bin/env python3
"""
Comprehensive BUG Removal Regression Suite (v2.0.0 vs v3.x).

Tests BOTH good (already-clean translucent/swapped) AND bad (opaque multi-color,
radial white glow, bottom-border overscan, broadcast TiVo, alternate promo) BUG
sources head-to-head on GPU VRAM, measuring:
  - GPU throughput (fps)
  - Sharpness retention (%)
  - Full-frame SSIM / PSNR
  - BUG-ROI residual edge energy (lower = cleaner BUG removal)
  - Non-BUG region bit-exactness (0.000 diff outside active BUG ROIs)
  - Side-by-side zoomed crops: ORIGINAL | v2.0.0 | v3.x | 6x DIFF
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path("/home/jfloyd/GitHub/VideoThing")
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "ai-workers"))

from vidclean_ai.diagnostics import prepare_bug_hints_for_video
from vidclean_ai.gpu_store import GpuVideoStore


CASES: list[dict[str, Any]] = [
    # --- TIER 1: Removable Corner BUGs (Good + Bad) ---
    {
        "id": "boyfriend_605s_opaque_glow",
        "tier": "T1_REMOVABLE",
        "kind": "BAD (Opaque multi-color + white glow + static wood)",
        "video": "/home/jfloyd/Desktop/A Boyfriend for Christmas [aired 2019-12-06].mp4",
        "sample_sec": 603.0,
        "duration_sec": 4.0,
        "crop": (1344, 880, 1920, 1080),
        "interlaced": True,
    },
    {
        "id": "ted_cooper_480s_dual_translucent",
        "tier": "T1_REMOVABLE",
        "kind": "GOOD (Translucent BR + opaque BL on clean progressive)",
        "video": "/home/jfloyd/Desktop/2010/Merry Christmas Ted Cooper 2025_vidclean.mp4",
        "sample_sec": 478.0,
        "duration_sec": 4.0,
        "crop_pair": [(90, 860, 560, 1055), (1500, 880, 1860, 1055)],
    },
    {
        "id": "ted_cooper_4752s_fake_overlay",
        "tier": "T1_REMOVABLE",
        "kind": "GOOD (Fake in-program BUG overlaid by real BUG)",
        "video": "/home/jfloyd/Desktop/2010/Merry Christmas Ted Cooper 2025_vidclean.mp4",
        "sample_sec": 4750.0,
        "duration_sec": 4.0,
        "crop": (1480, 870, 1880, 1060),
    },
    {
        "id": "keller_700s_swapped_promo",
        "tier": "T1_REMOVABLE",
        "kind": "GOOD (Swapped BL promo over bright bokeh + BR Hallmark)",
        "video": "/home/jfloyd/Desktop/2025/A Keller Christmas Vacation.mp4",
        "sample_sec": 698.0,
        "duration_sec": 4.0,
        "crop": (0, 860, 620, 1075),
    },
    {
        "id": "silver_bells_300s_tivo_broadcast",
        "tier": "T1_REMOVABLE",
        "kind": "BAD (TiVo broadcast dual-corner BUG)",
        "video": "/home/jfloyd/Desktop/Silver Bells [aired 2016-12-11] from Tivo.mp4",
        "sample_sec": 298.0,
        "duration_sec": 4.0,
        "crop": (1340, 860, 1860, 1075),
        "interlaced": True,
    },
    # --- TIER 2: Hard / Unsolved Overlays (Banners, Animated, 1/3-Screen, Hashtags) ---
    {
        "id": "boyfriend_2175s_opaque_promo",
        "tier": "T2_UNSOLVED_TRACKED",
        "kind": "UNSOLVED (Short-lived alternate opaque promo bumper)",
        "video": "/home/jfloyd/Desktop/A Boyfriend for Christmas [aired 2019-12-06].mp4",
        "sample_sec": 2173.0,
        "duration_sec": 4.0,
        "crop": (1344, 840, 1920, 1080),
        "interlaced": True,
    },
    {
        "id": "silver_bells_45s_top_hashtag_credit",
        "tier": "T2_UNSOLVED_TRACKED",
        "kind": "MIXED (Top-right hashtag + in-program cast credit)",
        "video": "/home/jfloyd/Desktop/Silver Bells [aired 2016-12-11] from Tivo.mp4",
        "sample_sec": 43.0,
        "duration_sec": 4.0,
        "crop": (0, 0, 1920, 1080),
    },
    {
        "id": "silver_bells_5125s_sliding_ribbon",
        "tier": "T2_UNSOLVED_TRACKED",
        "kind": "UNSOLVED (Sliding candy-cane ribbon lower-third banner)",
        "video": "/home/jfloyd/Desktop/Silver Bells [aired 2016-12-11] from Tivo.mp4",
        "sample_sec": 5123.5,
        "duration_sec": 4.0,
        "crop": (0, 760, 1920, 1080),
    },
    {
        "id": "boyfriend_5706s_fullwidth_animated",
        "tier": "T2_UNSOLVED_TRACKED",
        "kind": "UNSOLVED (Full-width animated promo banner + wreath)",
        "video": "/home/jfloyd/Desktop/A Boyfriend for Christmas [aired 2019-12-06].mp4",
        "sample_sec": 5704.0,
        "duration_sec": 4.0,
        "crop": (0, 820, 1920, 1080),
    },
    {
        "id": "boyfriend_1468s_translucent_banner",
        "tier": "T2_UNSOLVED_TRACKED",
        "kind": "UNSOLVED (Translucent lower-third promo + ornaments)",
        "video": "/home/jfloyd/Desktop/A Boyfriend for Christmas [aired 2019-12-06].mp4",
        "sample_sec": 1466.0,
        "duration_sec": 4.0,
        "crop": (0, 780, 1920, 1080),
    },
    {
        "id": "make_or_break_150s_qr_banner",
        "tier": "T2_UNSOLVED_TRACKED",
        "kind": "UNSOLVED (Opaque lower-third promo banner + QR code)",
        "video": "/home/jfloyd/Desktop/2025/A Make or Break Holiday.mp4",
        "sample_sec": 148.5,
        "duration_sec": 4.0,
        "crop": (0, 800, 1920, 1080),
    },
    {
        "id": "good_witch_1173s_one_third_actor",
        "tier": "T2_UNSOLVED_TRACKED",
        "kind": "UNSOLVED (1/3-screen animated banner + pop-up actor)",
        "video": "/home/jfloyd/Desktop/2010/The Good Witchs Gift [aired 2015-11-18].mp4",
        "sample_sec": 1171.5,
        "duration_sec": 4.0,
        "crop": (0, 700, 1920, 1080),
    },
    {
        "id": "good_witch_5844s_up_next_solid",
        "tier": "T2_UNSOLVED_TRACKED",
        "kind": "UNSOLVED (Full-width solid 'Up Next' banner + hashtag)",
        "video": "/home/jfloyd/Desktop/2010/The Good Witchs Gift [aired 2015-11-18].mp4",
        "sample_sec": 5842.0,
        "duration_sec": 4.0,
        "crop": (0, 800, 1920, 1080),
    },
    # --- TIER 3: Negative Control (Do-No-Harm Gate) ---
    {
        "id": "mrs_miracle_2720s_clean_control",
        "tier": "T3_NEGATIVE_CONTROL",
        "kind": "CONTROL (Clean scene, 0 BUGs — must stay 100% untouched)",
        "video": "/home/jfloyd/Desktop/2010/Call Me Mrs. Miracle [aired 2022-12-10].mp4",
        "sample_sec": 2718.0,
        "duration_sec": 4.0,
        "crop": (0, 720, 1920, 1080),
    },
]


def _grad_energy(bgr: np.ndarray) -> float:
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    return float(np.mean(np.sqrt(gx * gx + gy * gy)))


def _label(img: np.ndarray, text: str, color=(255, 255, 255)) -> np.ndarray:
    out = img.copy()
    cv2.rectangle(out, (0, 0), (min(out.shape[1], 480), 26), (18, 18, 22), -1)
    cv2.putText(out, text, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.54, color, 1, cv2.LINE_AA)
    return out


def _make_heatmap(orig: np.ndarray, proc: np.ndarray) -> np.ndarray:
    diff = np.abs(orig.astype(np.float32) - proc.astype(np.float32)).mean(axis=2)
    boosted = np.clip(diff * 6.0, 0, 255).astype(np.uint8)
    return cv2.applyColorMap(boosted, cv2.COLORMAP_INFERNO)


def _sharpness(bgr: np.ndarray) -> float:
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    lap = cv2.Laplacian(g, cv2.CV_32F, ksize=3)
    return float(np.var(lap))


def _ssim_gray(a_bgr: np.ndarray, b_bgr: np.ndarray) -> float:
    a = cv2.cvtColor(a_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    b = cv2.cvtColor(b_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    mu1 = cv2.GaussianBlur(a, (11, 11), 1.5)
    mu2 = cv2.GaussianBlur(b, (11, 11), 1.5)
    s1 = cv2.GaussianBlur(a * a, (11, 11), 1.5) - mu1 * mu1
    s2 = cv2.GaussianBlur(b * b, (11, 11), 1.5) - mu2 * mu2
    s12 = cv2.GaussianBlur(a * b, (11, 11), 1.5) - mu1 * mu2
    c1, c2 = 6.5025, 58.5225
    num = (2 * mu1 * mu2 + c1) * (2 * s12 + c2)
    den = (mu1 * mu1 + mu2 * mu2 + c1) * (s1 + s2 + c2)
    return float(np.mean(num / np.maximum(den, 1e-6)))


def run_one(store: GpuVideoStore, case: dict[str, Any], hints: list[dict[str, Any]], version: str) -> dict[str, Any]:
    chain: list[dict[str, Any]] = []
    # BUG removal operates best on progressive frames: prepend deinterlace@7.0.0 on interlaced broadcast sources!
    if case.get("interlaced"):
        chain.append({
            "id": "deinterlace",
            "version": "7.0.0",
            "params": {},
        })
    chain.append({
        "id": "bug_removal",
        "version": version,
        "params": {
            "strength": 1.0,
            "auto_discover": 0.0,
            "temporal_weight": 1.0,
            "deblend_detail": 1.0,
            "clone_stamp": 1.0,
            "self_check": 1.0,
            "bug_hints": hints,
        },
    })
    t0 = time.time()
    res = store.eval_chain_raw_vram(
        case["video"],
        start_sec=case["sample_sec"],
        duration_sec=case["duration_sec"],
        plugin_chain=chain,
        compute_gpu=0,
        max_stored_frames=240,
    )
    elapsed = time.time() - t0
    sid = int(res["raw_session_id"])
    n_frames = int(res.get("frames_stored") or res.get("frame_count") or 1)
    w = int(res.get("width") or 1920)
    h = int(res.get("height") or 1080)
    mid = max(0, min(n_frames - 1, n_frames // 2))
    try:
        orig_bgr = store.get_raw_eval_frame_bgr(sid, mid, False, w, h)
        proc_bgr = store.get_raw_eval_frame_bgr(sid, mid, True, w, h)
    finally:
        store.release_raw_eval_session(sid)

    if orig_bgr is None or proc_bgr is None:
        raise RuntimeError(f"Failed to read frame {mid} from raw eval session {sid}")

    # Measure non-BUG bit-exactness outside all hint boxes (+24px margin)
    outside_mask = np.ones((h, w), dtype=bool)
    for hnt in hints:
        x0 = max(0, int(hnt["x"]) - 24)
        y0 = max(0, int(hnt["y"]) - 24)
        x1 = min(w, int(hnt["x"]) + int(hnt["w"]) + 24)
        y1 = min(h, int(hnt["y"]) + int(hnt["h"]) + 24)
        outside_mask[y0:y1, x0:x1] = False
    outside_diff = np.abs(orig_bgr.astype(np.int16) - proc_bgr.astype(np.int16)).max(axis=2)
    outside_changed_px = int(np.sum(outside_diff[outside_mask] > 0))

    # Measure BUG-crop residual gradient energy
    if "crop" in case:
        x0, y0, x1, y1 = case["crop"]
        g_orig = _grad_energy(orig_bgr[y0:y1, x0:x1])
        g_proc = _grad_energy(proc_bgr[y0:y1, x0:x1])
    else:
        g_orig = float(np.mean([_grad_energy(orig_bgr[y0:y1, x0:x1]) for (x0, y0, x1, y1) in case["crop_pair"]]))
        g_proc = float(np.mean([_grad_energy(proc_bgr[y0:y1, x0:x1]) for (x0, y0, x1, y1) in case["crop_pair"]]))

    sh_orig = _sharpness(orig_bgr)
    sh_proc = _sharpness(proc_bgr)
    sharp_pct = 100.0 * sh_proc / max(1e-5, sh_orig)
    ssim_val = _ssim_gray(orig_bgr, proc_bgr)
    mse = float(np.mean((orig_bgr.astype(np.float32) - proc_bgr.astype(np.float32)) ** 2))
    psnr_db = 99.0 if mse < 1e-6 else float(10.0 * np.log10((255.0 * 255.0) / mse))

    fps = float(res.get("fps") or (n_frames / max(0.05, elapsed)))
    tel_list = res.get("plugin_telemetry") or res.get("telemetry") or [{}]
    tel = tel_list[0] if tel_list else {}
    return {
        "version": version,
        "elapsed_sec": round(elapsed, 2),
        "fps": round(fps, 1),
        "sharpness_pct": round(sharp_pct, 2),
        "ssim": round(ssim_val, 5),
        "psnr_db": round(psnr_db, 2),
        "bug_grad_orig": round(g_orig, 2),
        "bug_grad_proc": round(g_proc, 2),
        "bug_grad_drop_pct": round(100.0 * (g_orig - g_proc) / max(1e-5, g_orig), 1),
        "outside_changed_px": outside_changed_px,
        "notes": str(tel.get("notes") or ""),
        "orig_bgr": orig_bgr,
        "proc_bgr": proc_bgr,
    }


def main() -> None:
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/home/jfloyd/.gemini/antigravity/brain/c0d14106-1455-4964-8e7e-86512729dad6/plugin_examples/bug_regression")
    out_dir.mkdir(parents=True, exist_ok=True)
    v_new = sys.argv[2] if len(sys.argv) > 2 else "3.1.0"

    store = GpuVideoStore.instance()
    assert store.available, "GpuVideoStore not available!"

    hints_cache: dict[str, list[dict[str, Any]]] = {}
    summary: list[dict[str, Any]] = []

    print(f"\n=== BUG Removal Regression Suite: v2.0.0 vs v{v_new} ===\n")
    for case in CASES:
        vid = case["video"]
        if not os.path.exists(vid):
            print(f"[SKIP] missing {vid}")
            continue
        if vid not in hints_cache:
            print(f"[Hints] Preparing v12 hints for {Path(vid).name}...")
            hints_cache[vid] = prepare_bug_hints_for_video(vid)
        hints_v2 = list(hints_cache[vid])
        hints_vnew = list(hints_v2)

        # Run the GPU-VRAM Edge-Rail Banner Scanner on ALL cases (T1 corner-BUGs, T2 banners, T3 clean control)!
        # T1 corner-BUG scenes (e.g. keller_700s with Christmas tree & light above BUG) and T3 clean control
        # MUST return found=False (0 banner false positives); T2 banner clips attach their banner hint to v4.2+!
        info = store.ingest_file(vid)
        b_dir = out_dir / "banner_hints" / case["id"]
        b_start = max(0.0, float(case["sample_sec"]) - 5.0)
        b_res = store.scan_banner_hint_vram(int(info["handle"]), b_start, 16.0, str(b_dir), compute_gpu=0)
        if b_res.get("found") and b_res.get("hint"):
            if case.get("tier") in ("T1_REMOVABLE", "T3_NEGATIVE_CONTROL"):
                print(
                    f"  [REGRESSION FAIL! GPU BannerScan FALSE POSITIVE on {case['tier']}] "
                    f"mask={b_res.get('mask_pct')}% box=({b_res['hint']['x']},{b_res['hint']['y']},{b_res['hint']['w']}x{b_res['hint']['h']})"
                )
            hints_vnew.append(b_res["hint"])
            print(
                f"  [GPU BannerScan] DETECTED mask={b_res.get('mask_pct')}% "
                f"on={b_res.get('on_samples')} off={b_res.get('off_samples')} "
                f"in {b_res.get('elapsed_sec')}s -> box=({b_res['hint']['x']},{b_res['hint']['y']},{b_res['hint']['w']}x{b_res['hint']['h']})"
            )
        else:
            print(f"  [GPU BannerScan] none ({b_res.get('reason', 'clean')}) in {b_res.get('elapsed_sec', 0)}s")

        print(f"[Run] {case['id']} (v2:{len(hints_v2)} / v{v_new}:{len(hints_vnew)} hints) ...")
        r2 = run_one(store, case, hints_v2, "2.0.0")
        r3 = run_one(store, case, hints_vnew, v_new)

        # Save zoomed side-by-side composite
        if "crop" in case:
            x0, y0, x1, y1 = case["crop"]
            c_orig = _label(r2["orig_bgr"][y0:y1, x0:x1], f"ORIGINAL ({case['id']})")
            c_v2   = _label(r2["proc_bgr"][y0:y1, x0:x1], f"v2.0.0 (grad -{r2['bug_grad_drop_pct']}%, {r2['fps']}fps)")
            c_v3   = _label(r3["proc_bgr"][y0:y1, x0:x1], f"v{v_new} (grad -{r3['bug_grad_drop_pct']}%, {r3['fps']}fps)", (140, 255, 160))
            c_hm   = _label(_make_heatmap(r3["orig_bgr"][y0:y1, x0:x1], r3["proc_bgr"][y0:y1, x0:x1]), f"6x DIFF (v{v_new} vs ORIG)")
            comp = np.vstack([np.hstack([c_orig, c_v2]), np.hstack([c_v3, c_hm])])
        else:
            rows = []
            for idx_c, (x0, y0, x1, y1) in enumerate(case["crop_pair"]):
                c_orig = _label(r2["orig_bgr"][y0:y1, x0:x1], f"ORIG #{idx_c+1}")
                c_v2   = _label(r2["proc_bgr"][y0:y1, x0:x1], f"v2.0.0 #{idx_c+1}")
                c_v3   = _label(r3["proc_bgr"][y0:y1, x0:x1], f"v{v_new} #{idx_c+1}", (140, 255, 160))
                c_hm   = _label(_make_heatmap(r3["orig_bgr"][y0:y1, x0:x1], r3["proc_bgr"][y0:y1, x0:x1]), f"6x DIFF #{idx_c+1}")
                rows.append(np.hstack([c_orig, c_v2, c_v3, c_hm]))
            # Pad rows to same width
            max_w = max(r.shape[1] for r in rows)
            padded = [cv2.copyMakeBorder(r, 0, 0, 0, max_w - r.shape[1], cv2.BORDER_CONSTANT, value=(20, 20, 24)) for r in rows]
            comp = np.vstack(padded)

        img_path = out_dir / f"bug_reg_{case['id']}.jpg"
        cv2.imwrite(str(img_path), comp, [cv2.IMWRITE_JPEG_QUALITY, 95])

        rec = {
            "id": case["id"],
            "kind": case["kind"],
            "image": str(img_path),
            "v2": {k: v for k, v in r2.items() if k not in ("orig_bgr", "proc_bgr")},
            "v3": {k: v for k, v in r3.items() if k not in ("orig_bgr", "proc_bgr")},
        }
        summary.append(rec)
        print(
            f"  v2.0.0: fps={r2['fps']:5.1f} sharp={r2['sharpness_pct']:6.2f}% ssim={r2['ssim']:.5f} "
            f"bug_grad={r2['bug_grad_orig']:5.2f}->{r2['bug_grad_proc']:5.2f} (-{r2['bug_grad_drop_pct']:4.1f}%) "
            f"out_px={r2['outside_changed_px']} | {r2['notes']}"
        )
        print(
            f"  v{v_new}: fps={r3['fps']:5.1f} sharp={r3['sharpness_pct']:6.2f}% ssim={r3['ssim']:.5f} "
            f"bug_grad={r3['bug_grad_orig']:5.2f}->{r3['bug_grad_proc']:5.2f} (-{r3['bug_grad_drop_pct']:4.1f}%) "
            f"out_px={r3['outside_changed_px']} | {r3['notes']}"
        )

    (out_dir / "regression_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nSaved summary & crops to {out_dir}")


if __name__ == "__main__":
    main()
