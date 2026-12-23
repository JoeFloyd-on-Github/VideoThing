"""
Plain-English Source Diagnostics & Exact Same-Frame Processing Comparison Lab (M2).

Tests appropriate GPU processing methods on a short (~4s) representative section of the
source video (staying in GPU VRAM via GpuVideoStore whenever available) and extracts the
EXACT SAME FRAME index for Original vs. Processed A/B slider comparison + metrics.
"""

from __future__ import annotations

import base64
import subprocess
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .gpu_store import GpuVideoStore


def explain_source_material(analysis: dict[str, Any]) -> dict[str, Any]:
    """Produce a clear, plain-English diagnosis of the source video's scan/cadence/artifacts."""
    stream = analysis.get("stream") or {}
    deint = analysis.get("deinterlace") or {}
    qual = analysis.get("quality") or {}

    fps = float(stream.get("fps") or 30.0)
    w = int(stream.get("width") or 1920)
    h = int(stream.get("height") or 1080)
    cls = str(deint.get("classification") or "clean_progressive")
    comb = float(deint.get("mean_comb_score") or 0.0)
    block = float(deint.get("mean_block_score") or 0.0)
    bitrate_mbps = round(float(stream.get("bit_rate") or 0) / 1e6, 2) if stream.get("bit_rate") else None

    if cls == "still_interlaced_combed" or comb >= 0.015:
        if fps >= 50.0:
            headline = f"{w}×{h} @ {fps:.2f} fps progressive container with baked interlacing/combing artifacts"
            detail = (
                "This broadcast was previously converted from interlaced video into a 60p progressive container, "
                "leaving residual horizontal comb teeth on motion edges. Motion-Adaptive GPU ELA Decombing + "
                "8×8 Deblocking cleans comb artifacts while preserving natural cadence and sharp static detail."
            )
            recommended = "cuda_ela_decomb_deblock"
        else:
            headline = f"{w}×{h} @ {fps:.2f} fps interlaced / combed source"
            detail = (
                "Strong interlacing comb artifacts were measured on moving edges. GPU Motion-Adaptive ELA Decombing "
                "or GPU bwdif_cuda deinterlacing is recommended to remove tearing without introducing soap-opera motion."
            )
            recommended = "cuda_ela_decomb_deblock"
    elif cls == "telecine_cadence_3_2":
        headline = f"{w}×{h} @ {fps:.2f} fps 3:2 telecine film source"
        detail = (
            "This source carries 23.976p film inside a 29.97/59.94 broadcast stream using 3:2 pulldown. "
            "Decombing removes pulldown tearing while preserving the authentic 24p cinematic film look."
        )
        recommended = "cuda_ela_decomb_deblock"
    elif block >= 0.12:
        headline = f"{w}×{h} @ {fps:.2f} fps progressive source with broadcast compression blocking"
        detail = (
            "The progressive frames are free of interlacing, but broadcast re-encoding introduced visible 8×8 macroblock "
            "edges. GPU Adaptive 8×8 Deblocking smooths block seams while keeping fine film grain intact."
        )
        recommended = "cuda_deblock_only"
    else:
        headline = f"{w}×{h} @ {fps:.2f} fps clean progressive source"
        detail = (
            "No significant interlacing or heavy compression blocking was detected. Pass-Through (Original) or light "
            "GPU 8×8 Deblocking will preserve maximum fidelity."
        )
        recommended = "passthrough"

    return {
        "headline": headline,
        "detail": detail,
        "recommended_method": recommended,
        "metrics": {
            "resolution": f"{w}×{h}",
            "fps": round(fps, 2),
            "bitrate_mbps": bitrate_mbps,
            "classification": cls,
            "comb_score": round(comb, 4),
            "block_score": round(block, 4),
            "overall_score": round(float(qual.get("overall_score") or 85.0), 1),
        },
    }


def _measure_frame_artifacts(bgr: np.ndarray) -> tuple[float, float]:
    """Compute local vertical comb energy and 8x8 block seam ratio on a single BGR frame."""
    y = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    # Vertical comb energy: |y[r] - 0.5*(y[r-1]+y[r+1])| - 0.5*|y[r-1]-y[r+1]|
    v_avg = 0.5 * (y[:-2, :] + y[2:, :])
    v_diff = np.abs(y[:-2, :] - y[2:, :])
    comb = np.maximum(0.0, np.abs(y[1:-1, :] - v_avg) - 0.5 * v_diff)
    comb_score = float(np.mean(comb > 8.0))

    # 8x8 block boundary discontinuity vs interior gradient
    gx = np.abs(y[:, 1:] - y[:, :-1])
    b_cols = gx[:, 7::8]
    i_cols = gx[:, 3::8]
    block_score = float(max(0.0, np.mean(b_cols) - np.mean(i_cols)) / 25.0)
    return round(comb_score, 5), round(block_score, 5)


def _encode_jpg_b64(bgr: np.ndarray, quality: int = 88) -> str:
    ok, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        return ""
    return "data:image/jpeg;base64," + base64.b64encode(bytes(enc)).decode("ascii")


def run_same_frame_processing_lab(
    video_path: str,
    analysis: dict[str, Any],
    sample_sec: float | None = None,
) -> dict[str, Any]:
    """
    Test appropriate GPU processing methods on a short (3.5s) representative section of `video_path`
    (decoded directly from GPU VRAM!) and return EXACT SAME-FRAME Original vs. Processed A/B images
    plus comb/block reduction metrics for every candidate method.
    """
    diag = explain_source_material(analysis)
    dur = float((analysis.get("stream") or {}).get("duration_sec") or 0.0)
    if dur <= 1.0:
        try:
            pr = subprocess.check_output(
                ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", video_path],
                text=True, timeout=10,
            ).strip()
            dur = float(pr) if pr else 3600.0
        except Exception:
            dur = 3600.0
    # Pick a representative mid-show timestamp (or user-specified sample_sec)
    if sample_sec is None or sample_sec <= 1.0 or sample_sec >= dur - 5.0:
        # Prefer a point inside show content (~12% into the video, away from opening logos)
        sample_sec = round(max(10.0, min(dur - 8.0, dur * 0.12)), 2)

    clip_s = max(0.0, float(sample_sec))
    clip_e = min(dur - 0.2, clip_s + 3.5)
    mid_offset = 1.5  # exact same relative offset inside the 3.5s clip!

    store = GpuVideoStore.instance()
    if not store.available:
        raise RuntimeError("GPU Video Store (libvidclean_core.so) is required for the Processing Lab")

    info = store.ingest_file(video_path)
    src_h = int(info["handle"])

    # 1. Extract the EXACT original reference frame at `clip_s + mid_offset` from GPU VRAM
    orig_frames = store.extract_video_bgr24(
        src_h, clip_s + mid_offset, duration_sec=0.25, target_fps=10.0, width=960, height=540, compute_gpu=0
    )
    if orig_frames is None or len(orig_frames) == 0:
        raise RuntimeError(f"Could not decode reference frame at {clip_s + mid_offset:.2f}s")
    orig_bgr = orig_frames[0]
    orig_comb, orig_block = _measure_frame_artifacts(orig_bgr)
    orig_b64 = _encode_jpg_b64(orig_bgr)

    candidates = [
        {
            "id": "passthrough",
            "name": "Original (Pass-Through)",
            "description": "No spatial/temporal filtering — preserves every original pixel untouched (cuts commercials only).",
            "enable_decomb": False,
            "enable_deblock": False,
        },
        {
            "id": "cuda_deblock_only",
            "name": "GPU Adaptive 8×8 Deblock",
            "description": "Removes broadcast MPEG/H.264 macroblock seams in GPU VRAM while leaving progressive detail sharp.",
            "enable_decomb": False,
            "enable_deblock": True,
        },
        {
            "id": "cuda_ela_decomb_deblock",
            "name": "GPU Motion-Adaptive ELA Decomb + 8×8 Deblock",
            "description": "Custom Pascal CUDA kernel: cleans baked/live interlacing comb teeth on motion edges, stabilizes static areas, and smooths 8×8 blocking while preserving natural cadence.",
            "enable_decomb": True,
            "enable_deblock": True,
        },
    ]

    results: list[dict[str, Any]] = []
    for cand in candidates:
        if cand["id"] == "passthrough":
            results.append({
                "id": cand["id"],
                "name": cand["name"],
                "description": cand["description"],
                "recommended": cand["id"] == diag["recommended_method"],
                "before_b64": orig_b64,
                "after_b64": orig_b64,
                "comb_before": orig_comb,
                "comb_after": orig_comb,
                "comb_reduction_pct": 0.0,
                "block_before": orig_block,
                "block_after": orig_block,
                "block_reduction_pct": 0.0,
                "test_fps": 0.0,
            })
            continue

        rem = store.remaster_in_vram(
            video_path,
            [(clip_s, clip_e)],
            enable_decomb=cand["enable_decomb"],
            enable_deblock=cand["enable_deblock"],
            compute_gpu=0,
            prefer_storage_gpu=-1,
        )
        out_h = int(rem["output_handle"])
        try:
            proc_frames = store.extract_video_bgr24(
                out_h, mid_offset, duration_sec=0.25, target_fps=10.0, width=960, height=540, compute_gpu=0
            )
            proc_bgr = proc_frames[0] if (proc_frames is not None and len(proc_frames) > 0) else orig_bgr
        finally:
            store.release_handle(out_h)

        p_comb, p_block = _measure_frame_artifacts(proc_bgr)
        comb_red = round(100.0 * (orig_comb - p_comb) / max(orig_comb, 1e-6), 1) if orig_comb > 0.0005 else 0.0
        block_red = round(100.0 * (orig_block - p_block) / max(orig_block, 1e-6), 1) if orig_block > 0.0005 else 0.0

        results.append({
            "id": cand["id"],
            "name": cand["name"],
            "description": cand["description"],
            "recommended": cand["id"] == diag["recommended_method"],
            "before_b64": orig_b64,
            "after_b64": _encode_jpg_b64(proc_bgr),
            "comb_before": orig_comb,
            "comb_after": p_comb,
            "comb_reduction_pct": comb_red,
            "block_before": orig_block,
            "block_after": p_block,
            "block_reduction_pct": block_red,
            "test_fps": round(float(rem.get("fps") or 0.0), 1),
        })

    return {
        "sample_sec": round(clip_s + mid_offset, 2),
        "diagnosis": diag,
        "methods": results,
    }
