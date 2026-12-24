"""
VidClean Challenge-Clip Miner & Perceptual CUDA Evaluation Harness.

Automatically scans 1+ broadcast video files to extract difficult-to-process
Challenge Clips into `research/testbench/clips/` and evaluates candidate CUDA
processing parameters with full perceptual + artifact metrics:
  - Combing energy (interlacing / tearing)
  - 8x8 blockiness ratio (compression artifacts)
  - Laplacian high-frequency sharpness retention (anti-softening gate >= 94%)
  - SSIM & PSNR
  - 6x amplified pixel-difference heatmap (|Processed - Original| * 6)
"""

from __future__ import annotations

import base64
import json
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def _repo_root() -> Path:
    return Path(os.environ.get("VIDCLEAN_ROOT", Path(__file__).resolve().parents[2]))


def testbench_dir() -> Path:
    d = _repo_root() / "research" / "testbench"
    (d / "clips").mkdir(parents=True, exist_ok=True)
    return d


def manifest_path() -> Path:
    return testbench_dir() / "manifest.json"


def baselines_path() -> Path:
    return testbench_dir() / "restoration_baselines.json"


def load_baselines() -> list[dict[str, Any]]:
    bp = baselines_path()
    if bp.exists():
        try:
            data = json.loads(bp.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return list(data.get("baselines") or [])
        except Exception:
            pass
    return []


def save_baselines(items: list[dict[str, Any]]) -> None:
    payload = {"schema_version": 1, "updated_at": int(time.time()), "baselines": items}
    baselines_path().write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _baseline_key(video_path: str, sample_sec: float) -> str:
    return f"{_slugify(Path(video_path).name)}@{int(round(sample_sec))}s"


def accept_restoration_baseline(
    eval_result: dict[str, Any],
    note: str = "",
) -> dict[str, Any]:
    """Promote an evaluated CUDA restoration result to the accepted regression baseline."""
    vp = str(eval_result.get("video_path") or "")
    if not vp:
        raise ValueError("Missing video_path in evaluation result")
    sample_sec = float(eval_result.get("sample_sec") or 0.0)
    bkey = _baseline_key(vp, sample_sec)
    raw_m = dict(eval_result.get("metrics") or {})
    # Strip large base64 preview images from the persisted regression JSON
    clean_metrics = {
        k: v for k, v in raw_m.items()
        if k not in ("before_b64", "after_b64", "diff_heatmap_b64")
    }
    entry = {
        "baseline_id": bkey,
        "source_name": Path(vp).name,
        "video_path": vp,
        "sample_sec": round(sample_sec, 3),
        "clip_window": eval_result.get("clip_window") or [max(0.0, sample_sec - 1.75), sample_sec + 1.75],
        "mode": eval_result.get("mode", "custom"),
        "params": eval_result.get("params") or {},
        "test_fps": eval_result.get("test_fps", 0.0),
        "metrics": clean_metrics,
        "note": note.strip(),
        "accepted_at": int(time.time()),
    }

    items = [x for x in load_baselines() if x.get("baseline_id") != bkey]
    items.insert(0, entry)
    save_baselines(items)

    # Also attach accepted_baseline summary onto matching clip in manifest.json
    manifest = load_manifest()
    changed = False
    for c in manifest.get("clips", []):
        if Path(c.get("clip_path", "")).resolve() == Path(vp).resolve():
            c["accepted_baseline"] = {
                "baseline_id": bkey,
                "mode": entry["mode"],
                "metrics": clean_metrics,
                "accepted_at": entry["accepted_at"],
                "note": entry["note"],
            }
            changed = True
    if changed:
        save_manifest(manifest)

    return {"accepted": True, "baseline": entry, "total_baselines": len(items)}


def load_manifest() -> dict[str, Any]:
    mp = manifest_path()
    if mp.exists():
        try:
            return json.loads(mp.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"schema_version": 1, "clips": [], "updated_at": int(time.time())}


def save_manifest(data: dict[str, Any]) -> None:
    data["updated_at"] = int(time.time())
    manifest_path().write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def _slugify(name: str) -> str:
    stem = re.sub(r"_processed_orig$", "", Path(name).stem, flags=re.IGNORECASE)
    return re.sub(r"[^a-zA-Z0-9]+", "_", stem).strip("_").lower() or "clip"


def _encode_jpg_b64(bgr: np.ndarray, quality: int = 92) -> str:
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return ""
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def _comb_metric(gray_f: np.ndarray) -> float:
    # Vertical inter-field comb energy: |2*y[r] - y[r-1] - y[r+1]| normalized
    if gray_f.shape[0] < 6:
        return 0.0
    lap_v = np.abs(2.0 * gray_f[1:-1, :] - gray_f[:-2, :] - gray_f[2:, :])
    grad_h = np.abs(gray_f[1:-1, 1:] - gray_f[1:-1, :-1])
    mean_v = float(np.mean(lap_v))
    mean_h = float(np.mean(grad_h)) + 1e-4
    return round(mean_v / (mean_h + 12.0), 5)


def _block_metric(gray_f: np.ndarray) -> float:
    # 8x8 block boundary step vs interior step ratio (1.0 = zero blockiness)
    h, w = gray_f.shape
    if h < 16 or w < 16:
        return 1.0
    dh = np.abs(gray_f[:, 1:] - gray_f[:, :-1])
    dv = np.abs(gray_f[1:, :] - gray_f[:-1, :])
    bx = np.arange(dh.shape[1]) % 8 == 7
    by = np.arange(dv.shape[0]) % 8 == 7
    b_step = 0.5 * (float(np.mean(dh[:, bx])) + float(np.mean(dv[by, :])))
    i_step = 0.5 * (float(np.mean(dh[:, ~bx])) + float(np.mean(dv[~by, :]))) + 1e-4
    return round(b_step / i_step, 5)


def _sharpness_metric(gray_f: np.ndarray) -> float:
    lap = cv2.Laplacian(gray_f, cv2.CV_32F, ksize=3)
    return round(float(np.var(lap)), 3)


def _ssim_metric(g1: np.ndarray, g2: np.ndarray) -> float:
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    mu1 = cv2.GaussianBlur(g1, (11, 11), 1.5)
    mu2 = cv2.GaussianBlur(g2, (11, 11), 1.5)
    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2
    s1_sq = cv2.GaussianBlur(g1 * g1, (11, 11), 1.5) - mu1_sq
    s2_sq = cv2.GaussianBlur(g2 * g2, (11, 11), 1.5) - mu2_sq
    s12 = cv2.GaussianBlur(g1 * g2, (11, 11), 1.5) - mu1_mu2
    num = (2.0 * mu1_mu2 + c1) * (2.0 * s12 + c2)
    den = (mu1_sq + mu2_sq + c1) * (s1_sq + s2_sq + c2) + 1e-8
    return round(float(np.mean(num / den)), 5)


def compute_perceptual_metrics(orig_bgr: np.ndarray, proc_bgr: np.ndarray) -> dict[str, Any]:
    """Compute physical + perceptual scorecard and 6x amplified pixel-difference heatmap."""
    if orig_bgr.shape != proc_bgr.shape:
        proc_bgr = cv2.resize(proc_bgr, (orig_bgr.shape[1], orig_bgr.shape[0]), interpolation=cv2.INTER_AREA)

    g_orig = cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    g_proc = cv2.cvtColor(proc_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)

    comb_b = _comb_metric(g_orig)
    comb_a = _comb_metric(g_proc)
    block_b = _block_metric(g_orig)
    block_a = _block_metric(g_proc)
    sharp_b = _sharpness_metric(g_orig)
    sharp_a = _sharpness_metric(g_proc)
    sharp_ret = round(100.0 * sharp_a / max(1e-3, sharp_b), 2)

    mse = float(np.mean((orig_bgr.astype(np.float32) - proc_bgr.astype(np.float32)) ** 2))
    psnr = 99.0 if mse < 1e-6 else round(float(10.0 * np.log10((255.0 ** 2) / mse)), 2)
    ssim = _ssim_metric(g_orig, g_proc)

    # 6x amplified absolute pixel difference heatmap so softening & artificial combing pop out visually
    diff = np.abs(proc_bgr.astype(np.float32) - orig_bgr.astype(np.float32))
    diff_gray = np.clip(np.mean(diff, axis=2) * 6.0, 0, 255).astype(np.uint8)
    diff_heat = cv2.applyColorMap(diff_gray, cv2.COLORMAP_INFERNO)

    comb_delta_pct = round(100.0 * (comb_b - comb_a) / max(1e-5, comb_b), 2)
    block_delta_pct = round(100.0 * (block_b - block_a) / max(1e-5, block_b), 2)

    return {
        "comb_before": comb_b,
        "comb_after": comb_a,
        "comb_reduction_pct": comb_delta_pct,
        "block_before": block_b,
        "block_after": block_a,
        "block_reduction_pct": block_delta_pct,
        "sharpness_before": sharp_b,
        "sharpness_after": sharp_a,
        "sharpness_retention_pct": sharp_ret,
        "anti_softening_passed": sharp_ret >= 94.0,
        "ssim": ssim,
        "psnr_db": psnr,
        "mean_abs_pixel_diff": round(float(np.mean(diff)), 3),
        "before_b64": _encode_jpg_b64(orig_bgr),
        "after_b64": _encode_jpg_b64(proc_bgr),
        "diff_heatmap_b64": _encode_jpg_b64(diff_heat),
    }


def _probe_duration(video_path: str) -> float:
    out = subprocess.check_output(
        [
            "ffprobe", "-v", "error", "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1", video_path,
        ],
        text=True,
    ).strip()
    return float(out) if out else 0.0


def _extract_frame_cv(video_path: str, ts_sec: float, width: int = 1280) -> np.ndarray | None:
    cmd = [
        "ffmpeg", "-v", "error", "-ss", f"{max(0.0, ts_sec):.3f}", "-i", video_path,
        "-vframes", "1", "-vf", f"scale={width}:-2", "-f", "image2pipe", "-vcodec", "png", "-",
    ]
    res = subprocess.run(cmd, capture_output=True, check=False)
    if res.returncode != 0 or not res.stdout:
        return None
    arr = np.frombuffer(res.stdout, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def evaluate_video_with_params(
    video_path: str,
    sample_sec: float = 120.0,
    clip_duration_sec: float = 3.5,
    enable_decomb: bool = True,
    enable_deblock: bool = True,
    bitrate_kbps: int = 14000,
    gpu_id: int = 0,
    passthrough: bool = False,
) -> dict[str, Any]:
    """
    Run GPU VRAM remastering on a short clip with explicit engineering parameters and
    return exact same-frame Original vs. Processed perceptual metrics + 6x diff heatmap.
    """
    from .gpu_store import GpuVideoStore

    t0 = time.perf_counter()
    dur = _probe_duration(video_path)
    s0 = max(0.0, min(sample_sec, max(0.0, dur - clip_duration_sec - 0.5)))
    s1 = min(dur, s0 + max(1.0, clip_duration_sec))
    mid_offset = 0.5 * (s1 - s0)

    store = GpuVideoStore.instance()
    orig_bgr = None
    if store.available:
        try:
            info = store.ingest_file(video_path)
            arr = store.extract_video_bgr24(int(info["handle"]), s0 + mid_offset, 0.25, 4.0, 1280, 720, compute_gpu=int(gpu_id))
            if arr is not None and len(arr) > 0:
                orig_bgr = arr[0]
        except Exception:
            orig_bgr = None
    if orig_bgr is None:
        orig_bgr = _extract_frame_cv(video_path, s0 + mid_offset, width=1280)
    if orig_bgr is None:
        raise RuntimeError(f"Failed to decode reference frame at {s0 + mid_offset:.2f}s from {video_path}")

    test_fps = 0.0
    if passthrough or (not enable_decomb and not enable_deblock):
        proc_bgr = orig_bgr.copy()
        mode_name = "passthrough"
    else:
        rem = store.remaster_in_vram(
            video_path,
            keep_segments=[(s0, s1)],
            enable_decomb=enable_decomb,
            enable_deblock=enable_deblock,
            target_bitrate_kbps=int(bitrate_kbps),
            compute_gpu=int(gpu_id),
        )
        out_handle = int(rem["output_handle"])
        test_fps = round(float(rem.get("fps", 0.0)), 1)
        try:
            arr_p = store.extract_video_bgr24(out_handle, mid_offset, 0.25, 4.0, 1280, 720, compute_gpu=int(gpu_id))
            proc_bgr = arr_p[0] if (arr_p is not None and len(arr_p) > 0) else None
        finally:
            store.release_handle(out_handle)
        if proc_bgr is None:
            raise RuntimeError("Failed to decode processed frame from VRAM output handle")
        mode_name = f"cuda(decomb={int(enable_decomb)},deblock={int(enable_deblock)},br={bitrate_kbps}k)"

    metrics = compute_perceptual_metrics(orig_bgr, proc_bgr)
    bkey = _baseline_key(video_path, s0 + mid_offset)
    existing_base = next((b for b in load_baselines() if b.get("baseline_id") == bkey), None)
    vs_baseline = None
    if existing_base and isinstance(existing_base.get("metrics"), dict):
        bm = existing_base["metrics"]
        vs_baseline = {
            "baseline_id": bkey,
            "baseline_mode": existing_base.get("mode"),
            "sharpness_retention_delta": round(metrics["sharpness_retention_pct"] - float(bm.get("sharpness_retention_pct", 0.0)), 2),
            "comb_delta": round(metrics["comb_after"] - float(bm.get("comb_after", 0.0)), 5),
            "block_delta": round(metrics["block_after"] - float(bm.get("block_after", 0.0)), 5),
            "ssim_delta": round(metrics["ssim"] - float(bm.get("ssim", 0.0)), 5),
            "psnr_delta": round(metrics["psnr_db"] - float(bm.get("psnr_db", 0.0)), 2),
        }

    return {
        "video_path": video_path,
        "sample_sec": round(s0 + mid_offset, 3),
        "clip_window": [round(s0, 3), round(s1, 3)],
        "params": {
            "enable_decomb": enable_decomb,
            "enable_deblock": enable_deblock,
            "bitrate_kbps": bitrate_kbps,
            "gpu_id": gpu_id,
            "passthrough": passthrough,
        },
        "mode": mode_name,
        "test_fps": test_fps,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "metrics": metrics,
        "vs_baseline": vs_baseline,
    }


def mine_challenge_clips(
    video_paths: list[str],
    clips_per_category: int = 2,
    clip_duration_sec: float = 5.0,
    sample_step_sec: float = 30.0,
) -> dict[str, Any]:
    """
    Scan 1+ videos for difficult sections (worst combing, worst 8x8 blocking,
    sharp progressive detail traps, and active BUG scenes), extract lossless
    stream-copy clips into `research/testbench/clips/`, and register them in manifest.json.
    """
    manifest = load_manifest()
    existing_ids = {c["clip_id"] for c in manifest.get("clips", [])}
    clips_dir = testbench_dir() / "clips"
    added: list[dict[str, Any]] = []

    for vp in video_paths:
        p = Path(vp)
        if not p.exists():
            continue
        dur = _probe_duration(str(p))
        if dur < 15.0:
            continue
        slug = _slugify(p.name)

        # Sample frames across the movie (skip first/last 60s credits)
        samples: list[dict[str, Any]] = []
        t = min(60.0, dur * 0.05)
        t_end = max(t + 1.0, dur - min(60.0, dur * 0.05))
        step = max(10.0, float(sample_step_sec))
        while t < t_end and len(samples) < 160:
            bgr = _extract_frame_cv(str(p), t, width=960)
            if bgr is not None:
                gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
                h, w = gray.shape
                # Measure corner edge density (bottom_right / bottom_left BUG activity)
                br = gray[int(h * 0.78):, int(w * 0.72):]
                bug_edge = float(np.mean(np.abs(cv2.Sobel(br, cv2.CV_32F, 1, 0, ksize=3))))
                samples.append({
                    "t": round(t, 2),
                    "comb": _comb_metric(gray),
                    "block": _block_metric(gray),
                    "sharp": _sharpness_metric(gray),
                    "bug_edge": round(bug_edge, 2),
                })
            t += step

        if not samples:
            continue

        # Select top non-overlapping candidates per category
        def _pick_top(key_fn, cat_name: str, reason_fmt: str) -> None:
            ranked = sorted(samples, key=key_fn, reverse=True)
            chosen_ts: list[float] = []
            for s in ranked:
                if len(chosen_ts) >= clips_per_category:
                    break
                if any(abs(s["t"] - ct) < max(20.0, clip_duration_sec * 3.0) for ct in chosen_ts):
                    continue
                chosen_ts.append(s["t"])
                s0 = max(0.0, s["t"] - 0.5 * clip_duration_sec)
                cid = f"{slug}_{cat_name}_{int(round(s0))}s"
                out_mp4 = clips_dir / f"{cid}.mp4"
                subprocess.run(
                    [
                        "ffmpeg", "-y", "-v", "error", "-ss", f"{s0:.3f}", "-i", str(p),
                        "-t", f"{clip_duration_sec:.3f}", "-c", "copy", "-avoid_negative_ts", "1",
                        str(out_mp4),
                    ],
                    check=False,
                )
                if not out_mp4.exists() or out_mp4.stat().st_size < 1024:
                    continue
                entry = {
                    "clip_id": cid,
                    "category": cat_name,
                    "source_name": p.name,
                    "source_timestamp_sec": s["t"],
                    "clip_path": str(out_mp4),
                    "duration_sec": clip_duration_sec,
                    "reason": reason_fmt.format(**s),
                    "baseline": {
                        "comb": s["comb"],
                        "block": s["block"],
                        "sharpness": s["sharp"],
                        "bug_edge": s["bug_edge"],
                    },
                    "mined_at": int(time.time()),
                }
                if cid not in existing_ids:
                    manifest["clips"].append(entry)
                    existing_ids.add(cid)
                added.append(entry)

        _pick_top(lambda x: x["comb"], "combing_interlacing", "Peak combing energy ({comb:.4f}) at {t}s")
        _pick_top(lambda x: x["block"], "compression_artifacts", "Peak 8x8 blockiness ({block:.4f}) at {t}s")
        _pick_top(lambda x: x["sharp"] / (x["comb"] + 0.05), "progressive_detail_trap", "High fine detail ({sharp:.1f}) with low comb ({comb:.4f}) at {t}s")
        _pick_top(lambda x: x["bug_edge"], "bug_overlay", "Strong corner BUG edge activity ({bug_edge:.1f}) at {t}s")

    save_manifest(manifest)
    return {"added_count": len(added), "total_clips": len(manifest["clips"]), "added": added}
