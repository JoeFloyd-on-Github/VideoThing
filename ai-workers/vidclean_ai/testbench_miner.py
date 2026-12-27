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
import shutil
import subprocess
import tempfile
import time
import uuid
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
        cp = str(c.get("clip_path", ""))
        if cp == str(vp) or (not cp.startswith("/proc/") and not str(vp).startswith("/proc/") and Path(cp).resolve() == Path(vp).resolve()):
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


def _analyze_interlace_edges(gray_f: np.ndarray) -> tuple[float, np.ndarray]:
    """
    Edge-detection based interlacing artifact analyzer:
      - Detects strong edges via Sobel magnitude (|Gx| + |Gy| > 35)
      - Detects sawtooth/bad interlaced edges via 5-row alternating scanline parity (+ - + -)
        with horizontal band continuity (>=2 of 5 horizontal neighbors).
    Returns:
      - bad_edge_pct: % of strong edge pixels exhibiting sawtooth interlaced bad edges
      - vis_bgr: dimmed grayscale frame with Cyan = clean edges, Bright Red/Magenta = bad interlaced edges
    """
    h, w = gray_f.shape
    vis = np.stack([np.clip(gray_f * 0.35, 0, 255).astype(np.uint8)] * 3, axis=2)
    if h < 6 or w < 6:
        return 0.0, vis

    gx = np.abs(cv2.Sobel(gray_f, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(gray_f, cv2.CV_32F, 0, 1, ksize=3))
    strong_edge = (gx + gy) > 42.0

    # 5-row alternating scanline parity + same-field continuity check on interior rows [2..h-3]
    ym2 = gray_f[:-4, :]
    ym1 = gray_f[1:-3, :]
    y0 = gray_f[2:-2, :]
    yp1 = gray_f[3:-1, :]
    yp2 = gray_f[4:, :]
    d0 = ym1 - ym2
    d1 = y0 - ym1
    d2 = yp1 - y0
    d3 = yp2 - yp1

    alt = (d1 * d2 < 0.0) & (((d0 * d1 < 0.0) & (np.abs(d0) > 8.0)) | ((d2 * d3 < 0.0) & (np.abs(d3) > 8.0)))
    cross = np.abs(y0 - 0.5 * (ym1 + yp1))
    same_f = 0.5 * (np.abs(y0 - ym2) + np.abs(y0 - yp2))
    raw_comb = (alt & (cross > 15.0) & (cross > same_f * 1.8 + 8.0)).astype(np.float32)

    # Require horizontal band support (>=3 of 5 horizontal pixels) so isolated 2D noise isn't flagged
    h_sum = cv2.boxFilter(raw_comb, -1, (5, 1), normalize=False, borderType=cv2.BORDER_REPLICATE)
    bad_comb = np.zeros((h, w), dtype=bool)
    bad_comb[2:-2, :] = (raw_comb > 0.5) & (h_sum >= 3.0)

    good_edge = strong_edge & (~bad_comb)
    bad_edge = bad_comb

    total_edges = int(np.sum(strong_edge | bad_edge))
    bad_cnt = int(np.sum(bad_edge))
    bad_edge_pct = round(100.0 * bad_cnt / max(1, total_edges), 3)

    # Colorize: Cyan (B=248, G=189, R=56) for clean edges, Bright Red/Magenta (B=102, G=34, R=255) for bad comb edges
    vis[good_edge] = (248, 189, 56)
    vis[bad_edge] = (102, 34, 255)
    return bad_edge_pct, vis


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
    """
    Comb-immune perceptual sharpness metric:
    Measures horizontal edge gradient |Gx| + non-combed vertical edge gradient |Gy|
    (excluding alternating interlace comb teeth so removing combing is not falsely penalized
    as softening, while any real spatial blur immediately drops the score).
    """
    gx = np.abs(cv2.Sobel(gray_f, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(gray_f, cv2.CV_32F, 0, 1, ksize=3))
    if gray_f.shape[0] >= 6:
        y0 = gray_f[2:-2, :]
        ym1, yp1 = gray_f[1:-3, :], gray_f[3:-1, :]
        ym2, yp2 = gray_f[:-4, :], gray_f[4:, :]
        alt = ((y0 - ym1) * (yp1 - y0)) < 0.0
        cross = np.abs(y0 - 0.5 * (ym1 + yp1))
        same_f = 0.5 * (np.abs(y0 - ym2) + np.abs(y0 - yp2))
        is_comb = np.zeros_like(gray_f, dtype=bool)
        is_comb[2:-2, :] = alt & (cross > 14.0) & (cross > same_f * 1.6 + 6.0)
        gy_clean = gy[~is_comb]
        v_score = float(np.mean(gy_clean)) if gy_clean.size > 0 else float(np.mean(gy))
    else:
        v_score = float(np.mean(gy))
    h_score = float(np.mean(gx))
    return round((h_score + v_score) * 100.0, 3)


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


def _probe_stream_info(video_path: str) -> tuple[float, float, int, int]:
    out = subprocess.check_output(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "format=duration:stream=width,height,r_frame_rate,avg_frame_rate",
            "-of", "json", video_path,
        ],
        text=True,
    )
    d = json.loads(out)
    dur = float((d.get("format") or {}).get("duration") or 0.0)
    fps = 29.97
    w, h = 1280, 720
    streams = d.get("streams") or []
    if streams:
        w = int(streams[0].get("width") or 1280)
        h = int(streams[0].get("height") or 720)
        fr = str(streams[0].get("avg_frame_rate") or streams[0].get("r_frame_rate") or "30000/1001")
        if "/" in fr:
            n, den = fr.split("/", 1)
            if float(den) > 0 and float(n) > 0:
                fps = float(n) / float(den)
        elif float(fr) > 0:
            fps = float(fr)
    fps = max(12.0, min(60.0, fps))
    return dur, fps, w, h


def _probe_duration(video_path: str) -> float:
    dur, _, _, _ = _probe_stream_info(video_path)
    return dur


_EVAL_SESSIONS_DIR = Path(tempfile.gettempdir()) / "vidclean_eval_sessions"


_VRAM_EVAL_SESSIONS: dict[str, dict[str, tuple[int, int]]] = {}
_VRAM_EVAL_ORDER: list[str] = []


def register_eval_vram_handles(session_id: str, handles: dict[str, tuple[int, int]], keep: int = 4) -> None:
    """Keep recent evaluation MP4 buffers resident in GPU VRAM for zero-disk direct streaming."""
    from .gpu_store import GpuVideoStore

    _VRAM_EVAL_SESSIONS[session_id] = handles
    _VRAM_EVAL_ORDER.append(session_id)
    while len(_VRAM_EVAL_ORDER) > keep:
        old_sid = _VRAM_EVAL_ORDER.pop(0)
        old_map = _VRAM_EVAL_SESSIONS.pop(old_sid, None)
        if old_map:
            store = GpuVideoStore.instance()
            released: set[int] = set()
            for h, _ in old_map.values():
                if h and h not in released:
                    released.add(h)
                    try:
                        store.release_handle(int(h))
                    except Exception:
                        pass


def get_eval_session_vram_handle(session_id: str, which: str) -> tuple[int, int] | None:
    if not re.fullmatch(r"(orig|proc)", which):
        return None
    if not re.fullmatch(r"[a-f0-9]{12,32}", session_id):
        return None
    sess = _VRAM_EVAL_SESSIONS.get(session_id)
    if not sess:
        return None
    return sess.get(which)


def get_eval_session_video(session_id: str, which: str) -> Path | None:
    if not re.fullmatch(r"(orig|proc|diff|edges|diff_stage_[1-9]\d*)", which):
        return None
    if not re.fullmatch(r"[a-f0-9]{12,32}", session_id):
        return None
    p = _EVAL_SESSIONS_DIR / session_id / f"{which}.mp4"
    return p if p.exists() else None


def _cleanup_old_eval_sessions(keep: int = 8) -> None:
    if not _EVAL_SESSIONS_DIR.exists():
        return
    dirs = sorted(
        [d for d in _EVAL_SESSIONS_DIR.iterdir() if d.is_dir()],
        key=lambda x: x.stat().st_mtime,
        reverse=True,
    )
    for old in dirs[keep:]:
        shutil.rmtree(old, ignore_errors=True)


def _encode_bgr_loop_mp4(frames: list[np.ndarray], fps: float, out_path: Path) -> None:
    if not frames:
        return
    h, w = frames[0].shape[:2]
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", f"{fps:.6f}",
        "-i", "-",
        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "16",
        "-pix_fmt", "yuv420p", "-g", "15", "-movflags", "+faststart",
        str(out_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for fr in frames:
            proc.stdin.write(np.ascontiguousarray(fr).tobytes())
        proc.stdin.close()
    except Exception:
        pass
    proc.wait(timeout=90)


def _align_frame_sequences(
    orig_frames: np.ndarray,
    proc_frames: np.ndarray,
) -> tuple[list[np.ndarray], list[np.ndarray], int]:
    """
    Find the exact integer frame offset `k*` that minimizes L1 pixel distance between
    orig_frames[k* + i] and proc_frames[i], eliminating any GOP/keyframe seek offset.
    """
    n_o = len(orig_frames)
    n_p = len(proc_frames)
    if n_o == 0 or n_p == 0:
        return [], [], 0

    # Downscale to 160x90 gray for ultra-fast exact frame alignment (<3ms)
    o_small = np.array([cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (160, 90)).astype(np.float32) for f in orig_frames])
    p_small = np.array([cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (160, 90)).astype(np.float32) for f in proc_frames])

    # Search offsets k (orig_idx - proc_idx) across all overlapping shifts
    probe_count = min(8, n_p)
    probe_idxs = np.linspace(max(0, n_p // 6), max(0, n_p - 1 - n_p // 6), probe_count, dtype=int)
    best_k = 0
    best_err = 1e18
    for k in range(-(n_p // 2), n_o):
        errs = []
        for pi in probe_idxs:
            oi = pi + k
            if 0 <= oi < n_o:
                errs.append(float(np.mean(np.abs(o_small[oi] - p_small[pi]))))
        if len(errs) >= max(2, probe_count // 2):
            m = sum(errs) / len(errs)
            if m < best_err:
                best_err = m
                best_k = k

    aligned_o: list[np.ndarray] = []
    aligned_p: list[np.ndarray] = []
    # Per-frame local refinement (+/-3 frames around running cursor) eliminates 1-frame VFR/PTS slips
    # that otherwise cause dramatic false flashes in the difference heatmap on scene cuts/motion!
    cur_o = best_k
    for pi in range(n_p):
        lo = max(0, cur_o - 3)
        hi = min(n_o - 1, cur_o + 3)
        if lo > hi:
            cur_o += 1
            continue
        best_oi = lo
        best_d = 1e18
        p_ref = p_small[pi]
        for cand in range(lo, hi + 1):
            # Tiny tie-break preference toward expected monotonic step `cur_o`
            d = float(np.mean(np.abs(o_small[cand] - p_ref))) + 0.05 * abs(cand - cur_o)
            if d < best_d:
                best_d = d
                best_oi = cand
        aligned_o.append(orig_frames[best_oi])
        aligned_p.append(proc_frames[pi])
        cur_o = best_oi + 1
    return aligned_o, aligned_p, int(best_k)


def _compute_color_tone_stats(orig_bgr: np.ndarray, proc_bgr: np.ndarray) -> dict[str, Any]:
    """Compute brightness, contrast, saturation, RGB color balance, and 64-bin histograms."""
    o_f = orig_bgr.astype(np.float32)
    p_f = proc_bgr.astype(np.float32)
    o_y = cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    p_y = cv2.cvtColor(proc_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)

    o_hsv = cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    p_hsv = cv2.cvtColor(proc_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)

    def _hist64(plane: np.ndarray) -> list[float]:
        h, _ = np.histogram(plane, bins=64, range=(0, 256))
        tot = float(np.sum(h)) + 1e-6
        return [round(float(x) / tot, 5) for x in h]

    o_b, o_g, o_r = [float(np.mean(o_f[:, :, c])) for c in (0, 1, 2)]
    p_b, p_g, p_r = [float(np.mean(p_f[:, :, c])) for c in (0, 1, 2)]

    o_y_mean, p_y_mean = float(np.mean(o_y)), float(np.mean(p_y))
    o_y_std, p_y_std = float(np.std(o_y)), float(np.std(p_y))
    o_p05, o_p95 = float(np.percentile(o_y, 5)), float(np.percentile(o_y, 95))
    p_p05, p_p95 = float(np.percentile(p_y, 5)), float(np.percentile(p_y, 95))
    o_sat, p_sat = float(np.mean(o_hsv[:, :, 1])), float(np.mean(p_hsv[:, :, 1]))

    return {
        "brightness": {
            "before": round(o_y_mean, 2),
            "after": round(p_y_mean, 2),
            "delta": round(p_y_mean - o_y_mean, 2),
        },
        "contrast": {
            "before": round(o_y_std, 2),
            "after": round(p_y_std, 2),
            "delta": round(p_y_std - o_y_std, 2),
            "range_before": round(o_p95 - o_p05, 1),
            "range_after": round(p_p95 - p_p05, 1),
        },
        "saturation": {
            "before": round(o_sat, 2),
            "after": round(p_sat, 2),
            "delta": round(p_sat - o_sat, 2),
        },
        "color_balance": {
            "r_before": round(o_r, 2), "r_after": round(p_r, 2), "r_delta": round(p_r - o_r, 2),
            "g_before": round(o_g, 2), "g_after": round(p_g, 2), "g_delta": round(p_g - o_g, 2),
            "b_before": round(o_b, 2), "b_after": round(p_b, 2), "b_delta": round(p_b - o_b, 2),
        },
        "histograms": {
            "luma_before": _hist64(o_y),
            "luma_after": _hist64(p_y),
            "r_before": _hist64(o_f[:, :, 2]),
            "r_after": _hist64(p_f[:, :, 2]),
            "g_before": _hist64(o_f[:, :, 1]),
            "g_after": _hist64(p_f[:, :, 1]),
            "b_before": _hist64(o_f[:, :, 0]),
            "b_after": _hist64(p_f[:, :, 0]),
        },
    }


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
    clip_duration_sec: float = 3.0,
    enable_decomb: bool = True,
    enable_deblock: bool = True,
    bitrate_kbps: int = 14000,
    gpu_id: int = 0,
    passthrough: bool = False,
    plugin_chain: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """
    Run GPU VRAM remastering on a short clip with explicit engineering parameters,
    perform exact 0-frame temporal alignment between Original and Processed sequences,
    encode synchronized native-FPS loop MP4s (orig, proc, 6x diff heatmap), and compute
    full perceptual + color/tone telemetry.
    """
    from .gpu_store import GpuVideoStore

    t0 = time.perf_counter()
    dur, native_fps, src_w, src_h = _probe_stream_info(video_path)
    win_dur = max(1.5, min(float(clip_duration_sec), 60.0))
    # Extended clips (>6s, e.g. 30s): stream `orig.mp4` and `proc.mp4` DIRECTLY from GPU VRAM
    # at full native resolution/FPS (zero CPU libx264 re-encoding!), while computing metrics &
    # diff/edge overlays on a compact 5fps @ 640x360 sample (~3s total overhead instead of ~200s!).
    vram_direct_stream = win_dur > 6.0
    if vram_direct_stream:
        eval_w = min(src_w, 640)
        eval_h = min(src_h, 360)
        preview_fps = 5.0
    else:
        # Preserve native vertical scanlines (zero vertical scaling!) for short inspection clips (<=6s)
        eval_w = min(src_w, 1920)
        eval_h = min(src_h, 1080)
        preview_fps = native_fps
    s0 = max(0.0, min(sample_sec, max(0.0, dur - win_dur - 0.5)))
    s1 = min(dur, s0 + win_dur)
    mid_offset = 0.5 * (s1 - s0)

    store = GpuVideoStore.instance()
    if not store.available:
        raise RuntimeError("GPU VRAM store is unavailable")

    info = store.ingest_file(video_path)
    src_handle = int(info["handle"])

    test_fps = 0.0
    plugin_telemetry: list[dict[str, Any]] = []
    total_pixels_modified = 0
    resolved_chain: list[dict[str, Any]] = []
    vram_orig_handle: int | None = None
    vram_orig_bytes = 0
    vram_proc_handle: int | None = None
    vram_proc_bytes = 0

    if plugin_chain is not None:
        effective_chain = list(plugin_chain)
    else:
        effective_chain = []
        if enable_decomb:
            effective_chain.append({"id": "deinterlace", "version": "latest", "params": {}})
        if enable_deblock:
            effective_chain.append({"id": "deblock", "version": "latest", "params": {}})

    if vram_direct_stream:
        # Fast GPU VRAM passthrough clip for `orig.mp4` (exact same GOP/timestamps as `proc.mp4`, ~250+ fps!)
        rem_orig = store.remaster_chain_in_vram(
            video_path,
            keep_segments=[(s0, s1)],
            plugin_chain=[],
            target_bitrate_kbps=int(bitrate_kbps),
            compute_gpu=int(gpu_id),
        )
        vram_orig_handle = int(rem_orig["output_handle"])
        vram_orig_bytes = int(rem_orig.get("output_bytes", 0))
        orig_seq = store.extract_video_bgr24(vram_orig_handle, 0.0, s1 - s0, preview_fps, eval_w, eval_h, compute_gpu=int(gpu_id))
        if orig_seq is None or len(orig_seq) == 0:
            store.release_handle(vram_orig_handle)
            raise RuntimeError(f"Failed to sample original sequence at {s0:.2f}s")
    else:
        # Decode slightly wider original window (+/-0.6s) at preview_fps
        o_start = max(0.0, s0 - 0.6)
        o_dur = min(dur - o_start, (s1 - s0) + 1.2)
        orig_seq = store.extract_video_bgr24(src_handle, o_start, o_dur, preview_fps, eval_w, eval_h, compute_gpu=int(gpu_id))
        if orig_seq is None or len(orig_seq) == 0:
            raise RuntimeError(f"Failed to decode original video sequence at {s0:.2f}s")

    if passthrough or not effective_chain:
        if vram_direct_stream and vram_orig_handle is not None:
            vram_proc_handle = vram_orig_handle
            vram_proc_bytes = vram_orig_bytes
            aligned_o = [f for f in orig_seq]
            aligned_p = [f.copy() for f in aligned_o]
        else:
            pad_n = int(round((s0 - o_start) * preview_fps))
            end_n = min(len(orig_seq), pad_n + int(round((s1 - s0) * preview_fps)))
            aligned_o = [orig_seq[i] for i in range(pad_n, max(pad_n + 1, end_n))]
            aligned_p = [f.copy() for f in aligned_o]
        frame_offset = 0
        mode_name = "passthrough"
    else:
        val = store.validate_plugin_chain(effective_chain)
        if not val.get("valid", False):
            if vram_orig_handle is not None:
                store.release_handle(vram_orig_handle)
            errs = "; ".join(val.get("errors") or ["Incompatible processor plugin chain"])
            raise ValueError(f"Plugin chain validation failed: {errs}")
        resolved_chain = val.get("resolved_chain") or effective_chain
        rem = store.remaster_chain_in_vram(
            video_path,
            keep_segments=[(s0, s1)],
            plugin_chain=resolved_chain,
            target_bitrate_kbps=int(bitrate_kbps),
            compute_gpu=int(gpu_id),
        )
        out_handle = int(rem["output_handle"])
        test_fps = round(float(rem.get("fps", 0.0)), 1)
        plugin_telemetry = rem.get("plugin_telemetry") or []
        total_pixels_modified = int(rem.get("total_pixels_modified", 0))
        try:
            proc_seq = store.extract_video_bgr24(out_handle, 0.0, s1 - s0, preview_fps, eval_w, eval_h, compute_gpu=int(gpu_id))
        finally:
            if not vram_direct_stream:
                store.release_handle(out_handle)
        if vram_direct_stream:
            vram_proc_handle = out_handle
            vram_proc_bytes = int(rem.get("output_bytes", 0))
        if proc_seq is None or len(proc_seq) == 0:
            raise RuntimeError("Failed to decode processed frame sequence from VRAM output handle")
        aligned_o, aligned_p, frame_offset = _align_frame_sequences(orig_seq, proc_seq)
        if not aligned_o:
            raise RuntimeError("Failed to temporally align original and processed sequences")
        chain_desc = " -> ".join(f"{c['id']}@{c.get('version','latest')}" for c in resolved_chain)
        mode_name = f"plugins({chain_desc}, br={bitrate_kbps}k)"

    # Honor the full requested clip window
    max_loop_frames = max(90, min(360, int(round(win_dur * preview_fps)) + 4))
    n_frames = min(len(aligned_o), len(aligned_p), max_loop_frames)
    aligned_o = aligned_o[:n_frames]
    aligned_p = aligned_p[:n_frames]

    # Build 6x amplified pixel-difference heatmap + Interlace Bad-Edge overlay frames in lockstep
    diff_frames: list[np.ndarray] = []
    edge_frames: list[np.ndarray] = []
    per_frame: list[dict[str, Any]] = []
    stride_metrics = max(1, n_frames // 30)  # up to 30 detailed metric points across the loop
    edge_stride = 3 if n_frames > 150 else 1
    last_edge_split: np.ndarray | None = None
    last_be_o, last_be_p = 0.0, 0.0
    for i in range(n_frames):
        ob, pb = aligned_o[i], aligned_p[i]
        diff = np.abs(pb.astype(np.float32) - ob.astype(np.float32))
        diff_gray = np.clip(np.mean(diff, axis=2) * 6.0, 0, 255).astype(np.uint8)
        diff_frames.append(cv2.applyColorMap(diff_gray, cv2.COLORMAP_INFERNO))

        need_metric = (i % stride_metrics == 0 or i == n_frames - 1)
        if last_edge_split is None or (i % edge_stride == 0) or need_metric:
            g_o = cv2.cvtColor(ob, cv2.COLOR_BGR2GRAY).astype(np.float32)
            g_p = cv2.cvtColor(pb, cv2.COLOR_BGR2GRAY).astype(np.float32)
            be_o, vis_o = _analyze_interlace_edges(g_o)
            be_p, vis_p = _analyze_interlace_edges(g_p)
            mid_x = vis_o.shape[1] // 2
            edge_split = np.concatenate([vis_o[:, :mid_x], vis_p[:, mid_x:]], axis=1)
            cv2.line(edge_split, (mid_x, 0), (mid_x, edge_split.shape[0] - 1), (248, 189, 56), 2)
            last_edge_split = edge_split
            last_be_o, last_be_p = be_o, be_p
        edge_frames.append(last_edge_split)

        if need_metric:
            sb = _sharpness_metric(g_o)
            sa = _sharpness_metric(g_p)
            mse_i = float(np.mean(diff ** 2))
            per_frame.append({
                "frame": i,
                "t_sec": round(i / preview_fps, 3),
                "ssim": _ssim_metric(g_o, g_p),
                "psnr_db": 99.0 if mse_i < 1e-6 else round(float(10.0 * np.log10((255.0 ** 2) / mse_i)), 2),
                "sharpness_retention_pct": round(100.0 * sa / max(1e-3, sb), 2),
                "comb_before": _comb_metric(g_o),
                "comb_after": _comb_metric(g_p),
                "bad_edge_before_pct": last_be_o,
                "bad_edge_after_pct": last_be_p,
                "block_before": _block_metric(g_o),
                "block_after": _block_metric(g_p),
            })

    # Compute mid-frame preview + sequence-averaged perceptual metrics + color/tone stats
    mid_i = n_frames // 2
    metrics = compute_perceptual_metrics(aligned_o[mid_i], aligned_p[mid_i])
    if per_frame:
        metrics["ssim"] = round(sum(x["ssim"] for x in per_frame) / len(per_frame), 5)
        metrics["psnr_db"] = round(sum(x["psnr_db"] for x in per_frame) / len(per_frame), 2)
        metrics["sharpness_retention_pct"] = round(sum(x["sharpness_retention_pct"] for x in per_frame) / len(per_frame), 2)
        metrics["anti_softening_passed"] = metrics["sharpness_retention_pct"] >= 94.0
        metrics["comb_before"] = round(sum(x["comb_before"] for x in per_frame) / len(per_frame), 5)
        metrics["comb_after"] = round(sum(x["comb_after"] for x in per_frame) / len(per_frame), 5)
        metrics["comb_reduction_pct"] = round(100.0 * (metrics["comb_before"] - metrics["comb_after"]) / max(1e-5, metrics["comb_before"]), 2)
        metrics["bad_edge_before_pct"] = round(sum(x["bad_edge_before_pct"] for x in per_frame) / len(per_frame), 3)
        metrics["bad_edge_after_pct"] = round(sum(x["bad_edge_after_pct"] for x in per_frame) / len(per_frame), 3)
        metrics["bad_edge_reduction_pct"] = round(
            100.0 * (metrics["bad_edge_before_pct"] - metrics["bad_edge_after_pct"]) / max(0.001, metrics["bad_edge_before_pct"]),
            2,
        ) if metrics["bad_edge_before_pct"] > 0.001 else 0.0
        metrics["block_before"] = round(sum(x["block_before"] for x in per_frame) / len(per_frame), 5)
        metrics["block_after"] = round(sum(x["block_after"] for x in per_frame) / len(per_frame), 5)
        metrics["block_reduction_pct"] = round(100.0 * (metrics["block_before"] - metrics["block_after"]) / max(1e-5, metrics["block_before"]), 2)

    color_tone = _compute_color_tone_stats(aligned_o[mid_i], aligned_p[mid_i])

    # Stream orig.mp4 & proc.mp4 directly from GPU VRAM for extended clips (zero CPU re-encode!),
    # and encode compact diff.mp4 & edges.mp4 in parallel
    _cleanup_old_eval_sessions(keep=8)
    session_id = uuid.uuid4().hex[:16]
    sess_dir = _EVAL_SESSIONS_DIR / session_id
    sess_dir.mkdir(parents=True, exist_ok=True)
    from concurrent.futures import ThreadPoolExecutor
    if vram_direct_stream and vram_orig_handle is not None and vram_proc_handle is not None:
        register_eval_vram_handles(session_id, {
            "orig": (vram_orig_handle, vram_orig_bytes),
            "proc": (vram_proc_handle, vram_proc_bytes),
        })
        with ThreadPoolExecutor(max_workers=2) as enc_ex:
            futs = [
                enc_ex.submit(_encode_bgr_loop_mp4, diff_frames, preview_fps, sess_dir / "diff.mp4"),
                enc_ex.submit(_encode_bgr_loop_mp4, edge_frames, preview_fps, sess_dir / "edges.mp4"),
            ]
            for fut in futs:
                fut.result()
    else:
        with ThreadPoolExecutor(max_workers=4) as enc_ex:
            futs = [
                enc_ex.submit(_encode_bgr_loop_mp4, aligned_o, preview_fps, sess_dir / "orig.mp4"),
                enc_ex.submit(_encode_bgr_loop_mp4, aligned_p, preview_fps, sess_dir / "proc.mp4"),
                enc_ex.submit(_encode_bgr_loop_mp4, diff_frames, preview_fps, sess_dir / "diff.mp4"),
                enc_ex.submit(_encode_bgr_loop_mp4, edge_frames, preview_fps, sess_dir / "edges.mp4"),
            ]
            for fut in futs:
                fut.result()

    # Per-phase heatmaps: End-of-Chain cumulative + isolated delta for every phase in the plugin chain
    stage_heatmaps: list[dict[str, Any]] = [
        {
            "id": "final",
            "label": "End of Chain (Final vs Orig)",
            "url": f"/api/lab/eval-session/{session_id}/diff.mp4",
            "b64": metrics.get("diff_heatmap_b64", ""),
            "mean_abs_diff": metrics.get("mean_abs_pixel_diff", 0.0),
        }
    ]
    if not passthrough and len(resolved_chain) == 1:
        st0 = resolved_chain[0]
        stage_heatmaps.append({
            "id": "stage_1",
            "label": f"Phase 1: {st0['id']}@{st0.get('version', 'latest')}",
            "url": f"/api/lab/eval-session/{session_id}/diff.mp4",
            "b64": metrics.get("diff_heatmap_b64", ""),
            "mean_abs_diff": metrics.get("mean_abs_pixel_diff", 0.0),
        })
    elif not passthrough and len(resolved_chain) >= 2:
        # Evaluate intermediate prefixes in GPU VRAM to isolate each phase's exact contribution
        prefix_seqs: list[list[np.ndarray]] = [aligned_o]
        for k in range(1, len(resolved_chain)):
            rem_k = store.remaster_chain_in_vram(
                video_path,
                keep_segments=[(s0, s1)],
                plugin_chain=resolved_chain[:k],
                target_bitrate_kbps=int(bitrate_kbps),
                compute_gpu=int(gpu_id),
            )
            hk = int(rem_k["output_handle"])
            try:
                raw_k = store.extract_video_bgr24(hk, 0.0, s1 - s0, preview_fps, eval_w, eval_h, compute_gpu=int(gpu_id))
            finally:
                store.release_handle(hk)
            if raw_k is not None and len(raw_k) > 0:
                _, ak, _ = _align_frame_sequences(aligned_o, raw_k)
                # Ensure exact length `n_frames`
                if len(ak) >= n_frames:
                    prefix_seqs.append(ak[:n_frames])
                elif len(ak) > 0:
                    prefix_seqs.append(ak + [ak[-1]] * (n_frames - len(ak)))
                else:
                    prefix_seqs.append(aligned_o)
            else:
                prefix_seqs.append(aligned_o)
        prefix_seqs.append(aligned_p)

        for k, step in enumerate(resolved_chain, start=1):
            prev_s = prefix_seqs[k - 1]
            cur_s = prefix_seqs[k]
            st_diff_frames: list[np.ndarray] = []
            st_diffs: list[float] = []
            for i in range(n_frames):
                d_k = np.abs(cur_s[i].astype(np.float32) - prev_s[i].astype(np.float32))
                st_diffs.append(float(np.mean(d_k)))
                dg = np.clip(np.mean(d_k, axis=2) * 6.0, 0, 255).astype(np.uint8)
                st_diff_frames.append(cv2.applyColorMap(dg, cv2.COLORMAP_INFERNO))
            fname = f"diff_stage_{k}.mp4"
            _encode_bgr_loop_mp4(st_diff_frames, preview_fps, sess_dir / fname)
            stage_heatmaps.append({
                "id": f"stage_{k}",
                "label": f"Phase {k}: {step['id']}@{step.get('version', 'latest')}",
                "url": f"/api/lab/eval-session/{session_id}/{fname}",
                "b64": _encode_jpg_b64(st_diff_frames[mid_i], quality=90),
                "mean_abs_diff": round(sum(st_diffs) / max(1, len(st_diffs)), 3),
            })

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
        "session_id": session_id,
        "video_path": video_path,
        "sample_sec": round(s0 + mid_offset, 3),
        "clip_window": [round(s0, 3), round(s1, 3)],
        "loop_fps": round(native_fps if vram_direct_stream else preview_fps, 3),
        "loop_frames": int(round(win_dur * native_fps)) if vram_direct_stream else n_frames,
        "aligned_frame_offset": frame_offset,
        "video_urls": {
            "orig": f"/api/lab/eval-session/{session_id}/orig.mp4",
            "proc": f"/api/lab/eval-session/{session_id}/proc.mp4",
            "diff": f"/api/lab/eval-session/{session_id}/diff.mp4",
            "edges": f"/api/lab/eval-session/{session_id}/edges.mp4",
        },
        "stage_heatmaps": stage_heatmaps,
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
        "color_tone": color_tone,
        "per_frame": per_frame,
        "vs_baseline": vs_baseline,
        "plugin_chain": resolved_chain,
        "plugin_telemetry": plugin_telemetry,
        "total_pixels_modified": total_pixels_modified,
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
