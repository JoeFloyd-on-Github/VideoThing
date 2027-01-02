"""
VidClean VRAM-First Diagnostics Suite:
  1. Content-addressable stream_uid + Perceptual content_fp (video DCT pHash + audio energy fingerprint)
  2. Bitstream Syntax & Container Integrity Report (`syntax`)
  3. Decoded A/V Signal Dropout & Corruption Report (`signal_dropout`)
  4. Multi-BUG Blueprint Report (`bug_blueprint`) with bounding boxes, active intervals & PNG masks

All reports persist to SQLite (`vidclean.db`) AND portable JSON sidecar files alongside local videos.
"""

from __future__ import annotations

import base64
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .db import VidCleanDB
from .gpu_store import GpuVideoStore
from .logo_detect import prepare_bug_hints_for_video  # noqa: F401  (moved; shared with the commercial scan)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sidecar_path(video_path: str, suffix: str) -> Path | None:
    if not video_path or str(video_path).startswith("/proc/"):
        return None
    p = Path(video_path)
    if not p.parent.exists():
        return None
    stem = p.stem
    for pfx in ("_vidclean", "_processed_orig"):
        if stem.endswith(pfx):
            stem = stem[: -len(pfx)]
    return p.parent / f"{stem}.vidclean.{suffix}.json"


def _compute_dct_phash64(bgr: np.ndarray) -> str:
    """Compute a 64-bit 2D-DCT perceptual hash invariant to bitrate, resolution & mild grading."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    dct = cv2.dct(small)
    low = dct[:8, :8].flatten()
    med = float(np.median(low[1:]))  # exclude DC term
    bits = 0
    for i, val in enumerate(low):
        if val > med:
            bits |= 1 << i
    return f"{bits:016x}"


def _is_in_commercial(t: float, commercials: list[dict[str, Any]]) -> bool:
    for c in commercials:
        if float(c.get("start_sec", 0.0)) <= t <= float(c.get("end_sec", 0.0)):
            return True
    return False


def _sample_show_timestamps(
    duration_sec: float,
    commercials: list[dict[str, Any]],
    n_samples: int,
) -> list[float]:
    if duration_sec <= 5.0:
        return [max(0.0, duration_sec * 0.5)]
    margin = min(15.0, duration_sec * 0.03)
    ts_all = np.linspace(margin, max(margin + 1.0, duration_sec - margin), n_samples * 2)
    kept = [float(t) for t in ts_all if not _is_in_commercial(float(t), commercials)]
    if len(kept) < max(8, n_samples // 3):
        kept = [float(t) for t in np.linspace(margin, max(margin + 1.0, duration_sec - margin), n_samples)]
    if len(kept) > n_samples:
        idxs = np.linspace(0, len(kept) - 1, n_samples).astype(int)
        kept = [kept[i] for i in idxs]
    return kept


def _compute_dct_phash64_batch_gpu(frames: list[np.ndarray]) -> list[str]:
    """Compute 64-bit 2D-DCT perceptual hashes in a single batched GPU pass via PyTorch CUDA."""
    if not frames:
        return []
    try:
        import torch
        import torch.nn.functional as F

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable")
        device = torch.device("cuda:0")
        # Upload batch (N, H, W, 3) uint8 -> BT.601 luma (N, 1, H, W) float32 on GPU
        arr = np.stack(frames, axis=0)
        t_bgr = torch.from_numpy(arr).to(device=device, dtype=torch.float32)
        t_y = (0.114 * t_bgr[:, :, :, 0] + 0.587 * t_bgr[:, :, :, 1] + 0.299 * t_bgr[:, :, :, 2])
        # Skip near-black frames (< 20 mean luma)
        means = t_y.mean(dim=(1, 2))
        keep_mask = means >= 20.0
        if not bool(keep_mask.any().item()):
            return []
        t_y = t_y[keep_mask].unsqueeze(1)  # (M, 1, H, W)
        t_32 = F.interpolate(t_y, size=(32, 32), mode="area").squeeze(1)  # (M, 32, 32)
        # Orthonormal 32x32 Type-II DCT basis matrix on GPU
        n = torch.arange(32, device=device, dtype=torch.float32)
        k = n.unsqueeze(1)
        C = torch.cos(np.pi * (n + 0.5) * k / 32.0) * np.sqrt(2.0 / 32.0)
        C[0, :] *= (1.0 / np.sqrt(2.0))
        dct = C @ t_32 @ C.T  # (M, 32, 32)
        low = dct[:, :8, :8].reshape(-1, 64)
        med = low[:, 1:].median(dim=1, keepdim=True).values
        bits = (low > med).to(torch.int64).cpu().numpy()
        out: list[str] = []
        for row in bits:
            val = 0
            for i in range(64):
                if row[i]:
                    val |= 1 << i
            out.append(f"{val:016x}")
        return out
    except Exception:
        return [_compute_dct_phash64(fr) for fr in frames if float(np.mean(fr)) >= 20.0]


def _analyze_video_dropouts_gpu(
    sampled_frames: list[tuple[float, np.ndarray]],
    src_w: int,
    src_h: int,
    duration_sec: float,
) -> list[dict[str, Any]]:
    """Run batched video luma, Laplacian variance, and extreme-chroma dropout checks on GPU CUDA."""
    if len(sampled_frames) < 4:
        return []
    events: list[dict[str, Any]] = []
    try:
        import torch
        import torch.nn.functional as F

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable")
        device = torch.device("cuda:0")
        arr = np.stack([fr for _, fr in sampled_frames], axis=0)  # (N, H, W, 3) uint8 BGR
        t_bgr = torch.from_numpy(arr).to(device=device, dtype=torch.float32)
        b, g, r = t_bgr[:, :, :, 0], t_bgr[:, :, :, 1], t_bgr[:, :, :, 2]
        # ITU-R BT.601 full-range Y, Cr, Cb on GPU
        y = 0.299 * r + 0.587 * g + 0.114 * b
        cr = (r - y) * 0.713
        cb = (b - y) * 0.564
        luma_means = y.mean(dim=(1, 2)).cpu().numpy()

        lap_k = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]], device=device).view(1, 1, 3, 3)
        lap = F.conv2d(y.unsqueeze(1), lap_k, padding=1).squeeze(1)
        lap_vars = lap.var(dim=(1, 2)).cpu().numpy()
        med_lap = float(np.median(lap_vars)) + 1e-3

        extreme = ((cr.abs() > 95.0) | (cb.abs() > 95.0)) & (y > 30.0)
        ext_fracs = extreme.float().mean(dim=(1, 2)).cpu().numpy()

        fh, fw = arr.shape[1], arr.shape[2]
        sx = src_w / float(fw)
        sy = src_h / float(fh)
        for idx, (ts, _) in enumerate(sampled_frames):
            ef = float(ext_fracs[idx])
            if ef > 0.04 and float(lap_vars[idx]) > med_lap * 2.2:
                ext_np = extreme[idx].cpu().numpy()
                ys, xs = np.where(ext_np)
                if len(xs) > 0:
                    bx0, bx1 = int(xs.min()), int(xs.max())
                    by0, by1 = int(ys.min()), int(ys.max())
                    events.append({
                        "id": f"sig_{len(events) + 1}",
                        "start_sec": round(ts, 2),
                        "end_sec": round(min(duration_sec, ts + 0.5), 2),
                        "duration_sec": 0.5,
                        "domain": "video",
                        "kind": "macroblock_corruption",
                        "severity": "high" if ef > 0.12 else "medium",
                        "confidence": round(min(0.98, 0.65 + ef * 2.0), 3),
                        "affected_bbox_px": [int(bx0 * sx), int(by0 * sy), max(16, int((bx1 - bx0) * sx)), max(16, int((by1 - by0) * sy))],
                        "detail": f"Localized chroma/macroblock burst ({ef * 100:.1f}% frame area, high spatial variance) [GPU]",
                        "recommended_action": "mc_frame_reconstruct",
                    })
            if 0 < idx < len(sampled_frames) - 1:
                if luma_means[idx] < 17.5 and luma_means[idx - 1] > 48.0 and luma_means[idx + 1] > 48.0:
                    events.append({
                        "id": f"sig_{len(events) + 1}",
                        "start_sec": round(ts, 2),
                        "end_sec": round(min(duration_sec, ts + 0.4), 2),
                        "duration_sec": 0.4,
                        "domain": "video",
                        "kind": "black_dropout",
                        "severity": "medium",
                        "confidence": 0.84,
                        "affected_bbox_px": [0, 0, src_w, src_h],
                        "detail": f"Abrupt dark frame dropout (Y={luma_means[idx]:.1f} between Y={luma_means[idx-1]:.1f} and Y={luma_means[idx+1]:.1f}) [GPU]",
                        "recommended_action": "inspect",
                    })
        return events
    except Exception:
        return []


def _track_bug_intervals_gpu(
    sampled_frames: list[tuple[float, np.ndarray]],
    hint: dict[str, Any],
    src_w: int,
    src_h: int,
    duration_sec: float,
    store: GpuVideoStore,
    compute_gpu: int = 0,
) -> tuple[list[dict[str, Any]], float, list[bool], str]:
    """
    Correlate a GPU-learned corner BUG template (`mask_vram_key` / `gx_vram_key` / `gy_vram_key`)
    across all sampled frames on GPU CUDA using PyTorch batched Sobel NCC.
    Returns `(intervals, peak_sec, active_flags, mask_png_b64)`.
    """
    hx, hy, hw, hh = int(hint["x"]), int(hint["y"]), int(hint["w"]), int(hint["h"])
    n_pix = hw * hh
    if hw < 16 or hh < 8 or not sampled_frames:
        return [], 0.0, [False] * len(sampled_frames), ""

    def _read_tpl_bytes(vkey: str, fpath: str) -> bytes | None:
        if vkey:
            b = store.vram_blob_read(vkey, device_id=compute_gpu)
            if b:
                return b
        if fpath and Path(fpath).exists():
            return Path(fpath).read_bytes()
        return None

    m_bytes = _read_tpl_bytes(str(hint.get("mask_vram_key") or ""), str(hint.get("mask_path") or ""))
    gx_bytes = _read_tpl_bytes(str(hint.get("gx_vram_key") or ""), str(hint.get("gx_path") or ""))
    gy_bytes = _read_tpl_bytes(str(hint.get("gy_vram_key") or ""), str(hint.get("gy_path") or ""))

    mask_b64 = ""
    if m_bytes and len(m_bytes) == n_pix:
        m_raw = np.frombuffer(m_bytes, dtype=np.uint8).reshape(hh, hw)
        pw = min(320, hw)
        ph = max(16, int(round(hh * (pw / float(max(1, hw))))))
        m_prev = cv2.resize(m_raw, (pw, ph), interpolation=cv2.INTER_AREA)
        ok_p, enc_p = cv2.imencode(".png", m_prev)
        if ok_p:
            mask_b64 = "data:image/png;base64," + base64.b64encode(bytes(enc_p)).decode("ascii")

    corrs = np.zeros(len(sampled_frames), dtype=np.float32)
    if m_bytes and gx_bytes and gy_bytes and len(m_bytes) == n_pix and len(gx_bytes) == n_pix * 4 and len(gy_bytes) == n_pix * 4:
        m_arr = (np.frombuffer(m_bytes, dtype=np.uint8).reshape(hh, hw) > 32).astype(np.float32)
        tgx = np.frombuffer(gx_bytes, dtype=np.float32).reshape(hh, hw) * m_arr
        tgy = np.frombuffer(gy_bytes, dtype=np.float32).reshape(hh, hw) * m_arr

        sh, sw = sampled_frames[0][1].shape[:2]
        sx0 = max(0, min(sw - 1, int(round(hx * sw / float(max(1, src_w))))))
        sy0 = max(0, min(sh - 1, int(round(hy * sh / float(max(1, src_h))))))
        sx1 = max(sx0 + 1, min(sw, int(round((hx + hw) * sw / float(max(1, src_w))))))
        sy1 = max(sy0 + 1, min(sh, int(round((hy + hh) * sh / float(max(1, src_h))))))
        rw, rh = sx1 - sx0, sy1 - sy0

        tgx_s = cv2.resize(tgx, (rw, rh), interpolation=cv2.INTER_AREA)
        tgy_s = cv2.resize(tgy, (rw, rh), interpolation=cv2.INTER_AREA)
        tm_s = (cv2.resize(m_arr, (rw, rh), interpolation=cv2.INTER_AREA) > 0.25).astype(np.float32)

        try:
            import torch
            import torch.nn.functional as F

            if not torch.cuda.is_available():
                raise RuntimeError("CUDA unavailable")
            dev = torch.device(f"cuda:{compute_gpu}")
            crops = np.stack([fr[sy0:sy1, sx0:sx1] for _, fr in sampled_frames], axis=0)
            tb = torch.from_numpy(crops).to(device=dev, dtype=torch.float32)
            ty = (0.114 * tb[:, :, :, 0] + 0.587 * tb[:, :, :, 1] + 0.299 * tb[:, :, :, 2]).unsqueeze(1)
            kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=dev).view(1, 1, 3, 3)
            ky = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]], device=dev).view(1, 1, 3, 3)
            fgx = F.conv2d(ty, kx, padding=1).squeeze(1)
            fgy = F.conv2d(ty, ky, padding=1).squeeze(1)
            t_gx = torch.from_numpy(tgx_s).to(dev)
            t_gy = torch.from_numpy(tgy_s).to(dev)
            t_m = torch.from_numpy(tm_s).to(dev)
            dot = ((fgx * t_gx + fgy * t_gy) * t_m).sum(dim=(1, 2))
            fsq = (((fgx * fgx + fgy * fgy) * t_m).sum(dim=(1, 2))).clamp_min(1e-4)
            tsq = float(((t_gx * t_gx + t_gy * t_gy) * t_m).sum().clamp_min(1e-4).item())
            corrs = (dot / torch.sqrt(fsq * tsq)).clamp(-1.0, 1.0).cpu().numpy()
        except Exception:
            tsq = float(np.sum((tgx_s * tgx_s + tgy_s * tgy_s) * tm_s)) + 1e-4
            for fi, (_, fr) in enumerate(sampled_frames):
                g = cv2.cvtColor(fr[sy0:sy1, sx0:sx1], cv2.COLOR_BGR2GRAY).astype(np.float32)
                fgx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
                fgy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
                dot = float(np.sum((fgx * tgx_s + fgy * tgy_s) * tm_s))
                fsq = float(np.sum((fgx * fgx + fgy * fgy) * tm_s)) + 1e-4
                corrs[fi] = dot / float(np.sqrt(fsq * tsq))

    active_flags = [bool(c >= 0.30) for c in corrs]
    step_sec = duration_sec / max(1, len(sampled_frames))
    intervals: list[dict[str, Any]] = []
    cur_s: float | None = None
    last_on_t = 0.0
    best_iv_c = -1.0
    best_iv_t = 0.0
    for fi, (ts, _) in enumerate(sampled_frames):
        if active_flags[fi]:
            if cur_s is None:
                cur_s = max(0.0, ts - step_sec * 0.5)
                best_iv_c = float(corrs[fi])
                best_iv_t = ts
            elif float(corrs[fi]) > best_iv_c:
                best_iv_c = float(corrs[fi])
                best_iv_t = ts
            last_on_t = ts
        elif cur_s is not None and (ts - last_on_t) > max(20.0, step_sec * 2.0):
            end_t = min(duration_sec, last_on_t + step_sec * 0.5)
            intervals.append({
                "start_sec": round(cur_s, 2),
                "end_sec": round(end_t, 2),
                "peak_sec": round(best_iv_t, 2),
                "duration_sec": round(max(0.1, end_t - cur_s), 2),
            })
            cur_s = None
    if cur_s is not None:
        end_t = min(duration_sec, last_on_t + step_sec * 0.5)
        intervals.append({
            "start_sec": round(cur_s, 2),
            "end_sec": round(end_t, 2),
            "peak_sec": round(best_iv_t, 2),
            "duration_sec": round(max(0.1, end_t - cur_s), 2),
        })
    peak_sec = float(sampled_frames[int(np.argmax(corrs))][0]) if len(corrs) > 0 else 0.0
    if not intervals and float(hint.get("coverage_frac", 0.0)) >= 0.08:
        intervals = [{
            "start_sec": 0.0,
            "end_sec": round(duration_sec, 2),
            "peak_sec": round(peak_sec, 2),
            "duration_sec": round(duration_sec, 2),
        }]
    return intervals, round(peak_sec, 2), active_flags, mask_b64


def _classify_region(cx_norm: float, cy_norm: float, nw: float, nh: float) -> str:
    if nw > 0.42:
        return "banner_top" if cy_norm < 0.5 else "banner_bottom"
    if cy_norm < 0.35:
        if 0.30 <= cx_norm <= 0.70:
            return "top_center"
        return "top_left" if cx_norm < 0.5 else "top_right"
    if cy_norm > 0.65:
        if 0.30 <= cx_norm <= 0.70:
            return "bottom_center"
        return "bottom_left" if cx_norm < 0.5 else "bottom_right"
    return "edge_left" if cx_norm < 0.5 else "edge_right"


def run_diagnostics_suite(
    group_id: str,
    video_path: str,
    db: VidCleanDB,
    *,
    commercials: list[dict[str, Any]] | None = None,
    run_syntax: bool = True,
    run_dropouts: bool = True,
    run_bugs: bool = True,
    save_sidecar_files: bool = True,
) -> dict[str, Any]:
    """
    Execute requested GPU-VRAM diagnostics (zero disk reads!), save fingerprints & reports
    to SQLite (`vidclean.db`), and write portable user-accessible sidecar JSON files.
    """
    t_all0 = time.perf_counter()
    store = GpuVideoStore.instance()
    if not store.available:
        raise RuntimeError("GPU VRAM engine (libvidclean_core.so) is unavailable")

    comm_list = list(commercials or [])
    info = store.ingest_file(video_path)
    handle = int(info["handle"])

    # === 1. Fast Bitstream Syntax Scan + Deterministic `stream_uid` ===
    syntax_report: dict[str, Any] | None = None
    existing_fp = db.get_fingerprint_for_group(group_id, role="source")
    stream_uid = str((existing_fp or {}).get("stream_uid") or "")
    stream_info: dict[str, Any] = {}

    if run_syntax or not stream_uid:
        syntax_report = store.scan_syntax_from_vram(video_path)
        stream_uid = str(syntax_report.get("stream_uid") or "")
        stream_info = dict(syntax_report.get("stream_info") or {})
        syntax_report["generated_at"] = _now_iso()
        if run_syntax:
            sp_path = _sidecar_path(video_path, "syntax") if save_sidecar_files else None
            if sp_path is not None:
                try:
                    sp_path.write_text(json.dumps(syntax_report, indent=2))
                except Exception:
                    sp_path = None
            db.save_diagnostic_report(
                group_id, "syntax", stream_uid,
                summary=syntax_report.get("summary") or {},
                report=syntax_report,
                file_path=str(sp_path) if sp_path else None,
            )

    duration_sec = float(stream_info.get("duration_sec") or (existing_fp or {}).get("duration_sec") or 0.0)
    src_w = int(stream_info.get("width") or (existing_fp or {}).get("width") or 1920)
    src_h = int(stream_info.get("height") or (existing_fp or {}).get("height") or 1080)
    if duration_sec <= 0.0:
        g = db.load_full_group_state(group_id)
        if g and g.get("versions"):
            v0 = g["versions"][0]
            st = v0.get("stream") or (v0.get("analysis") or {}).get("stream") or {}
            duration_sec = float(st.get("duration_sec") or 0.0)
            src_w = int(st.get("width") or src_w)
            src_h = int(st.get("height") or src_h)

    # === 2. Shared GPU-VRAM Frame Sampling for Perceptual `content_fp`, Dropouts & Multi-BUG ===
    need_frames = run_dropouts or run_bugs or not (existing_fp and existing_fp.get("content_fp"))
    video_phashes: list[str] = list((existing_fp or {}).get("video_phashes") or [])
    content_fp = str((existing_fp or {}).get("content_fp") or "")
    audio_fp = str((existing_fp or {}).get("audio_fp") or "")

    sampled_frames: list[tuple[float, np.ndarray]] = []
    if need_frames and duration_sec > 1.0:
        # 64 show-segment landmarks decoded in a SINGLE C++ container/decoder session (~1-2s vs ~75s!)
        sample_ts = _sample_show_timestamps(duration_sec, comm_list, n_samples=64)
        sw, sh = 640, 360
        if hasattr(store, "sample_frames_bgr24"):
            sampled_frames = store.sample_frames_bgr24(handle, sample_ts, width=sw, height=sh)
        if not sampled_frames:
            from concurrent.futures import ThreadPoolExecutor

            def _grab_one(ts: float) -> tuple[float, np.ndarray | None]:
                try:
                    arr = store.extract_video_bgr24(handle, max(0.0, ts - 0.02), 0.14, target_fps=10.0, width=sw, height=sh, compute_gpu=0)
                    if arr is not None and len(arr) > 0:
                        return (ts, arr[0])
                except Exception:
                    pass
                return (ts, None)

            with ThreadPoolExecutor(max_workers=4) as ex:
                for ts, fr in ex.map(_grab_one, sample_ts):
                    if fr is not None:
                        sampled_frames.append((ts, fr))

        # Compute perceptual video pHashes on GPU CUDA (skipping near-black frames)
        if sampled_frames and not video_phashes:
            phashes = _compute_dct_phash64_batch_gpu([fr for _, fr in sampled_frames])
            video_phashes = phashes
            if video_phashes:
                h = hashlib.sha256("|".join(video_phashes).encode("utf-8")).hexdigest()[:24]
                content_fp = f"v1:{h}"

    # Extract compact 4 kHz audio across timeline from GPU VRAM (for audio_fp + audio dropout scan)
    pcm_4k: np.ndarray | None = None
    if (run_dropouts or not audio_fp) and duration_sec > 1.0:
        try:
            pcm_4k = store.extract_audio_f32(handle, 0.0, min(duration_sec, 10800.0), sample_rate=4000)
            if pcm_4k is not None and len(pcm_4k) >= 4000:
                # 128-bin normalized audio energy-delta fingerprint
                n_bins = 128
                bin_len = max(1, len(pcm_4k) // n_bins)
                rms_bins = [
                    float(np.sqrt(np.mean(pcm_4k[i * bin_len : (i + 1) * bin_len] ** 2)))
                    for i in range(n_bins)
                ]
                bits = 0
                for i in range(1, min(65, len(rms_bins))):
                    if rms_bins[i] > rms_bins[i - 1]:
                        bits |= 1 << (i - 1)
                audio_fp = f"a1:{bits:016x}"
        except Exception:
            pcm_4k = None

    # Persist content-addressable fingerprint & find cross-version matches in SQLite
    if stream_uid:
        db.save_fingerprint(
            stream_uid,
            group_id,
            role="source",
            content_fp=content_fp,
            video_phashes=video_phashes,
            audio_fp=audio_fp,
            duration_sec=duration_sec,
            width=src_w,
            height=src_h,
            video_codec=str(stream_info.get("video_codec") or ""),
            audio_codec=str(stream_info.get("audio_codec") or ""),
            file_size_bytes=int(stream_info.get("file_size_bytes") or 0),
        )
    content_matches = db.find_matching_content_versions(stream_uid, video_phashes) if stream_uid and video_phashes else []

    # === 3. Decoded A/V Signal Dropout & Corruption Scanner (`signal_dropout`) ===
    dropout_report: dict[str, Any] | None = None
    if run_dropouts:
        t_d0 = time.perf_counter()
        d_events: list[dict[str, Any]] = []

        # 3a. Video decoded signal corruption checks across sampled frames (GPU CUDA)
        if len(sampled_frames) >= 4:
            gpu_ev = _analyze_video_dropouts_gpu(sampled_frames, src_w, src_h, duration_sec)
            d_events.extend(gpu_ev)

        # 3b. Audio decoded signal dropout & screech/clipping burst checks (full timeline @ 4 kHz!)
        if pcm_4k is not None and len(pcm_4k) >= 4000:
            win_sec = 0.05  # 50 ms windows
            win_n = int(4000 * win_sec)
            n_w = len(pcm_4k) // win_n
            if n_w > 10:
                chunks = pcm_4k[: n_w * win_n].reshape(n_w, win_n)
                rms = np.sqrt(np.mean(chunks * chunks, axis=1) + 1e-12)
                db_rms = 20.0 * np.log10(rms)
                peak = np.max(np.abs(chunks), axis=1)

                # Digital silence dropout: abrupt step-drop to < -58 dBFS for 0.10s..2.5s
                # flanked on BOTH sides by active audio > -34 dBFS (not a commercial fade!)
                silent = db_rms < -58.0
                i = 2
                while i < n_w - 2:
                    if silent[i]:
                        j = i
                        while j < n_w and silent[j]:
                            j += 1
                        dur_s = (j - i) * win_sec
                        if 0.10 <= dur_s <= 2.5:
                            pre_db = float(np.mean(db_rms[max(0, i - 6) : i]))
                            post_db = float(np.mean(db_rms[j : min(n_w, j + 6)]))
                            t_s = i * win_sec
                            if pre_db > -34.0 and post_db > -34.0 and not _is_in_commercial(t_s, comm_list):
                                d_events.append({
                                    "id": f"sig_{len(d_events) + 1}",
                                    "start_sec": round(t_s, 2),
                                    "end_sec": round(j * win_sec, 2),
                                    "duration_sec": round(dur_s, 2),
                                    "domain": "audio",
                                    "kind": "audio_silence_dropout",
                                    "severity": "high" if dur_s >= 0.4 else "medium",
                                    "confidence": 0.88,
                                    "affected_bbox_px": None,
                                    "detail": f"Abrupt {dur_s:.2f}s digital silence dropout inside active audio (pre={pre_db:.1f}dB, post={post_db:.1f}dB)",
                                    "recommended_action": "audio_gap_conceal",
                                })
                        i = j
                    else:
                        i += 1

                # Digital clipping / screech bursts (sustained full-scale >= 0.995 for >= 150ms)
                clipped = (peak >= 0.995) & (db_rms > -6.0)
                i = 0
                while i < n_w:
                    if clipped[i]:
                        j = i
                        while j < n_w and clipped[j]:
                            j += 1
                        dur_s = (j - i) * win_sec
                        t_s = i * win_sec
                        if dur_s >= 0.15 and not _is_in_commercial(t_s, comm_list):
                            d_events.append({
                                "id": f"sig_{len(d_events) + 1}",
                                "start_sec": round(t_s, 2),
                                "end_sec": round(j * win_sec, 2),
                                "duration_sec": round(dur_s, 2),
                                "domain": "audio",
                                "kind": "audio_burst_clipping",
                                "severity": "high" if dur_s >= 0.4 else "medium",
                                "confidence": 0.85,
                                "affected_bbox_px": None,
                                "detail": f"Sustained {dur_s:.2f}s full-scale audio burst/clipping (peak >= 0.995, rms={float(np.max(db_rms[i:j])):.1f}dB)",
                                "recommended_action": "audio_declip_or_mute",
                            })
                        i = j
                    else:
                        i += 1

        d_events.sort(key=lambda e: float(e["start_sec"]))
        for k, ev in enumerate(d_events, start=1):
            ev["id"] = f"sig_{k}"
        hi_d = sum(1 for e in d_events if e["severity"] == "high")
        med_d = sum(1 for e in d_events if e["severity"] == "medium")
        dropout_report = {
            "schema_version": 1,
            "report_type": "signal_dropout",
            "generated_at": _now_iso(),
            "stream_uid": stream_uid,
            "content_fp": content_fp,
            "summary": {
                "status": "clean" if not d_events else ("dropouts_found" if hi_d > 0 else "warnings_found"),
                "total_events": len(d_events),
                "high_severity_count": hi_d,
                "medium_severity_count": med_d,
                "video_events": sum(1 for e in d_events if e["domain"] == "video"),
                "audio_events": sum(1 for e in d_events if e["domain"] == "audio"),
                "frames_inspected": len(sampled_frames),
                "elapsed_sec": round(time.perf_counter() - t_d0, 3),
            },
            "events": d_events,
        }
        dp_path = _sidecar_path(video_path, "dropouts") if save_sidecar_files else None
        if dp_path is not None:
            try:
                dp_path.write_text(json.dumps(dropout_report, indent=2))
            except Exception:
                dp_path = None
        db.save_diagnostic_report(
            group_id, "signal_dropout", stream_uid,
            summary=dropout_report["summary"],
            report=dropout_report,
            file_path=str(dp_path) if dp_path else None,
        )

    # === 4. GPU-VRAM Multi-BUG Blueprint Scanner (`bug_blueprint`) ===
    # Reuses the exact shared CUDA Corner Template Learner (`prepare_bug_hints_for_video` ->
    # `logo_learn_kernels.cu`) + GPU PyTorch Sobel NCC interval tracking, eliminating the old
    # CPU `np.percentile(98.5)` loop that invented fake BUGs on clean movies like HBO's Cocoon!
    bug_report: dict[str, Any] | None = None
    if run_bugs and duration_sec > 2.0:
        from .logo_detect import BUG_DETECT_LIB_VERSION

        t_b0 = time.perf_counter()
        bugs_out: list[dict[str, Any]] = []
        max_simul = 0

        corner_hints = prepare_bug_hints_for_video(video_path, compute_gpu=0, db=db) if duration_sec >= 30.0 else []
        per_frame_active = [0] * max(1, len(sampled_frames))
        for ch in corner_hints:
            hx, hy, hw, hh = int(ch.get("x", 0)), int(ch.get("y", 0)), int(ch.get("w", 0)), int(ch.get("h", 0))
            if hw < 16 or hh < 8:
                continue
            intervals, peak_s, flags, mask_b64 = _track_bug_intervals_gpu(
                sampled_frames, ch, src_w, src_h, duration_sec, store, compute_gpu=0
            )
            for fi, is_on in enumerate(flags):
                if is_on and fi < len(per_frame_active):
                    per_frame_active[fi] += 1
            if not intervals:
                continue

            cx_n = (hx + hw * 0.5) / float(max(1, src_w))
            cy_n = (hy + hh * 0.5) / float(max(1, src_h))
            nw = hw / float(max(1, src_w))
            nh = hh / float(max(1, src_h))
            region = _classify_region(cx_n, cy_n, nw, nh)
            est_alpha = round(float(ch.get("alpha", 0.65)), 2)
            cov_pct = round(min(100.0, 100.0 * float(ch.get("coverage_frac", 0.0))), 1)
            total_on_sec = sum(float(iv.get("duration_sec", 0.0)) for iv in intervals)
            presence_pct = round(max(cov_pct, min(100.0, 100.0 * total_on_sec / max(1.0, duration_sec))), 1)
            deblendable = int(ch.get("deblendable", 0))
            if nw > 0.35:
                cls_name = "promo_banner"
            elif presence_pct < 25.0 and region == "top_left":
                cls_name = "rating_bug"
            elif deblendable == 0 and est_alpha >= 0.72:
                cls_name = "opaque_logo"
            else:
                cls_name = "translucent_watermark"

            bugs_out.append({
                "bug_id": f"bug_{len(bugs_out) + 1}",
                "classification": cls_name,
                "region": region,
                "bbox_px": [hx, hy, hw, hh],
                "bbox_norm": [round(hx / float(max(1, src_w)), 4), round(hy / float(max(1, src_h)), 4), round(nw, 4), round(nh, 4)],
                "estimated_alpha": est_alpha,
                "presence_pct": presence_pct,
                "strength_score": round(min(999.0, 100.0 * est_alpha * (0.5 + 0.5 * float(ch.get("coverage_frac", 0.5)))), 1),
                "mask_png_b64": mask_b64,
                "peak_sec": peak_s,
                "intervals": intervals,
                "lib_version": BUG_DETECT_LIB_VERSION,
                "detector_backend": "cuda_logo_learn_v2",
                "deblendable": deblendable,
            })

        max_simul = max(per_frame_active) if bugs_out and per_frame_active else 0

        # Also run the GPU-VRAM Full-Movie Edge-Rail Banner Scanner across non-commercial show
        # segments so transient lower-third / 1/3-screen banners appear in Tab 2 (`bug_blueprint`)
        # for human review and are immediately available to Processing Lab & Stage 4 remastering!
        banner_count = 0
        if duration_sec >= 30.0 and hasattr(store, "scan_movie_banners_vram"):
            try:
                from .logo_detect import BUG_DETECT_LIB_VERSION

                # Build kept show segments from known commercials (if any)
                keep_segs: list[tuple[float, float]] = []
                if comm_list:
                    cur_t = 0.0
                    for c in sorted(comm_list, key=lambda x: float(x.get("start_sec", 0.0))):
                        cs = float(c.get("start_sec", 0.0))
                        ce = float(c.get("end_sec", 0.0))
                        if cs > cur_t + 10.0:
                            keep_segs.append((cur_t, cs))
                        cur_t = max(cur_t, ce)
                    if duration_sec > cur_t + 10.0:
                        keep_segs.append((cur_t, duration_sec))
                else:
                    keep_segs = [(0.0, duration_sec)]

                b_key = hashlib.sha256(f"diag_ban|{BUG_DETECT_LIB_VERSION}|{video_path}|{stream_uid}".encode("utf-8")).hexdigest()[:16]
                b_dir = Path("/tmp/vidclean_bug_priors") / f"diag_ban_{b_key}"
                b_res = store.scan_movie_banners_vram(handle, keep_segs, str(b_dir), compute_gpu=0, max_candidates=44)
                for b_item in (b_res.get("banners") or []):
                    h = b_item.get("hint") or {}
                    bx, by, bw, bh = int(h.get("x", 0)), int(h.get("y", 0)), int(h.get("w", 0)), int(h.get("h", 0))
                    if bw < 64 or bh < 24:
                        continue
                    peak_s = float(b_item.get("peak_sec", 0.0))
                    iv_s = round(max(0.0, float(b_item.get("start_sec", max(0.0, peak_s - 6.0)))), 2)
                    iv_e = round(min(duration_sec, float(b_item.get("end_sec", min(duration_sec, peak_s + 6.0)))), 2)
                    if iv_e <= iv_s + 0.5:
                        iv_e = round(min(duration_sec, iv_s + 4.0), 2)
                    iv_dur = round(max(1.0, iv_e - iv_s), 2)
                    peak_s = round(peak_s if iv_s <= peak_s <= iv_e else 0.5 * (iv_s + iv_e), 2)

                    b_mask_b64 = ""
                    mp = str(h.get("mask_path") or "")
                    if mp and Path(mp).exists():
                        try:
                            m_raw = np.frombuffer(Path(mp).read_bytes(), dtype=np.uint8).reshape(bh, bw)
                            pw = min(320, bw)
                            ph = max(16, int(round(bh * (pw / float(bw)))))
                            m_prev = cv2.resize(m_raw, (pw, ph), interpolation=cv2.INTER_AREA)
                            ok_p, enc_p = cv2.imencode(".png", m_prev)
                            if ok_p:
                                b_mask_b64 = "data:image/png;base64," + base64.b64encode(bytes(enc_p)).decode("ascii")
                        except Exception:
                            pass

                    bugs_out.append({
                        "bug_id": f"bug_{len(bugs_out) + 1}",
                        "classification": "promo_banner",
                        "region": "banner_bottom",
                        "bbox_px": [bx, by, bw, bh],
                        "bbox_norm": [
                            round(bx / float(max(1, src_w)), 4),
                            round(by / float(max(1, src_h)), 4),
                            round(bw / float(max(1, src_w)), 4),
                            round(bh / float(max(1, src_h)), 4),
                        ],
                        "estimated_alpha": float(h.get("alpha", 0.92)),
                        "presence_pct": round(min(100.0, 100.0 * iv_dur / max(1.0, duration_sec)), 2),
                        "strength_score": round(float(b_item.get("rail_score", 0.9)) * 100.0, 1),
                        "mask_png_b64": b_mask_b64,
                        "peak_sec": peak_s,
                        "intervals": [{"start_sec": iv_s, "end_sec": iv_e, "peak_sec": peak_s, "duration_sec": iv_dur}],
                        "lib_version": BUG_DETECT_LIB_VERSION,
                        "banner_mask_pct": b_item.get("mask_pct"),
                        "hint_paths": {
                            "mask_path": mp,
                            "gx_path": str(h.get("gx_path") or ""),
                            "gy_path": str(h.get("gy_path") or ""),
                        },
                    })
                    banner_count += 1
                    max_simul = max(max_simul, 1)
            except Exception as exc:
                print(f"[diagnostics] GPU banner scan error: {exc}", flush=True)

        bugs_out.sort(key=lambda b: (b["presence_pct"], b["strength_score"]), reverse=True)
        for idx_b, b in enumerate(bugs_out, start=1):
            b["bug_id"] = f"bug_{idx_b}"

        bug_report = {
            "schema_version": 1,
            "report_type": "bug_blueprint",
            "generated_at": _now_iso(),
            "stream_uid": stream_uid,
            "content_fp": content_fp,
            "resolution": [src_w, src_h],
            "summary": {
                "status": "none_detected" if not bugs_out else "bugs_detected",
                "total_bugs": len(bugs_out),
                "banner_count": banner_count,
                "max_simultaneous_bugs": max_simul,
                "regions": sorted({b["region"] for b in bugs_out}),
                "frames_inspected": len(sampled_frames),
                "elapsed_sec": round(time.perf_counter() - t_b0, 3),
            },
            "bugs": bugs_out,
        }
        bp_path = _sidecar_path(video_path, "bugs") if save_sidecar_files else None
        if bp_path is not None:
            try:
                bp_path.write_text(json.dumps(bug_report, indent=2))
            except Exception:
                bp_path = None
        db.save_diagnostic_report(
            group_id, "bug_blueprint", stream_uid,
            summary=bug_report["summary"],
            report=bug_report,
            file_path=str(bp_path) if bp_path else None,
        )

    return {
        "group_id": group_id,
        "stream_uid": stream_uid,
        "content_fp": content_fp,
        "audio_fp": audio_fp,
        "matching_versions": content_matches,
        "elapsed_sec": round(time.perf_counter() - t_all0, 3),
        "reports": db.get_diagnostic_reports(group_id),
    }
