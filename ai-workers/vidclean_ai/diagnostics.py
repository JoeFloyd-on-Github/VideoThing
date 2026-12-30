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


def _classify_region(cx_norm: float, cy_norm: float, nw: float, nh: float) -> str:
    if nw > 0.42:
        return "banner_top" if cy_norm < 0.5 else "banner_bottom"
    if cy_norm < 0.35:
        return "top_left" if cx_norm < 0.5 else "top_right"
    if cy_norm > 0.65:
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
        from concurrent.futures import ThreadPoolExecutor

        # 64 show-segment landmarks decoded in 4-way parallel via NVDEC in GPU VRAM (~10-15s total!)
        sample_ts = _sample_show_timestamps(duration_sec, comm_list, n_samples=64)
        sw, sh = 640, 360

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

        # Compute perceptual video pHashes (skipping near-black frames)
        if sampled_frames and not video_phashes:
            phashes: list[str] = []
            for _, fr in sampled_frames:
                if float(np.mean(fr)) >= 20.0:
                    phashes.append(_compute_dct_phash64(fr))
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

        # 3a. Video decoded signal corruption checks across sampled frames
        if len(sampled_frames) >= 4:
            luma_means = [float(np.mean(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY))) for _, f in sampled_frames]
            lap_vars = [float(cv2.Laplacian(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), cv2.CV_32F).var()) for _, f in sampled_frames]
            med_lap = float(np.median(lap_vars)) + 1e-3

            for idx, (ts, fr) in enumerate(sampled_frames):
                # Check localized macroblock / green-magenta chroma explosion (YCrCb extreme chroma clusters)
                ycrcb = cv2.cvtColor(fr, cv2.COLOR_BGR2YCrCb)
                cr = ycrcb[:, :, 1].astype(np.int16) - 128
                cb = ycrcb[:, :, 2].astype(np.int16) - 128
                # Extreme illegal-broadcast chroma burst (classic green/magenta macroblock corruption)
                extreme_mask = ((np.abs(cr) > 95) | (np.abs(cb) > 95)) & (ycrcb[:, :, 0] > 30)
                ext_frac = float(np.mean(extreme_mask))
                if ext_frac > 0.04 and lap_vars[idx] > med_lap * 2.2:
                    ys, xs = np.where(extreme_mask)
                    bx0, bx1 = int(xs.min()), int(xs.max())
                    by0, by1 = int(ys.min()), int(ys.max())
                    sx = src_w / float(fr.shape[1])
                    sy = src_h / float(fr.shape[0])
                    d_events.append({
                        "id": f"sig_{len(d_events) + 1}",
                        "start_sec": round(ts, 2),
                        "end_sec": round(min(duration_sec, ts + 0.5), 2),
                        "duration_sec": 0.5,
                        "domain": "video",
                        "kind": "macroblock_corruption",
                        "severity": "high" if ext_frac > 0.12 else "medium",
                        "confidence": round(min(0.98, 0.65 + ext_frac * 2.0), 3),
                        "affected_bbox_px": [int(bx0 * sx), int(by0 * sy), max(16, int((bx1 - bx0) * sx)), max(16, int((by1 - by0) * sy))],
                        "detail": f"Localized chroma/macroblock burst ({ext_frac * 100:.1f}% frame area, high spatial variance)",
                        "recommended_action": "mc_frame_reconstruct",
                    })

                # Check sudden isolated black dropout (flanked by bright neighbors)
                if 0 < idx < len(sampled_frames) - 1:
                    if luma_means[idx] < 17.5 and luma_means[idx - 1] > 48.0 and luma_means[idx + 1] > 48.0:
                        d_events.append({
                            "id": f"sig_{len(d_events) + 1}",
                            "start_sec": round(ts, 2),
                            "end_sec": round(min(duration_sec, ts + 0.4), 2),
                            "duration_sec": 0.4,
                            "domain": "video",
                            "kind": "black_dropout",
                            "severity": "medium",
                            "confidence": 0.84,
                            "affected_bbox_px": [0, 0, src_w, src_h],
                            "detail": f"Abrupt dark frame dropout (Y={luma_means[idx]:.1f} between Y={luma_means[idx-1]:.1f} and Y={luma_means[idx+1]:.1f})",
                            "recommended_action": "inspect",
                        })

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

    # === 4. Multi-BUG Blueprint Scanner (`bug_blueprint`) ===
    bug_report: dict[str, Any] | None = None
    if run_bugs and len(sampled_frames) >= 10:
        t_b0 = time.perf_counter()
        sh, sw = sampled_frames[0][1].shape[:2]

        # Build temporal gradient persistence & edge-stability maps across show frames
        gx_acc = np.zeros((sh, sw), dtype=np.float32)
        gy_acc = np.zeros((sh, sw), dtype=np.float32)
        mag_acc = np.zeros((sh, sw), dtype=np.float32)
        luma_acc = np.zeros((sh, sw), dtype=np.float32)
        frame_grads: list[tuple[float, np.ndarray]] = []

        valid_cnt = 0
        for ts, fr in sampled_frames:
            gray = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY).astype(np.float32)
            if float(np.mean(gray)) < 18.0:
                continue
            gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
            mag = np.sqrt(gx * gx + gy * gy)
            gx_acc += gx
            gy_acc += gy
            mag_acc += mag
            luma_acc += gray
            frame_grads.append((ts, mag))
            valid_cnt += 1

        bugs_out: list[dict[str, Any]] = []
        max_simul = 0

        if valid_cnt >= 8:
            # Directional edge persistence = |mean(∇I)| / (mean(|∇I|) + eps) * mean(|∇I|)
            # Moving background edges cancel in signed mean(∇I); static network BUGs reinforce!
            mean_gx = gx_acc / valid_cnt
            mean_gy = gy_acc / valid_cnt
            mean_mag = mag_acc / valid_cnt
            mean_luma = luma_acc / valid_cnt
            signed_mag = np.sqrt(mean_gx * mean_gx + mean_gy * mean_gy)
            consistency = signed_mag / (mean_mag + 8.0)
            persist_score = signed_mag * consistency

            # Restrict search to border/corner perimeter zones (outer 22% top/bottom, 26% left/right)
            perim_mask = np.zeros((sh, sw), dtype=np.uint8)
            bh = max(16, int(sh * 0.24))
            bw = max(24, int(sw * 0.28))
            perim_mask[:bh, :] = 1
            perim_mask[sh - bh :, :] = 1
            perim_mask[:, :bw] = 1
            perim_mask[:, sw - bw :] = 1
            # Ignore 4px outer overscan border (pillarbox/letterbox edge lines)
            perim_mask[:5, :] = 0
            perim_mask[sh - 5 :, :] = 0
            perim_mask[:, :5] = 0
            perim_mask[:, sw - 5 :] = 0

            # Adaptive threshold for static overlay edges
            masked_scores = persist_score * perim_mask
            thr = max(14.0, float(np.percentile(masked_scores[perim_mask > 0], 98.5)))
            bin_mask = ((masked_scores >= thr) & (consistency >= 0.42)).astype(np.uint8)

            # Dilate slightly to merge individual letters/icon strokes of the same BUG into one cluster
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 11))
            clustered = cv2.morphologyEx(bin_mask, cv2.MORPH_CLOSE, kernel)
            clustered = cv2.dilate(clustered, cv2.getStructuringElement(cv2.MORPH_RECT, (7, 5)), iterations=1)

            num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(clustered, connectivity=8)

            sx = src_w / float(sw)
            sy = src_h / float(sh)

            # Track per-frame active BUG count for `max_simultaneous_bugs`
            per_frame_active = [0] * len(frame_grads)

            for lbl in range(1, num_labels):
                x, y, w, h, area = [int(v) for v in stats[lbl]]
                if w < 14 or h < 8 or area < 140:
                    continue
                if w > int(sw * 0.55) or h > int(sh * 0.24):
                    continue  # ignore full-width letterbox bars

                # Extract template & mask inside bbox
                pad = 4
                x0, y0 = max(0, x - pad), max(0, y - pad)
                x1, y1 = min(sw, x + w + pad), min(sh, y + h + pad)
                roi_score = persist_score[y0:y1, x0:x1]
                roi_cons = consistency[y0:y1, x0:x1]
                roi_luma = mean_luma[y0:y1, x0:x1]
                peak_score = float(np.max(roi_score))
                if peak_score < 16.0:
                    continue

                # Build clean 0..255 alpha/edge mask PNG for future BUG removal plugin
                norm_m = np.clip((roi_score / max(peak_score, 1.0)) * 255.0, 0, 255).astype(np.uint8)
                ok_png, enc_png = cv2.imencode(".png", norm_m)
                mask_b64 = ("data:image/png;base64," + base64.b64encode(bytes(enc_png)).decode("ascii")) if ok_png else ""

                # Track exact active intervals across all sampled frames via template edge correlation
                tpl = roi_score
                tpl_norm = float(np.linalg.norm(tpl)) + 1e-6
                active_flags: list[bool] = []
                for fi, (ts, fmag) in enumerate(frame_grads):
                    f_roi = fmag[y0:y1, x0:x1]
                    f_norm = float(np.linalg.norm(f_roi)) + 1e-6
                    corr = float(np.sum(f_roi * tpl) / (f_norm * tpl_norm))
                    is_on = corr >= 0.42
                    active_flags.append(is_on)
                    if is_on:
                        per_frame_active[fi] += 1

                # Convert boolean presence flags into clean active time intervals
                intervals: list[dict[str, Any]] = []
                step_sec = (duration_sec / max(1, len(frame_grads)))
                cur_s: float | None = None
                last_on_t = 0.0
                for fi, is_on in enumerate(active_flags):
                    t_cur = frame_grads[fi][0]
                    if is_on:
                        if cur_s is None:
                            cur_s = max(0.0, t_cur - step_sec * 0.5)
                        last_on_t = t_cur
                    else:
                        if cur_s is not None and (t_cur - last_on_t) > max(20.0, step_sec * 2.0):
                            end_t = min(duration_sec, last_on_t + step_sec * 0.5)
                            intervals.append({
                                "start_sec": round(cur_s, 2),
                                "end_sec": round(end_t, 2),
                                "duration_sec": round(max(0.1, end_t - cur_s), 2),
                            })
                            cur_s = None
                if cur_s is not None:
                    end_t = min(duration_sec, last_on_t + step_sec * 0.5)
                    intervals.append({
                        "start_sec": round(cur_s, 2),
                        "end_sec": round(end_t, 2),
                        "duration_sec": round(max(0.1, end_t - cur_s), 2),
                    })

                if not intervals:
                    continue

                cx_n = (x0 + x1) * 0.5 / float(sw)
                cy_n = (y0 + y1) * 0.5 / float(sh)
                nw = (x1 - x0) / float(sw)
                nh = (y1 - y0) / float(sh)
                region = _classify_region(cx_n, cy_n, nw, nh)
                est_alpha = round(float(np.clip(np.mean(roi_cons[roi_score >= thr * 0.6]), 0.15, 0.98)), 2)
                mean_y_bug = float(np.mean(roi_luma[roi_score >= thr * 0.6]))
                total_on_sec = sum(iv["duration_sec"] for iv in intervals)
                presence_pct = round(min(100.0, 100.0 * total_on_sec / max(1.0, duration_sec)), 1)

                if nw > 0.35:
                    cls_name = "promo_banner"
                elif presence_pct < 25.0 and region == "top_left":
                    cls_name = "rating_bug"
                elif est_alpha >= 0.78 and mean_y_bug > 150.0:
                    cls_name = "opaque_logo"
                else:
                    cls_name = "translucent_watermark"

                bugs_out.append({
                    "bug_id": f"bug_{len(bugs_out) + 1}",
                    "classification": cls_name,
                    "region": region,
                    "bbox_px": [int(x0 * sx), int(y0 * sy), int((x1 - x0) * sx), int((y1 - y0) * sy)],
                    "bbox_norm": [round(x0 / sw, 4), round(y0 / sh, 4), round(nw, 4), round(nh, 4)],
                    "estimated_alpha": est_alpha,
                    "presence_pct": presence_pct,
                    "strength_score": round(peak_score, 1),
                    "mask_png_b64": mask_b64,
                    "intervals": intervals,
                })

            max_simul = max(per_frame_active) if per_frame_active else 0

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


def prepare_bug_hints_for_video(
    video_path: str,
    bug_blueprint: dict[str, Any] | None = None,
    compute_gpu: int = 0,
) -> list[dict[str, Any]]:
    """
    Build (and cache) full-native-resolution pixel-exact stroke priors & signed-gradient
    templates for `bug_removal@1.0.0` purely from GPU VRAM frames.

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

    cache_key_src = f"v13|{video_path}|{size_bytes}|{approved_boxes}"
    cache_key = hashlib.sha256(cache_key_src.encode("utf-8")).hexdigest()[:20]
    cache_dir = Path("/tmp/vidclean_bug_priors") / cache_key
    hints_json_path = cache_dir / "hints.json"

    if hints_json_path.exists():
        try:
            cached = json.loads(hints_json_path.read_text())
            if isinstance(cached, list) and all(
                Path(h["mask_path"]).exists() and Path(h["gx_path"]).exists() and Path(h["gy_path"]).exists()
                for h in cached
            ):
                return cached
        except Exception:
            pass

    # Probe stream dimensions & duration from VRAM via fast syntax scan header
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

    cache_dir.mkdir(parents=True, exist_ok=True)
    hints_out: list[dict[str, Any]] = []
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
        for pass_k in range(3):
            if len(rem_indices) < 3 or len(hints_out) >= 10:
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
            for ci in range(len(rem_indices)):
                nbrs = [ci] + [cj for cj in range(len(rem_indices)) if sim[ci, cj] >= 0.42]
                if len(nbrs) > len(best_cluster):
                    best_cluster = nbrs
            if len(best_cluster) < (4 if pass_k == 0 else 3):
                break
            work_indices = [rem_indices[ci] for ci in best_cluster]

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

            min_persist = 14.0 if pass_k == 0 else 16.0
            min_cons = 0.44 if pass_k == 0 else 0.48
            min_agree = 0.55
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
                break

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
                break

            tx0 = max(0, int(xs.min()) - 12)
            ty0 = max(0, int(ys.min()) - 12)
            tx1 = min(rw, int(xs.max()) + 13)
            ty1 = min(rh, int(ys.max()) + 13)
            tw, th = tx1 - tx0, ty1 - ty0

            sub_mask = np.ascontiguousarray(clean_mask[ty0:ty1, tx0:tx1], dtype=np.uint8)
            sub_gx = np.ascontiguousarray(mgx[ty0:ty1, tx0:tx1], dtype=np.float32)
            sub_gy = np.ascontiguousarray(mgy[ty0:ty1, tx0:tx1], dtype=np.float32)

            # Remove ONLY this cluster's frames (and frames matching this exact template at corr >= 0.58)
            # so overlapping secondary promos stay in `off_frames_k` for the next pass!
            work_set = set(work_indices)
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
                if corr_f >= 0.58:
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

            tag = f"{idx_r}_{pass_k}"
            m_path = cache_dir / f"mask_{tag}.bin"
            gx_path = cache_dir / f"gx_{tag}.bin"
            gy_path = cache_dir / f"gy_{tag}.bin"
            s_path = cache_dir / f"s_{tag}.bin"
            cy_path = cache_dir / f"cy_{tag}.bin"
            m_path.write_bytes(sub_mask.tobytes())
            gx_path.write_bytes(sub_gx.tobytes())
            gy_path.write_bytes(sub_gy.tobytes())
            s_path.write_bytes(np.ascontiguousarray(s_map, dtype=np.float32).tobytes())
            cy_path.write_bytes(np.ascontiguousarray(cy_map, dtype=np.float32).tobytes())

            hints_out.append({
                "x": int(rx + tx0),
                "y": int(ry + ty0),
                "w": int(tw),
                "h": int(th),
                "alpha": round(est_alpha, 3),
                "deblendable": deblendable,
                "mask_path": str(m_path),
                "gx_path": str(gx_path),
                "gy_path": str(gy_path),
                "s_path": str(s_path),
                "cy_path": str(cy_path),
            })
            rem_indices = off_frames_k

    try:
        hints_json_path.write_text(json.dumps(hints_out, indent=2))
    except Exception:
        pass
    return hints_out
