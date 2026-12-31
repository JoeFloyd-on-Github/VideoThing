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

                # Track exact active intervals & best-correlation peak timestamps across sampled frames
                tpl = roi_score
                tpl_norm = float(np.linalg.norm(tpl)) + 1e-6
                active_flags: list[bool] = []
                frame_corrs: list[float] = []
                for fi, (ts, fmag) in enumerate(frame_grads):
                    f_roi = fmag[y0:y1, x0:x1]
                    f_norm = float(np.linalg.norm(f_roi)) + 1e-6
                    corr = float(np.sum(f_roi * tpl) / (f_norm * tpl_norm))
                    is_on = corr >= 0.42
                    active_flags.append(is_on)
                    frame_corrs.append(corr)
                    if is_on:
                        per_frame_active[fi] += 1

                # Convert boolean presence flags into clean active time intervals with true peak_sec
                intervals: list[dict[str, Any]] = []
                step_sec = (duration_sec / max(1, len(frame_grads)))
                cur_s: float | None = None
                last_on_t = 0.0
                best_iv_corr = -1.0
                best_iv_t = 0.0
                for fi, is_on in enumerate(active_flags):
                    t_cur = frame_grads[fi][0]
                    if is_on:
                        if cur_s is None:
                            cur_s = max(0.0, t_cur - step_sec * 0.5)
                            best_iv_corr = frame_corrs[fi]
                            best_iv_t = t_cur
                        elif frame_corrs[fi] > best_iv_corr:
                            best_iv_corr = frame_corrs[fi]
                            best_iv_t = t_cur
                        last_on_t = t_cur
                    else:
                        if cur_s is not None and (t_cur - last_on_t) > max(20.0, step_sec * 2.0):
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
                b_res = store.scan_movie_banners_vram(handle, keep_segs, str(b_dir), compute_gpu=0, max_candidates=28)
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
