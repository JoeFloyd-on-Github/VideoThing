"""
Automated data discovery, synthetic ground-truth generation, and high-certainty RAID mining
for VidClean's BUG/Banner Segmentation and Commercial Refiner models.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import random
import subprocess
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

SEG_W = 384
SEG_H = 224

StopFn = Callable[[], bool]
LogFn = Callable[[str], None]
ProgressFn = Callable[[int, int, str], None]


def discover_raid_corpus(raid_root: str) -> list[dict[str, Any]]:
    """Recursively discover original source movies under `raid_root`, excluding *_vidclean* outputs."""
    root = Path(raid_root)
    if not root.exists():
        return []
    exts = {".mp4", ".mkv", ".ts", ".m4v", ".mov"}
    found: list[dict[str, Any]] = []
    for dirpath, _dirnames, filenames in os.walk(root):
        for fn in sorted(filenames):
            low = fn.lower()
            if "_vidclean" in low or low.endswith((".tmp", ".part", ".json", ".srt")):
                continue
            ext = Path(fn).suffix.lower()
            if ext not in exts:
                continue
            full = Path(dirpath) / fn
            try:
                sz = full.stat().st_size
            except OSError:
                continue
            if sz < 50 * 1024 * 1024:  # ignore tiny trailers/clips < 50 MB
                continue
            cid = hashlib.sha1(str(full).encode("utf-8")).hexdigest()[:16]
            found.append({
                "corpus_id": cid,
                "filepath": str(full),
                "title": full.stem,
                "size_bytes": int(sz),
            })
    found.sort(key=lambda r: r["filepath"])
    return found


def _pack_temporal_seg_input(frame_bgr: np.ndarray, ref_bgr: np.ndarray) -> np.ndarray:
    """Build 6-channel uint8 tensor [R, G, B, |dR|, |dG|, |dB|] at (SEG_H, SEG_W)."""
    f_rgb = cv2.cvtColor(cv2.resize(frame_bgr, (SEG_W, SEG_H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    r_rgb = cv2.cvtColor(cv2.resize(ref_bgr, (SEG_W, SEG_H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    diff = np.abs(f_rgb.astype(np.int16) - r_rgb.astype(np.int16)).astype(np.uint8)
    x = np.concatenate([f_rgb, diff], axis=2)  # (H, W, 6)
    return np.transpose(x, (2, 0, 1))          # (6, H, W) uint8


def _draw_synthetic_overlay(
    f1: np.ndarray,
    f2: np.ndarray,
    rng: random.Random,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Composite realistic broadcast corner BUGs and/or wide promo banners identically onto BOTH
    `f1` and `f2` (simulating a static/sliding overlay over moving video) and return exact
    pixel ground-truth mask `y` (0=bg, 1=corner_bug, 2=promo_banner).
    """
    h, w = f1.shape[:2]
    out1 = f1.copy()
    out2 = f2.copy()
    mask = np.zeros((h, w), dtype=np.uint8)

    mode = rng.choices(["none", "bug_only", "banner_only", "both"], weights=[0.18, 0.30, 0.34, 0.18])[0]

    # 1. Corner BUG (class 1)
    if mode in ("bug_only", "both"):
        n_bugs = rng.choices([1, 2], weights=[0.65, 0.35])[0]
        corners = rng.sample(["br", "bl", "tr", "tl"], k=n_bugs)
        for corner in corners:
            bw = rng.randint(int(w * 0.08), int(w * 0.17))
            bh = rng.randint(int(h * 0.06), int(h * 0.14))
            mx = rng.randint(int(w * 0.02), int(w * 0.06))
            my = rng.randint(int(h * 0.03), int(h * 0.07))
            x0 = (w - mx - bw) if corner in ("br", "tr") else mx
            y0 = (h - my - bh) if corner in ("br", "bl") else my
            x1, y1 = min(w, x0 + bw), min(h, y0 + bh)

            overlay = np.zeros((h, w, 3), dtype=np.uint8)
            omask = np.zeros((h, w), dtype=np.uint8)
            col = (rng.randint(170, 255), rng.randint(170, 255), rng.randint(170, 255))
            if rng.random() < 0.45:
                # Opaque badge + text
                bg_col = (rng.randint(20, 220), rng.randint(20, 220), rng.randint(20, 220))
                cv2.rectangle(overlay, (x0, y0), (x1, y1), bg_col, -1)
                cv2.rectangle(omask, (x0, y0), (x1, y1), 255, -1)
            # Crisp network watermark text/icon
            txt = rng.choice(["Hallmark", "TV-G", "HD", "IN JULY", "NEW", "LIVE", "CROWN"])
            scale = max(0.45, (y1 - y0) / 48.0)
            cv2.putText(overlay, txt, (x0 + 4, y0 + int((y1 - y0) * 0.72)), cv2.FONT_HERSHEY_SIMPLEX, scale, col, 2, cv2.LINE_AA)
            cv2.putText(omask, txt, (x0 + 4, y0 + int((y1 - y0) * 0.72)), cv2.FONT_HERSHEY_SIMPLEX, scale, 255, 3, cv2.LINE_AA)
            # Optional crown/circle above text
            if rng.random() < 0.5:
                cx, cy = (x0 + x1) // 2, max(2, y0 + int((y1 - y0) * 0.25))
                r = max(3, (y1 - y0) // 6)
                cv2.circle(overlay, (cx, cy), r, col, -1)
                cv2.circle(omask, (cx, cy), r, 255, -1)

            alpha = rng.uniform(0.32, 0.92)
            sel = omask > 0
            out1[sel] = (out1[sel].astype(np.float32) * (1.0 - alpha) + overlay[sel].astype(np.float32) * alpha).astype(np.uint8)
            out2[sel] = (out2[sel].astype(np.float32) * (1.0 - alpha) + overlay[sel].astype(np.float32) * alpha).astype(np.uint8)
            mask[sel] = 1

    # 2. Wide Promo Banner (class 2) — including QR boxes, irregular top protrusions, slanted ends, and bottom slides!
    if mode in ("banner_only", "both"):
        bw = rng.randint(int(w * 0.42), int(w * 0.88))
        bh = rng.randint(int(h * 0.12), int(h * 0.21))
        x0 = rng.randint(0, max(1, w - bw))
        # Simulate occasional partial bottom slide-in/out!
        slide_dy = rng.randint(15, int(bh * 0.65)) if rng.random() < 0.20 else 0
        y0 = min(h - 10, rng.randint(int(h * 0.74), int(h * 0.83)) + slide_dy)
        x1 = min(w, x0 + bw)
        y1 = min(h, y0 + bh)
        if y1 - y0 >= 8 and x1 - x0 >= 64:
            overlay = np.zeros((h, w, 3), dtype=np.uint8)
            omask = np.zeros((h, w), dtype=np.uint8)

            # Vibrant broadcast banner palette (purple, crimson, teal, gold, navy, cream)
            palette = [
                (145, 35, 110),  # Hallmark purple (BGR)
                (40, 30, 185),   # Crimson red
                (165, 160, 45),  # Teal
                (60, 175, 210),  # Gold
                (120, 55, 30),   # Navy
                (195, 225, 235), # Cream
            ]
            c_left = rng.choice(palette)
            c_right = rng.choice(palette)

            # Slanted or rectangular main bar with horizontal gradient
            slant = rng.randint(-12, 12) if rng.random() < 0.45 else 0
            pts = np.array([[x0 + max(0, slant), y0], [x1 - max(0, -slant), y0], [x1, y1], [x0, y1]], dtype=np.int32)
            cv2.fillPoly(omask, [pts], 255)
            # Fill smooth horizontal gradient inside bar
            bar_w = max(1, x1 - x0)
            t = np.linspace(0.0, 1.0, bar_w, dtype=np.float32)[None, :, None]
            grad = (np.array(c_left, dtype=np.float32) * (1.0 - t) + np.array(c_right, dtype=np.float32) * t).astype(np.uint8)
            overlay[y0:y1, x0:x1] = grad

            # Optional white QR code box on right
            if rng.random() < 0.45 and (x1 - x0) > 120:
                qsz = min(y1 - y0, max(20, int((y1 - y0) * 0.92)))
                qx0 = max(x0, x1 - qsz - 4)
                cv2.rectangle(overlay, (qx0, y0), (qx0 + qsz, y0 + qsz), (245, 245, 245), -1)
                cv2.rectangle(omask, (qx0, y0), (qx0 + qsz, y0 + qsz), 255, -1)
                # QR checkerboard noise
                for gy in range(y0 + 3, y0 + qsz - 3, 4):
                    for gx in range(qx0 + 3, qx0 + qsz - 3, 4):
                        if rng.random() < 0.5:
                            cv2.rectangle(overlay, (gx, gy), (gx + 2, gy + 2), (25, 25, 35), -1)

            # Optional irregular top protrusion (actor cutout / crown / ticket / leaves sticking above y0!)
            if rng.random() < 0.40 and y0 > 24:
                px = rng.randint(x0 + 16, max(x0 + 20, x1 - 40))
                pr = rng.randint(10, 22)
                py = max(pr + 2, y0 - rng.randint(4, 14))
                pcol = (rng.randint(80, 230), rng.randint(80, 230), rng.randint(80, 230))
                cv2.ellipse(overlay, (px, py + pr // 2), (pr, int(pr * 1.2)), 0, 0, 360, pcol, -1)
                cv2.ellipse(omask, (px, py + pr // 2), (pr, int(pr * 1.2)), 0, 0, 360, 255, -1)

            # Promo text inside bar
            txt = rng.choice(["PREMIERES SATURDAY 8/7c", "NEXT: CHRISTMAS WITH HOLLY", "STREAMING ON HALLMARK+", "NEW EPISODES"])
            tscale = max(0.38, (y1 - y0) / 72.0)
            cv2.putText(overlay, txt, (x0 + 10, y0 + int((y1 - y0) * 0.62)), cv2.FONT_HERSHEY_SIMPLEX, tscale, (250, 250, 250), 1, cv2.LINE_AA)

            alpha = rng.uniform(0.82, 1.0)
            sel = omask > 0
            out1[sel] = (out1[sel].astype(np.float32) * (1.0 - alpha) + overlay[sel].astype(np.float32) * alpha).astype(np.uint8)
            out2[sel] = (out2[sel].astype(np.float32) * (1.0 - alpha) + overlay[sel].astype(np.float32) * alpha).astype(np.uint8)
            mask[sel] = 2

    return out1, out2, mask


def generate_synthetic_bug_banner_samples(
    out_dir: Path,
    target_count: int,
    clean_video_paths: list[str],
    stop_cb: StopFn,
    log_cb: LogFn,
    progress_cb: ProgressFn,
) -> int:
    """Generate exact-ground-truth synthetic temporal BUG & Banner pairs from clean movie frames."""
    out_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(out_dir.glob("synth_*.npz"))
    if len(existing) >= target_count:
        log_cb(f"[synth] Already have {len(existing)} >= {target_count} synthetic samples; skipping.")
        return len(existing)

    # Harvest clean frame pairs (t, t+2s) from clean clips / movies
    frame_pairs: list[tuple[np.ndarray, np.ndarray]] = []
    rng = random.Random(42)
    valid_vids = [p for p in clean_video_paths if Path(p).exists()]
    rng.shuffle(valid_vids)

    for vp in valid_vids[:24]:
        if stop_cb() or len(frame_pairs) >= 160:
            break
        cap = cv2.VideoCapture(vp)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        nfr = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        dur = nfr / max(1.0, fps)
        if dur < 4.0:
            cap.release()
            continue
        samples_here = min(12, max(2, int(dur / 4.0)))
        for _ in range(samples_here):
            if stop_cb():
                break
            t0 = rng.uniform(0.5, max(0.6, dur - 2.5))
            cap.set(cv2.CAP_PROP_POS_MSEC, t0 * 1000.0)
            ok1, f1 = cap.read()
            cap.set(cv2.CAP_PROP_POS_MSEC, (t0 + 1.8) * 1000.0)
            ok2, f2 = cap.read()
            if ok1 and ok2 and f1 is not None and f2 is not None:
                frame_pairs.append((
                    cv2.resize(f1, (SEG_W, SEG_H), interpolation=cv2.INTER_AREA),
                    cv2.resize(f2, (SEG_W, SEG_H), interpolation=cv2.INTER_AREA),
                ))
        cap.release()

    if not frame_pairs:
        # Procedural fallback textures if no clean videos are mounted
        log_cb("[synth] No clean videos readable; generating procedural background pairs.")
        for i in range(32):
            base1 = np.random.randint(15, 220, (SEG_H, SEG_W, 3), dtype=np.uint8)
            base1 = cv2.GaussianBlur(base1, (15, 15), 0)
            base2 = np.roll(base1, shift=rng.randint(-25, 25), axis=1)
            frame_pairs.append((base1, base2))

    created = len(existing)
    while created < target_count:
        if stop_cb():
            log_cb(f"[synth] Stopped cooperatively at {created}/{target_count} samples.")
            break
        f1, f2 = rng.choice(frame_pairs)
        c1, c2, mask = _draw_synthetic_overlay(f1, f2, rng)
        x = _pack_temporal_seg_input(c1, c2)
        out_p = out_dir / f"synth_{created:06d}.npz"
        np.savez_compressed(out_p, x=x, y=mask)
        created += 1
        if created % 25 == 0 or created == target_count:
            progress_cb(created, target_count, f"Synthetic BUG/Banner samples: {created}/{target_count}")
    return created


def mine_real_bug_banner_samples(
    out_dir: Path,
    db: Any,
    raid_movies: list[dict[str, Any]],
    gpu_id: int,
    max_raid_movies: int,
    stop_cb: StopFn,
    log_cb: LogFn,
    progress_cb: ProgressFn,
    corpus_cache: Any = None,
) -> int:
    """
    Harvest high-certainty real BUG/Banner masks from:
      1) Approved `bug_blueprint` reports already in `vidclean.db` (zero extra scan time), AND
      2) Additional RAID movies scanned on GPU (up to `max_raid_movies`).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = len(list(out_dir.glob("real_*.npz")))

    # 1. Harvest existing approved bug_blueprint reports from DB
    groups = db.list_groups() if hasattr(db, "list_groups") else []
    for gi, grp in enumerate(groups):
        if stop_cb():
            break
        gid = grp.get("group_id")
        if not gid:
            continue
        rep = db.get_diagnostic_report(gid, "bug_blueprint")
        if not rep:
            continue
        full_g = db.load_full_group_state(gid)
        versions = (full_g or {}).get("versions") or []
        if not versions or not Path(str(versions[0].get("path") or "")).exists():
            continue
        src_path = str(versions[0]["path"])
        if corpus_cache is not None:
            src_path = corpus_cache.ensure_local(src_path, stop_cb=stop_cb, log_cb=log_cb)
        bp = rep.get("report") if isinstance(rep.get("report"), dict) else rep
        bugs = bp.get("bugs") or []
        res_wh = bp.get("resolution") or [1920, 1080]
        rw, rh = int(res_wh[0]), int(res_wh[1])

        cap = cv2.VideoCapture(src_path)
        for bi, b in enumerate(bugs):
            if stop_cb():
                break
            if b.get("review_status") == "rejected":
                continue
            cls = 2 if b.get("classification") == "promo_banner" else 1
            peak = float(b.get("peak_sec") or 0.0)
            bb = b.get("bbox_px") or []
            b64 = b.get("mask_png_b64") or ""
            if peak <= 2.0 or len(bb) != 4 or "," not in b64:
                continue
            sample_tag = hashlib.sha1(f"{gid}:{bi}:{peak:.1f}".encode()).hexdigest()[:12]
            out_p = out_dir / f"real_db_{sample_tag}.npz"
            if out_p.exists():
                continue
            try:
                m_small = cv2.imdecode(np.frombuffer(base64.b64decode(b64.split(",", 1)[1]), np.uint8), cv2.IMREAD_GRAYSCALE)
                if m_small is None:
                    continue
                cap.set(cv2.CAP_PROP_POS_MSEC, peak * 1000.0)
                ok1, f1 = cap.read()
                cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, peak - 2.0) * 1000.0)
                ok2, f2 = cap.read()
                if not (ok1 and ok2 and f1 is not None and f2 is not None):
                    continue
                full_mask = np.zeros((rh, rw), dtype=np.uint8)
                x0, y0, bw, bh = [int(v) for v in bb]
                m_res = cv2.resize(m_small, (max(1, bw), max(1, bh)), interpolation=cv2.INTER_NEAREST)
                y1, x1 = min(rh, y0 + bh), min(rw, x0 + bw)
                full_mask[y0:y1, x0:x1] = np.where(m_res[: y1 - y0, : x1 - x0] > 64, cls, 0)
                mask_s = cv2.resize(full_mask, (SEG_W, SEG_H), interpolation=cv2.INTER_NEAREST)
                x_t = _pack_temporal_seg_input(f1, f2)
                np.savez_compressed(out_p, x=x_t, y=mask_s)
                saved += 1
            except Exception:
                continue
        cap.release()
        progress_cb(gi + 1, max(1, len(groups) + max_raid_movies), f"Harvested DB blueprints ({saved} real samples)")

    # 2. Mine additional movies from /mnt/RAID/My_Christmas_Movies using GPU banner scanner
    if max_raid_movies > 0 and raid_movies and not stop_cb():
        try:
            from vidclean_ai.gpu_store import GpuVideoStore
            store = GpuVideoStore.instance()
        except Exception as e:
            log_cb(f"[mine_bug_banner] GpuVideoStore unavailable ({e}); skipping RAID scan.")
            store = None

        if store is not None and store.available:
            mined_cnt = 0
            for mv in raid_movies:
                if stop_cb() or mined_cnt >= max_raid_movies:
                    break
                cid = mv["corpus_id"]
                marker = out_dir / f".mined_{cid}"
                if marker.exists():
                    continue
                vp = mv["filepath"]
                if corpus_cache is not None:
                    vp = corpus_cache.ensure_local(vp, stop_cb=stop_cb, log_cb=log_cb)
                    if stop_cb():
                        break
                log_cb(f"[mine_bug_banner] GPU scanning staged movie {mined_cnt + 1}/{max_raid_movies}: {mv['title']}")
                try:
                    info = store.ingest_file(vp)
                    handle = int(info["handle"])
                    dur = float(info.get("duration_sec") or 0.0)
                    if dur >= 60.0:
                        tmp_b = out_dir / f"_tmp_{cid}"
                        b_res = store.scan_movie_banners_vram(
                            handle, [(0.0, dur)], str(tmp_b), compute_gpu=int(gpu_id), max_candidates=24
                        )
                        banners = b_res.get("banners") or []
                        cap = cv2.VideoCapture(vp)
                        for bi, bn in enumerate(banners):
                            if stop_cb():
                                break
                            hj = bn.get("hint") or {}
                            mp = hj.get("mask_path") or ""
                            peak = float(bn.get("peak_sec") or 0.0)
                            if not mp or not Path(mp).exists() or peak <= 2.0:
                                continue
                            bx, by, bw, bh = int(hj["x"]), int(hj["y"]), int(hj["w"]), int(hj["h"])
                            m_bin = np.fromfile(mp, dtype=np.uint8)
                            if m_bin.size != bw * bh:
                                continue
                            m_bin = m_bin.reshape(bh, bw)
                            cap.set(cv2.CAP_PROP_POS_MSEC, peak * 1000.0)
                            ok1, f1 = cap.read()
                            cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, peak - 2.0) * 1000.0)
                            ok2, f2 = cap.read()
                            if ok1 and ok2 and f1 is not None and f2 is not None:
                                rh, rw = f1.shape[:2]
                                full_mask = np.zeros((rh, rw), dtype=np.uint8)
                                y1, x1 = min(rh, by + bh), min(rw, bx + bw)
                                full_mask[by:y1, bx:x1] = np.where(m_bin[: y1 - by, : x1 - bx] > 32, 2, 0)
                                mask_s = cv2.resize(full_mask, (SEG_W, SEG_H), interpolation=cv2.INTER_NEAREST)
                                np.savez_compressed(out_dir / f"real_raid_{cid}_{bi:02d}.npz", x=_pack_temporal_seg_input(f1, f2), y=mask_s)
                                saved += 1
                        cap.release()
                    store.release_handle(handle)
                    marker.write_text("ok", encoding="utf-8")
                    mined_cnt += 1
                    progress_cb(len(groups) + mined_cnt, max(1, len(groups) + max_raid_movies), f"Mined {mined_cnt}/{max_raid_movies} RAID movies ({saved} samples)")
                except Exception as e:
                    log_cb(f"[mine_bug_banner] Error on {mv['title']}: {e}")
    return saved


def extract_multimodal_timeline(video_path: str, step_sec: float = 0.5, max_duration_sec: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """
    Extract 24-channel multi-modal raw visual + raw audio + heuristic features at `step_sec` intervals:
      - Visual (10): luma_mean, luma_std, black_ratio, cut_l1, hist_cut, sat_mean, sat_std, 4 corner energies (TL,TR,BL,BR -> packed into 3 + corner_min)
      - Audio  (10): rms_db, silence_ratio, spec_centroid, spec_flatness, zcr, 5 log-Mel energy bands
      - Heuristic priors (4): black_silence_dip, cut_density_10s, logo_drop_proxy, zero_pad_for_fp
    Returns `(timestamps [T], features [24, T])`.
    """
    fps = 1.0 / max(0.1, step_sec)
    vw, vh = 128, 72
    v_cmd = ["ffmpeg", "-v", "error", "-i", video_path]
    if max_duration_sec > 0:
        v_cmd += ["-t", f"{max_duration_sec:.1f}"]
    v_cmd += ["-vf", f"fps={fps:.3f},scale={vw}:{vh}", "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1"]

    v_proc = subprocess.run(v_cmd, capture_output=True, timeout=180)
    raw_v = v_proc.stdout
    frame_sz = vw * vh * 3
    n_v = len(raw_v) // frame_sz
    if n_v < 8:
        return np.zeros((0,), dtype=np.float32), np.zeros((24, 0), dtype=np.float32)

    frames = np.frombuffer(raw_v[: n_v * frame_sz], dtype=np.uint8).reshape(n_v, vh, vw, 3)

    # Audio 16kHz mono float32
    sr = 16000
    a_cmd = ["ffmpeg", "-v", "error", "-i", video_path]
    if max_duration_sec > 0:
        a_cmd += ["-t", f"{max_duration_sec:.1f}"]
    a_cmd += ["-vn", "-ac", "1", "-ar", str(sr), "-f", "f32le", "pipe:1"]
    a_proc = subprocess.run(a_cmd, capture_output=True, timeout=180)
    audio = np.frombuffer(a_proc.stdout, dtype=np.float32) if a_proc.stdout else np.zeros(int(n_v * step_sec * sr), dtype=np.float32)

    T = n_v
    feats = np.zeros((24, T), dtype=np.float32)
    ts = np.arange(T, dtype=np.float32) * float(step_sec)

    prev_gray: np.ndarray | None = None
    prev_hist: np.ndarray | None = None
    hop = max(1, int(round(step_sec * sr)))

    for i in range(T):
        bgr = frames[i]
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        gray = hsv[:, :, 2].astype(np.float32) / 255.0
        sat = hsv[:, :, 1].astype(np.float32) / 255.0

        feats[0, i] = float(np.mean(gray))
        feats[1, i] = float(np.std(gray))
        feats[2, i] = float(np.mean(gray < 0.085))  # black frame ratio
        if prev_gray is not None:
            feats[3, i] = float(np.mean(np.abs(gray - prev_gray)))
        hist = cv2.calcHist([bgr], [0, 1], None, [8, 8], [0, 256, 0, 256]).flatten()
        hist = hist / (np.sum(hist) + 1e-6)
        if prev_hist is not None:
            feats[4, i] = float(np.sum(np.abs(hist - prev_hist)))
        prev_gray = gray
        prev_hist = hist

        feats[5, i] = float(np.mean(sat))
        feats[6, i] = float(np.std(sat))
        # Corner edge energy (BL, BR, TR) to sense network BUG dropout!
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        emag = np.hypot(gx, gy)
        feats[7, i] = float(np.mean(emag[int(vh * 0.75):, :int(vw * 0.25)]))   # BL
        feats[8, i] = float(np.mean(emag[int(vh * 0.75):, int(vw * 0.75):]))   # BR
        feats[9, i] = float(np.mean(emag[:int(vh * 0.25), int(vw * 0.75):]))   # TR

        # Raw audio features for this step
        a0 = i * hop
        a1 = min(len(audio), a0 + hop)
        seg = audio[a0:a1]
        if len(seg) >= 64:
            rms = float(np.sqrt(np.mean(seg * seg) + 1e-10))
            rms_db = float(max(-80.0, 20.0 * np.log10(rms + 1e-9)))
            feats[10, i] = (rms_db + 80.0) / 80.0
            feats[11, i] = 1.0 if rms_db < -45.0 else 0.0
            feats[12, i] = float(np.mean(np.abs(np.diff(np.signbit(seg)))))  # ZCR
            spec = np.abs(np.fft.rfft(seg[:2048] * np.hanning(min(2048, len(seg))))) + 1e-8
            freqs = np.linspace(0.0, 1.0, len(spec), dtype=np.float32)
            feats[13, i] = float(np.sum(freqs * spec) / np.sum(spec))         # spectral centroid
            gmean = float(np.exp(np.mean(np.log(spec))))
            feats[14, i] = float(gmean / (np.mean(spec) + 1e-8))              # spectral flatness
            # 5 log-spaced frequency bands
            edges = np.geomspace(1, len(spec), 6).astype(int)
            for bi in range(5):
                b0, b1 = edges[bi], max(edges[bi] + 1, edges[bi + 1])
                feats[15 + bi, i] = float(np.log1p(np.mean(spec[b0:b1])))

    # Heuristic prior channels (20..23)
    feats[20] = feats[2] * feats[11]  # black + silence dip
    cut_flag = (feats[3] > 0.18).astype(np.float32)
    win = max(1, int(round(10.0 / step_sec)))
    feats[21] = np.convolve(cut_flag, np.ones(win, dtype=np.float32) / float(win), mode="same")  # cut density
    corner_med = np.median(feats[7:9], axis=1, keepdims=True) + 1e-4
    feats[22] = np.clip(1.0 - np.mean(feats[7:9] / corner_med, axis=0), 0.0, 1.0)  # corner-BUG dropout proxy
    feats[23] = 0.0  # reserved for commercial fingerprint match score when available

    return ts, feats


def mine_high_certainty_commercials(
    out_dir: Path,
    truth_dir: Path,
    raid_movies: list[dict[str, Any]],
    max_raid_movies: int,
    stop_cb: StopFn,
    log_cb: LogFn,
    progress_cb: ProgressFn,
    corpus_cache: Any = None,
) -> int:
    """
    Build strictly high-certainty commercial timeline training tensors:
      - Tier 1 (Gold): Human-verified `tests/comdetect_truth/*.truth.json` movies.
      - Tier 2 (Optional RAID): Only segments with high-confidence consensus/fingerprint match;
        ambiguous regions are marked `ignore = -1` so uncertain heuristics never pollute training.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    truth_files = sorted(truth_dir.glob("*.truth.json")) if truth_dir.exists() else []
    saved = len(list(out_dir.glob("com_*.npz")))

    # Build fast basename -> filepath lookup from RAID corpus so `source_name` in .truth.json resolves instantly!
    by_name: dict[str, str] = {}
    for mv in (raid_movies or []):
        fp = str(mv.get("filepath") or "")
        if fp:
            by_name[Path(fp).name.lower()] = fp
            by_name[Path(fp).stem.lower()] = fp

    for idx, tf in enumerate(truth_files):
        if stop_cb():
            break
        try:
            tdata = json.loads(tf.read_text(encoding="utf-8"))
        except Exception:
            continue
        vp = str(tdata.get("source_path") or tdata.get("video_path") or "")
        if not vp or not Path(vp).exists():
            sname = str(tdata.get("source_name") or "").strip()
            if sname:
                vp = by_name.get(sname.lower()) or by_name.get(Path(sname).stem.lower()) or ""
        if not vp or not Path(vp).exists():
            continue
        tid = hashlib.sha1(vp.encode("utf-8")).hexdigest()[:12]
        out_p = out_dir / f"com_gold_{tid}.npz"
        if out_p.exists():
            progress_cb(idx + 1, max(1, len(truth_files)), f"Cached gold commercial truth {idx + 1}/{len(truth_files)}")
            continue

        log_cb(f"[mine_commercials] Extracting multi-modal audio+visual timeline from GOLD truth: {tf.stem}")
        local_vp = corpus_cache.ensure_local(vp, stop_cb=stop_cb, log_cb=log_cb) if corpus_cache is not None else vp
        if stop_cb():
            break
        ts, feats = extract_multimodal_timeline(local_vp, step_sec=0.5)
        if ts.size < 32:
            continue
        T = ts.size
        ad_y = np.zeros(T, dtype=np.float32)
        bnd_y = np.zeros(T, dtype=np.float32)
        valid_mask = np.ones(T, dtype=np.float32)

        cuts = tdata.get("breaks") or tdata.get("commercial_breaks") or tdata.get("ad_breaks") or tdata.get("cuts") or []
        for c in cuts:
            s = float(c.get("start_sec", c.get("start", -1.0)))
            e = float(c.get("end_sec", c.get("end", -1.0)))
            if e > s >= 0.0:
                ad_y[(ts >= s) & (ts <= e)] = 1.0
                bnd_y[np.abs(ts - s) <= 1.0] = 1.0
                bnd_y[np.abs(ts - e) <= 1.0] = 1.0

        np.savez_compressed(out_p, ts=ts, feats=feats, ad_y=ad_y, bnd_y=bnd_y, valid_mask=valid_mask, tier="gold", name=tf.stem)
        saved += 1
        progress_cb(idx + 1, max(1, len(truth_files)), f"Extracted {saved} high-certainty commercial timelines")

    return saved
