#!/usr/bin/env python3
"""
Library-Wide Deinterlacing & BUG/Banner Regression Clip Miner.

Scans all non-vidclean .mp4 movies under /home/jfloyd/Desktop (deduplicated by file size),
measures per-timestamp combing, sharpness, blockiness, 4-corner BUG edge/chroma energy,
and lower-third horizontal banner edge spikes, verifies banner candidates on GPU 0 via
`scan_banner_hint_vram`, extracts 15-second lossless `-c copy` clips into
`research/testbench/clips/`, appends them to `research/testbench/manifest.json`,
and builds visual contact sheets.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path("/home/jfloyd/GitHub/VideoThing")
CLIPS_DIR = ROOT / "research" / "testbench" / "clips"
MANIFEST_PATH = ROOT / "research" / "testbench" / "manifest.json"
ART_DIR = Path("/home/jfloyd/.gemini/antigravity/brain/c0d14106-1455-4964-8e7e-86512729dad6/plugin_examples/library_mining")

sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "ai-workers"))


def slugify(name: str) -> str:
    s = Path(name).stem.lower()
    s = re.sub(r"[^a-z0-9]+", "_", s).strip("_")
    return s[:48]


def probe_movie(path: Path) -> dict[str, Any]:
    out = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=codec_name,width,height,r_frame_rate,field_order:format=duration",
        "-of", "json", str(path),
    ], text=True)
    d = json.loads(out)
    st = d["streams"][0]
    num, den = (st["r_frame_rate"].split("/") + ["1"])[:2]
    fps = float(num) / max(1.0, float(den))
    return {
        "path": str(path),
        "name": path.name,
        "width": int(st["width"]),
        "height": int(st["height"]),
        "fps": round(fps, 3),
        "field_order": str(st.get("field_order", "unknown")),
        "duration": float(d["format"].get("duration", 0.0)),
    }


def measure_frame_metrics(bgr: np.ndarray) -> dict[str, float]:
    """Compute combing energy, sharpness, 8x8 blockiness, 4-corner BUG edge/sat, and lower-third banner edge."""
    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    mean_y = float(np.mean(gray))
    if mean_y < 18.0:
        return {"dark": 1.0}

    # 1. Alternating vertical field-parity combing (Nyquist sawtooth)
    # Compare odd/even scanline alternating differences inside central active picture
    yc = gray[int(h * 0.08):int(h * 0.88), int(w * 0.06):int(w * 0.94)]
    d0 = yc[1:-3, :] - yc[:-4, :]
    d1 = yc[2:-2, :] - yc[1:-3, :]
    d2 = yc[3:-1, :] - yc[2:-2, :]
    d3 = yc[4:,   :] - yc[3:-1, :]
    alt = (d1 * d2 < 0.0) & (((d0 * d1 < 0.0) & (np.abs(d0) > 8.0)) | ((d2 * d3 < 0.0) & (np.abs(d3) > 8.0)))
    amp = np.minimum(np.abs(d1), np.abs(d2))
    strong_comb = alt & (amp > 14.0)
    comb_pct = float(np.mean(strong_comb)) * 100.0
    comb_energy = float(np.mean(np.where(strong_comb, amp, 0.0)))

    # 2. Sharpness (Laplacian variance)
    lap = cv2.Laplacian(yc, cv2.CV_32F, ksize=3)
    sharp = float(np.var(lap))

    # 3. 8x8 blockiness ratio
    dx = np.abs(yc[:, 1:] - yc[:, :-1])
    b_edge = float(np.mean(dx[:, 7::8])) + 1e-4
    b_in = float(np.mean(dx[:, 3::8])) + 1e-4
    block_ratio = b_edge / b_in

    # 4. 4-corner BUG edge energy + chroma saturation (outer 20% height x 24% width, inset 12px from VBI)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1].astype(np.float32)

    ch, cw = int(h * 0.20), int(w * 0.24)
    corners = {
        "br": (slice(h - ch, h - 12), slice(w - cw, w - 12)),
        "bl": (slice(h - ch, h - 12), slice(12, cw)),
        "tr": (slice(12, ch),         slice(w - cw, w - 12)),
        "tl": (slice(12, ch),         slice(12, cw)),
    }
    corner_edges = {k: float(np.mean(mag[sy, sx])) for k, (sy, sx) in corners.items()}
    corner_sats  = {k: float(np.percentile(sat[sy, sx], 92)) for k, (sy, sx) in corners.items()}
    max_corner = max(corner_edges, key=corner_edges.get)

    # 5. Lower-third horizontal banner rail spike (strong |gy| spanning middle 70% of lower 34% of frame)
    ly0, ly1 = int(h * 0.66), h - 12
    lx0, lx1 = int(w * 0.12), int(w * 0.88)
    lgy = np.abs(gy[ly0:ly1, lx0:lx1])
    row_rail = np.mean(lgy >= 22.0, axis=1)
    banner_rail_peak = float(np.max(row_rail)) if len(row_rail) > 0 else 0.0
    banner_edge_mean = float(np.mean(mag[ly0:ly1, lx0:lx1]))

    return {
        "dark": 0.0,
        "mean_y": round(mean_y, 1),
        "comb_pct": round(comb_pct, 4),
        "comb_energy": round(comb_energy, 4),
        "sharp": round(sharp, 1),
        "block": round(block_ratio, 4),
        "bug_br": round(corner_edges["br"], 2),
        "bug_bl": round(corner_edges["bl"], 2),
        "bug_tr": round(corner_edges["tr"], 2),
        "bug_tl": round(corner_edges["tl"], 2),
        "bug_max": round(corner_edges[max_corner], 2),
        "bug_corner": max_corner,
        "bug_sat": round(corner_sats[max_corner], 1),
        "banner_rail": round(banner_rail_peak, 4),
        "banner_edge": round(banner_edge_mean, 2),
    }


def scan_one_movie(movie_info: dict[str, Any]) -> dict[str, Any]:
    """Fast keyframe-seek scan of 32 timestamps across one movie (~2.5s per movie)."""
    path = movie_info["path"]
    dur = movie_info["duration"]
    if dur < 120.0:
        return {"movie": movie_info, "samples": []}

    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return {"movie": movie_info, "samples": []}

    # Sample 32 evenly spaced points from 60s to dur-120s
    ts_list = np.linspace(60.0, max(120.0, dur - 120.0), 32)
    samples: list[dict[str, Any]] = []
    for ts in ts_list:
        cap.set(cv2.CAP_PROP_POS_MSEC, float(ts) * 1000.0)
        ok, fr = cap.read()
        if not ok or fr is None:
            continue
        m = measure_frame_metrics(fr)
        if m.get("dark", 0.0) > 0.5:
            continue
        m["ts"] = round(float(ts), 1)
        samples.append(m)
    cap.release()
    return {"movie": movie_info, "samples": samples}


def extract_clip_lossless(src_path: str, start_sec: float, dur_sec: float, dst_path: Path) -> bool:
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-ss", f"{max(0.0, start_sec):.2f}",
        "-i", src_path,
        "-t", f"{dur_sec:.2f}",
        "-c", "copy",
        "-avoid_negative_ts", "make_zero",
        str(dst_path),
    ]
    r = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return r.returncode == 0 and dst_path.exists() and dst_path.stat().st_size > 200_000


def make_contact_sheet(clips: list[dict[str, Any]], out_path: Path, cols: int = 3) -> None:
    if not clips:
        return
    tiles = []
    tw, th = 480, 270
    for c in clips:
        cap = cv2.VideoCapture(c["clip_path"])
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1)
        cap.set(cv2.CAP_PROP_POS_FRAMES, n // 2)
        ok, fr = cap.read()
        cap.release()
        if not ok or fr is None:
            tile = np.zeros((th, tw, 3), dtype=np.uint8)
        else:
            tile = cv2.resize(fr, (tw, th), interpolation=cv2.INTER_AREA)
        cv2.rectangle(tile, (0, 0), (tw, 42), (14, 14, 18), -1)
        cv2.putText(tile, f"[{c['category']}] {c['clip_id'][:38]}", (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (120, 255, 160), 1, cv2.LINE_AA)
        cv2.putText(tile, c["reason"][:62], (6, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (220, 220, 225), 1, cv2.LINE_AA)
        tiles.append(tile)
    while len(tiles) % cols != 0:
        tiles.append(np.zeros((th, tw, 3), dtype=np.uint8))
    rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88])


def main() -> None:
    t0 = time.time()
    ART_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Discover all unique non-vidclean .mp4 movies under /home/jfloyd/Desktop
    seen_sizes: set[int] = set()
    movie_paths: list[Path] = []
    for p in sorted(Path("/home/jfloyd/Desktop").rglob("*.mp4")):
        if "vidclean" in p.name.lower():
            continue
        sz = p.stat().st_size
        if sz < 100_000_000 or sz in seen_sizes:
            continue
        seen_sizes.add(sz)
        movie_paths.append(p)

    print(f"[1/4] Probing {len(movie_paths)} unique non-vidclean movies...")
    movies = [probe_movie(p) for p in movie_paths]

    # Load existing manifest so we avoid duplicating existing clips
    manifest = json.loads(MANIFEST_PATH.read_text()) if MANIFEST_PATH.exists() else {"schema_version": 1, "clips": []}
    existing_ids = {c["clip_id"] for c in manifest["clips"]}
    existing_pairs = {(c["source_name"], int(round(float(c["source_timestamp_sec"]) / 30.0))) for c in manifest["clips"]}
    print(f"      Existing manifest has {len(manifest['clips'])} clips.")

    # 2. Parallel scan of all 31 movies across 8 CPU cores (~15s total!)
    print(f"[2/4] Scanning 32 timestamps per movie across {len(movies)} movies...")
    scan_results: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(scan_one_movie, m) for m in movies]
        for f in as_completed(futs):
            r = f.result()
            scan_results.append(r)
            mv = r["movie"]
            smps = r["samples"]
            if smps:
                max_c = max(s["comb_pct"] for s in smps)
                max_b = max(s["banner_rail"] for s in smps)
                max_s = max(s["sharp"] for s in smps)
                print(f"      {mv['name']:58s} | {mv['width']}x{mv['height']}@{mv['fps']:4.1f} | n={len(smps):2d} | maxComb={max_c:5.2f}% | maxRail={max_b:.2f} | maxSharp={max_s:7.0f}")

    # Collect ranked candidates per category (diverse movies first!)
    comb_cands: list[tuple[float, dict[str, Any], dict[str, Any]]] = []
    prog_trap_cands: list[tuple[float, dict[str, Any], dict[str, Any]]] = []
    bug_cands: list[tuple[float, dict[str, Any], dict[str, Any]]] = []
    banner_cands: list[tuple[float, dict[str, Any], dict[str, Any]]] = []
    clean_cands: list[tuple[float, dict[str, Any], dict[str, Any]]] = []

    for r in scan_results:
        mv = r["movie"]
        for s in r["samples"]:
            # Deinterlace: genuine high-combing (including progressive-flagged baked combing!)
            if s["comb_pct"] >= 0.45:
                comb_cands.append((s["comb_pct"] * (1.0 + 0.05 * s["comb_energy"]), mv, s))
            # Deinterlace: progressive detail traps (high sharpness, near-zero combing!)
            if s["comb_pct"] < 0.04 and s["sharp"] >= 1800.0:
                prog_trap_cands.append((s["sharp"], mv, s))
            # BUG removal: strong corner BUGs (prefer diverse corners, high chroma/edge, 720p & 1080p)
            if s["bug_max"] >= 18.0 and s["banner_rail"] < 0.35:
                score = s["bug_max"] + 0.15 * s["bug_sat"] + (8.0 if mv["width"] == 1280 else 0.0)
                bug_cands.append((score, mv, s))
            # Banner removal: strong horizontal rail in lower third
            if s["banner_rail"] >= 0.38:
                banner_cands.append((s["banner_rail"] * 100.0 + s["banner_edge"], mv, s))
            # Clean negative control: very low corner edges, very low banner rail, low combing
            if s["bug_max"] < 8.0 and s["banner_rail"] < 0.15 and s["comb_pct"] < 0.05 and s["sharp"] > 300.0:
                clean_cands.append((-s["bug_max"] - s["banner_rail"] * 20.0, mv, s))

    comb_cands.sort(key=lambda x: x[0], reverse=True)
    prog_trap_cands.sort(key=lambda x: x[0], reverse=True)
    bug_cands.sort(key=lambda x: x[0], reverse=True)
    banner_cands.sort(key=lambda x: x[0], reverse=True)
    clean_cands.sort(key=lambda x: x[0], reverse=True)

    def pick_diverse(cands, limit: int, max_per_movie: int = 2) -> list[tuple[dict[str, Any], dict[str, Any]]]:
        chosen = []
        per_mv: dict[str, int] = {}
        for _, mv, s in cands:
            if len(chosen) >= limit:
                break
            mname = mv["name"]
            if per_mv.get(mname, 0) >= max_per_movie:
                continue
            bucket = int(round(s["ts"] / 30.0))
            if (mname, bucket) in existing_pairs:
                continue
            # Also ensure >= 90s apart from already chosen in same movie
            if any(cmv["name"] == mname and abs(cs["ts"] - s["ts"]) < 90.0 for cmv, cs in chosen):
                continue
            per_mv[mname] = per_mv.get(mname, 0) + 1
            chosen.append((mv, s))
        return chosen

    picked_comb = pick_diverse(comb_cands, limit=12, max_per_movie=2)
    picked_prog = pick_diverse(prog_trap_cands, limit=10, max_per_movie=1)
    picked_bugs = pick_diverse(bug_cands, limit=14, max_per_movie=1)
    picked_clean = pick_diverse(clean_cands, limit=4, max_per_movie=1)

    # 3. GPU-verify top banner candidates via CUDA `scan_banner_hint_vram`!
    print(f"[3/4] GPU-verifying top banner candidates (of {len(banner_cands)} rail spikes)...")
    from vidclean_ai.gpu_store import GpuVideoStore
    store = GpuVideoStore.instance()
    assert store.available, "GpuVideoStore unavailable!"

    picked_banners: list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]] = []
    per_mv_ban: dict[str, int] = {}
    cand_ban_diverse = pick_diverse(banner_cands, limit=28, max_per_movie=2)
    for mv, s in cand_ban_diverse:
        if len(picked_banners) >= 12:
            break
        if per_mv_ban.get(mv["name"], 0) >= 1:
            continue
        try:
            info = store.ingest_file(mv["path"])
            b_start = max(0.0, s["ts"] - 6.0)
            b_res = store.scan_banner_hint_vram(int(info["handle"]), b_start, 16.0, "", compute_gpu=0)
            if b_res.get("found"):
                per_mv_ban[mv["name"]] = per_mv_ban.get(mv["name"], 0) + 1
                picked_banners.append((mv, s, b_res))
                print(f"      [GPU VERIFIED BANNER] {mv['name']} @{s['ts']}s -> mask={b_res['mask_pct']}% ({b_res['elapsed_sec']}s)")
            store.release_handle(int(info["handle"]))
        except Exception as e:
            print(f"      [WARN] banner scan failed on {mv['name']}: {e}")

    # 4. Extract lossless 15-second clips and append to manifest.json
    print(f"[4/4] Extracting clips: comb={len(picked_comb)}, prog_trap={len(picked_prog)}, bugs={len(picked_bugs)}, banners={len(picked_banners)}, clean={len(picked_clean)}...")
    new_deint_clips: list[dict[str, Any]] = []
    new_bug_clips: list[dict[str, Any]] = []
    now_ts = int(time.time())

    def add_clip(mv: dict[str, Any], s: dict[str, Any], category: str, reason: str, extra: dict[str, Any] | None = None) -> dict[str, Any] | None:
        ts = float(s["ts"])
        start_s = max(0.0, ts - 6.0)
        cid = f"{slugify(mv['name'])}_{category}_{int(round(ts))}s"
        if cid in existing_ids:
            return None
        dst = CLIPS_DIR / f"{cid}.mp4"
        if not extract_clip_lossless(mv["path"], start_s, 15.0, dst):
            return None
        rec = {
            "clip_id": cid,
            "category": category,
            "source_name": mv["name"],
            "source_path": mv["path"],
            "source_timestamp_sec": ts,
            "clip_path": str(dst),
            "duration_sec": 15.0,
            "reason": reason,
            "baseline": {
                "width": mv["width"],
                "height": mv["height"],
                "fps": mv["fps"],
                "field_order": mv["field_order"],
                "comb": round(s["comb_pct"] / 100.0, 5),
                "comb_pct": s["comb_pct"],
                "comb_energy": s["comb_energy"],
                "block": s["block"],
                "sharpness": s["sharp"],
                "bug_edge": s["bug_max"],
                "bug_corner": s["bug_corner"],
                "banner_rail": s["banner_rail"],
                **(extra or {}),
            },
            "mined_at": now_ts,
        }
        existing_ids.add(cid)
        manifest["clips"].append(rec)
        return rec

    for mv, s in picked_comb:
        rec = add_clip(
            mv, s, "combing_interlacing",
            f"Comb {s['comb_pct']:.2f}% (E={s['comb_energy']:.2f}, {mv['width']}x{mv['height']}@{mv['fps']}fps {mv['field_order']})",
        )
        if rec:
            new_deint_clips.append(rec)

    for mv, s in picked_prog:
        rec = add_clip(
            mv, s, "progressive_detail_trap",
            f"Sharpness {s['sharp']:.0f}, comb {s['comb_pct']:.3f}% ({mv['width']}x{mv['height']}@{mv['fps']}fps)",
        )
        if rec:
            new_deint_clips.append(rec)

    for mv, s in picked_bugs:
        rec = add_clip(
            mv, s, "bug_overlay",
            f"Corner {s['bug_corner'].upper()} edge={s['bug_max']:.1f} sat={s['bug_sat']:.0f} ({mv['width']}x{mv['height']}@{mv['fps']}fps)",
        )
        if rec:
            new_bug_clips.append(rec)

    for mv, s, b_res in picked_banners:
        rec = add_clip(
            mv, s, "banner_overlay",
            f"GPU-verified banner mask={b_res['mask_pct']}% rail={s['banner_rail']:.2f} ({mv['width']}x{mv['height']}@{mv['fps']}fps)",
            extra={"banner_mask_pct": b_res["mask_pct"]},
        )
        if rec:
            new_bug_clips.append(rec)

    for mv, s in picked_clean:
        rec = add_clip(
            mv, s, "clean_negative_control",
            f"Clean scene (bug={s['bug_max']:.1f}, comb={s['comb_pct']:.3f}%, {mv['width']}x{mv['height']}@{mv['fps']}fps)",
        )
        if rec:
            new_bug_clips.append(rec)

    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2))
    make_contact_sheet(new_deint_clips, ART_DIR / "new_deinterlace_regression_clips.jpg", cols=3)
    make_contact_sheet(new_bug_clips, ART_DIR / "new_bug_banner_regression_clips.jpg", cols=3)

    elapsed = time.time() - t0
    print(f"\nDONE in {elapsed:.1f}s!")
    print(f"Added {len(new_deint_clips)} deinterlace clips + {len(new_bug_clips)} BUG/banner/control clips.")
    print(f"Total manifest clips: {len(manifest['clips'])}")
    print(f"Contact sheets: {ART_DIR / 'new_deinterlace_regression_clips.jpg'} & {ART_DIR / 'new_bug_banner_regression_clips.jpg'}")


if __name__ == "__main__":
    main()
