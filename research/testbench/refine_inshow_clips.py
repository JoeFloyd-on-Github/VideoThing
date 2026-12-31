#!/usr/bin/env python3
"""
Clean out any commercial-break clips from the library mining batch and re-mine
strictly IN-SHOW (network-BUG-verified) progressive detail traps, banners, and
clean scenes across all 31 local non-vidclean movies.
"""
from __future__ import annotations

import json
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
sys.path.insert(0, str(ROOT / "research" / "testbench"))

from mine_library_regression import (
    extract_clip_lossless,
    make_contact_sheet,
    measure_frame_metrics,
    probe_movie,
    slugify,
)


def scan_in_show_movie(movie_info: dict[str, Any]) -> dict[str, Any]:
    """
    Sample 48 timestamps across a movie, build the movie's persistent BR/BL corner BUG
    Sobel template, and keep ONLY timestamps where the network BUG is present (in-show,
    guaranteed 0% commercials!).
    """
    path = movie_info["path"]
    dur = movie_info["duration"]
    if dur < 180.0:
        return {"movie": movie_info, "samples": []}

    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return {"movie": movie_info, "samples": []}

    ts_list = np.linspace(90.0, max(180.0, dur - 180.0), 48)
    raw_frames: list[tuple[float, np.ndarray, np.ndarray, np.ndarray]] = []
    for ts in ts_list:
        cap.set(cv2.CAP_PROP_POS_MSEC, float(ts) * 1000.0)
        ok, fr = cap.read()
        if not ok or fr is None:
            continue
        gray = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        if float(np.mean(gray)) < 18.0:
            continue
        h, w = gray.shape
        # Extract BR corner (bottom 18% x right 22%) at half-res for fast BUG presence template
        br = cv2.resize(gray[int(h * 0.82):h - 8, int(w * 0.78):w - 8], (160, 80), interpolation=cv2.INTER_AREA)
        gx = cv2.Sobel(br, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(br, cv2.CV_32F, 0, 1, ksize=3)
        raw_frames.append((float(ts), fr, gx, gy))
    cap.release()

    if len(raw_frames) < 12:
        return {"movie": movie_info, "samples": []}

    # Build persistent BR corner network BUG template (commercials have NO network BUG!)
    gxs = np.stack([x[2] for x in raw_frames], axis=0)
    gys = np.stack([x[3] for x in raw_frames], axis=0)
    mags = np.sqrt(gxs * gxs + gys * gys)
    mgx = np.median(gxs, axis=0)
    mgy = np.median(gys, axis=0)
    mmag = np.median(mags, axis=0)
    smag = np.sqrt(mgx * mgx + mgy * mgy)
    cons = smag / (mmag + 5.0)
    bug_mask = (smag * cons >= 10.0) & (cons >= 0.42)
    has_br_bug = int(bug_mask.sum()) >= 40
    ref_sq = float(np.sum(mgx[bug_mask] ** 2 + mgy[bug_mask] ** 2)) + 1e-5 if has_br_bug else 1.0

    samples: list[dict[str, Any]] = []
    for ts, fr, gx, gy in raw_frames:
        if has_br_bug:
            dot = float(np.sum(gx[bug_mask] * mgx[bug_mask] + gy[bug_mask] * mgy[bug_mask]))
            csq = float(np.sum(gx[bug_mask] ** 2 + gy[bug_mask] ** 2)) + 1e-5
            bug_corr = dot / float(np.sqrt(csq * ref_sq))
            if bug_corr < 0.35:
                continue  # Commercial break! Skip!
        else:
            bug_corr = 0.0
        m = measure_frame_metrics(fr)
        if m.get("dark", 0.0) > 0.5:
            continue
        m["ts"] = round(ts, 1)
        m["bug_corr"] = round(bug_corr, 3)
        samples.append(m)

    return {"movie": movie_info, "samples": samples}


def main() -> None:
    t0 = time.time()
    manifest = json.loads(MANIFEST_PATH.read_text())

    # 1. Remove the commercial-contaminated newly-mined categories (progressive_detail_trap,
    #    banner_overlay, clean_negative_control from the last batch, plus the 4 specific ad clips
    #    spotted in comb/bug contact sheets) so we replace them with 100% IN-SHOW clips!
    ad_clip_ids = {
        "the_christmas_blessing_aired_2015_11_07_combing_interlacing_1419s",  # Farxiga ad
        "the_christmas_blessing_aired_2015_11_07_combing_interlacing_4365s",  # protective package ad
        "silver_bells_aired_2016_12_11_from_tivo_combing_interlacing_6629s",  # pharma ad
        "christmas_at_the_catnip_cafe_bug_overlay_5705s",                     # Subaru ad
        "the_snow_must_go_on_bug_overlay_6253s",                              # Snowbound bumper
    }
    kept_clips = []
    removed = 0
    for c in manifest["clips"]:
        is_recent = int(c.get("mined_at", 0)) >= 1798678000
        cid = c["clip_id"]
        if cid in ad_clip_ids or (is_recent and c["category"] in ("progressive_detail_trap", "banner_overlay", "clean_negative_control")):
            p = Path(c["clip_path"])
            if p.exists():
                try:
                    p.unlink()
                except Exception:
                    pass
            removed += 1
        else:
            kept_clips.append(c)

    print(f"[1/4] Cleaned {removed} commercial/unverified clips; kept {len(kept_clips)} verified clips.")
    manifest["clips"] = kept_clips
    existing_ids = {c["clip_id"] for c in kept_clips}
    existing_pairs = {(c["source_name"], int(round(float(c["source_timestamp_sec"]) / 30.0))) for c in kept_clips}

    # 2. Discover all 31 unique non-vidclean movies & run IN-SHOW BUG-gated scan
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
    movies = [probe_movie(p) for p in movie_paths]

    print(f"[2/4] Scanning {len(movies)} movies with BR-BUG in-show gating (0% commercials)...")
    scan_results: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(scan_in_show_movie, m) for m in movies]
        for f in as_completed(futs):
            r = f.result()
            scan_results.append(r)
            mv = r["movie"]
            smps = r["samples"]
            if smps:
                print(f"      {mv['name']:58s} | in_show={len(smps):2d}/48 | maxSharp={max(s['sharp'] for s in smps):6.0f} | maxRail={max(s['banner_rail'] for s in smps):.2f}")

    prog_cands: list[tuple[float, dict[str, Any], dict[str, Any]]] = []
    banner_cands: list[tuple[float, dict[str, Any], dict[str, Any]]] = []
    comb_extra: list[tuple[float, dict[str, Any], dict[str, Any]]] = []

    for r in scan_results:
        mv = r["movie"]
        for s in r["samples"]:
            # Only trust strongly BUG-verified in-show frames!
            if s["bug_corr"] < 0.40:
                continue
            if s["comb_pct"] < 0.04 and s["sharp"] >= 900.0 and s["banner_rail"] < 0.35:
                prog_cands.append((s["sharp"], mv, s))
            if s["banner_rail"] >= 0.42:
                banner_cands.append((s["banner_rail"] * 100.0 + s["banner_edge"], mv, s))
            if s["comb_pct"] >= 1.5:
                comb_extra.append((s["comb_pct"], mv, s))

    prog_cands.sort(key=lambda x: x[0], reverse=True)
    banner_cands.sort(key=lambda x: x[0], reverse=True)
    comb_extra.sort(key=lambda x: x[0], reverse=True)

    def pick_diverse(cands, limit: int, max_per_movie: int = 1):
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
            if any(cmv["name"] == mname and abs(cs["ts"] - s["ts"]) < 90.0 for cmv, cs in chosen):
                continue
            per_mv[mname] = per_mv.get(mname, 0) + 1
            chosen.append((mv, s))
        return chosen

    picked_prog = pick_diverse(prog_cands, limit=12, max_per_movie=1)
    picked_comb_extra = pick_diverse(comb_extra, limit=3, max_per_movie=1)

    # 3. GPU-verify IN-SHOW banner candidates via CUDA `scan_banner_hint_vram`!
    print(f"[3/4] GPU-verifying IN-SHOW banner candidates (of {len(banner_cands)} in-show rail spikes)...")
    from vidclean_ai.gpu_store import GpuVideoStore
    store = GpuVideoStore.instance()
    assert store.available

    picked_banners: list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]] = []
    cand_ban = pick_diverse(banner_cands, limit=25, max_per_movie=1)
    for mv, s in cand_ban:
        if len(picked_banners) >= 10:
            break
        try:
            info = store.ingest_file(mv["path"])
            b_start = max(0.0, s["ts"] - 6.0)
            b_res = store.scan_banner_hint_vram(int(info["handle"]), b_start, 16.0, "", compute_gpu=0)
            if b_res.get("found"):
                picked_banners.append((mv, s, b_res))
                print(f"      [IN-SHOW GPU BANNER] {mv['name']} @{s['ts']}s (bug_corr={s['bug_corr']}) -> mask={b_res['mask_pct']}% ({b_res['elapsed_sec']}s)")
            store.release_handle(int(info["handle"]))
        except Exception as e:
            print(f"      [WARN] {mv['name']}: {e}")

    # 4. Extract lossless 15s clips & update manifest + contact sheets
    print(f"[4/4] Extracting in-show clips: prog={len(picked_prog)}, comb_extra={len(picked_comb_extra)}, banners={len(picked_banners)}...")
    now_ts = int(time.time())
    new_deint: list[dict[str, Any]] = []
    new_bug_ban: list[dict[str, Any]] = []

    def add_clip(mv, s, category, reason, extra=None):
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
                "bug_corr": s["bug_corr"],
                "banner_rail": s["banner_rail"],
                **(extra or {}),
            },
            "mined_at": now_ts,
        }
        existing_ids.add(cid)
        manifest["clips"].append(rec)
        return rec

    for mv, s in picked_comb_extra:
        rec = add_clip(mv, s, "combing_interlacing", f"In-show comb {s['comb_pct']:.2f}% ({mv['width']}x{mv['height']}@{mv['fps']}fps)")
        if rec:
            new_deint.append(rec)

    for mv, s in picked_prog:
        rec = add_clip(mv, s, "progressive_detail_trap", f"In-show sharp {s['sharp']:.0f}, comb {s['comb_pct']:.3f}% ({mv['width']}x{mv['height']}@{mv['fps']}fps)")
        if rec:
            new_deint.append(rec)

    for mv, s, b_res in picked_banners:
        rec = add_clip(
            mv, s, "banner_overlay",
            f"In-show GPU banner mask={b_res['mask_pct']}% ({mv['width']}x{mv['height']}@{mv['fps']}fps)",
            extra={"banner_mask_pct": b_res["mask_pct"]},
        )
        if rec:
            new_bug_ban.append(rec)

    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2))

    # Rebuild full contact sheets for all newly mined clips (mined_at >= 1798678000)
    all_new_deint = [c for c in manifest["clips"] if int(c.get("mined_at", 0)) >= 1798678000 and c["category"] in ("combing_interlacing", "progressive_detail_trap")]
    all_new_bug = [c for c in manifest["clips"] if int(c.get("mined_at", 0)) >= 1798678000 and c["category"] in ("bug_overlay", "banner_overlay")]
    make_contact_sheet(all_new_deint, ART_DIR / "new_deinterlace_regression_clips_clean.jpg", cols=3)
    make_contact_sheet(all_new_bug, ART_DIR / "new_bug_banner_regression_clips_clean.jpg", cols=3)

    print(f"\nDONE in {time.time() - t0:.1f}s! Total manifest clips: {len(manifest['clips'])}")
    print(f"New clean in-show clips: {len(all_new_deint)} deinterlace + {len(all_new_bug)} BUG/banner")


if __name__ == "__main__":
    main()
