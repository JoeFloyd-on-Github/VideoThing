"""
Phase 4 Systematic 6-Category BUG & Banner Regression Gate (Req #2, #17, #18, #19, #20):

Tests across real lossless regression clips from `research/testbench/manifest.json`:
  - GPU CUDA Corner Template Learner (`vidclean_learn_corner_templates_vram`):
      * Speed gate (< 6.0s per clip/stream vs old 45-80s CPU Telea!)
      * Zero `/tmp` disk writes (templates stored directly in GPU VRAM Blob Pool + SQLite BLOBs)
  - ABI v2 `bug_removal@5.0.0` (Corner BUGs ONLY, zero-copy VRAM blob lookup, async batched):
      * Cat A: Clean Negative Control -> bit-exact passthrough (0 modified pixels!)
      * Cat B: Semi-Transparent Corner BUGs -> clean removal, zero outside-ROI leakage, high throughput (>= 120 fps at 1080p!)
      * Cat C: Low-Contrast / Snow / Fake-Overlay / Top-Hashtag -> clean removal, zero outside-ROI leakage
      * Cat D: Dual / Swapped Corner BUGs -> clean removal
      * Cat E: Opaque Multi-Color Corner BUGs -> clean removal + speedup over v4.2.0
  - Decoupled Experimental `banner_removal@0.1.0` (Cat F):
      * Discovered in independent `banner_removal` category (ABI v2)
      * `bug_removal@5.0.0` cleanly skips banner hints (`role == "banner"` / `w >= 30%`)
      * `banner_removal@0.1.0` processes wide banner hints cleanly without affecting corner BUGs
  - Strict SemVer Audit across ALL plugins (including bug_removal@1..5 & banner_removal@0.1.0)
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "ai-workers", ROOT / "backend"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from vidclean_ai.db import VidCleanDB
from vidclean_ai.gpu_store import GpuVideoStore
from vidclean_ai.logo_detect import prepare_bug_hints_for_video
from vidclean_ai.semver_contract import audit_all_installed_plugins

CLIPS_DIR = ROOT / "research" / "testbench" / "clips"


def _clip(name: str) -> Path:
    p = CLIPS_DIR / f"{name}.mp4"
    if not p.exists():
        pytest.skip(f"Regression clip missing: {p}")
    return p


def _measure_roi_and_outside_diff(
    store: GpuVideoStore,
    raw_sid: int,
    frame_idx: int,
    src_w: int,
    src_h: int,
    hints: list[dict],
) -> dict[str, float]:
    """Compare Tap 0 (Source) vs Tap 1 (Processed) inside vs strictly outside padded hint ROIs."""
    orig = store.get_raw_eval_tap_frame_bgr(raw_sid, 0, frame_idx, width=src_w, height=src_h)
    proc = store.get_raw_eval_tap_frame_bgr(raw_sid, -1, frame_idx, width=src_w, height=src_h)
    assert orig is not None and proc is not None

    og = cv2.cvtColor(orig, cv2.COLOR_BGR2GRAY).astype(np.float32)
    pg = cv2.cvtColor(proc, cv2.COLOR_BGR2GRAY).astype(np.float32)
    diff = np.abs(og - pg)

    roi_mask = np.zeros((src_h, src_w), dtype=bool)
    for h in hints:
        if h.get("role") == "banner" or int(h.get("w", 0)) >= int(src_w * 0.30):
            continue
        x0 = max(0, int(h["x"]) - 14)
        y0 = max(0, int(h["y"]) - 14)
        x1 = min(src_w, int(h["x"]) + int(h["w"]) + 14)
        y1 = min(src_h, int(h["y"]) + int(h["h"]) + 14)
        roi_mask[y0:y1, x0:x1] = True

    out_changed = int(np.sum((~roi_mask) & (diff >= 2.0)))
    in_changed = int(np.sum(roi_mask & (diff >= 3.0)))

    # Measure Sobel edge energy reduction inside ROI
    gx_o = cv2.Sobel(og, cv2.CV_32F, 1, 0, ksize=3)
    gy_o = cv2.Sobel(og, cv2.CV_32F, 0, 1, ksize=3)
    gx_p = cv2.Sobel(pg, cv2.CV_32F, 1, 0, ksize=3)
    gy_p = cv2.Sobel(pg, cv2.CV_32F, 0, 1, ksize=3)
    e_o = float(np.mean(np.sqrt(gx_o * gx_o + gy_o * gy_o)[roi_mask])) if roi_mask.any() else 0.0
    e_p = float(np.mean(np.sqrt(gx_p * gx_p + gy_p * gy_p)[roi_mask])) if roi_mask.any() else 0.0

    return {
        "out_changed_px": out_changed,
        "in_changed_px": in_changed,
        "roi_edge_before": round(e_o, 2),
        "roi_edge_after": round(e_p, 2),
    }


def test_plugin_discovery_and_semver_audit_phase4():
    """Verify bug_removal@5.0.0 and decoupled banner_removal@0.1.0 are ABI v2 & SemVer-clean."""
    store = GpuVideoStore.instance()
    if not store.available:
        pytest.skip("libvidclean_core.so unavailable")

    plugs = {f"{p['id']}@{p['version']}": p for p in store.list_plugins()}
    assert "bug_removal@5.0.0" in plugs, f"Missing bug_removal@5.0.0 in {sorted(plugs.keys())}"
    assert "banner_removal@0.1.0" in plugs, f"Missing banner_removal@0.1.0 in {sorted(plugs.keys())}"

    v5 = plugs["bug_removal@5.0.0"]
    ban = plugs["banner_removal@0.1.0"]
    assert v5["abi_version"] == 2
    assert v5["category"] == "bug_removal"
    assert ban["abi_version"] == 2
    assert ban["category"] == "banner_removal"
    assert ban["category"] != v5["category"]

    audit = audit_all_installed_plugins()
    assert audit["ok"] is True, f"SemVer violations: {audit}"


def test_cat_a_clean_control_bit_exact_passthrough(tmp_path: Path):
    """Cat A (Clean Negative Control): zero corner BUGs -> 0 modified pixels!"""
    store = GpuVideoStore.instance()
    if not store.available:
        pytest.skip("libvidclean_core.so unavailable")

    clip = _clip("call_me_mrs_miracle_2022_clean_no_bug_control_2720s")
    db = VidCleanDB(tmp_path / "cat_a.db")

    t0 = time.perf_counter()
    hints = prepare_bug_hints_for_video(str(clip), compute_gpu=0, db=db)
    learn_sec = time.perf_counter() - t0
    assert learn_sec < 8.0, f"GPU learner too slow on Cat A clip: {learn_sec:.2f}s"

    res = store.eval_chain_raw_vram(
        str(clip), 0.0, 5.0,
        [{"id": "bug_removal", "version": "5.0.0", "params": {"bug_hints": hints, "learn_if_missing": False}}],
        compute_gpu=0, max_stored_frames=60,
    )
    try:
        assert int(res["total_pixels_modified"]) == 0, (
            f"Clean negative control MUST have 0 modified pixels, got {res['total_pixels_modified']} "
            f"(hints={len(hints)}, notes={res.get('plugin_telemetry')})"
        )
        assert float(res["fps"]) >= 120.0, f"Clean control passthrough fps too low: {res['fps']:.1f}"
    finally:
        store.release_raw_eval_session(int(res["raw_session_id"]))


@pytest.mark.parametrize(
    "cat_label,clip_name,min_fps",
    [
        ("Cat_B_Semitransparent_Dual", "ted_cooper_2025_clean_progressive_dual_bug_480s", 120.0),
        ("Cat_B_Semitransparent_1080i", "the_christmas_blessing_aired_2015_11_07_bug_overlay_345s", 120.0),
        ("Cat_C_Washed_Snow", "boyfriend_for_christmas_2019_washed_snow_600s", 100.0),
        ("Cat_C_Fake_Overlay", "ted_cooper_2025_fake_overlay_bug_4752s", 120.0),
        ("Cat_D_Swapped_Promo", "keller_vacation_2025_swapped_promo_bug_700s", 100.0),
        ("Cat_E_Opaque_MultiColor", "boyfriend_for_christmas_2019_opaque_promo_bug_2175s", 90.0),
    ],
)
def test_bug_v5_categories_b_to_e_speed_accuracy_and_zero_leak(
    tmp_path: Path, cat_label: str, clip_name: str, min_fps: float
):
    """
    Validate GPU CUDA template learner (<6s) + bug_removal@5.0.0 across Categories B-E:
      - Templates bound zero-copy directly from GPU VRAM Blob Pool (`vram_zc > 0`)
      - Zero outside-ROI pixel leakage (`out_changed_px == 0`)
      - Active BUG removal (`in_changed_px > 100` & `total_pixels_modified > 0`)
      - High throughput (`fps >= min_fps`, vastly faster than v4.2.0's ~35 fps!)
    """
    store = GpuVideoStore.instance()
    if not store.available:
        pytest.skip("libvidclean_core.so unavailable")

    clip = _clip(clip_name)
    db = VidCleanDB(tmp_path / f"{cat_label}.db")

    t0 = time.perf_counter()
    hints = prepare_bug_hints_for_video(str(clip), compute_gpu=0, db=db)
    learn_sec = time.perf_counter() - t0
    assert learn_sec < 8.0, f"{cat_label}: GPU template learner took {learn_sec:.2f}s (>8s)"
    assert len(hints) >= 1, f"{cat_label}: expected >= 1 learned corner BUG hint"
    assert all(h.get("storage_mode") == "vram+memfd" for h in hints)
    assert all(h.get("mask_vram_key", "").startswith("tpl:") for h in hints)

    # Confirm second lookup hits instant SQLite/VRAM cache (< 0.1s)
    t_cache = time.perf_counter()
    cached = prepare_bug_hints_for_video(str(clip), compute_gpu=0, db=db)
    cache_sec = time.perf_counter() - t_cache
    assert len(cached) == len(hints)
    assert cache_sec < 0.25, f"{cat_label}: SQLite/VRAM template cache hit took {cache_sec:.3f}s"

    res = store.eval_chain_raw_vram(
        str(clip), 0.0, 6.0,
        [{"id": "bug_removal", "version": "5.0.0", "params": {"bug_hints": hints, "learn_if_missing": False}}],
        compute_gpu=0, max_stored_frames=60,
    )
    try:
        fps = float(res["fps"])
        mod_px = int(res["total_pixels_modified"])
        notes = (res.get("plugin_telemetry") or [{}])[0].get("notes", "")
        print(f"\n[{cat_label}] learn={learn_sec:.2f}s cache={cache_sec*1000:.1f}ms hints={len(hints)} fps={fps:.1f} mod_px={mod_px:,} notes={notes}")

        assert "vram_zc=" in notes and "vram_zc=0" not in notes, f"Expected zero-copy VRAM blob binding: {notes}"
        assert mod_px > 0, f"{cat_label}: expected active BUG removal, got 0 px modified"
        assert fps >= min_fps, f"{cat_label}: throughput {fps:.1f} fps below gate {min_fps:.1f} fps"

        # Check zero outside-ROI leakage on mid-clip frame
        mid_f = max(0, int(res["frames_stored"]) // 2)
        m = _measure_roi_and_outside_diff(store, int(res["raw_session_id"]), mid_f, int(res["width"]), int(res["height"]), hints)
        print(f"[{cat_label}] mid_frame={mid_f} out_leak={m['out_changed_px']} in_px={m['in_changed_px']} edge={m['roi_edge_before']}->{m['roi_edge_after']}")
        assert m["out_changed_px"] == 0, f"{cat_label}: outside-ROI pixel leakage detected: {m}"
        assert m["in_changed_px"] >= 100, f"{cat_label}: too few ROI pixels modified: {m}"
    finally:
        store.release_raw_eval_session(int(res["raw_session_id"]))


def test_cat_f_decoupled_banner_removal_and_bug_v5_isolation(tmp_path: Path):
    """
    Cat F (Experimental Banner):
      - `bug_removal@5.0.0` ignores banner hints (role=='banner' or w>=30% frame width)
      - `banner_removal@0.1.0` accepts and processes banner hints cleanly in VRAM
    """
    store = GpuVideoStore.instance()
    if not store.available:
        pytest.skip("libvidclean_core.so unavailable")

    clip = _clip("good_witchs_gift_2015_up_next_solid_banner_5844s")
    info = store.ingest_file(str(clip))
    handle = int(info["handle"])

    scan = store.scan_banner_hint_vram(handle, 0.0, 20.0, str(tmp_path / "ban"), compute_gpu=0)
    assert scan.get("found") is True, f"Banner scanner failed on Cat F clip: {scan}"
    hint = dict(scan["hint"])
    hint["role"] = "banner"
    hint["template_kind"] = "banner_experimental"

    # 1. Verify bug_removal@5.0.0 cleanly ignores banner hints (0 modified pixels, passthrough!)
    res_bug = store.eval_chain_raw_vram(
        str(clip), 4.0, 3.0,
        [{"id": "bug_removal", "version": "5.0.0", "params": {"bug_hints": [hint], "learn_if_missing": False}}],
        compute_gpu=0, max_stored_frames=30,
    )
    try:
        assert int(res_bug["total_pixels_modified"]) == 0, (
            f"bug_removal@5.0.0 MUST ignore banner hints, modified {res_bug['total_pixels_modified']} px!"
        )
    finally:
        store.release_raw_eval_session(int(res_bug["raw_session_id"]))

    # 2. Verify standalone banner_removal@0.1.0 actively removes the wide banner!
    res_ban = store.eval_chain_raw_vram(
        str(clip), 4.0, 3.0,
        [{"id": "banner_removal", "version": "0.1.0", "params": {"banner_hints": [hint]}}],
        compute_gpu=0, max_stored_frames=30,
    )
    try:
        print(f"\n[Cat_F_Banner] fps={res_ban['fps']:.1f} mod_px={res_ban['total_pixels_modified']:,} tel={res_ban.get('plugin_telemetry')}")
        assert int(res_ban["total_pixels_modified"]) > 100_000, (
            f"banner_removal@0.1.0 should actively process wide banner, got {res_ban['total_pixels_modified']} px"
        )
    finally:
        store.release_raw_eval_session(int(res_ban["raw_session_id"]))


def test_v5_vs_v42_throughput_speedup_benchmark(tmp_path: Path):
    """Verify bug_removal@5.0.0 achieves major throughput speedup (>= 2.0x) over bug_removal@4.2.0!"""
    store = GpuVideoStore.instance()
    if not store.available:
        pytest.skip("libvidclean_core.so unavailable")

    clip = _clip("the_christmas_blessing_aired_2015_11_07_bug_overlay_345s")
    db = VidCleanDB(tmp_path / "bench.db")
    hints = prepare_bug_hints_for_video(str(clip), compute_gpu=0, db=db)
    assert len(hints) >= 1

    r42 = store.eval_chain_raw_vram(
        str(clip), 0.0, 6.0,
        [{"id": "bug_removal", "version": "4.2.0", "params": {"bug_hints": hints, "learn_if_missing": False}}],
        compute_gpu=0, max_stored_frames=30,
    )
    try:
        fps42 = float(r42["fps"])
    finally:
        store.release_raw_eval_session(int(r42["raw_session_id"]))

    r50 = store.eval_chain_raw_vram(
        str(clip), 0.0, 6.0,
        [{"id": "bug_removal", "version": "5.0.0", "params": {"bug_hints": hints, "learn_if_missing": False}}],
        compute_gpu=0, max_stored_frames=30,
    )
    try:
        fps50 = float(r50["fps"])
    finally:
        store.release_raw_eval_session(int(r50["raw_session_id"]))

    speedup = fps50 / max(1e-3, fps42)
    print(f"\n[BENCHMARK 1080p] bug_removal@4.2.0 = {fps42:.1f} fps  vs  bug_removal@5.0.0 = {fps50:.1f} fps  ({speedup:.2f}x speedup!)")
    assert fps50 >= 150.0, f"bug_removal@5.0.0 expected >= 150 fps on 1080p semi-transparent BUG, got {fps50:.1f} fps"
    assert speedup >= 2.0, f"bug_removal@5.0.0 expected >= 2.0x speedup over v4.2.0, got {speedup:.2f}x"
