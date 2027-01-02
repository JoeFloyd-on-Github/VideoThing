"""
GPU Edge-Rail Banner Scanner Precision & Recall Regression Suite.

Verifies that `scan_banner_hint_vram` (CUDA `banner_scan_kernels.cu`):
  - Detects all 6 diverse broadcast banner types (red actor cutout, solid green Up Next,
    white/silver animated Dollywood, translucent lower-third, QR-code banner, sliding ribbon).
  - Returns `found=False` (ZERO false positives!) on:
      * Clean negative controls (`mrs_miracle_2720s`)
      * Corner-BUG-only scenes with stationary props near the BUG — specifically
        `A Keller Christmas Vacation` @ 700s (Christmas tree & fairy light above BL BUG),
        plus `boyfriend_605s`, `ted_cooper_480s`, `ted_cooper_4752s`, and `silver_bells_300s`.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ai-workers"))
sys.path.insert(0, str(ROOT / "backend"))

from vidclean_ai.gpu_store import GpuVideoStore

CLIPS = ROOT / "research" / "testbench" / "clips"

BANNER_CASES = [
    # 6 real banners -> MUST detect (expect=True)
    ("good_witch_1173s_red_actor",      str(CLIPS / "good_witchs_gift_2015_one_third_actor_banner_1173s.mp4"), 0.0, 15.0, True),
    ("good_witch_5844s_green_upnext",   str(CLIPS / "good_witchs_gift_2015_up_next_solid_banner_5844s.mp4"),   0.0, 15.0, True),
    ("boyfriend_5706s_white_dollywood", str(CLIPS / "boyfriend_2019_fullwidth_animated_banner_5706s.mp4"),     0.0, 15.0, True),
    ("boyfriend_1468s_translucent",     str(CLIPS / "boyfriend_2019_translucent_lower_third_1468s.mp4"),       0.0, 15.0, True),
    ("make_or_break_150s_qr_banner",    str(CLIPS / "make_or_break_2025_qr_code_banner_150s.mp4"),             0.0, 15.0, True),
    ("silver_bells_5125s_candycane",    str(CLIPS / "silver_bells_2016_sliding_ribbon_banner_5125s.mp4"),      0.0, 15.0, True),
    ("keller_5129s_hallmarkplus_qr",    str(CLIPS / "keller_vacation_2025_hallmarkplus_qr_banner_5129s.mp4"),  0.0, 22.0, True),
    ("keller_1968s_hallmarkplus_red_qr", str(CLIPS / "keller_vacation_2025_hallmarkplus_red_qr_banner_1968s.mp4"), 0.0, 25.0, True),
    ("keller_4799s_winter_escape",      str(CLIPS / "keller_vacation_2025_winter_escape_banner_4799s.mp4"),     0.0, 22.0, True),
    # Clean negative control -> MUST reject (expect=False)
    ("mrs_miracle_2720s_clean_control", str(CLIPS / "call_me_mrs_miracle_2022_clean_no_bug_control_2720s.mp4"), 0.0, 15.0, False),
    # Corner-BUG-only scenes with stationary props -> MUST reject (expect=False)
    ("keller_700s_tree_and_light_bug",  str(CLIPS / "keller_vacation_2025_swapped_promo_bug_700s.mp4"),        0.0, 15.0, False),
    ("boyfriend_605s_corner_bug",       str(CLIPS / "boyfriend_for_christmas_2019_washed_snow_600s.mp4"),      0.0, 15.0, False),
    ("ted_cooper_480s_corner_bug",      str(CLIPS / "ted_cooper_2025_clean_progressive_dual_bug_480s.mp4"),    0.0, 15.0, False),
    ("ted_cooper_4752s_fake_bug",       str(CLIPS / "ted_cooper_2025_fake_overlay_bug_4752s.mp4"),             0.0, 15.0, False),
    ("silver_bells_300s_corner_bug",    str(CLIPS / "silver_bells_2016_bad_deinterlace_washed_300s.mp4"),      0.0, 15.0, False),
]


@pytest.mark.parametrize("case_id,path,start_sec,dur_sec,expect_found", BANNER_CASES, ids=[c[0] for c in BANNER_CASES])
def test_gpu_banner_scan_precision_recall(case_id: str, path: str, start_sec: float, dur_sec: float, expect_found: bool):
    if not os.path.exists(path):
        pytest.skip(f"Clip not present: {path}")
    store = GpuVideoStore.instance()
    if not store.available:
        pytest.skip("GpuVideoStore unavailable")

    info = store.ingest_file(path)
    try:
        res = store.scan_banner_hint_vram(int(info["handle"]), start_sec, dur_sec, "", compute_gpu=0)
        got = bool(res.get("found"))
        assert got == expect_found, (
            f"{case_id}: expected found={expect_found}, got found={got} "
            f"(reason={res.get('reason')}, mask_pct={res.get('mask_pct')})"
        )
    finally:
        store.release_handle(int(info["handle"]))


@pytest.mark.parametrize(
    "clip_name,dur_sec",
    [
        ("nine_lives_2014_banner_2974s_stars_live_purple.mp4", 26.0),
        ("nine_lives_2014_banner_1590s_devoted_purple.mp4", 22.0),
    ],
)
def test_gpu_full_movie_banner_scan_scene_bleed_trim(clip_name: str, dur_sec: float):
    """
    Verify full-movie `scan_movie_banners_vram` catches banners overlaid on locked-off
    high-detail shots (e.g. Hallmark STARS Live @ 2974s, Devoted @ 1590s) by trimming
    upward background scene-bleed instead of rejecting the banner with bh > 340 / by <= 668.
    """
    path = str(CLIPS / clip_name)
    if not os.path.exists(path):
        pytest.skip(f"Clip not present: {path}")
    store = GpuVideoStore.instance()
    if not store.available:
        pytest.skip("GpuVideoStore unavailable")

    info = store.ingest_file(path)
    try:
        res = store.scan_movie_banners_vram(int(info["handle"]), [(0.0, dur_sec)], "", compute_gpu=0)
        banners = res.get("banners") or []
        assert len(banners) >= 1, f"{clip_name}: expected >=1 banner from full scan, got {res}"
        h = banners[0].get("hint") or {}
        assert int(h.get("y", 0)) >= 780, f"{clip_name}: top-rail scene bleed not trimmed (y={h.get('y')})"
        assert int(h.get("h", 999)) <= 280, f"{clip_name}: banner height inflated by background (h={h.get('h')})"
    finally:
        store.release_handle(int(info["handle"]))
