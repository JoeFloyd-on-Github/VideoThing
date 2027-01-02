"""
Quantitative Banner Removal Benchmark & Failed-Case Regression Suite.

Measures `banner_removal` plugin versions against concrete, objective perceptual and geometric
quality gates rather than simple modified-pixel counts:
  1. Full Ground-Truth Banner + QR Box Mask Coverage (`full_mask_coverage_pct`, `qr_mask_coverage_pct`)
  2. Opaque Banner Chroma/Bar Elimination (`bar_color_removed_pct`)
  3. High-Contrast QR Box Elimination (`qr_box_removed_pct`)
  4. Interior Edge/Text Energy Reduction (`edge_energy_reduction_pct`)
  5. Top/Bottom Boundary Seam Discontinuity (`boundary_seam_l1`)
  6. Zero Outside-Banner Pixel Leakage (`outside_leak_px == 0`)

Failed Benchmark Cases (each tracked with `@pytest.mark.xfail(strict=True)` on the quality gate
so pytest prints live quantitative metrics every run and triggers `XPASS` as soon as a newer
`banner_removal` version actually solves that case):
  1. `keller_5129s_hallmarkplus_purple_qr`:
     Opaque full-width purple Hallmark+ "Second Chance Love" bar (`[72, 855, 1406, 189]`) +
     right-hand white QR box (`[1472, 845, 182, 196]`) over dark indoor scene.
  2. `keller_1968s_hallmarkplus_red_qr`:
     Opaque full-width red Hallmark+ "Twelve Dates 'Til Christmas" bar (`[74, 856, 1381, 186]`) +
     right-hand white QR box (`[1456, 856, 244, 190]`) over bright outdoor crowd scene.
  3. `keller_4799s_winter_escape`:
     Multi-color lower-third "Winter Escape / All Month Long" banner (`[728, 885, 1086, 145]`,
     navy crown badge + cream center ribbon + teal right ribbon, no QR box) over an outdoor
     crowd scene. User-rated partial/almost-working result on `banner_removal@0.1.0` with
     visible blur/color-smear artifacts.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "ai-workers", ROOT / "backend"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from vidclean_ai.gpu_store import GpuVideoStore

CLIPS_DIR = ROOT / "research" / "testbench" / "clips"
MANIFEST_PATH = ROOT / "research" / "testbench" / "manifest.json"


@dataclass(frozen=True)
class BannerBenchmarkCase:
    case_id: str
    clip_id: str
    scan_dur_sec: float
    eval_start_sec: float
    eval_dur_sec: float
    bar_color_kind: str  # "purple" | "red" | "winter_escape"
    bar_bbox_px: tuple[int, int, int, int]
    qr_bbox_px: tuple[int, int, int, int] | None
    full_bbox_px: tuple[int, int, int, int]
    xfail_reason: str
    category: str = "banner_removal_failed"
    expected_xfail: bool = True


FAILED_BANNER_CASES: list[BannerBenchmarkCase] = [
    BannerBenchmarkCase(
        case_id="keller_5129s_hallmarkplus_purple_qr",
        clip_id="keller_vacation_2025_hallmarkplus_qr_banner_5129s",
        scan_dur_sec=22.0,
        eval_start_sec=11.8,
        eval_dur_sec=2.0,
        bar_color_kind="purple",
        bar_bbox_px=(72, 855, 1406, 189),
        qr_bbox_px=(1472, 845, 182, 196),
        full_bbox_px=(72, 845, 1582, 199),
        xfail_reason=(
            "Known failed banner removal baseline on banner_removal@0.1.0: smears text inside "
            "the Hallmark+ purple bar while leaving the opaque purple rectangle and right-hand "
            "white QR box intact."
        ),
    ),
    BannerBenchmarkCase(
        case_id="keller_1968s_hallmarkplus_red_qr",
        clip_id="keller_vacation_2025_hallmarkplus_red_qr_banner_1968s",
        scan_dur_sec=25.0,
        eval_start_sec=11.3,
        eval_dur_sec=2.0,
        bar_color_kind="red",
        bar_bbox_px=(74, 856, 1381, 186),
        qr_bbox_px=(1456, 856, 244, 190),
        full_bbox_px=(74, 856, 1626, 190),
        xfail_reason=(
            "Known failed banner removal baseline on banner_removal@0.1.0: blurs text into red "
            "smear inside the opaque Hallmark+ red bar ('Twelve Dates Til Christmas') and leaves "
            "the solid red bar plus a blurry right-hand QR smudge over the crowd."
        ),
    ),
    BannerBenchmarkCase(
        case_id="keller_4799s_winter_escape",
        clip_id="keller_vacation_2025_winter_escape_banner_4799s",
        scan_dur_sec=22.0,
        eval_start_sec=11.4,
        eval_dur_sec=2.0,
        bar_color_kind="winter_escape",
        bar_bbox_px=(728, 885, 1086, 145),
        qr_bbox_px=None,
        full_bbox_px=(728, 885, 1086, 145),
        category="banner_removal_partial",
        expected_xfail=False,
        xfail_reason=(
            "Partial/almost-working banner removal baseline on banner_removal@0.1.0: covers the "
            "Winter Escape ribbon well but leaves blurred teal/cream/navy smear artifacts."
        ),
    ),
]


def _bar_color_mask(ycc: np.ndarray, kind: str) -> np.ndarray:
    Y, Cr, Cb = ycc[:, :, 0], ycc[:, :, 1], ycc[:, :, 2]
    if kind == "purple":
        return (Cr > 142) & (Cb > 145) & (Y > 25)
    if kind == "red":
        return (Cr > 165) & (Cb < 120) & (Y > 20)
    if kind == "winter_escape":
        teal = (Cr < 110) & (Cb > 124) & (Y > 65)
        cream = (Y > 195) & (Cr >= 115) & (Cr <= 145) & (Cb >= 105) & (Cb <= 135)
        navy = (Cb > 133) & (Cr < 122) & (Y < 130) & (Y > 30)
        return teal | cream | navy
    raise ValueError(f"Unsupported bar_color_kind: {kind}")


def _evaluate_banner_case(
    case: BannerBenchmarkCase,
    tmp_path: Path,
    *,
    plugin_version: str = "latest",
) -> dict[str, Any]:
    """Run GPU banner scan + `banner_removal` on `case` and return quantitative scorecard."""
    clip_path = CLIPS_DIR / f"{case.clip_id}.mp4"
    if not clip_path.exists():
        pytest.skip(f"Regression clip missing: {clip_path}")
    store = GpuVideoStore.instance()
    if not store.available:
        pytest.skip("libvidclean_core.so unavailable")

    info = store.ingest_file(str(clip_path))
    handle = int(info["handle"])
    scan_dir = tmp_path / f"{case.case_id}_scan"
    scan = store.scan_banner_hint_vram(handle, 0.0, case.scan_dur_sec, str(scan_dir), compute_gpu=0)
    assert scan.get("found") is True, f"Banner scanner failed on {case.case_id}: {scan}"

    hint = dict(scan["hint"])
    hint["role"] = "banner"
    hint["template_kind"] = "banner_experimental"

    hx, hy, hw, hh = int(hint["x"]), int(hint["y"]), int(hint["w"]), int(hint["h"])
    det_mask_full = np.zeros((1080, 1920), dtype=bool)
    mp = Path(str(hint.get("mask_path") or ""))
    if mp.exists() and hw > 0 and hh > 0:
        m_raw = np.frombuffer(mp.read_bytes(), dtype=np.uint8).reshape(hh, hw)
        det_mask_full[hy : hy + hh, hx : hx + hw] = m_raw > 32

    bx, by, bw, bh = case.bar_bbox_px
    fx, fy, fw, fh = case.full_bbox_px

    bar_mask_cov = 100.0 * float(np.mean(det_mask_full[by : by + bh, bx : bx + bw]))
    if case.qr_bbox_px is not None:
        qx, qy, qw, qh = case.qr_bbox_px
        qr_mask_cov: float | None = 100.0 * float(np.mean(det_mask_full[qy : qy + qh, qx : qx + qw]))
    else:
        qr_mask_cov = None
    full_mask_cov = 100.0 * float(np.mean(det_mask_full[fy : fy + fh, fx : fx + fw]))

    res = store.eval_chain_raw_vram(
        str(clip_path),
        case.eval_start_sec,
        case.eval_dur_sec,
        [{"id": "banner_removal", "version": plugin_version, "params": {"banner_hints": [hint]}}],
        compute_gpu=0,
        max_stored_frames=30,
    )
    try:
        sid = int(res["raw_session_id"])
        w, h = int(res["width"]), int(res["height"])
        mid_f = max(0, int(res["frames_stored"]) // 2)
        orig = store.get_raw_eval_tap_frame_bgr(sid, 0, mid_f, width=w, height=h)
        proc = store.get_raw_eval_tap_frame_bgr(sid, -1, mid_f, width=w, height=h)
        assert orig is not None and proc is not None

        orig_ycc = cv2.cvtColor(orig, cv2.COLOR_BGR2YCrCb)
        proc_ycc = cv2.cvtColor(proc, cv2.COLOR_BGR2YCrCb)

        # 1. Opaque colored banner bar elimination
        orig_bar_px = int(np.sum(_bar_color_mask(orig_ycc[by : by + bh, bx : bx + bw], case.bar_color_kind)))
        proc_bar_px = int(np.sum(_bar_color_mask(proc_ycc[by : by + bh, bx : bx + bw], case.bar_color_kind)))
        bar_removed_pct = 100.0 * max(0.0, orig_bar_px - proc_bar_px) / float(max(1, orig_bar_px))

        # 2. High-contrast white QR box elimination (when present)
        if case.qr_bbox_px is not None:
            qx, qy, qw, qh = case.qr_bbox_px
            o_q = orig_ycc[qy : qy + qh, qx : qx + qw]
            p_q = proc_ycc[qy : qy + qh, qx : qx + qw]
            orig_qr_px = int(np.sum((o_q[:, :, 0] > 185) & (np.abs(o_q[:, :, 1].astype(int) - 128) < 35)))
            proc_qr_px = int(np.sum((p_q[:, :, 0] > 185) & (np.abs(p_q[:, :, 1].astype(int) - 128) < 35)))
            qr_removed_pct: float | None = round(100.0 * max(0.0, orig_qr_px - proc_qr_px) / float(max(1, orig_qr_px)), 2)
        else:
            orig_qr_px = 0
            proc_qr_px = 0
            qr_removed_pct = None

        # 3. Sobel edge energy reduction inside combined GT banner+QR box
        og = orig_ycc[:, :, 0].astype(np.float32)
        pg = proc_ycc[:, :, 0].astype(np.float32)
        eo = np.hypot(cv2.Sobel(og, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(og, cv2.CV_32F, 0, 1, ksize=3))
        ep = np.hypot(cv2.Sobel(pg, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(pg, cv2.CV_32F, 0, 1, ksize=3))
        edge_before = float(np.mean(eo[fy : fy + fh, fx : fx + fw]))
        edge_after = float(np.mean(ep[fy : fy + fh, fx : fx + fw]))
        edge_red_pct = 100.0 * (edge_before - edge_after) / max(1e-3, edge_before)

        # 4. Top/bottom boundary seam discontinuity across GT banner top/bottom rails
        top_seam = float(np.mean(np.abs(pg[fy + 2, fx : fx + fw] - pg[max(0, fy - 4), fx : fx + fw])))
        bot_seam = float(np.mean(np.abs(pg[min(h - 1, fy + fh - 3), fx : fx + fw] - pg[min(h - 1, fy + fh + 3), fx : fx + fw])))
        boundary_seam_l1 = 0.5 * (top_seam + bot_seam)

        # 5. Outside-banner leakage check (strictly outside padded combined GT box)
        gt_pad = np.zeros((h, w), dtype=bool)
        gt_pad[max(0, fy - 24) : min(h, fy + fh + 24), max(0, fx - 24) : min(w, fx + fw + 24)] = True
        outside_leak_px = int(np.sum((~gt_pad) & (np.abs(og - pg) >= 2.0)))

        return {
            "case_id": case.case_id,
            "plugin": f"banner_removal@{plugin_version}",
            "bar_color_kind": case.bar_color_kind,
            "fps": round(float(res["fps"]), 1),
            "total_pixels_modified": int(res["total_pixels_modified"]),
            "detected_bbox_px": [hx, hy, hw, hh],
            "gt_full_bbox_px": list(case.full_bbox_px),
            "bar_mask_coverage_pct": round(bar_mask_cov, 2),
            "qr_mask_coverage_pct": round(qr_mask_cov, 2) if qr_mask_cov is not None else None,
            "full_mask_coverage_pct": round(full_mask_cov, 2),
            "orig_bar_px": orig_bar_px,
            "proc_bar_px": proc_bar_px,
            "bar_color_removed_pct": round(bar_removed_pct, 2),
            "orig_qr_px": orig_qr_px,
            "proc_qr_px": proc_qr_px,
            "qr_box_removed_pct": qr_removed_pct,
            "edge_before": round(edge_before, 2),
            "edge_after": round(edge_after, 2),
            "edge_energy_reduction_pct": round(edge_red_pct, 2),
            "boundary_seam_l1": round(boundary_seam_l1, 2),
            "outside_leak_px": outside_leak_px,
            "telemetry": res.get("plugin_telemetry") or [],
        }
    finally:
        store.release_raw_eval_session(int(res["raw_session_id"]))


@pytest.mark.parametrize("case", FAILED_BANNER_CASES, ids=[c.case_id for c in FAILED_BANNER_CASES])
def test_failed_banner_case_registered_and_measurable(case: BannerBenchmarkCase, tmp_path: Path) -> None:
    """Verify every failed banner benchmark clip is registered in manifest.json and produces full metrics."""
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    entry = next((c for c in (manifest.get("clips") or []) if c.get("clip_id") == case.clip_id), None)
    assert entry is not None, f"{case.clip_id} missing from manifest.json"
    assert entry["category"] == case.category
    assert Path(entry["clip_path"]).exists()

    score = _evaluate_banner_case(case, tmp_path, plugin_version="0.1.0")
    print(f"\n[BANNER REMOVAL BENCHMARK: {case.case_id}]", json.dumps(score, indent=2))
    assert score["orig_bar_px"] > 100_000
    if case.qr_bbox_px is not None:
        assert score["orig_qr_px"] > 4_000
    assert score["outside_leak_px"] == 0, f"Banner removal must not leak outside banner ROI: {score}"


@pytest.mark.parametrize(
    "case",
    [
        pytest.param(
            c,
            id=c.case_id,
            marks=pytest.mark.xfail(strict=True, reason=c.xfail_reason) if c.expected_xfail else (),
        )
        for c in FAILED_BANNER_CASES
    ],
)
def test_banner_removal_quality_gate(case: BannerBenchmarkCase, tmp_path: Path) -> None:
    """
    Target acceptance gate for measuring future `banner_removal` plugin versions:
      - Covers >= 85% of full banner+QR bbox AND >= 80% of the separate QR code box
      - Eliminates >= 90% of the opaque colored banner bar pixels
      - Eliminates >= 85% of the bright white QR code box pixels
      - Reduces interior banner/QR Sobel edge energy by >= 55%
      - Keeps top/bottom boundary seam L1 <= 18.0 with 0 outside-ROI pixel leakage
    """
    score = _evaluate_banner_case(case, tmp_path, plugin_version="latest")
    print(f"\n[QUALITY GATE: {case.case_id}]", json.dumps(score, indent=2))

    assert score["outside_leak_px"] == 0, f"Outside-ROI leakage: {score['outside_leak_px']} px"
    assert score["full_mask_coverage_pct"] >= 85.0, (
        f"Incomplete banner mask coverage: {score['full_mask_coverage_pct']}% < 85% "
        f"(detected={score['detected_bbox_px']} vs gt={score['gt_full_bbox_px']})"
    )
    if case.qr_bbox_px is not None:
        assert score["qr_mask_coverage_pct"] >= 80.0, (
            f"Right-hand QR box missed by banner mask: {score['qr_mask_coverage_pct']}% < 80%"
        )
    assert score["bar_color_removed_pct"] >= 90.0, (
        f"Opaque {case.bar_color_kind} bar not removed: only {score['bar_color_removed_pct']}% removed "
        f"({score['proc_bar_px']:,} / {score['orig_bar_px']:,} {case.bar_color_kind} px still visible!)"
    )
    if case.qr_bbox_px is not None:
        assert score["qr_box_removed_pct"] >= 85.0, (
            f"White QR code box not removed: only {score['qr_box_removed_pct']}% removed "
            f"({score['proc_qr_px']:,} / {score['orig_qr_px']:,} white QR px still visible!)"
        )
    assert score["edge_energy_reduction_pct"] >= 55.0, (
        f"Insufficient banner edge/text removal: {score['edge_energy_reduction_pct']}% < 55%"
    )
    assert score["boundary_seam_l1"] <= 18.0, (
        f"Visible banner boundary seam artifact: seam_l1={score['boundary_seam_l1']} > 18.0"
    )


NINE_LIVES_ALL_9_CLIPS: list[str] = [
    "nine_lives_2014_banner_156s_twelve_days_red_qr",
    "nine_lives_2014_banner_855s_holly_firehouse",
    "nine_lives_2014_banner_1248s_paris_teal_qr",
    "nine_lives_2014_banner_1590s_devoted_purple",
    "nine_lives_2014_banner_2543s_biltmore_left",
    "nine_lives_2014_banner_3313s_holly_crimson_mint",
    "nine_lives_2014_banner_3909s_devoted_purple_day",
    "nine_lives_2014_banner_4302s_paris_purple_qr",
    "nine_lives_2014_banner_4700s_christmas_sea_red",
    "nine_lives_2014_banner_5513s_good_taste_red_qr",
    "nine_lives_2014_banner_6320s_countdown_gold",
    "nine_lives_2014_banner_6670s_holly_crimson_dark",
]

NINE_LIVES_COLOR_EXCLUSION_CASES: list[tuple[str, float]] = [
    ("nine_lives_2014_banner_156s_twelve_days_red_qr", 14.0),
    ("nine_lives_2014_banner_1248s_paris_teal_qr", 11.0),
    ("nine_lives_2014_banner_4302s_paris_purple_qr", 11.7),
    ("nine_lives_2014_banner_4700s_christmas_sea_red", 11.8),
    ("nine_lives_2014_banner_5513s_good_taste_red_qr", 11.2),
    ("nine_lives_2014_banner_6320s_countdown_gold", 11.7),
]


def test_nine_lives_all_9_banners_registered_in_manifest() -> None:
    """All 9 banners mined from The Nine Lives of Christmas 2014 must be registered in manifest.json."""
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    by_id = {c["clip_id"]: c for c in (manifest.get("clips") or [])}
    for cid in NINE_LIVES_ALL_9_CLIPS:
        assert cid in by_id, f"{cid} missing from manifest.json"
        assert Path(by_id[cid]["clip_path"]).exists(), f"Missing clip file: {by_id[cid]['clip_path']}"


@pytest.mark.parametrize("clip_id,eval_start_sec", NINE_LIVES_COLOR_EXCLUSION_CASES, ids=[c[0] for c in NINE_LIVES_COLOR_EXCLUSION_CASES])
def test_nine_lives_banner_color_exclusion_and_removal(clip_id: str, eval_start_sec: float, tmp_path: Path) -> None:
    """
    Verify GPU `banner_removal` removes >= 90% of banner-exclusive colors (colors inside the
    banner box not seen in the surrounding video) and reduces interior Sobel edges by >= 75%
    with 0 outside-ROI leakage across The Nine Lives of Christmas 2014 banners.
    """
    clip_path = CLIPS_DIR / f"{clip_id}.mp4"
    if not clip_path.exists():
        pytest.skip(f"Regression clip missing: {clip_path}")
    store = GpuVideoStore.instance()
    if not store.available:
        pytest.skip("libvidclean_core.so unavailable")

    info = store.ingest_file(str(clip_path))
    handle = int(info["handle"])
    scan = store.scan_banner_hint_vram(handle, 0.0, 22.0, str(tmp_path / f"scan_{clip_id}"), compute_gpu=0)
    assert scan.get("found") is True, f"Banner scan failed on {clip_id}: {scan}"
    hint = dict(scan["hint"])
    hint["role"] = "banner"
    hint["template_kind"] = "banner_experimental"

    res = store.eval_chain_raw_vram(
        str(clip_path),
        eval_start_sec,
        1.5,
        [{"id": "banner_removal", "version": "latest", "params": {"banner_hints": [hint]}}],
        compute_gpu=0,
        max_stored_frames=20,
    )
    try:
        sid = int(res["raw_session_id"])
        w, h = int(res["width"]), int(res["height"])
        mid = max(0, int(res["frames_stored"]) // 2)
        orig = store.get_raw_eval_tap_frame_bgr(sid, 0, mid, width=w, height=h)
        proc = store.get_raw_eval_tap_frame_bgr(sid, -1, mid, width=w, height=h)
        assert orig is not None and proc is not None

        bx, by, bw, bh = int(hint["x"]), int(hint["y"]), int(hint["w"]), int(hint["h"])
        orig_ycc = cv2.cvtColor(orig, cv2.COLOR_BGR2YCrCb)
        proc_ycc = cv2.cvtColor(proc, cv2.COLOR_BGR2YCrCb)

        # Build clean surround UV gamut outside banner box (32x32 bins)
        ring = np.zeros((h, w), dtype=bool)
        ring[max(0, by - 28) : min(h, by + bh + 28), max(0, bx - 28) : min(w, bx + bw + 28)] = True
        ring[max(0, by - 4) : min(h, by + bh + 4), max(0, bx - 4) : min(w, bx + bw + 4)] = False
        s_cr = (orig_ycc[:, :, 1][ring] >> 3).astype(np.int32)
        s_cb = (orig_ycc[:, :, 2][ring] >> 3).astype(np.int32)
        hist = np.zeros((32, 32), dtype=np.int32)
        np.add.at(hist, (s_cr, s_cb), 1)
        hist_dil = cv2.dilate(hist.astype(np.float32), np.ones((3, 3), dtype=np.float32))

        def _banner_only_chroma_px(ycc_roi: np.ndarray) -> int:
            cr = ycc_roi[:, :, 1].astype(np.int32)
            cb = ycc_roi[:, :, 2].astype(np.int32)
            sat = np.hypot(cr - 128, cb - 128) >= 18.0
            absent = hist_dil[cr >> 3, cb >> 3] < 6.0
            return int(np.sum(sat & absent))

        o_excl = _banner_only_chroma_px(orig_ycc[by : by + bh, bx : bx + bw])
        p_excl = _banner_only_chroma_px(proc_ycc[by : by + bh, bx : bx + bw])
        excl_removed_pct = 100.0 * max(0, o_excl - p_excl) / float(max(1, o_excl))

        og = orig_ycc[:, :, 0].astype(np.float32)
        pg = proc_ycc[:, :, 0].astype(np.float32)
        eo = float(np.mean(np.hypot(cv2.Sobel(og, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(og, cv2.CV_32F, 0, 1, ksize=3))[by : by + bh, bx : bx + bw]))
        ep = float(np.mean(np.hypot(cv2.Sobel(pg, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(pg, cv2.CV_32F, 0, 1, ksize=3))[by : by + bh, bx : bx + bw]))
        edge_red_pct = 100.0 * (eo - ep) / max(1e-3, eo)

        pad = np.zeros((h, w), dtype=bool)
        pad[max(0, by - 24) : min(h, by + bh + 24), max(0, bx - 24) : min(w, bx + bw + 24)] = True
        outside_leak = int(np.sum((~pad) & (np.abs(og - pg) >= 2.0)))

        assert outside_leak == 0, f"{clip_id}: outside leak {outside_leak} px"
        assert edge_red_pct >= 75.0, f"{clip_id}: edge reduction {edge_red_pct:.1f}% < 75%"
        if o_excl >= 500:
            assert excl_removed_pct >= 90.0, (
                f"{clip_id}: banner-exclusive color bleed! only {excl_removed_pct:.1f}% removed ({p_excl}/{o_excl} px left)"
            )
    finally:
        store.release_raw_eval_session(int(res["raw_session_id"]))


def test_banner_removal_pts_time_window_fast_bypass(tmp_path: Path) -> None:
    """
    Verify `banner_removal` bypasses Sobel/NCC locate & inpainting when frame PTS is outside
    the detected [start_sec - pad, end_sec + pad] window, and activates cleanly inside it.
    """
    clip_path = CLIPS_DIR / "nine_lives_2014_banner_4700s_christmas_sea_red.mp4"
    if not clip_path.exists():
        pytest.skip(f"Regression clip missing: {clip_path}")
    store = GpuVideoStore.instance()
    if not store.available:
        pytest.skip("libvidclean_core.so unavailable")

    info = store.ingest_file(str(clip_path))
    handle = int(info["handle"])
    scan = store.scan_banner_hint_vram(handle, 0.0, 22.0, str(tmp_path / "scan_bypass"), compute_gpu=0)
    assert scan.get("found") is True
    hint = dict(scan["hint"])
    hint["role"] = "banner"
    hint["template_kind"] = "banner_experimental"
    # Banner is active around 8..16s inside this 22s clip
    hint["start_sec"] = 9.0
    hint["end_sec"] = 15.0
    hint["peak_sec"] = 11.8

    # 1. Outside window (0.5..2.0s with pad=2.0 -> window [7.0..17.0]): MUST fast-bypass!
    res_out = store.eval_chain_raw_vram(
        str(clip_path),
        0.5,
        1.5,
        [{"id": "banner_removal", "version": "latest", "params": {"banner_hints": [hint], "time_pad_sec": 2.0}}],
        compute_gpu=0,
        max_stored_frames=10,
    )
    try:
        assert int(res_out["total_pixels_modified"]) == 0
        tel_out = (res_out.get("plugin_telemetry") or [{}])[0]
        assert "time-bypass" in str(tel_out.get("notes") or ""), f"Expected time-bypass telemetry, got {tel_out}"
    finally:
        store.release_raw_eval_session(int(res_out["raw_session_id"]))

    # 2. Inside window (11.2..12.2s): MUST activate and remove the banner!
    res_in = store.eval_chain_raw_vram(
        str(clip_path),
        11.2,
        1.0,
        [{"id": "banner_removal", "version": "latest", "params": {"banner_hints": [hint], "time_pad_sec": 2.0}}],
        compute_gpu=0,
        max_stored_frames=10,
    )
    try:
        assert int(res_in["total_pixels_modified"]) > 1_000_000
        tel_in = (res_in.get("plugin_telemetry") or [{}])[0]
        assert "active=1/1" in str(tel_in.get("notes") or ""), f"Expected active=1/1 telemetry, got {tel_in}"
    finally:
        store.release_raw_eval_session(int(res_in["raw_session_id"]))


def test_banner_removal_multiphase_animated_and_clean_post_frame(tmp_path: Path) -> None:
    """
    Regression test for multi-phase/animated banners (`nine_lives_2014_banner_1248s_paris_teal_qr`):
      - Phase 1 (10.0s): Teal "Paris is Always a Good Idea" bar + far-left purple edge slivers
        must be cleanly removed (`>= 95%` purple slivers gone).
      - Phase 2 (16.0s): Purple "k+ | Hallmark+" morph phase (where Sobel template NCC drops)
        must still activate via GPU surround-gamut color fallback and remove `>= 90%` of purple ink.
      - Post-banner (20.0s): Clean frame immediately after banner disappears must remain untouched
        (`0` pixels modified).
    """
    clip_path = CLIPS_DIR / "nine_lives_2014_banner_1248s_paris_teal_qr.mp4"
    if not clip_path.exists():
        pytest.skip(f"Regression clip missing: {clip_path}")
    store = GpuVideoStore.instance()
    if not store.available:
        pytest.skip("libvidclean_core.so unavailable")

    info = store.ingest_file(str(clip_path))
    handle = int(info["handle"])
    scan = store.scan_banner_hint_vram(handle, 0.0, 22.0, str(tmp_path / "scan_multiphase"), compute_gpu=0)
    assert scan.get("found") is True, f"Banner scan failed: {scan}"
    hint = dict(scan["hint"])
    hint["role"] = "banner"
    hint["template_kind"] = "banner_experimental"

    def _count_purple_px(bgr: np.ndarray, bx: int, by: int, bw: int, bh: int) -> int:
        ycc = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
        roi = ycc[max(0, by - 12) : by + bh + 12, max(0, bx - 32) : bx + bw + 32]
        return int(np.sum((roi[:, :, 1] > 142) & (roi[:, :, 2] > 152)))

    bx, by, bw, bh = int(hint["x"]), int(hint["y"]), int(hint["w"]), int(hint["h"])

    # 1. Teal phase + far-left purple slivers (10.0s)
    res_teal = store.eval_chain_raw_vram(
        str(clip_path), 10.0, 1.0,
        [{"id": "banner_removal", "version": "latest", "params": {"banner_hints": [hint]}}],
        compute_gpu=0, max_stored_frames=10,
    )
    try:
        sid = int(res_teal["raw_session_id"])
        w, h = int(res_teal["width"]), int(res_teal["height"])
        mid = max(0, int(res_teal["frames_stored"]) // 2)
        orig = store.get_raw_eval_tap_frame_bgr(sid, 0, mid, width=w, height=h)
        proc = store.get_raw_eval_tap_frame_bgr(sid, -1, mid, width=w, height=h)
        assert orig is not None and proc is not None
        p_before = _count_purple_px(orig, bx, by, bw, bh)
        p_after = _count_purple_px(proc, bx, by, bw, bh)
        assert int(res_teal["total_pixels_modified"]) > 1_000_000
        if p_before >= 100:
            assert p_after <= int(0.05 * p_before), f"Far-left purple slivers left on teal phase: {p_before} -> {p_after}"
    finally:
        store.release_raw_eval_session(int(res_teal["raw_session_id"]))

    # 2. Purple "k+ | Hallmark+" morph phase (16.0s)
    res_purple = store.eval_chain_raw_vram(
        str(clip_path), 16.0, 1.0,
        [{"id": "banner_removal", "version": "latest", "params": {"banner_hints": [hint]}}],
        compute_gpu=0, max_stored_frames=10,
    )
    try:
        sid = int(res_purple["raw_session_id"])
        w, h = int(res_purple["width"]), int(res_purple["height"])
        mid = max(0, int(res_purple["frames_stored"]) // 2)
        orig = store.get_raw_eval_tap_frame_bgr(sid, 0, mid, width=w, height=h)
        proc = store.get_raw_eval_tap_frame_bgr(sid, -1, mid, width=w, height=h)
        assert orig is not None and proc is not None
        p_before = _count_purple_px(orig, bx, by, bw, bh)
        p_after = _count_purple_px(proc, bx, by, bw, bh)
        removed_pct = 100.0 * max(0, p_before - p_after) / float(max(1, p_before))
        assert p_before > 50_000, f"Expected purple Hallmark+ phase at 16s, got only {p_before} purple px"
        assert int(res_purple["total_pixels_modified"]) > 1_000_000
        assert removed_pct >= 90.0, f"Purple Hallmark+ morph phase not removed: {removed_pct:.1f}% ({p_before} -> {p_after})"
    finally:
        store.release_raw_eval_session(int(res_purple["raw_session_id"]))

    # 3. Clean post-banner frame (20.0s) must NOT trigger false removal
    res_clean = store.eval_chain_raw_vram(
        str(clip_path), 20.0, 1.0,
        [{"id": "banner_removal", "version": "latest", "params": {"banner_hints": [hint]}}],
        compute_gpu=0, max_stored_frames=10,
    )
    try:
        assert int(res_clean["total_pixels_modified"]) == 0, (
            f"Clean post-banner frame at 20s was modified ({res_clean['total_pixels_modified']} px)"
        )
    finally:
        store.release_raw_eval_session(int(res_clean["raw_session_id"]))


def test_banner_removal_color_guided_bottom_slide_and_bidirectional_window(tmp_path: Path) -> None:
    """
    Regression test for `nine_lives_2014_banner_2974s_stars_live_purple.mp4` (Hallmark STARS Live):
      - Bi-directional time search expands `start_sec` backward to <= 3.0s (catching Phase 1 before 5.5s).
      - Clean pre-banner (0.2s) and clean post-banner (21.5s) frames stay completely untouched (0 px modified).
      - Static home (12.0s) AND bottom slide-out frames (20.2s @ dy=+102px, 20.3s @ dy=+188px)
        all remove >= 90% of purple banner pixels via GPU color-guided rigid mask translation.
    """
    clip_path = CLIPS_DIR / "nine_lives_2014_banner_2974s_stars_live_purple.mp4"
    if not clip_path.exists():
        pytest.skip(f"Regression clip missing: {clip_path}")
    store = GpuVideoStore.instance()
    if not store.available:
        pytest.skip("libvidclean_core.so unavailable")

    info = store.ingest_file(str(clip_path))
    handle = int(info["handle"])
    scan = store.scan_banner_hint_vram(handle, 0.0, 26.0, str(tmp_path / "scan_2974_slide"), compute_gpu=0)
    assert scan.get("found") is True, f"Banner scan failed on 2974s clip: {scan}"
    assert float(scan.get("start_sec", 99.0)) <= 3.0, (
        f"Bi-directional search did not expand start_sec into Phase 1: {scan.get('start_sec')}s > 3.0s"
    )
    hint = dict(scan["hint"])
    hint["role"] = "banner"
    hint["template_kind"] = "banner_experimental"
    hint["start_sec"] = float(scan["start_sec"])
    hint["end_sec"] = float(scan["end_sec"])

    def _purple_px(bgr: np.ndarray) -> int:
        ycc = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
        roi = ycc[840:1080, 200:1650]
        return int(np.sum((roi[:, :, 1] > 142) & (roi[:, :, 2] > 152)))

    # 1. Clean pre-banner (0.2s) & post-banner (21.5s): MUST modify 0 pixels!
    for label, ts in [("clean_pre", 0.1), ("clean_post", 21.3)]:
        res = store.eval_chain_raw_vram(
            str(clip_path), ts, 0.4,
            [{"id": "banner_removal", "version": "latest", "params": {"banner_hints": [hint]}}],
            compute_gpu=0, max_stored_frames=10,
        )
        try:
            assert int(res["total_pixels_modified"]) == 0, f"{label} frame modified: {res['total_pixels_modified']} px"
        finally:
            store.release_raw_eval_session(int(res["raw_session_id"]))

    # 2. Active phases: Phase 1 (2.5s), Home (12.0s), Bottom Slide-Out (20.2s & 20.3s)
    for label, ts, dur, min_pct in [
        ("phase1_2.5s", 2.3, 0.4, 88.0),
        ("home_12.0s", 11.8, 0.4, 95.0),
        ("slide_out_20.2s", 20.15, 0.12, 95.0),
        ("slide_out_20.3s", 20.26, 0.08, 95.0),
    ]:
        res = store.eval_chain_raw_vram(
            str(clip_path), ts, dur,
            [{"id": "banner_removal", "version": "latest", "params": {"banner_hints": [hint]}}],
            compute_gpu=0, max_stored_frames=12,
        )
        try:
            sid = int(res["raw_session_id"])
            w, h = int(res["width"]), int(res["height"])
            mid = max(0, int(res["frames_stored"]) // 2)
            o = store.get_raw_eval_tap_frame_bgr(sid, 0, mid, width=w, height=h)
            pr = store.get_raw_eval_tap_frame_bgr(sid, -1, mid, width=w, height=h)
            assert o is not None and pr is not None
            pb, pa = _purple_px(o), _purple_px(pr)
            assert pb > 5_000, f"{label}: expected banner purple pixels, got {pb}"
            rem_pct = 100.0 * max(0, pb - pa) / float(max(1, pb))
            assert rem_pct >= min_pct, f"{label}: only {rem_pct:.1f}% removed ({pb} -> {pa})"
        finally:
            store.release_raw_eval_session(sid)


def test_banner_removal_irregular_actor_head_and_purple_gradient_edges(tmp_path: Path) -> None:
    """
    Regression tests for:
      1. `nine_lives_2014_banner_5871s_toast_italy_head.mp4`: irregular actor-head protrusion
         sticking above the horizontal banner bar must NOT be sliced off by upper-stalk trim
         (`y <= 835`) and must achieve >= 85% Sobel edge reduction across the head region.
      2. `nine_lives_2014_banner_3909s_devoted_purple_day.mp4`: slanted purple gradient banner
         must remove >= 99.5% of purple banner pixels (zero visible purple slivers on either edge).
    """
    store = GpuVideoStore.instance()
    if not store.available:
        pytest.skip("libvidclean_core.so unavailable")

    # 1. Toast to Italy irregular actor-head protrusion (5871s)
    p5871 = CLIPS_DIR / "nine_lives_2014_banner_5871s_toast_italy_head.mp4"
    if not p5871.exists():
        pytest.skip(f"Clip missing: {p5871}")
    info1 = store.ingest_file(str(p5871))
    scan1 = store.scan_movie_banners_vram(int(info1["handle"]), [(0.0, 22.0)], str(tmp_path / "scan_5871"), compute_gpu=0)
    assert scan1.get("banners"), f"5871s Toast to Italy banner not detected: {scan1}"
    b1 = scan1["banners"][0]
    h1 = dict(b1["hint"])
    assert int(h1["y"]) <= 835, f"5871s actor head protrusion sliced off by upper trim (y={h1['y']} > 835)"
    h1.update({"role": "banner", "template_kind": "banner_experimental", "start_sec": b1["start_sec"], "end_sec": b1["end_sec"]})
    res1 = store.eval_chain_raw_vram(
        str(p5871), 11.8, 0.8,
        [{"id": "banner_removal", "version": "latest", "params": {"banner_hints": [h1]}}],
        compute_gpu=0, max_stored_frames=10,
    )
    try:
        sid = int(res1["raw_session_id"])
        w, hh = int(res1["width"]), int(res1["height"])
        mid = max(0, int(res1["frames_stored"]) // 2)
        o = store.get_raw_eval_tap_frame_bgr(sid, 0, mid, width=w, height=hh)
        pr = store.get_raw_eval_tap_frame_bgr(sid, -1, mid, width=w, height=hh)
        assert o is not None and pr is not None
        og = cv2.cvtColor(o, cv2.COLOR_BGR2GRAY).astype(np.float32)
        pg = cv2.cvtColor(pr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        eo = float(np.mean(np.hypot(cv2.Sobel(og, cv2.CV_32F, 1, 0), cv2.Sobel(og, cv2.CV_32F, 0, 1))[815:865, 1010:1120]))
        ep = float(np.mean(np.hypot(cv2.Sobel(pg, cv2.CV_32F, 1, 0), cv2.Sobel(pg, cv2.CV_32F, 0, 1))[815:865, 1010:1120]))
        red_pct = 100.0 * (eo - ep) / max(1e-3, eo)
        assert red_pct >= 85.0, f"5871s actor head not cleanly removed: edge reduction {red_pct:.1f}% < 85%"
    finally:
        store.release_raw_eval_session(int(res1["raw_session_id"]))

    # 2. Absolutely Devoted to You purple gradient banner (3909s)
    p3909 = CLIPS_DIR / "nine_lives_2014_banner_3909s_devoted_purple_day.mp4"
    if not p3909.exists():
        pytest.skip(f"Clip missing: {p3909}")
    info2 = store.ingest_file(str(p3909))
    scan2 = store.scan_movie_banners_vram(int(info2["handle"]), [(0.0, 22.0)], str(tmp_path / "scan_3909"), compute_gpu=0)
    assert scan2.get("banners"), f"3909s Devoted banner not detected: {scan2}"
    b2 = scan2["banners"][0]
    h2 = dict(b2["hint"])
    h2.update({"role": "banner", "template_kind": "banner_experimental", "start_sec": b2["start_sec"], "end_sec": b2["end_sec"]})
    res2 = store.eval_chain_raw_vram(
        str(p3909), 11.0, 0.8,
        [{"id": "banner_removal", "version": "latest", "params": {"banner_hints": [h2]}}],
        compute_gpu=0, max_stored_frames=10,
    )
    try:
        sid = int(res2["raw_session_id"])
        w, hh = int(res2["width"]), int(res2["height"])
        mid = max(0, int(res2["frames_stored"]) // 2)
        o = store.get_raw_eval_tap_frame_bgr(sid, 0, mid, width=w, height=hh)
        pr = store.get_raw_eval_tap_frame_bgr(sid, -1, mid, width=w, height=hh)
        assert o is not None and pr is not None
        oy = cv2.cvtColor(o, cv2.COLOR_BGR2YCrCb)[850:1060, 760:1860]
        py = cv2.cvtColor(pr, cv2.COLOR_BGR2YCrCb)[850:1060, 760:1860]
        pb = int(np.sum((oy[:, :, 1] > 142) & (oy[:, :, 2] > 152)))
        pa = int(np.sum((py[:, :, 1] > 142) & (py[:, :, 2] > 152)))
        rem_pct = 100.0 * max(0, pb - pa) / float(max(1, pb))
        assert pb > 50_000
        assert rem_pct >= 99.5, f"3909s purple gradient sliver left behind: {rem_pct:.2f}% ({pb} -> {pa})"
    finally:
        store.release_raw_eval_session(int(res2["raw_session_id"]))
