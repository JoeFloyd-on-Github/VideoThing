"""
Quantitative Banner Removal Benchmark & Failed-Case Regression Suite.

Measures `banner_removal` plugin versions against concrete, objective perceptual and geometric
quality gates rather than simple modified-pixel counts:
  1. Full Ground-Truth Banner + QR Box Mask Coverage (`gt_bbox_coverage_pct`, `qr_box_coverage_pct`)
  2. Opaque Banner Chroma/Bar Elimination (`purple_bar_removed_pct`)
  3. High-Contrast QR Box Elimination (`qr_box_removed_pct`)
  4. Interior Edge/Text Energy Reduction (`edge_energy_reduction_pct`)
  5. Top/Bottom Boundary Seam Discontinuity (`boundary_seam_l1`)
  6. Zero Outside-Banner Pixel Leakage (`outside_leak_px == 0`)

Failed Benchmark Cases:
  - `keller_vacation_2025_hallmarkplus_qr_banner_5129s`:
    Full-width opaque purple Hallmark+ "Second Chance Love" bar (`[72, 855, 1406, 189]`) +
    adjacent white QR code box (`[1472, 845, 182, 196]`, combined `[72, 845, 1582, 199]`)
    from *A Keller Christmas Vacation* @ 5129.8s.
    On `banner_removal@0.1.0`, interior text is smeared into purple while the opaque purple
    bar itself and the white QR box remain largely intact. Tracked as `@pytest.mark.xfail(strict=True)`
    so every future `banner_removal` version is objectively measured against it and pytest flags
    `XPASS` the moment the plugin actually solves it.
"""

from __future__ import annotations

import json
import sys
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

KELLER_5129_CLIP = CLIPS_DIR / "keller_vacation_2025_hallmarkplus_qr_banner_5129s.mp4"
KELLER_5129_PURPLE_BBOX = (72, 855, 1406, 189)   # x, y, w, h at 1920x1080
KELLER_5129_QR_BBOX = (1472, 845, 182, 196)      # x, y, w, h at 1920x1080
KELLER_5129_FULL_BBOX = (72, 845, 1582, 199)     # combined opaque bar + QR box


def _evaluate_keller_5129_banner_removal(
    tmp_path: Path,
    *,
    plugin_version: str = "latest",
) -> dict[str, Any]:
    """Run GPU banner scan + `banner_removal` on the Keller 5129s clip and return full scorecard."""
    if not KELLER_5129_CLIP.exists():
        pytest.skip(f"Regression clip missing: {KELLER_5129_CLIP}")
    store = GpuVideoStore.instance()
    if not store.available:
        pytest.skip("libvidclean_core.so unavailable")

    info = store.ingest_file(str(KELLER_5129_CLIP))
    handle = int(info["handle"])
    scan_dir = tmp_path / "keller_5129_scan"
    scan = store.scan_banner_hint_vram(handle, 0.0, 22.0, str(scan_dir), compute_gpu=0)
    assert scan.get("found") is True, f"Banner scanner failed to detect Keller 5129s banner: {scan}"

    hint = dict(scan["hint"])
    hint["role"] = "banner"
    hint["template_kind"] = "banner_experimental"

    # Measure detected mask coverage against ground-truth purple bar and QR box
    hx, hy, hw, hh = int(hint["x"]), int(hint["y"]), int(hint["w"]), int(hint["h"])
    det_mask_full = np.zeros((1080, 1920), dtype=bool)
    mp = Path(str(hint.get("mask_path") or ""))
    if mp.exists() and hw > 0 and hh > 0:
        m_raw = np.frombuffer(mp.read_bytes(), dtype=np.uint8).reshape(hh, hw)
        det_mask_full[hy : hy + hh, hx : hx + hw] = m_raw > 32

    px, py, pw, ph = KELLER_5129_PURPLE_BBOX
    qx, qy, qw, qh = KELLER_5129_QR_BBOX
    fx, fy, fw, fh = KELLER_5129_FULL_BBOX

    purple_mask_cov = 100.0 * float(np.mean(det_mask_full[py : py + ph, px : px + pw]))
    qr_mask_cov = 100.0 * float(np.mean(det_mask_full[qy : qy + qh, qx : qx + qw]))
    full_mask_cov = 100.0 * float(np.mean(det_mask_full[fy : fy + fh, fx : fx + fw]))

    # Evaluate `banner_removal` across 2.0s centered on the peak banner plateau (clip t=11.8..13.8s -> movie 5128.8..5130.8s)
    res = store.eval_chain_raw_vram(
        str(KELLER_5129_CLIP),
        11.8,
        2.0,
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

        # 1. Opaque purple bar signature pixels inside GT purple bbox (Cr > 142 & Cb > 145 & Y > 25)
        o_p = orig_ycc[py : py + ph, px : px + pw]
        p_p = proc_ycc[py : py + ph, px : px + pw]
        orig_purple_px = int(np.sum((o_p[:, :, 1] > 142) & (o_p[:, :, 2] > 145) & (o_p[:, :, 0] > 25)))
        proc_purple_px = int(np.sum((p_p[:, :, 1] > 142) & (p_p[:, :, 2] > 145) & (p_p[:, :, 0] > 25)))
        purple_removed_pct = 100.0 * max(0.0, orig_purple_px - proc_purple_px) / float(max(1, orig_purple_px))

        # 2. High-contrast white QR code box pixels inside GT QR bbox (Y > 205 & neutral chroma)
        o_q = orig_ycc[qy : qy + qh, qx : qx + qw]
        p_q = proc_ycc[qy : qy + qh, qx : qx + qw]
        orig_qr_px = int(np.sum((o_q[:, :, 0] > 205) & (np.abs(o_q[:, :, 1].astype(int) - 128) < 25) & (np.abs(o_q[:, :, 2].astype(int) - 128) < 25)))
        proc_qr_px = int(np.sum((p_q[:, :, 0] > 205) & (np.abs(p_q[:, :, 1].astype(int) - 128) < 25) & (np.abs(p_q[:, :, 2].astype(int) - 128) < 25)))
        qr_removed_pct = 100.0 * max(0.0, orig_qr_px - proc_qr_px) / float(max(1, orig_qr_px))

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

        # 5. Outside-banner leakage check (outside padded combined GT box)
        gt_pad = np.zeros((h, w), dtype=bool)
        gt_pad[max(0, fy - 24) : min(h, fy + fh + 24), max(0, fx - 24) : min(w, fx + fw + 24)] = True
        outside_leak_px = int(np.sum((~gt_pad) & (np.abs(og - pg) >= 2.0)))

        return {
            "plugin": f"banner_removal@{plugin_version}",
            "fps": round(float(res["fps"]), 1),
            "total_pixels_modified": int(res["total_pixels_modified"]),
            "detected_bbox_px": [hx, hy, hw, hh],
            "gt_full_bbox_px": list(KELLER_5129_FULL_BBOX),
            "purple_mask_coverage_pct": round(purple_mask_cov, 2),
            "qr_mask_coverage_pct": round(qr_mask_cov, 2),
            "full_mask_coverage_pct": round(full_mask_cov, 2),
            "orig_purple_px": orig_purple_px,
            "proc_purple_px": proc_purple_px,
            "purple_bar_removed_pct": round(purple_removed_pct, 2),
            "orig_qr_px": orig_qr_px,
            "proc_qr_px": proc_qr_px,
            "qr_box_removed_pct": round(qr_removed_pct, 2),
            "edge_before": round(edge_before, 2),
            "edge_after": round(edge_after, 2),
            "edge_energy_reduction_pct": round(edge_red_pct, 2),
            "boundary_seam_l1": round(boundary_seam_l1, 2),
            "outside_leak_px": outside_leak_px,
            "telemetry": res.get("plugin_telemetry") or [],
        }
    finally:
        store.release_raw_eval_session(int(res["raw_session_id"]))


def test_keller_5129s_failed_banner_case_registered_and_measurable(tmp_path: Path) -> None:
    """Verify the Keller 5129s failed banner clip is registered in manifest.json and produces full metrics."""
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    entry = next(
        (c for c in (manifest.get("clips") or []) if c.get("clip_id") == "keller_vacation_2025_hallmarkplus_qr_banner_5129s"),
        None,
    )
    assert entry is not None, "keller_vacation_2025_hallmarkplus_qr_banner_5129s missing from manifest.json"
    assert entry["category"] == "banner_removal_failed"
    assert Path(entry["clip_path"]).exists()

    score = _evaluate_keller_5129_banner_removal(tmp_path, plugin_version="0.1.0")
    print("\n[BANNER REMOVAL BENCHMARK: keller_5129s_hallmarkplus_qr]", json.dumps(score, indent=2))
    assert score["orig_purple_px"] > 100_000
    assert score["orig_qr_px"] > 4_000
    assert score["outside_leak_px"] == 0, f"Banner removal must not leak outside banner ROI: {score}"


@pytest.mark.xfail(
    strict=True,
    reason=(
        "Known failed banner removal baseline on banner_removal@0.1.0: smears text inside the "
        "Hallmark+ purple bar while leaving the opaque purple rectangle and right-hand white QR "
        "box intact. Remove xfail once a newer banner_removal version passes all quality gates."
    ),
)
def test_keller_5129s_hallmarkplus_qr_banner_removal_quality_gate(tmp_path: Path) -> None:
    """
    Target acceptance gate for measuring future `banner_removal` plugin versions on Keller @ 5129.8s:
      - Covers >= 85% of full banner+QR bbox AND >= 80% of the separate QR code box
      - Eliminates >= 90% of the opaque purple bar pixels
      - Eliminates >= 85% of the bright white QR code box pixels
      - Reduces interior banner/QR Sobel edge energy by >= 55%
      - Keeps top/bottom boundary seam L1 <= 18.0 with 0 outside-ROI pixel leakage
    """
    score = _evaluate_keller_5129_banner_removal(tmp_path, plugin_version="latest")
    print("\n[QUALITY GATE: keller_5129s_hallmarkplus_qr]", json.dumps(score, indent=2))

    assert score["outside_leak_px"] == 0, f"Outside-ROI leakage: {score['outside_leak_px']} px"
    assert score["full_mask_coverage_pct"] >= 85.0, (
        f"Incomplete banner mask coverage: {score['full_mask_coverage_pct']}% < 85% "
        f"(detected={score['detected_bbox_px']} vs gt={score['gt_full_bbox_px']})"
    )
    assert score["qr_mask_coverage_pct"] >= 80.0, (
        f"Right-hand QR box missed by banner mask: {score['qr_mask_coverage_pct']}% < 80%"
    )
    assert score["purple_bar_removed_pct"] >= 90.0, (
        f"Opaque purple bar not removed: only {score['purple_bar_removed_pct']}% removed "
        f"({score['proc_purple_px']:,} / {score['orig_purple_px']:,} purple px still visible!)"
    )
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
