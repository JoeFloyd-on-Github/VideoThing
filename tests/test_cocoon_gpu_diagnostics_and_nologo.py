"""
Cocoon (commercial-free, BUG-free HBO movie) Negative-Control Regression Tests:
  1. Modular parallel commercial ensemble (`comskip_blocks@1.0.0 || ad_dp_solver@2.0.0`
     + `ad_resolver@3.0.0`) returns 0 false commercial breaks on `cocoon_08_10_2011.features.json.gz`.
  2. GPU-first `diagnostics.py` (`_compute_dct_phash64_batch_gpu`, `_analyze_video_dropouts_gpu`,
     and `prepare_bug_hints_for_video` CUDA corner learner) produces 0 fake corner BUGs on
     clean negative-control clips and runs corner BUG detection strictly via CUDA.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "ai-workers", ROOT / "backend"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from vidclean_ai.comdetect_plugins.api import DetectorContext
from vidclean_ai.comdetect_plugins.registry import get_comdetect_registry
from vidclean_ai.db import VidCleanDB
from vidclean_ai.diagnostics import (
    _analyze_video_dropouts_gpu,
    _classify_region,
    _compute_dct_phash64_batch_gpu,
    run_diagnostics_suite,
)
from vidclean_ai.gpu_store import GpuVideoStore

TRUTH_DIR = ROOT / "tests" / "comdetect_truth"
COCOON_FEAT = TRUTH_DIR / "cocoon_08_10_2011.features.json.gz"
CLEAN_CLIP = ROOT / "research" / "testbench" / "clips" / "call_me_mrs_miracle_2022_clean_no_bug_control_2720s.mp4"


def test_cocoon_nologo_ensemble_returns_zero_interior_false_commercials() -> None:
    """Logo-less HBO movie (Cocoon) must return 0 interior false commercial breaks."""
    if not COCOON_FEAT.exists():
        pytest.skip(f"Missing fixture: {COCOON_FEAT}")

    reg = get_comdetect_registry()
    ctx = DetectorContext(
        video_path="/dev/null",
        duration_sec=7199.53,
        shared={"features_path": str(COCOON_FEAT)},
    )
    res = reg.run_pipeline(ctx, persist_reports=False)
    comms = res.get("commercials") or []
    interior = [c for c in comms if float(c["start_sec"]) > 2.0 and float(c["end_sec"]) < 7197.0]
    assert len(interior) == 0, f"Expected 0 interior false commercials on Cocoon, got {interior}"


def test_diagnostics_gpu_helpers_smoke() -> None:
    """Verify batched GPU pHash & video dropout helpers work cleanly and produce valid output."""
    frames = [np.full((360, 640, 3), 120, dtype=np.uint8) for _ in range(6)]
    # Add varying gradient pattern so pHash bits aren't flat
    for i, fr in enumerate(frames):
        fr[:, : (i + 1) * 80, :] = 180
    phashes = _compute_dct_phash64_batch_gpu(frames)
    assert len(phashes) == 6
    assert all(len(h) == 16 for h in phashes)

    # Inject one abrupt dark dropout frame between bright neighbors
    frames[3][:] = 8
    sampled = [(float(i * 10), f) for i, f in enumerate(frames)]
    ev = _analyze_video_dropouts_gpu(sampled, 1920, 1080, 60.0)
    assert any(e["kind"] == "black_dropout" for e in ev), f"Expected black_dropout event, got {ev}"

    # Verify center-top region is no longer mislabeled top_left
    assert _classify_region(0.43, 0.18, 0.04, 0.06) == "top_center"
    assert _classify_region(0.08, 0.10, 0.08, 0.08) == "top_left"


def test_diagnostics_suite_uses_gpu_bug_learner_zero_false_bugs(tmp_path: Path) -> None:
    """GPU-first diagnostics.py must report 0 corner BUGs on clean negative-control clip."""
    if not CLEAN_CLIP.exists():
        pytest.skip(f"Clean control clip missing: {CLEAN_CLIP}")
    store = GpuVideoStore.instance()
    if not store.available:
        pytest.skip("GpuVideoStore unavailable")

    db = VidCleanDB(tmp_path / "diag_clean.db")
    db.upsert_group("clean_ctrl", "Clean Control", str(tmp_path / "work"))
    res = run_diagnostics_suite(
        group_id="clean_ctrl",
        video_path=str(CLEAN_CLIP),
        db=db,
        run_syntax=True,
        run_dropouts=True,
        run_bugs=True,
        save_sidecar_files=False,
    )
    bug_rep = (res.get("reports") or {}).get("bug_blueprint") or {}
    bugs = (bug_rep.get("report") or {}).get("bugs") or []
    corner_bugs = [b for b in bugs if b.get("classification") != "promo_banner"]
    assert len(corner_bugs) == 0, f"Expected 0 fake corner BUGs on clean control, got {corner_bugs}"
