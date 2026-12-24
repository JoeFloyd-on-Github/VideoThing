"""
Automated Restoration Quality Regression Suite.

Verifies every accepted restoration baseline in
`research/testbench/restoration_baselines.json` (promoted via the Engineering Lab
"Accept as Regression Baseline" button) does not regress on:
  - Sharpness retention (anti-softening)
  - Residual combing energy
  - 8x8 blockiness ratio
  - Perceptual SSIM
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(os.environ.get("VIDCLEAN_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(REPO_ROOT / "ai-workers"))

from vidclean_ai.testbench_miner import baselines_path, evaluate_video_with_params  # noqa: E402


def _load_accepted_baselines() -> list[dict]:
    bp = baselines_path()
    if not bp.exists():
        return []
    try:
        return list(json.loads(bp.read_text(encoding="utf-8")).get("baselines") or [])
    except Exception:
        return []


BASELINES = _load_accepted_baselines()


@pytest.mark.parametrize("baseline", BASELINES, ids=[b.get("baseline_id", str(i)) for i, b in enumerate(BASELINES)])
def test_restoration_baseline_no_regression(baseline: dict):
    vp = str(baseline.get("video_path") or "")
    if not vp or not Path(vp).exists():
        pytest.skip(f"Source clip not present on disk: {vp}")

    params = baseline.get("params") or {}
    win = baseline.get("clip_window") or [0.0, 3.5]
    clip_dur = max(1.0, float(win[1]) - float(win[0]))
    start_sec = float(win[0])

    res = evaluate_video_with_params(
        video_path=vp,
        sample_sec=start_sec,
        clip_duration_sec=clip_dur,
        enable_decomb=bool(params.get("enable_decomb", True)),
        enable_deblock=bool(params.get("enable_deblock", True)),
        bitrate_kbps=int(params.get("bitrate_kbps", 14000)),
        gpu_id=int(params.get("gpu_id", 0)),
        passthrough=bool(params.get("passthrough", False)),
    )
    m = res["metrics"]
    bm = baseline.get("metrics") or {}

    assert m["sharpness_retention_pct"] >= float(bm.get("sharpness_retention_pct", 0.0)) - 1.5, (
        f"Sharpness retention regressed: {m['sharpness_retention_pct']}% < {bm.get('sharpness_retention_pct')}% - 1.5%"
    )
    assert m["comb_after"] <= float(bm.get("comb_after", 1.0)) * 1.05 + 0.005, (
        f"Combing regressed: {m['comb_after']} > {bm.get('comb_after')}"
    )
    assert m["block_after"] <= float(bm.get("block_after", 2.0)) * 1.05 + 0.01, (
        f"8x8 blockiness regressed: {m['block_after']} > {bm.get('block_after')}"
    )
    assert m["ssim"] >= float(bm.get("ssim", 0.0)) - 0.02, (
        f"SSIM regressed: {m['ssim']} < {bm.get('ssim')} - 0.02"
    )
