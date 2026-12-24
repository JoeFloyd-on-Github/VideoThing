"""
Automated Commercial-Detection Regression Suite (Feature-Replay & Backward-Compatibility).

Runs `vidclean-core comdetect --eval-features` against every human-verified
`tests/comdetect_truth/*.truth.json` + `*.features.json.gz` fixture in <1s per movie,
plus verifies missing-metric backward-compatibility when newer metrics are absent from
older feature dumps.
"""

from __future__ import annotations

import gzip
import json
import os
import subprocess
import tempfile
from pathlib import Path

import pytest

REPO_ROOT = Path(os.environ.get("VIDCLEAN_ROOT", Path(__file__).resolve().parents[1]))
CORE_BIN = REPO_ROOT / "core-cpp" / "build" / "vidclean-core"
TRUTH_DIR = REPO_ROOT / "tests" / "comdetect_truth"


def _discover_fixtures() -> list[Path]:
    if not TRUTH_DIR.exists():
        return []
    return sorted(TRUTH_DIR.glob("*.truth.json"))


def _eval_features_file(features_path: Path, gpu_id: int = 0) -> dict:
    """Run `vidclean-core comdetect --eval-features` (transparently decompressing .gz)."""
    assert CORE_BIN.exists(), f"Missing compiled binary: {CORE_BIN}"
    if features_path.suffix == ".gz":
        with tempfile.NamedTemporaryFile(suffix=".features.json", delete=False) as tf:
            tmp_path = Path(tf.name)
            with gzip.open(features_path, "rb") as gz:
                tf.write(gz.read())
        try:
            proc = subprocess.run(
                [str(CORE_BIN), "comdetect", "--eval-features", str(tmp_path), "--gpu", str(gpu_id)],
                capture_output=True,
                text=True,
                check=True,
            )
            return json.loads(proc.stdout)
        finally:
            tmp_path.unlink(missing_ok=True)
    else:
        proc = subprocess.run(
            [str(CORE_BIN), "comdetect", "--eval-features", str(features_path), "--gpu", str(gpu_id)],
            capture_output=True,
            text=True,
            check=True,
        )
        return json.loads(proc.stdout)


FIXTURES = _discover_fixtures()


@pytest.mark.parametrize("truth_path", FIXTURES, ids=[p.stem.replace(".truth", "") for p in FIXTURES])
def test_comdetect_feature_regression(truth_path: Path):
    """Verify break count and edge accuracy against each human-verified fixture."""
    truth = json.loads(truth_path.read_text(encoding="utf-8"))
    feat_name = truth.get("features_file")
    if not feat_name:
        pytest.skip(f"{truth_path.name} has no attached features_file yet")
    feat_path = truth_path.parent / feat_name
    assert feat_path.exists(), f"Missing feature dataset: {feat_path}"

    det = _eval_features_file(feat_path)
    det_breaks = det.get("breaks", [])
    exp_breaks = truth.get("breaks", [])

    # 1. Exact break count (catches both false positives on 0-break masters and missed breaks)
    assert len(det_breaks) == len(exp_breaks), (
        f"{truth['slug']}: expected {len(exp_breaks)} breaks, got {len(det_breaks)}\n"
        f"  expected: {[(b['start_sec'], b['end_sec']) for b in exp_breaks]}\n"
        f"  detected: {[(b['start_sec'], b['end_sec']) for b in det_breaks]}"
    )

    if not exp_breaks:
        return

    # 2. Boundary accuracy (feature-replay snaps on 10Hz audio + keyframe luma without 20fps NVDEC decode)
    max_edge_tol = float(truth.get("feature_replay_max_edge_err_sec", 8.0))
    max_mae_tol = float(truth.get("feature_replay_max_mae_sec", 3.5))
    edge_errs: list[float] = []
    for i, (exp_b, det_b) in enumerate(zip(exp_breaks, det_breaks), start=1):
        s_err = abs(float(det_b["start_sec"]) - float(exp_b["start_sec"]))
        e_err = abs(float(det_b["end_sec"]) - float(exp_b["end_sec"]))
        edge_errs.extend([s_err, e_err])
        assert s_err <= max_edge_tol, (
            f"{truth['slug']} break #{i} START drift {s_err:.2f}s > {max_edge_tol}s "
            f"(det={det_b['start_sec']}s vs exp={exp_b['start_sec']}s)"
        )
        assert e_err <= max_edge_tol, (
            f"{truth['slug']} break #{i} END drift {e_err:.2f}s > {max_edge_tol}s "
            f"(det={det_b['end_sec']}s vs exp={exp_b['end_sec']}s)"
        )

    mae = sum(edge_errs) / len(edge_errs)
    assert mae <= max_mae_tol, (
        f"{truth['slug']} overall edge MAE {mae:.2f}s > {max_mae_tol}s"
    )


def test_missing_metric_backward_compatibility():
    """
    Verify that older feature dumps missing newer metrics (e.g., top_left rating BUG,
    audio_is_deep_silence, audio_crest_db, letterbox_score) still evaluate cleanly
    by falling back to previous behavior without crashing or dropping breaks.
    """
    multi_break_truth = next(
        (p for p in FIXTURES if json.loads(p.read_text()).get("expected_break_count", 0) >= 4
         and json.loads(p.read_text()).get("features_file")),
        None,
    )
    if multi_break_truth is None:
        pytest.skip("No multi-break feature fixture available yet")

    truth = json.loads(multi_break_truth.read_text(encoding="utf-8"))
    feat_path = multi_break_truth.parent / truth["features_file"]
    with gzip.open(feat_path, "rt", encoding="utf-8") as gz:
        data = json.load(gz)

    # Simulate an older schema dump missing newer optional metrics
    for key in ("top_left_edge_density", "top_left_static", "letterbox_score"):
        data["video_samples"].pop(key, None)
    for key in ("is_deep_silence", "crest_db", "flux"):
        data["audio_bins"].pop(key, None)
    data["available_metrics"] = [
        m for m in data.get("available_metrics", [])
        if m not in {
            "top_left_edge_density", "top_left_static", "letterbox_score",
            "audio_is_deep_silence", "audio_crest_db", "audio_flux",
        }
    ]

    with tempfile.NamedTemporaryFile(mode="w", suffix=".old_schema.json", delete=False) as tf:
        json.dump(data, tf)
        old_path = Path(tf.name)

    try:
        det = _eval_features_file(old_path)
        assert len(det.get("breaks", [])) == truth["expected_break_count"], (
            f"Older-schema fallback expected {truth['expected_break_count']} breaks, "
            f"got {len(det.get('breaks', []))}"
        )
    finally:
        old_path.unlink(missing_ok=True)
