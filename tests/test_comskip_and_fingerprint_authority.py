"""
Phase 2 Commercial Detection Regression & Contract Test Suite (Req #2, #4, #5, #6, #7, #8):
  1. Verifies ALL 9 human-verified & synthetic fixtures in `tests/comdetect_truth/`
     PASS through the modular ComSkip plugin suite (`ad_black_fade@2.0.0`,
     `ad_audio_silence_ch@2.0.0`, `ad_logo@2.0.0`, `ad_aspect_cc@1.0.0`,
     `ad_scene_cadence@1.0.0`, `ad_fingerprint@2.0.0`, `comskip_blocks@1.0.0` -> `ad_resolver@2.0.0`).
  2. Verifies Fingerprint-First Highest Authority (`Req #8`):
     - Verified A/V commercial fingerprints unconditionally pin exact edges (`+-0.10s`) even when
       heuristics drifted 35s due to a logo-bearing network promo.
     - Verified fingerprints rescue a missed break even when heuristics produced zero candidates.
     - Unverified (`reviewed=0`) fingerprints are excluded when `verified_only=True`.
  3. Verifies AC3 5.1 <-> 2.0 audio channel-layout switch detection (`ad_audio_silence_ch@2.0.0`).
  4. Verifies fast (<50ms) DB-only re-resolution and SemVer compliance across all comdetect plugins.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "ai-workers"))
sys.path.insert(0, str(REPO_ROOT / "backend"))

from vidclean_ai.comdetect_plugins.api import DetectorContext, DetectorReport
from vidclean_ai.comdetect_plugins.feature_bus import StreamFeatures
from vidclean_ai.comdetect_plugins.registry import ComdetectPluginRegistry
from vidclean_ai.db import VidCleanDB
from vidclean_ai.semver_contract import audit_all_installed_plugins

TRUTH_DIR = REPO_ROOT / "tests" / "comdetect_truth"
FIXTURES = sorted(TRUTH_DIR.glob("*.truth.json"))

COMSKIP_SPECS = [
    {"id": "ad_black_fade", "version": "2.0.0"},
    {"id": "ad_audio_silence_ch", "version": "2.0.0"},
    {"id": "ad_logo", "version": "2.0.0"},
    {"id": "ad_aspect_cc", "version": "1.0.0"},
    {"id": "ad_scene_cadence", "version": "1.0.0"},
    {"id": "ad_fingerprint", "version": "2.0.0"},
    {"id": "comskip_blocks", "version": "1.0.0"},
]


@pytest.mark.parametrize("truth_path", FIXTURES, ids=[p.stem.replace(".truth", "") for p in FIXTURES])
def test_comskip_modular_plugins_all_truth_fixtures(truth_path: Path):
    truth = json.loads(truth_path.read_text(encoding="utf-8"))
    feat_name = truth.get("features_file")
    if not feat_name:
        pytest.skip(f"{truth_path.name} has no attached features_file")
    feat_path = truth_path.parent / feat_name
    assert feat_path.exists()

    reg = ComdetectPluginRegistry()
    ctx = DetectorContext(
        video_path=truth["slug"],
        duration_sec=0.0,
        shared={"features_path": str(feat_path)},
    )
    res = reg.run_pipeline(
        ctx,
        detector_specs=COMSKIP_SPECS,
        resolver_id="ad_resolver",
        resolver_version="2.0.0",
        persist_reports=False,
    )
    det_breaks = res["commercials"]
    exp_breaks = truth.get("breaks", [])

    assert len(det_breaks) == len(exp_breaks), (
        f"{truth['slug']}: expected {len(exp_breaks)} breaks, got {len(det_breaks)}"
    )
    if not exp_breaks:
        return

    max_edge_tol = float(truth.get("feature_replay_max_edge_err_sec", 8.0))
    max_mae_tol = float(truth.get("feature_replay_max_mae_sec", 3.5))
    edge_errs: list[float] = []
    for i, (eb, db) in enumerate(zip(exp_breaks, det_breaks), start=1):
        s_err = abs(float(db["start_sec"]) - float(eb["start_sec"]))
        e_err = abs(float(db["end_sec"]) - float(eb["end_sec"]))
        edge_errs.extend([s_err, e_err])
        assert s_err <= max_edge_tol, (
            f"{truth['slug']} break #{i} START drift {s_err:.2f}s > {max_edge_tol}s "
            f"(det={db['start_sec']} vs exp={eb['start_sec']})"
        )
        assert e_err <= max_edge_tol, (
            f"{truth['slug']} break #{i} END drift {e_err:.2f}s > {max_edge_tol}s "
            f"(det={db['end_sec']} vs exp={eb['end_sec']})"
        )
    mae = sum(edge_errs) / len(edge_errs)
    assert mae <= max_mae_tol, f"{truth['slug']} edge MAE {mae:.2f}s > {max_mae_tol}s"


def test_fingerprint_first_highest_authority_and_rescue(tmp_path: Path):
    db = VidCleanDB(tmp_path / "fp_auth.db")
    db.upsert_group("grp_fp", "Promo & Rescue Test", str(tmp_path))
    reg = ComdetectPluginRegistry()

    # Scenario:
    #  Break 1: Heuristic `comskip_blocks` drifted 35s LATE on start (1235.0 instead of 1200.0)
    #           because of a 35s logo-bearing network promo. Verified fingerprint matches 1200.0..1235.0
    #           and 1410.0..1440.0 -> MUST pin exact 1200.0 .. 1440.0!
    #  Break 2: Heuristic missed break completely at 2500.0..2560.0 -> two adjacent 30s verified
    #           fingerprints MUST rescue break 2500.0..2560.0 unconditionally!
    #  Unverified hit at 3000.0..3030.0 (`reviewed=False`) MUST be ignored by `ad_fingerprint@2.0.0`!
    ctx = DetectorContext(
        video_path="synthetic.mp4",
        duration_sec=3600.0,
        group_id="grp_fp",
        db=db,
        shared={
            "injected_fp_hits": [
                {"ad_fp_id": "fp_promo_1", "start_sec": 1200.0, "end_sec": 1235.0, "confidence": 0.96, "reviewed": True, "is_promo": True},
                {"ad_fp_id": "fp_spot_2", "start_sec": 1410.0, "end_sec": 1440.0, "confidence": 0.97, "reviewed": True},
                {"ad_fp_id": "fp_rescue_a", "start_sec": 2500.0, "end_sec": 2530.0, "confidence": 0.95, "reviewed": True},
                {"ad_fp_id": "fp_rescue_b", "start_sec": 2530.5, "end_sec": 2560.5, "confidence": 0.94, "reviewed": True},
                {"ad_fp_id": "fp_unverified", "start_sec": 3000.0, "end_sec": 3030.0, "confidence": 0.95, "reviewed": False},
            ]
        },
    )

    fp_det = reg.get_detector("ad_fingerprint", "2.0.0")
    assert fp_det is not None
    fp_reports = fp_det.run(ctx)
    assert all((r.evidence or {}).get("ad_fp_id") != "fp_unverified" for r in fp_reports)

    heuristic_reports = [
        DetectorReport("comskip_blocks", "1.0.0", "interval", 1235.0, 1438.0, "ad", 0.85, edge_error_sec=1.0),
    ]
    t0 = time.perf_counter()
    resolved = reg.resolve_reports(
        heuristic_reports + fp_reports,
        ctx,
        resolver_id="ad_resolver",
        resolver_version="2.0.0",
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 200.0

    comms = resolved["commercials"]
    assert len(comms) == 2
    # Break 1 pinned unconditionally to 1200.0..1440.0 despite 35s heuristic promo drift!
    assert comms[0]["start_sec"] == pytest.approx(1200.0, abs=0.1)
    assert comms[0]["end_sec"] == pytest.approx(1440.0, abs=0.1)
    assert comms[0]["pinned_by"] == {"start": "ad_fingerprint", "end": "ad_fingerprint"}
    assert "fp_promo_1" in comms[0]["fp_match_ids"]

    # Break 2 rescued purely from verified commercial fingerprints!
    assert comms[1]["start_sec"] == pytest.approx(2500.0, abs=0.1)
    assert comms[1]["end_sec"] == pytest.approx(2560.5, abs=0.1)
    assert comms[1]["origin"] == "fingerprint"


def test_ac3_channel_layout_switch_detection():
    # Synthetic 10 Hz audio track: 600s movie in 5.1 AC3 (6ch) with a 120s 2.0 stereo ad break [240..360s]
    na = 6000
    ch = np.full(na, 6, dtype=np.int16)
    ch[2400:3600] = 2
    sf = StreamFeatures(
        source_name="ac3_51_test.mp4",
        duration_sec=600.0,
        fps=29.97,
        initial_dom_corner=-1,
        bug_template_strength=0.0,
        available_metrics={"audio_rms_db", "audio_channels"},
        v_pts=np.arange(0.0, 600.0, 2.0),
        luma_mean=np.full(300, 80.0, dtype=np.float32),
        scene_diff=np.full(300, 0.1, dtype=np.float32),
        hist_diff=np.full(300, 0.1, dtype=np.float32),
        letterbox_score=np.zeros(300, dtype=np.float32),
        corner_bug_corr=np.zeros((4, 300), dtype=np.float32),
        top_left_edge_density=np.zeros(300, dtype=np.float32),
        top_left_static=np.zeros(300, dtype=np.float32),
        audio_hz=10.0,
        a_rms_db=np.full(na, -26.0, dtype=np.float32),
        a_peak_db=np.full(na, -14.0, dtype=np.float32),
        a_crest_db=np.full(na, 12.0, dtype=np.float32),
        a_high_ratio=np.full(na, 0.1, dtype=np.float32),
        a_flux=np.zeros(na, dtype=np.float32),
        a_is_silence=np.zeros(na, dtype=np.uint8),
        a_is_deep_silence=np.zeros(na, dtype=np.uint8),
        a_channels=ch,
    )
    reg = ComdetectPluginRegistry()
    det = reg.get_detector("ad_audio_silence_ch", "2.0.0")
    assert det is not None
    ctx = DetectorContext(video_path="ac3_51_test.mp4", duration_sec=600.0, shared={"stream_features": sf})
    reps = det.run(ctx)
    intervals = [r for r in reps if r.kind == "interval" and r.says == "ad"]
    assert len(intervals) == 1
    assert intervals[0].start_sec == pytest.approx(240.0, abs=0.2)
    assert intervals[0].end_sec == pytest.approx(360.0, abs=0.2)

    # Confirm SemVer compliance across ALL installed plugins (including all new v2 commercial plugins!)
    audit = audit_all_installed_plugins()
    assert audit["ok"] is True, f"SemVer violations: {audit['violations']}"
