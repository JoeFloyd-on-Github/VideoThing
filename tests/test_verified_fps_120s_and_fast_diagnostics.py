"""
Regression tests for:
  1. Strict Human-Verified-Only commercial fingerprint generation & matching
  2. Single commercials up to 120s (e.g., ASPCA 90s / 120s spots) staying intact
  3. ComSkip 90s / 120s spot duration support
  4. Fast single-session batch keyframe sampler (`sample_frames_bgr24`)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ai-workers"))
sys.path.insert(0, str(ROOT / "backend"))

from vidclean_ai.commercial_fingerprints import (
    SAMPLE_RATE,
    index_verified_commercials,
    match_known_commercials_in_video,
    segment_break_into_spots,
)
from vidclean_ai.comdetect_plugins.api import DetectorContext
from vidclean_ai.comdetect_plugins.builtins.ad_fingerprint_v2 import AdFingerprintV2Detector
from vidclean_ai.comdetect_plugins.builtins.comskip_blocks import STANDARD_SPOT_LENS
from vidclean_ai.db import VidCleanDB


def _make_tone_audio(dur_sec: float, freq: float = 440.0, amp: float = 0.20) -> np.ndarray:
    t = np.arange(int(round(dur_sec * SAMPLE_RATE)), dtype=np.float32) / float(SAMPLE_RATE)
    return (amp * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)


def test_120s_single_commercial_aspca_stays_intact() -> None:
    """A 120s single commercial (e.g., ASPCA) with mild mid-spot breath pauses must NOT be chopped in half."""
    pcm = _make_tone_audio(120.0, freq=380.0, amp=0.18)
    # Insert mild 120ms dramatic breath dips (-10 dB, NOT hard broadcast silence) at 30s, 60s, 90s
    for dip_t in (30.0, 60.0, 90.0):
        i0 = int(dip_t * SAMPLE_RATE)
        i1 = int((dip_t + 0.12) * SAMPLE_RATE)
        pcm[i0:i1] *= 0.35

    spots = segment_break_into_spots(1000.0, 1120.0, pcm)
    assert len(spots) == 1, f"Expected single 120s ASPCA spot, got {spots}"
    assert abs(spots[0]["duration_sec"] - 120.0) <= 0.5
    assert spots[0]["boundary_kind"] == "single_spot"


def test_180s_break_with_120s_spot_plus_two_30s_spots() -> None:
    """A 180s break with a 120s ASPCA spot + real broadcast silence + two 30s spots segments cleanly."""
    pcm = _make_tone_audio(180.0, freq=420.0, amp=0.20)
    # Deep broadcast silence valleys (-70 dBFS for 350ms) at 120s and 150s
    for cut_t in (120.0, 150.0):
        i0 = int((cut_t - 0.15) * SAMPLE_RATE)
        i1 = int((cut_t + 0.20) * SAMPLE_RATE)
        pcm[i0:i1] = 1e-4

    spots = segment_break_into_spots(2000.0, 2180.0, pcm)
    durs = [round(s["duration_sec"], 1) for s in spots]
    assert len(spots) == 3, f"Expected [120, 30, 30], got {durs}"
    assert abs(durs[0] - 120.0) <= 1.5
    assert abs(durs[1] - 30.0) <= 1.5
    assert abs(durs[2] - 30.0) <= 1.5


def test_comskip_supports_90s_and_120s_spots() -> None:
    assert 90.0 in STANDARD_SPOT_LENS
    assert 120.0 in STANDARD_SPOT_LENS


def test_unverified_cuts_never_generate_fingerprints(tmp_path: Path) -> None:
    """Unreviewed auto-detected breaks MUST be refused by index_verified_commercials."""
    db = VidCleanDB(tmp_path / "test_unverified.db")
    unreviewed_breaks = [
        {"id": "ad_1", "start_sec": 100.0, "end_sec": 220.0, "duration_sec": 120.0},
        {"id": "ad_2", "start_sec": 600.0, "end_sec": 750.0, "duration_sec": 150.0, "human_verified": False},
    ]
    res = index_verified_commercials(
        "grp_test",
        "/nonexistent/movie.mp4",
        unreviewed_breaks,
        db,
        cuts_reviewed=False,
        require_human_verified=True,
    )
    assert res["skipped_unverified"] is True
    assert res["breaks_indexed"] == 0
    assert res["new_spots_added"] == 0
    stats = db.get_commercial_fp_stats()
    assert int(stats["total_spots"]) == 0
    assert int(stats["verified_spots"]) == 0


def test_unverified_db_spots_ignored_by_verified_only_matcher(tmp_path: Path) -> None:
    """Legacy unreviewed rows (`reviewed=0`) in SQLite MUST NOT be matched when verified_only=True."""
    db = VidCleanDB(tmp_path / "test_ver_match.db")
    dummy_hashes = [(1000 + i, i * 2, "mid") for i in range(40)]
    db.save_commercial_fingerprint(
        ad_fp_id="ad_unverified_legacy",
        source_group_id="legacy_grp",
        source_break_idx=0,
        duration_sec=30.0,
        start_in_source_sec=100.0,
        end_in_source_sec=130.0,
        boundary_kind="middle",
        hashes=dummy_hashes,
        label="Unverified spot",
        reviewed=False,
    )
    stats = db.get_commercial_fp_stats()
    assert int(stats["total_spots"]) == 1
    assert int(stats["verified_spots"]) == 0

    m_res = match_known_commercials_in_video("/nonexistent/movie.mp4", db, verified_only=True)
    assert m_res["db_spots_checked"] == 0
    assert m_res["matched_spots"] == []

    # Plugin must also reject injected unreviewed rows
    det = AdFingerprintV2Detector()
    ctx = DetectorContext(
        video_path="/dev/null",
        duration_sec=3600.0,
        shared={
            "injected_fp_hits": [
                {"ad_fp_id": "ad_unverified", "start_sec": 100.0, "end_sec": 130.0, "confidence": 0.99, "reviewed": False},
                {"ad_fp_id": "ad_verified", "start_sec": 500.0, "end_sec": 620.0, "confidence": 0.99, "reviewed": True},
            ]
        },
        params={"verified_only": True},
    )
    reps = det.run(ctx)
    intervals = [r for r in reps if r.kind == "interval"]
    assert len(intervals) == 1
    assert intervals[0].evidence["ad_fp_id"] == "ad_verified"
    assert abs(intervals[0].end_sec - intervals[0].start_sec - 120.0) <= 0.1
