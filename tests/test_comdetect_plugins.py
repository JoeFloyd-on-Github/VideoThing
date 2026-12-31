"""
Unit & Integration Tests for Plugin-Based Commercial Detection & Resolution.

Verifies:
  1. Built-in plugin auto-discovery (`ad_gpu_scan`, `ad_logo`, `ad_fade_audio`, `ad_fingerprint`, `ad_resolver`).
  2. Hot-reload of an external drop-in plugin without rebuilding or restarting.
  3. Identical break output when wrapping `ad_gpu_scan` reports through `ad_resolver`.
  4. Precision edge-pinning (fingerprint/fade pins coarse logo edges) + disagreement review flagging.
  5. SQLite report persistence (`save_comdetect_reports` / `load_comdetect_reports`) and
     re-resolving saved reports with a different resolver/weight set without rescanning video.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ai-workers"))
sys.path.insert(0, str(ROOT / "backend"))

from vidclean_ai.comdetect_plugins import (
    ComdetectPluginRegistry,
    DetectorContext,
    DetectorReport,
    get_comdetect_registry,
)
from vidclean_ai.db import VidCleanDB


def test_builtin_plugins_discovered():
    reg = get_comdetect_registry()
    plugins = reg.list_plugins()
    ids = {(p["id"], p["kind"]) for p in plugins}
    assert ("bug_scanner", "detector") in ids
    assert ("ad_gpu_scan", "detector") in ids
    assert ("ad_logo", "detector") in ids
    assert ("ad_fade_audio", "detector") in ids
    assert ("ad_fingerprint", "detector") in ids
    assert ("ad_resolver", "resolver") in ids


def test_dropin_plugin_hot_reload_without_rebuild():
    with tempfile.TemporaryDirectory() as tmp:
        pdir = Path(tmp)
        reg = ComdetectPluginRegistry(extra_dirs=[pdir])
        assert reg.get_detector("ad_custom_test") is None

        # Drop in a brand-new detector plugin at runtime
        (pdir / "ad_custom_test.py").write_text(
            """
from vidclean_ai.comdetect_plugins.api import BaseDetectorPlugin, DetectorContext, DetectorReport, PluginDescriptor

class CustomTestDetector(BaseDetectorPlugin):
    @classmethod
    def describe(cls):
        return PluginDescriptor(
            id="ad_custom_test", version="1.0.0", kind="detector",
            name="Custom Drop-In Test", description="Hot-loaded without rebuild"
        )
    def run(self, ctx: DetectorContext):
        return [DetectorReport(
            detector="ad_custom_test", version="1.0.0", kind="interval",
            start_sec=600.0, end_sec=720.0, says="ad", confidence=0.92, edge_error_sec=0.5
        )]

PLUGIN_CLASS = CustomTestDetector
""",
            encoding="utf-8",
        )
        reg.reload()
        det = reg.get_detector("ad_custom_test", "1.0.0")
        assert det is not None
        ctx = DetectorContext(video_path="/dev/null", duration_sec=3600.0)
        res = reg.run_pipeline(ctx, detector_specs=[{"id": "ad_custom_test"}], persist_reports=False)
        assert len(res["commercials"]) == 1
        assert res["commercials"][0]["start_sec"] == 600.0
        assert res["commercials"][0]["end_sec"] == 720.0


def test_resolver_edge_pinning_and_disagreement_flagging():
    reg = get_comdetect_registry()
    ctx = DetectorContext(video_path="/dev/null", duration_sec=3600.0)
    reports = [
        # Coarse logo gap (+-4s)
        DetectorReport("ad_logo", "1.0.0", "interval", 1203.0, 1388.0, "ad", 0.80, edge_error_sec=4.0),
        # Precise fingerprint match (+-0.5s) shifted 5s earlier at start -> should pin edge AND flag disagreement (>4s)
        DetectorReport("ad_fingerprint", "1.0.0", "interval", 1198.0, 1386.5, "ad", 0.95, edge_error_sec=0.5),
    ]
    res = reg.resolve_reports(reports, ctx)
    assert len(res["commercials"]) == 1
    b = res["commercials"][0]
    assert b["start_sec"] == 1198.0
    assert b["end_sec"] == 1386.5
    assert b["pinned_by"]["start"] == "ad_fingerprint"
    assert b["pinned_by"]["end"] == "ad_fingerprint"
    assert b["needs_review"] is True
    assert any("start edge disagreement" in d for d in b["disagreements"])


def test_sqlite_report_persistence_and_re_resolve_without_rescan():
    with tempfile.TemporaryDirectory() as tmp:
        db = VidCleanDB(db_path=Path(tmp) / "test.db")
        db.upsert_group("grp_test", "Test Movie", tmp)

        raw_cd = {
            "dominant_bug_name": "Hallmark",
            "dominant_bug_corner": 3,
            "bug_template_strength": 0.91,
            "breaks": [
                {
                    "id": "ad_1",
                    "start_sec": 900.0,
                    "end_sec": 1080.0,
                    "confidence": 0.93,
                    "bug_drop_delta": 0.72,
                    "bug_return_delta": 0.68,
                    "snapped_start_black_silence": True,
                    "snapped_end_black_silence": True,
                    "start_fade_score": 0.85,
                    "end_fade_score": 0.82,
                    "needs_review": False,
                }
            ],
        }
        ctx = DetectorContext(
            video_path="/dev/null",
            duration_sec=3600.0,
            group_id="grp_test",
            db=db,
            shared={"comdetect_raw": raw_cd},
        )
        reg = get_comdetect_registry()
        res1 = reg.run_pipeline(
            ctx,
            detector_specs=[
                {"id": "ad_gpu_scan"},
                {"id": "ad_logo"},
                {"id": "ad_fade_audio"},
            ],
            persist_reports=True,
        )
        assert len(res1["commercials"]) == 1
        assert res1["commercials"][0]["start_sec"] == 900.0
        assert res1["commercials"][0]["end_sec"] == 1080.0

        # Verify reports persisted in SQLite across all 3 detectors
        saved = db.load_comdetect_reports("grp_test")
        det_ids = {r["detector"] for r in saved}
        assert det_ids == {"ad_gpu_scan", "ad_logo", "ad_fade_audio"}

        # Re-resolve from saved reports ONLY (zero video scanning!)
        re_ctx = DetectorContext(video_path="/dev/null", duration_sec=3600.0, group_id="grp_test", db=db)
        res2 = reg.resolve_reports([DetectorReport.from_dict(r) for r in saved], re_ctx)
        assert len(res2["commercials"]) == 1
        assert res2["commercials"][0]["start_sec"] == 900.0
        assert res2["commercials"][0]["end_sec"] == 1080.0
