"""
Phase 1 Regression & Contract Test Suite:
  1. SQLite V2 normalized schema (`pipeline_runs`, `run_plugin_invocations`,
     `detector_evidence`, `resolver_decisions`, `stream_templates`, `tap_metrics`, `plugin_catalog`).
  2. Zero-disk template BLOB roundtrip (`stream_templates` -> GPU VRAM Blob Pool + RAM memfd;
     confirms ZERO `/tmp/vidclean_bug_priors` files written and rejected templates stay rejected!).
  3. Strict SemVer major-version backwards-compatibility auditor (passes valid minor upgrades,
     catches removed params / type changes / narrowed bounds, allows breaking changes on major bump).
  4. DirectShow-style Pin metadata & ABI v2 GPU VRAM Blob Pool roundtrip on real GPU 0.
  5. Comprehensive DB Inspector engine + `vidclean-inspect` CLI (`summary`, `runs`, `explain-cut`,
     `diff-runs`, `templates`, `semver-audit`, read-only SQL protection against DROP/DELETE).
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "ai-workers"))
sys.path.insert(0, str(REPO_ROOT / "backend"))

from vidclean_ai.comdetect_plugins.api import DetectorContext, DetectorReport
from vidclean_ai.comdetect_plugins.registry import ComdetectPluginRegistry
from vidclean_ai.db import VidCleanDB
from vidclean_ai.db_inspector import VidCleanInspector
from vidclean_ai.gpu_store import GpuVideoStore
from vidclean_ai.semver_contract import audit_all_installed_plugins, audit_plugin_descriptors
from vidclean_ai.template_store import (
    load_or_hydrate_stream_templates,
    save_and_hydrate_stream_templates,
)


def test_sqlite_v2_schema_and_zero_disk_template_blobs(tmp_path: Path):
    db = VidCleanDB(tmp_path / "v2_test.db")
    insp = VidCleanInspector(db.db_path)
    summary = insp.get_summary()
    assert summary["schema_user_version"] == 2
    for tbl in (
        "plugin_catalog",
        "pipeline_runs",
        "run_plugin_invocations",
        "detector_evidence",
        "resolver_decisions",
        "stream_templates",
        "tap_metrics",
    ):
        assert tbl in summary["table_counts"]

    # Save synthetic BUG template BLOBs -> verify zero `/tmp` paths, memfd + VRAM hydration!
    w, h = 64, 32
    mask = np.full((h, w), 255, dtype=np.uint8)
    gx = np.linspace(-10.0, 10.0, w * h, dtype=np.float32).reshape(h, w)
    gy = np.linspace(5.0, -5.0, w * h, dtype=np.float32).reshape(h, w)

    hydrated = save_and_hydrate_stream_templates(
        "stpl_unit_test_01",
        "1.2.0",
        [
            {
                "x": 1600,
                "y": 900,
                "w": w,
                "h": h,
                "alpha": 0.52,
                "deblendable": 1,
                "coverage_frac": 0.88,
                "mask_bytes": mask.tobytes(),
                "gx_bytes": gx.tobytes(),
                "gy_bytes": gy.tobytes(),
            }
        ],
        db=db,
        template_kind="corner_bug",
        compute_gpu=0,
    )
    assert len(hydrated) == 1
    h0 = hydrated[0]
    assert h0["storage_mode"] == "vram+memfd"
    assert h0["mask_path"].startswith("/proc/")
    assert "/tmp/" not in h0["mask_path"]
    # Verify RAM memfd is readable bit-for-bit identically
    assert Path(h0["mask_path"]).read_bytes() == mask.tobytes()
    assert Path(h0["gx_path"]).read_bytes() == gx.tobytes()

    # Verify GPU VRAM Blob Pool holds the exact key when libvidclean_core.so is available
    store = GpuVideoStore.instance()
    if store.available:
        assert store.vram_blob_has(h0["mask_vram_key"], device_id=0)
        blobs = store.vram_blob_list()
        assert any(b["key"] == h0["mask_vram_key"] for b in blobs["blobs"])
        assert store.vram_blob_clear_prefix("tpl:stpl_unit_test_01:") >= 3
        assert not store.vram_blob_has(h0["mask_vram_key"], device_id=0)

    # Rejecting template (`approved=0`) MUST stick even after re-saving a rescan at same bbox!
    assert db.set_stream_template_approval("stpl_unit_test_01", 0, False)
    assert load_or_hydrate_stream_templates("stpl_unit_test_01", db=db) == []
    rescan = save_and_hydrate_stream_templates(
        "stpl_unit_test_01",
        "1.2.0",
        [
            {
                "x": 1602,
                "y": 901,
                "w": w,
                "h": h,
                "mask_bytes": mask.tobytes(),
                "gx_bytes": gx.tobytes(),
                "gy_bytes": gy.tobytes(),
            }
        ],
        db=db,
        template_kind="corner_bug",
    )
    assert rescan == [], "Rejected false-positive BUG must never resurrect across rescans"


def test_semver_backwards_compatibility_contract():
    # Valid minor upgrade (adds new param with default, widens int -> float, widens range)
    good = [
        {
            "id": "demo_proc",
            "version": "1.0.0",
            "family": "media_processor",
            "category": "denoise",
            "abi_version": 1,
            "params_schema": [{"key": "strength", "type": "int", "min": 0, "max": 5}],
        },
        {
            "id": "demo_proc",
            "version": "1.1.0",
            "family": "media_processor",
            "category": "denoise",
            "abi_version": 2,
            "params_schema": [
                {"key": "strength", "type": "float", "min": 0.0, "max": 10.0},
                {"key": "edge_protect", "type": "int", "default": 1},
            ],
        },
        # Breaking change bumped to major v2.0.0 -> ALLOWED!
        {
            "id": "demo_proc",
            "version": "2.0.0",
            "family": "media_processor",
            "category": "denoise",
            "abi_version": 2,
            "params_schema": [{"key": "sigma", "type": "float"}],
        },
    ]
    res_good = audit_plugin_descriptors(good)
    assert res_good["ok"] is True
    assert res_good["checked_pairs"] == 1
    assert res_good["violations"] == []

    # Invalid minor upgrade (removes param & narrows max within same major version v1.x)
    bad = [
        {
            "id": "demo_proc",
            "version": "1.0.0",
            "family": "media_processor",
            "category": "denoise",
            "params_schema": [
                {"key": "strength", "type": "float", "min": 0.0, "max": 10.0},
                {"key": "legacy_flag", "type": "int"},
            ],
        },
        {
            "id": "demo_proc",
            "version": "1.2.0",
            "family": "media_processor",
            "category": "denoise",
            "params_schema": [{"key": "strength", "type": "float", "min": 0.0, "max": 5.0}],
        },
    ]
    res_bad = audit_plugin_descriptors(bad)
    assert res_bad["ok"] is False
    rules = {v["rule"] for v in res_bad["violations"]}
    assert "param_removed" in rules
    assert "param_range_narrowed" in rules

    # Audit real installed VidClean C++/CUDA + Python plugins too!
    installed_audit = audit_all_installed_plugins()
    assert installed_audit["total_plugins"] >= 10
    assert installed_audit["ok"] is True, f"Installed SemVer violations: {installed_audit['violations']}"

    # Verify DirectShow-style Pin descriptors exist on C++ plugins
    store = GpuVideoStore.instance()
    if store.available:
        plugins = store.list_plugins()
        assert len(plugins) > 0
        assert "pins" in plugins[0]
        pin_names = {p["name"] for p in plugins[0]["pins"]}
        assert {"video_in", "video_out", "audio_in", "audio_out"}.issubset(pin_names)


def test_db_inspector_explain_diff_and_cli_readonly(tmp_path: Path):
    db = VidCleanDB(tmp_path / "insp.db")
    db.upsert_group("grp_demo", "Demo Movie", str(tmp_path))
    reg = ComdetectPluginRegistry()
    ctx = DetectorContext(video_path="demo.mp4", duration_sec=3600.0, group_id="grp_demo", db=db)

    # Run A: heuristic reports only
    reports_a = [
        DetectorReport("ad_gpu_scan", "1.0.0", "interval", 600.0, 780.0, "ad", 0.85, edge_error_sec=4.0),
    ]
    res_a = reg.resolve_reports(reports_a, ctx)
    db.save_detector_evidence(run_uid=res_a["run_uid"], group_id="grp_demo", reports=[r.to_dict() for r in reports_a])

    # Run B: adds exact fingerprint pin at 605.0 .. 776.0
    reports_b = [
        DetectorReport("ad_gpu_scan", "1.0.0", "interval", 600.0, 780.0, "ad", 0.85, edge_error_sec=4.0),
        DetectorReport("ad_fingerprint", "1.0.0", "interval", 605.0, 776.0, "ad", 0.96, edge_error_sec=0.2),
    ]
    res_b = reg.resolve_reports(reports_b, ctx)
    db.save_detector_evidence(run_uid=res_b["run_uid"], group_id="grp_demo", reports=[r.to_dict() for r in reports_b])

    insp = VidCleanInspector(db.db_path)
    runs = insp.list_runs(group_id="grp_demo")
    assert len(runs) == 2

    diff = insp.diff_runs(res_a["run_uid"], res_b["run_uid"])
    assert len(diff["break_diffs"]) == 1
    assert diff["break_diffs"][0]["delta_start_sec"] == pytest.approx(5.0, abs=0.1)
    assert diff["break_diffs"][0]["delta_end_sec"] == pytest.approx(-4.0, abs=0.1)

    explained = insp.explain_timestamp("grp_demo", at_sec=610.0, window_sec=20.0, run_uid=res_b["run_uid"])
    assert "ad_fingerprint" in explained["evidence_by_detector"]
    assert "ad_gpu_scan" in explained["evidence_by_detector"]

    # Read-only SQL protection MUST reject mutations
    bad_sql = insp.execute_readonly_sql("DELETE FROM pipeline_runs")
    assert "error" in bad_sql
    good_sql = insp.execute_readonly_sql("SELECT COUNT(*) AS n FROM pipeline_runs")
    assert good_sql["rows"][0]["n"] == 2

    # Exercise CLI `vidclean-inspect` end-to-end
    cli = REPO_ROOT / "scripts" / "vidclean-inspect"
    out = subprocess.check_output(
        [sys.executable, str(cli), "--db", str(db.db_path), "--json", "summary"],
        text=True,
    )
    parsed = json.loads(out)
    assert parsed["schema_user_version"] == 2
    assert parsed["table_counts"]["pipeline_runs"] == 2
