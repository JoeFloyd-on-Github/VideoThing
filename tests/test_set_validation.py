"""
Automated tests for GUI file-browser, pre-flight sliding-window set-coherence
validation (preserving partial recordings at arbitrary timeline offsets while
catching non-matching videos), and full-pipeline mismatch exclusion.
"""

from __future__ import annotations

import sys
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "ai-workers"))

from vidclean_api.app import app

SAMPLES = ROOT / "samples"
SAMPLES_1080P = SAMPLES / "movie_1080p"


def test_file_browser_partial_match_and_mismatch_detection():
    client = TestClient(app)

    sA = str(SAMPLES / "Starlight_S01E01_AiringA_NBC.mp4")
    sB = str(SAMPLES / "Starlight_S01E01_AiringB_Rerun.mp4")
    sC = str(SAMPLES / "Starlight_S01E01_AiringC_BadDeinterlace.mp4")
    sD_partial = str(SAMPLES / "Starlight_S01E01_AiringD_PartialAct2Act3.mp4")
    unrel = str(SAMPLES / "Unrelated_GalacticChef_S04E09.mp4")

    for p in (sA, sB, sC, sD_partial, unrel):
        assert Path(p).exists(), f"Missing sample {p}. Run tests/generate_samples.py first!"

    # 1. File browser lists all generated Starlight + unrelated samples
    r_fs = client.get("/api/fs/browse", params={"path": str(SAMPLES)})
    assert r_fs.status_code == 200
    fs_data = r_fs.json()
    assert fs_data["current_path"] == str(SAMPLES)
    assert len(fs_data["files"]) >= 5

    # 2. Full + Partial recording set: Partial Act2+Act3 recording MUST BE KEPT (partial_match)
    r_part = client.post("/api/groups/validate", json={"recording_paths": [sA, sB, sC, sD_partial]})
    assert r_part.status_code == 200
    d_part = r_part.json()
    assert d_part["all_matched"] is True, f"Partial recording should NOT be discarded: {d_part}"
    assert d_part["matched_count"] == 4
    assert d_part["mismatched_count"] == 0
    partial_item = d_part["files"][3]
    assert partial_item["in_set"] is True
    assert partial_item["match_type"] == "partial_match"
    print(f"[PARTIAL KEPT] {partial_item['filename']}: {partial_item['reason']}")

    # 3. Full + Partial + Unrelated show: Unrelated_GalacticChef_S04E09 MUST BE CAUGHT,
    #    while Starlight_S01E01_AiringD_PartialAct2Act3 MUST STILL BE KEPT!
    r_mix = client.post("/api/groups/validate", json={"recording_paths": [sA, sB, sD_partial, unrel]})
    assert r_mix.status_code == 200
    d_mix = r_mix.json()
    assert d_mix["all_matched"] is False
    assert d_mix["matched_count"] == 3
    assert d_mix["mismatched_count"] == 1
    assert d_mix["files"][2]["in_set"] is True
    assert d_mix["files"][2]["match_type"] == "partial_match"
    assert d_mix["files"][3]["in_set"] is False
    assert d_mix["files"][3]["status"] == "mismatch"
    print(f"[MISMATCH CAUGHT] {d_mix['files'][3]['filename']}: {d_mix['files'][3]['reason']}")

    # 4. POST /api/groups refuses a set containing Unrelated_GalacticChef_S04E09 with HTTP 422
    r_rej = client.post(
        "/api/groups",
        json={"title": "Should Reject Unrelated", "recording_paths": [sA, sB, sD_partial, unrel]},
    )
    assert r_rej.status_code == 422
    detail = r_rej.json()["detail"]
    assert detail["validation"]["mismatched_count"] == 1
    assert detail["validation"]["files"][3]["status"] == "mismatch"
    assert detail["validation"]["files"][2]["in_set"] is True

    # 5. Matching 1080p 4-version set still passes cleanly
    m1 = str(SAMPLES_1080P / "MidnightSignal_V1_CinemaHD_Bug_DropoutAct2_BannerAct3.mp4")
    m2 = str(SAMPLES_1080P / "MidnightSignal_V2_PremiumNoBug_DropoutFreezeAct1.mp4")
    m3 = str(SAMPLES_1080P / "MidnightSignal_V3_NoBugAct1_BlockyBannerAct2.mp4")
    m4 = str(SAMPLES_1080P / "MidnightSignal_V4_BadDeinterlace_BakedCombing.mp4")
    if all(Path(p).exists() for p in (m1, m2, m3, m4)):
        r_m = client.post("/api/groups/validate", json={"recording_paths": [m1, m2, m3, m4]})
        assert r_m.status_code == 200
        assert r_m.json()["all_matched"] is True

    # 6. Missing file detected as invalid
    r_inv = client.post("/api/groups/validate", json={"recording_paths": [sA, "/nonexistent/fake.mp4"]})
    assert r_inv.status_code == 200
    assert r_inv.json()["files"][1]["status"] == "invalid"


def test_single_file_mode_scope_and_auto_restoration(tmp_path: Path):
    """
    Prove that when a single file is provided:
      - Multi-version alignment & cross-version splicing are skipped
      - Commercial detection & removal, lip-sync verification, and automatic
        interlacing/compression artifact removal run cleanly.
    """
    from vidclean_ai.db import VidCleanDB
    from vidclean_ai.pipeline import run_group_pipeline

    rec_c = SAMPLES / "Starlight_S01E01_AiringC_BadDeinterlace.mp4"
    assert rec_c.exists(), f"Missing {rec_c}"

    db = VidCleanDB(tmp_path / "single_file_test.db")
    state = run_group_pipeline(
        group_id="single_file_combed",
        title="Single File Combed Test",
        recording_paths=[str(rec_c)],
        work_dir=tmp_path / "work",
        inspect_sample_fps=8.0,
        assembly_mode="edl_direct_render",
        ollama_host="http://127.0.0.1:19999",  # fast deterministic fallback for unit test
        db=db,
        resume=False,
    )

    sp = state["splice_plan"]
    assert sp["single_file_mode"] is True
    assert sp["rescue_splices"] == []
    assert sp["alignments"] == []
    assert sp["allowed_operations"] == [
        "commercial_detection_and_removal",
        "lipsync_verification",
        "compression_artifact_removal",
        "interlacing_artifact_removal",
    ]
    assert len(state["versions"]) == 1
    assert len(state["versions"][0]["commercials"]) >= 1
    assert state["lipsync_proof"]["overall_passed"] is True
    assert state["restoration"] is not None, "Expected automatic Stage 5 restoration on combed single file"
    assert state["restoration"]["comb_reduction_pct"] > 50.0
    print(
        f"[SINGLE-FILE MODE OK] commercials={len(state['versions'][0]['commercials'])}, "
        f"lipsync_max=±{state['lipsync_proof']['max_abs_offset_ms']}ms, "
        f"auto_restore={state['restoration']['preset_key']} (comb -{state['restoration']['comb_reduction_pct']}%)"
    )
