"""
Automated tests for GUI file-browser, pre-flight set-coherence validation,
and mismatched-file rejection in POST /api/groups.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "ai-workers"))

from vidclean_api.app import app

SAMPLES = ROOT / "samples"
SAMPLES_1080P = SAMPLES / "movie_1080p"


def test_file_browser_and_set_mismatch_detection(tmp_path: Path):
    client = TestClient(app)

    # 1. File browser lists directories & video files
    r_fs = client.get("/api/fs/browse", params={"path": str(SAMPLES)})
    assert r_fs.status_code == 200
    fs_data = r_fs.json()
    assert fs_data["current_path"] == str(SAMPLES)
    assert len(fs_data["files"]) >= 3

    sA = str(SAMPLES / "Starlight_S01E01_AiringA_NBC.mp4")
    sB = str(SAMPLES / "Starlight_S01E01_AiringB_Rerun.mp4")
    sC = str(SAMPLES / "Starlight_S01E01_AiringC_BadDeinterlace.mp4")
    m1 = str(SAMPLES_1080P / "MidnightSignal_V1_CinemaHD_Bug_DropoutAct2_BannerAct3.mp4")
    m2 = str(SAMPLES_1080P / "MidnightSignal_V2_PremiumNoBug_DropoutFreezeAct1.mp4")
    m3 = str(SAMPLES_1080P / "MidnightSignal_V3_NoBugAct1_BlockyBannerAct2.mp4")
    m4 = str(SAMPLES_1080P / "MidnightSignal_V4_BadDeinterlace_BakedCombing.mp4")

    # 2. Matching Starlight set (all 3 match)
    r_ok = client.post("/api/groups/validate", json={"recording_paths": [sA, sB, sC]})
    assert r_ok.status_code == 200
    d_ok = r_ok.json()
    assert d_ok["all_matched"] is True
    assert d_ok["matched_count"] == 3
    assert d_ok["mismatched_count"] == 0

    # 3. Matching MidnightSignal 4-version 1080p set (all 4 match)
    r_m = client.post("/api/groups/validate", json={"recording_paths": [m1, m2, m3, m4]})
    assert r_m.status_code == 200
    d_m = r_m.json()
    assert d_m["all_matched"] is True
    assert d_m["matched_count"] == 4

    # 4. Mixed set: 2 Starlight + 1 MidnightSignal -> flags MidnightSignal as NOT IN SET
    r_mix = client.post("/api/groups/validate", json={"recording_paths": [sA, sB, m1]})
    assert r_mix.status_code == 200
    d_mix = r_mix.json()
    assert d_mix["all_matched"] is False
    assert d_mix["matched_count"] == 2
    assert d_mix["mismatched_count"] == 1
    assert d_mix["files"][2]["status"] == "mismatch"
    assert d_mix["files"][2]["in_set"] is False

    # 5. Completely unrelated video (testsrc2) mixed into Starlight
    unrelated = tmp_path / "Unrelated_CookingShow_Ep9.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=25:duration=20",
            "-f", "lavfi", "-i", "sine=frequency=523:duration=20",
            "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac",
            str(unrelated),
        ],
        check=True,
    )
    r_unrel = client.post("/api/groups/validate", json={"recording_paths": [sA, sB, str(unrelated)]})
    assert r_unrel.status_code == 200
    d_unrel = r_unrel.json()
    assert d_unrel["all_matched"] is False
    assert d_unrel["matched_count"] == 2
    assert d_unrel["files"][2]["status"] == "mismatch"

    # 6. POST /api/groups refuses a mismatched set with HTTP 422
    r_rej = client.post(
        "/api/groups",
        json={"title": "Should Reject Mixed Set", "recording_paths": [sA, sB, str(unrelated)]},
    )
    assert r_rej.status_code == 422
    detail = r_rej.json()["detail"]
    assert detail["validation"]["mismatched_count"] == 1
    assert detail["validation"]["files"][2]["status"] == "mismatch"

    # 7. Missing file detected as invalid
    r_inv = client.post("/api/groups/validate", json={"recording_paths": [sA, "/nonexistent/fake.mp4"]})
    assert r_inv.status_code == 200
    assert r_inv.json()["files"][1]["status"] == "invalid"
