"""
Verify FastAPI Backend Endpoints & Hard Zero-Deletion Safety Gate.
Proves:
  - /api/system/status, /api/groups, /api/groups/{id} serve clean structured telemetry
  - Sign-Off Gate BLOCKS (HTTP 409) while Difficult Judgments are pending
  - Sign-Off Gate BLOCKS (HTTP 409) when confirm_checked is False
  - Sign-Off Gate SUCCEEDS (HTTP 200) only after all judgments are resolved + Lip-Sync passed + confirmed
  - Restores clean pending state afterwards for live GUI inspection
"""

import sys
from pathlib import Path
from fastapi.testclient import TestClient

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / "backend"))
sys.path.insert(0, str(ROOT_DIR / "ai-workers"))
from vidclean_api.app import app, db


def test_api_and_hard_signoff_safety_gate():
    client = TestClient(app)

    # 1. System status & SQLite group listing
    r_sys = client.get("/api/system/status")
    assert r_sys.status_code == 200
    assert len(r_sys.json()["gpus"]) == 2
    assert r_sys.json()["database_path"].endswith("vidclean.db")

    r_grp = client.get("/api/groups")
    assert r_grp.status_code == 200
    groups = r_grp.json()
    assert len(groups) >= 1
    gid = groups[0]["group_id"]

    # Snapshot decisions & signoff state so we restore clean pre-signoff GUI state afterwards
    orig_det = client.get(f"/api/groups/{gid}").json()
    orig_status = orig_det["status"]
    orig_djs = orig_det["difficult_judgments"]

    try:
        assert orig_det["lipsync_proof"]["overall_passed"] is True
        pending_djs = [d for d in orig_djs if d["status"] == "pending"]
        assert len(pending_djs) >= 1

        # Verify SQLite processing_runs audit trail endpoint
        r_runs = client.get(f"/api/groups/{gid}/runs")
        assert r_runs.status_code == 200
        assert len(r_runs.json()) >= 5

        # Verify frame JPEG and verification clip MP4 media routes serve 200 OK cleanly
        r_frame = client.get(f"/api/media/{gid}/frames/ab_splice_1_base.jpg")
        assert r_frame.status_code == 200 and r_frame.headers["content-type"].startswith("image/jpeg")
        assert len(r_frame.content) > 5000
        first_clip = orig_det["lipsync_proof"]["checkpoints"][0]["clip_filename"]
        r_clip = client.get(f"/api/media/{gid}/clips/{first_clip}")
        assert r_clip.status_code == 200 and r_clip.headers["content-type"].startswith("video/mp4")
        assert len(r_clip.content) > 50000

        # 2. Sign-Off MUST FAIL (409) while Difficult Judgments remain pending!
        r_block1 = client.post(
            f"/api/groups/{gid}/signoff",
            json={"confirm_checked": True, "action": "quarantine"},
        )
        assert r_block1.status_code == 409
        assert "unresolved Difficult Judgment" in str(r_block1.json())

        # 3. Resolve all Difficult Judgments via triage API
        for dj in pending_djs:
            r_res = client.post(
                f"/api/groups/{gid}/judgments/{dj['id']}",
                json={"decision": "approved", "nudge_sec": 0.0, "note": "Verified in API test"},
            )
            assert r_res.status_code == 200

        # 4. Sign-Off MUST STILL FAIL (409) if confirmation checkbox is False!
        r_block2 = client.post(
            f"/api/groups/{gid}/signoff",
            json={"confirm_checked": False, "action": "quarantine"},
        )
        assert r_block2.status_code == 409

        # 5. Now Sign-Off MUST SUCCEED (200) and never delete the original sample files!
        r_ok = client.post(
            f"/api/groups/{gid}/signoff",
            json={"confirm_checked": True, "action": "quarantine", "reviewer_note": "Passed all checks"},
        )
        assert r_ok.status_code == 200
        assert r_ok.json()["signed_off"] is True
        assert len(r_ok.json()["quarantined_files"]) == len(orig_det["versions"])
        for v in orig_det["versions"]:
            assert Path(v["path"]).exists()

    finally:
        # Restore pre-signoff DB state so live GUI shows pending triage workflow cleanly
        db.save_decisions(gid, orig_djs, preserve_resolved=False)
        db.save_artifact(gid, "signoff", {"signed_off": False, "action": None, "quarantined_files": [], "timestamp": None})
        db.update_group_status(gid, orig_status)
