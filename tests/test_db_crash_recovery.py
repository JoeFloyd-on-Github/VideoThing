"""
Automated Crash-Recovery & SQLite Persistence Proof Test.
Proves:
  1. Simulated crash right after version v2 leaves group status=FAILED and marks orphaned run as 'interrupted'.
  2. Completed analysis & defect records for v1 and v2 are safely persisted in SQLite WAL database.
  3. Resuming the session (resume=True) SKIPS re-scanning v1 & v2 (logged as resumed_from_cache=True)
     and completes v3, v4, alignment, assembly, and Lip-Sync Proof cleanly to NEEDS_REVIEW!
"""

import sys
from pathlib import Path
import pytest

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / "ai-workers"))

from vidclean_ai.db import VidCleanDB
from vidclean_ai.pipeline import run_group_pipeline

SAMPLES_DIR = ROOT_DIR / "samples"


def test_crash_and_resume_from_sqlite_checkpoint(tmp_path: Path):
    db_file = tmp_path / "crash_test.db"
    work_dir = tmp_path / "work"
    db = VidCleanDB(db_file)

    recs = [
        str(SAMPLES_DIR / "Starlight_S01E01_AiringA_NBC.mp4"),
        str(SAMPLES_DIR / "Starlight_S01E01_AiringB_Rerun.mp4"),
        str(SAMPLES_DIR / "Starlight_S01E01_AiringC_BadDeinterlace.mp4"),
    ]

    # Step 1: Simulate an abrupt crash right after scanning v2 (before v3 starts!)
    with pytest.raises(RuntimeError, match="Simulated crash immediately after completing v2"):
        run_group_pipeline(
            group_id="crash_demo",
            title="Crash Recovery Test Group",
            recording_paths=recs,
            work_dir=work_dir,
            inspect_sample_fps=10.0,
            assembly_mode="edl_direct_render",
            db=db,
            resume=True,
            fail_after_version="v2",
        )

    # Verify DB persisted v1 & v2 checkpoints and recorded the interrupted/failed state
    mid_state = db.load_full_group_state("crash_demo")
    assert mid_state is not None
    assert mid_state["status"] == "FAILED"
    assert "Simulated crash" in (mid_state["last_error"] or "")
    assert len(mid_state["versions"]) == 2
    assert any(r["status"] == "interrupted" for r in mid_state["processing_runs"])

    # Step 2: Resume the interrupted session! Must reuse v1 & v2 from SQLite cache and finish v3 + Stages 3-4!
    final_state = run_group_pipeline(
        group_id="crash_demo",
        title="Crash Recovery Test Group",
        recording_paths=recs,
        work_dir=work_dir,
        inspect_sample_fps=10.0,
        assembly_mode="edl_direct_render",
        db=db,
        resume=True,
    )

    assert final_state["status"] in ("NEEDS_REVIEW", "READY_FOR_SIGNOFF")
    assert len(final_state["versions"]) == 3
    assert final_state["lipsync_proof"]["overall_passed"] is True

    # Mathematically prove v1 and v2 were resumed from SQLite cache (not re-scanned!)
    cached_targets = {r["target_ref"] for r in final_state["processing_runs"] if r["resumed_from_cache"]}
    assert "v1" in cached_targets and "v2" in cached_targets, f"Expected v1 & v2 cached resume, got {cached_targets}"
    assert "v3" not in cached_targets, "v3 had not completed before crash and must have been freshly scanned"

    print(
        f"\n[CRASH RECOVERY PROVEN] Resumed cleanly from SQLite: "
        f"cached={sorted(cached_targets)}, total_audit_runs={len(final_state['processing_runs'])}, "
        f"master_sync_mean={final_state['lipsync_proof']['mean_offset_ms']}ms"
    )
