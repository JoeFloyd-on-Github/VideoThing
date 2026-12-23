"""
VidClean FastAPI Backend — SQLite WAL-Backed Media Group State Machine,
Processing Run Audit Trail, Crash-Safe Resume, Difficult Judgment Triage,
Stage 5 Restoration, and Hard Zero-Deletion Sign-Off Gate.
"""

from __future__ import annotations

import datetime
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

ROOT_DIR = Path(os.environ.get("VIDCLEAN_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(ROOT_DIR / "ai-workers"))

from vidclean_ai.db import DEFAULT_DB_PATH, VidCleanDB
from vidclean_ai.ollama_judge import OllamaJudge
from vidclean_ai.pipeline import run_group_pipeline, run_stage5_restoration
from vidclean_ai.restorer import PRESETS

DATA_DIR = ROOT_DIR / "data"
QUARANTINE_DIR = DATA_DIR / "_quarantine"

db = VidCleanDB(DEFAULT_DB_PATH)
# Automatically mark any orphaned 'running' rows from an abrupt crash/reboot on startup
db.mark_interrupted_runs()

app = FastAPI(title="VidClean Broadcast Mastering & AI Restoration API", version="0.3.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _query_gpu_telemetry() -> list[dict[str, Any]]:
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.used,memory.total,utilization.gpu,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True, text=True, timeout=2.0, check=True,
        ).stdout.strip()
        gpus = []
        for line in out.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 6:
                gpus.append({
                    "index": int(parts[0]),
                    "name": parts[1],
                    "vram_used_mb": int(parts[2]),
                    "vram_total_mb": int(parts[3]),
                    "utilization_pct": int(parts[4]),
                    "temp_c": int(parts[5]),
                    "live": True,
                })
        if gpus:
            return gpus
    except Exception:
        pass
    return [
        {
            "index": 0,
            "name": "Target Profile: Tesla P40 #0 (Ollama VLM — sm_61 / CUDA 12.9)",
            "vram_used_mb": 0,
            "vram_total_mb": 24576,
            "utilization_pct": 0,
            "temp_c": 0,
            "live": False,
        },
        {
            "index": 1,
            "name": "Target Profile: Tesla P40 #1 (CUDA Defects / SyncNet / Restore)",
            "vram_used_mb": 0,
            "vram_total_mb": 24576,
            "utilization_pct": 0,
            "temp_c": 0,
            "live": False,
        },
    ]


class JudgmentResolution(BaseModel):
    decision: str  # "approved" | "rejected" | "nudged"
    nudge_sec: float = 0.0
    note: str = ""


class RestoreRequest(BaseModel):
    preset_key: str = "decomb_qtgmc_or_ivtc"
    target_version: str = "v4"


class SignOffRequest(BaseModel):
    confirm_checked: bool = False
    action: str = "quarantine"  # "quarantine" | "keep_all"
    reviewer_note: str = ""


class ResumeRequest(BaseModel):
    assembly_mode: str = "edl_direct_render"


@app.get("/api/system/status")
def get_system_status() -> dict[str, Any]:
    judge = OllamaJudge()
    gpus = _query_gpu_telemetry()
    return {
        "service": "vidclean",
        "version": "0.3.0",
        "database_path": str(db.db_path),
        "runtime_mode": "gpu_p40_cuda" if any(g["live"] for g in gpus) else "cloud_cpu_sandbox",
        "ollama_host": judge.host,
        "ollama_online": judge.check_available(),
        "vlm_fast_model": judge.fast_model,
        "vlm_heavy_model": judge.heavy_model,
        "gpus": gpus,
        "restoration_presets": PRESETS,
    }


@app.get("/api/groups")
def list_groups() -> list[dict[str, Any]]:
    return db.list_groups()


@app.get("/api/groups/{group_id}")
def get_group(group_id: str) -> dict[str, Any]:
    g = db.load_full_group_state(group_id)
    if not g:
        raise HTTPException(status_code=404, detail=f"Group '{group_id}' not found")
    return g


@app.get("/api/groups/{group_id}/runs")
def get_group_runs(group_id: str) -> list[dict[str, Any]]:
    return db.list_runs(group_id)


@app.post("/api/groups/{group_id}/resume")
def resume_group(group_id: str, body: ResumeRequest) -> dict[str, Any]:
    """Resume an interrupted or failed group directly from its last SQLite checkpoint."""
    g = db.load_full_group_state(group_id)
    if not g:
        raise HTTPException(status_code=404, detail=f"Group '{group_id}' not found")
    rec_paths = [v["path"] for v in g["versions"]]
    if not rec_paths:
        raise HTTPException(status_code=400, detail="No source recordings registered in group")
    state = run_group_pipeline(
        group_id=group_id,
        title=g["title"],
        recording_paths=rec_paths,
        work_dir=Path(g["work_dir"]),
        assembly_mode=body.assembly_mode,
        db=db,
        resume=True,
    )
    return state


@app.post("/api/groups/{group_id}/judgments/{dj_id}")
def resolve_judgment(group_id: str, dj_id: str, body: JudgmentResolution) -> dict[str, Any]:
    g = db.load_full_group_state(group_id)
    if not g:
        raise HTTPException(status_code=404, detail="Group not found")

    updated = db.resolve_decision(group_id, dj_id, body.decision, body.nudge_sec, body.note)
    if not updated:
        raise HTTPException(status_code=404, detail=f"Judgment '{dj_id}' not found")

    run_id = db.start_run(group_id, "user_review", dj_id, f"User resolved {dj_id} -> {body.decision} (nudge={body.nudge_sec}s)")
    db.finish_run(run_id, "completed", {"decision": body.decision, "nudge_sec": body.nudge_sec, "note": body.note})

    refreshed = db.load_full_group_state(group_id)
    assert refreshed is not None
    pending = sum(1 for dj in refreshed["difficult_judgments"] if dj["status"] == "pending")
    new_status = "READY_FOR_SIGNOFF" if (pending == 0 and refreshed.get("lipsync_proof", {}).get("overall_passed")) else "NEEDS_REVIEW"
    db.update_group_status(group_id, new_status)
    return {"judgment": updated, "pending_remaining": pending, "group_status": new_status}


@app.post("/api/groups/{group_id}/restore")
def trigger_restoration(group_id: str, body: RestoreRequest) -> dict[str, Any]:
    g = db.load_full_group_state(group_id)
    if not g:
        raise HTTPException(status_code=404, detail="Group not found")
    return run_stage5_restoration(g, preset_key=body.preset_key, target_version=body.target_version, db=db)


@app.post("/api/groups/{group_id}/signoff")
def signoff_group(group_id: str, body: SignOffRequest) -> dict[str, Any]:
    """
    HARD SAFETY GATE (SQLite-backed & Audited):
      Refuses sign-off (HTTP 409) unless:
        1. Zero pending Difficult Judgments remain
        2. Lip-Sync Proof passed across all checkpoints
        3. User explicitly confirmed sign-off checkbox
    """
    g = db.load_full_group_state(group_id)
    if not g:
        raise HTTPException(status_code=404, detail="Group not found")

    blockers = []
    pending_djs = [dj["id"] for dj in g.get("difficult_judgments", []) if dj.get("status") == "pending"]
    if pending_djs:
        blockers.append(f"{len(pending_djs)} unresolved Difficult Judgment(s): {', '.join(pending_djs)}")
    if not g.get("lipsync_proof", {}).get("overall_passed", False):
        blockers.append("Lip-Sync Proof has NOT passed across the entire timeline")
    if not body.confirm_checked:
        blockers.append("Explicit user sign-off confirmation checkbox is required")

    if blockers:
        raise HTTPException(status_code=409, detail={"message": "Sign-off blocked by safety gate", "blockers": blockers})

    run_id = db.start_run(group_id, "signoff", group_id, f"User committed Sign-Off ({body.action})")
    quarantined = []
    if body.action == "quarantine":
        QUARANTINE_DIR.mkdir(parents=True, exist_ok=True)
        for v in g.get("versions", []):
            src = Path(v["path"])
            if src.exists():
                dst = QUARANTINE_DIR / src.name
                shutil.copy2(src, dst)
                quarantined.append(str(dst))

    signoff_rec = {
        "signed_off": True,
        "action": body.action,
        "reviewer_note": body.reviewer_note,
        "quarantined_files": quarantined,
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    db.save_artifact(group_id, "signoff", signoff_rec)
    db.update_group_status(group_id, "SIGNED_OFF", "signed_off", 100.0)
    db.finish_run(run_id, "completed", {"action": body.action, "quarantined_count": len(quarantined)})
    return signoff_rec


@app.get("/api/media/{group_id}/frames/{filename}")
def get_frame(group_id: str, filename: str):
    g = db.load_full_group_state(group_id)
    if not g:
        raise HTTPException(status_code=404, detail="Group not found")
    p = Path(g["work_dir"]) / "frames" / Path(filename).name
    if not p.exists():
        raise HTTPException(status_code=404, detail="Frame not found")
    return FileResponse(p, media_type="image/jpeg")


@app.get("/api/media/{group_id}/clips/{filename}")
def get_clip(group_id: str, filename: str):
    g = db.load_full_group_state(group_id)
    if not g:
        raise HTTPException(status_code=404, detail="Group not found")
    p = Path(g["work_dir"]) / "clips" / Path(filename).name
    if not p.exists():
        raise HTTPException(status_code=404, detail="Clip not found")
    return FileResponse(p, media_type="video/mp4")


@app.get("/api/media/{group_id}/video/{which}")
def get_video(group_id: str, which: str):
    g = db.load_full_group_state(group_id)
    if not g:
        raise HTTPException(status_code=404, detail="Group not found")
    if which == "master":
        p = Path(g["lossless_master"]["path"])
    elif which == "restored" and g.get("restoration"):
        p = Path(g["restoration"]["output_path"])
    else:
        v = next((x for x in g["versions"] if x["version_id"] == which), None)
        if not v:
            raise HTTPException(status_code=404, detail="Video target not found")
        p = Path(v["path"])
    if not p.exists():
        raise HTTPException(status_code=404, detail="Video file missing on disk")
    return FileResponse(p, media_type="video/mp4")


FRONTEND_DIST = ROOT_DIR / "frontend" / "dist"
if FRONTEND_DIST.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIST), html=True), name="frontend")
