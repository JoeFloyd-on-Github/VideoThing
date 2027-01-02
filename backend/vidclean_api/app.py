"""
VidClean FastAPI Backend — SQLite WAL-Backed Media Group State Machine,
Processing Run Audit Trail, Crash-Safe Resume, Difficult Judgment Triage,
Stage 5 Restoration, and Hard Zero-Deletion Sign-Off Gate.
"""

from __future__ import annotations

import datetime
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, RedirectResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

ROOT_DIR = Path(os.environ.get("VIDCLEAN_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(ROOT_DIR / "ai-workers"))

from vidclean_ai.db import DEFAULT_DB_PATH, VidCleanDB, mark_break_reviewed
from vidclean_ai.ollama_judge import OllamaJudge
from vidclean_ai.pipeline import cancel_group_processing, get_live_telemetry, run_group_pipeline, run_stage5_restoration
from vidclean_ai.restorer import PRESETS
from vidclean_ai.version_aligner import validate_recording_set

VIDEO_EXTENSIONS = {".mp4", ".mkv", ".ts", ".m2ts", ".mpg", ".mpeg", ".mov", ".avi", ".webm", ".wmv", ".m4v"}

DATA_DIR = ROOT_DIR / "data"
QUARANTINE_DIR = DATA_DIR / "_quarantine"
ARCHIVES_DIR = DATA_DIR / "_archives"

db = VidCleanDB(DEFAULT_DB_PATH)
# Automatically mark any orphaned 'running' rows and stuck group states from an abrupt crash/reboot on startup
db.mark_interrupted_runs()
for _gr in db.list_groups():
    if str(_gr.get("status") or "").upper() in ("ASSEMBLING", "SCANNING", "ANALYZING", "QUEUED"):
        db.update_group_status(
            _gr["group_id"],
            "CANCELLED",
            "interrupted",
            float(_gr.get("progress_pct") or 0.0),
            last_error="Interrupted by server restart — click Resume / Reprocess to retry.",
        )

from vidclean_ai.commercial_ai_worker import CommercialAIIdleWorker
_ad_ai_worker = CommercialAIIdleWorker(db, poll_interval_sec=30.0)
_ad_ai_worker.start()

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
    fresh: bool = False
    output_codec: str = "h264_nvenc"
    output_container: str = "mp4"
    output_quality: str = "auto"
    video_bitrate_kbps: int = 0
    audio_bitrate_kbps: int = 0


class ReviewCutsRequest(BaseModel):
    reviewed: bool = True


class ValidateSetRequest(BaseModel):
    recording_paths: list[str]


class CreateGroupRequest(BaseModel):
    title: str = ""
    recording_paths: list[str]
    assembly_mode: str = "edl_direct_render"
    allow_mismatched: bool = False
    bypass_commercial_defect_detection: bool = False
    restore_preset: str = "auto"


class ArchiveGroupRequest(BaseModel):
    archive_dir: str = ""
    remove_after_archive: bool = False


def _safe_remove_work_dir(work_dir_str: str | None, source_paths: list[str]) -> bool:
    """
    Delete a group's processing artifacts directory ONLY if it is strictly inside DATA_DIR
    and never contains or overlaps any original source input file.
    """
    if not work_dir_str:
        return False
    wd = Path(work_dir_str).resolve()
    data_root = DATA_DIR.resolve()
    if wd == data_root or data_root not in wd.parents:
        return False
    if not wd.exists() or not wd.is_dir():
        return False
    for sp in source_paths:
        try:
            sp_res = Path(sp).resolve()
            if sp_res == wd or wd in sp_res.parents:
                return False  # Never delete a folder containing a source input file!
        except Exception:
            continue
    shutil.rmtree(wd, ignore_errors=False)
    return True


def _slugify_group_id(title: str) -> str:
    base = re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_")[:40] or "media_group"
    existing = {g["group_id"] for g in db.list_groups()}
    if base not in existing:
        return base
    ts = datetime.datetime.now().strftime("%H%M%S")
    cand = f"{base}_{ts}"
    idx = 1
    while cand in existing:
        cand = f"{base}_{ts}_{idx}"
        idx += 1
    return cand


@app.get("/api/fs/browse")
def browse_filesystem(path: str | None = None) -> dict[str, Any]:
    """Browse local directories and video files (including /mnt/RAID2, /mnt/RAID, samples, home)."""
    candidates = [
        ("Samples", ROOT_DIR / "samples"),
        ("RAID2", Path("/mnt/RAID2")),
        ("RAID", Path("/mnt/RAID")),
        ("Home", Path.home()),
    ]
    bookmarks = [{"label": lbl, "path": str(p)} for lbl, p in candidates if p.exists() and p.is_dir()]

    if path:
        target = Path(path).expanduser()
    else:
        target = Path(bookmarks[0]["path"]) if bookmarks else Path.home()

    if not target.exists() or not target.is_dir():
        raise HTTPException(status_code=404, detail=f"Directory not found: {target}")

    dirs: list[dict[str, Any]] = []
    files: list[dict[str, Any]] = []
    try:
        for entry in sorted(target.iterdir(), key=lambda x: (not x.is_dir(), x.name.lower())):
            if entry.name.startswith("."):
                continue
            try:
                if entry.is_dir():
                    dirs.append({"name": entry.name, "path": str(entry)})
                elif entry.is_file() and entry.suffix.lower() in VIDEO_EXTENSIONS:
                    files.append({
                        "name": entry.name,
                        "path": str(entry),
                        "size_bytes": entry.stat().st_size,
                        "ext": entry.suffix.lower(),
                    })
            except OSError:
                continue
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=f"Permission denied: {exc}")

    parent = str(target.parent) if target.parent != target else None
    return {
        "current_path": str(target),
        "parent_path": parent,
        "bookmarks": bookmarks,
        "directories": dirs[:200],
        "files": files[:300],
    }


@app.post("/api/groups/validate")
def validate_group_files(body: ValidateSetRequest) -> dict[str, Any]:
    """Pre-flight check verifying all selected files are readable videos belonging to the same set."""
    paths = [p.strip() for p in body.recording_paths if p and p.strip()]
    if not paths:
        raise HTTPException(status_code=400, detail="Select at least one video file to validate.")
    return validate_recording_set(paths)


@app.post("/api/groups")
def create_and_process_group(body: CreateGroupRequest) -> dict[str, Any]:
    """
    Create a new Media Group from selected local video files and kick off background processing.
    Refuses with HTTP 422 if any file does not visually belong to the set (unless allow_mismatched=True).
    """
    seen: set[str] = set()
    paths: list[str] = []
    for raw in body.recording_paths:
        p = raw.strip()
        if p and p not in seen:
            seen.add(p)
            paths.append(p)
    if not paths:
        raise HTTPException(status_code=400, detail="At least one video file is required.")

    validation = validate_recording_set(paths)
    if not validation["all_matched"] and not body.allow_mismatched:
        raise HTTPException(
            status_code=422,
            detail={
                "message": validation["summary"],
                "validation": validation,
            },
        )

    title = body.title.strip() or Path(paths[0]).stem
    group_id = _slugify_group_id(title)
    work_dir = DATA_DIR / "groups" / group_id
    work_dir.mkdir(parents=True, exist_ok=True)

    judge = OllamaJudge()
    db.upsert_group(
        group_id=group_id,
        title=title,
        work_dir=str(work_dir),
        status="SCANNING",
        current_stage="stage1_scan",
        progress_pct=2.0,
        assembly_mode=body.assembly_mode,
        ollama_online=judge.check_available(),
        last_error=None,
    )

    def _worker() -> None:
        try:
            run_group_pipeline(
                group_id=group_id,
                title=title,
                recording_paths=paths,
                work_dir=work_dir,
                assembly_mode=body.assembly_mode,
                db=db,
                resume=False,
                bypass_commercial_defect_detection=body.bypass_commercial_defect_detection and len(paths) == 1,
                restore_preset=body.restore_preset,
                pause_before_stage4=True,
            )
        except Exception as exc:
            db.update_group_status(group_id, "FAILED", "failed", 0.0, last_error=str(exc))

    threading.Thread(target=_worker, name=f"vidclean-{group_id}", daemon=True).start()
    return {
        "group_id": group_id,
        "title": title,
        "status": "SCANNING",
        "validation": validation,
    }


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


_CANCELLED_BATCHES_LOCK = threading.Lock()
_CANCELLED_BATCHES: set[str] = set()


def _is_source_path_available(path: str | None) -> bool:
    """Return True iff `path` currently exists and (if a memfd `/proc/` path) is still open in this process."""
    if not path:
        return False
    s = str(path)
    if s.startswith("/proc/"):
        with _MEMFD_LOCK:
            if s not in _MEMFD_BY_PATH:
                return False
        return os.path.exists(s)
    return os.path.exists(s)


def _is_master_available(group_id: str, g_state: dict[str, Any] | None) -> bool:
    """Return True iff the rendered master is currently streamable from VRAM or exists on disk."""
    try:
        from vidclean_ai.gpu_store import GpuVideoStore
        if GpuVideoStore.instance().get_live_master_stream(group_id) is not None:
            return True
    except Exception:
        pass
    if isinstance(g_state, dict):
        mp = (g_state.get("lossless_master") or {}).get("path")
        if mp and not str(mp).startswith("vram://") and os.path.exists(str(mp)):
            return True
    return False


def _free_previous_memfd_and_vram(keep_paths: set[str] | None = None) -> int:
    """
    Close all open memfd descriptors not in `keep_paths` and release their VRAM/RAM buffers
    plus any previous live master VRAM streams so memory is freed immediately on a new batch/file.
    """
    keep = keep_paths or set()
    to_close: list[tuple[str, int]] = []
    with _MEMFD_LOCK:
        for p in list(_MEMFD_BY_PATH.keys()):
            if p not in keep:
                entry = _MEMFD_BY_PATH.pop(p, None)
                if entry and isinstance(entry.get("fd"), int) and entry["fd"] >= 0:
                    to_close.append((p, int(entry["fd"])))
    try:
        from vidclean_ai.gpu_store import GpuVideoStore
        store = GpuVideoStore.instance()
        for p, _ in to_close:
            try:
                store.release_file(p)
            except Exception:
                pass
        store.release_all_live_master_streams()
    except Exception:
        pass
    for _, fd in to_close:
        try:
            os.close(fd)
        except OSError:
            pass
    return len(to_close)


def _attach_batch_meta(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Attach batch metadata + live source_available/master_available flags to every group summary."""
    out: list[dict[str, Any]] = []
    for row in rows:
        gid = row["group_id"]
        bm_art = db.get_artifact(gid, "batch_meta")
        bm = (
            bm_art.get("metadata")
            if isinstance(bm_art, dict) and isinstance(bm_art.get("metadata"), dict)
            else (bm_art if isinstance(bm_art, dict) else {})
        )
        src_path = str(bm.get("source_path") or "")
        if not src_path:
            full = db.load_full_group_state(gid)
            v0 = (full.get("versions") or [None])[0] if isinstance(full, dict) else None
            src_path = str((v0 or {}).get("path") or "")
        enriched = dict(row)
        enriched["batch_id"] = str(bm.get("batch_id") or gid)
        enriched["batch_label"] = str(bm.get("batch_label") or row.get("title") or gid)
        enriched["batch_mode"] = str(bm.get("mode") or "single")
        enriched["batch_size"] = int(bm.get("batch_size") or 1)
        enriched["batch_index"] = int(bm.get("batch_index") or 0)
        enriched["source_available"] = _is_source_path_available(src_path)
        enriched["remote_stream"] = bool(bm.get("remote_stream")) or src_path.startswith("/proc/")
        out.append(enriched)
    return out


def _group_ids_for_batch(batch_id: str) -> list[str]:
    return [g["group_id"] for g in _attach_batch_meta(db.list_groups()) if g["batch_id"] == batch_id]


@app.get("/api/groups")
def list_groups() -> list[dict[str, Any]]:
    return _attach_batch_meta(db.list_groups())


@app.post("/api/batches/{batch_id}/cancel")
def cancel_batch(batch_id: str) -> dict[str, Any]:
    """Cancel an entire batch (1 or more files) in a single step — stops active GPU jobs & cancels queued items."""
    with _CANCELLED_BATCHES_LOCK:
        _CANCELLED_BATCHES.add(batch_id)
    gids = _group_ids_for_batch(batch_id)
    if not gids:
        raise HTTPException(status_code=404, detail=f"Batch '{batch_id}' not found")
    cancelled: list[str] = []
    for gid in gids:
        try:
            cancel_group_processing(gid, db=db)
            db.update_group_status(gid, "CANCELLED", "cancelled", 0.0, last_error="Batch stopped by user")
            cancelled.append(gid)
        except Exception:
            pass
    return {"batch_id": batch_id, "cancelled_group_ids": cancelled, "count": len(cancelled)}


@app.delete("/api/batches/{batch_id}")
def delete_batch(batch_id: str, delete_artifacts: bool = True) -> dict[str, Any]:
    """Cancel and remove an entire batch (1 or more files) in one step. Source video files are NEVER touched."""
    with _CANCELLED_BATCHES_LOCK:
        _CANCELLED_BATCHES.add(batch_id)
    gids = _group_ids_for_batch(batch_id)
    if not gids:
        raise HTTPException(status_code=404, detail=f"Batch '{batch_id}' not found")
    deleted: list[str] = []
    for gid in gids:
        try:
            delete_group(gid, delete_artifacts=delete_artifacts)
            deleted.append(gid)
        except Exception:
            pass
    return {"batch_id": batch_id, "deleted_group_ids": deleted, "count": len(deleted)}


@app.get("/api/groups/{group_id}")
def get_group(group_id: str) -> dict[str, Any]:
    g = db.load_full_group_state(group_id)
    if not g:
        raise HTTPException(status_code=404, detail=f"Group '{group_id}' not found")
    # Ensure every detected commercial break has BOTH its Start and End cut inspectable in the UI
    base_vid = (g.get("splice_plan") or {}).get("base_version_id")
    versions = g.get("versions") or []
    base_v = next((v for v in versions if v.get("version_id") == base_vid), versions[0] if versions else None)
    if base_v and base_v.get("commercials"):
        existing_djs = list(g.get("difficult_judgments") or [])
        existing_ids = {d.get("id") for d in existing_djs}
        added = False
        for idx, ad in enumerate(base_v["commercials"], start=1):
            for edge, ts_key, vlm_key in (("start", "start_sec", "vlm_start"), ("end", "end_sec", "vlm_end")):
                dj_id = f"dj_ad_{idx}_{edge}"
                if dj_id not in existing_ids:
                    vlm_info = ad.get(vlm_key) or {}
                    existing_djs.append({
                        "id": dj_id,
                        "version_id": base_v["version_id"],
                        "version_label": base_v.get("label", ""),
                        "category": "commercial_boundary",
                        "timestamp_sec": float(ad.get(ts_key, 0.0)),
                        "end_sec": float(ad.get("end_sec", 0.0)),
                        "severity": "low",
                        "title": f"Break #{idx} — {edge.upper()} (AI Converged)",
                        "reasoning": str(vlm_info.get("reasoning") or f"AI-converged commercial {edge} boundary."),
                        "engine": str(vlm_info.get("engine") or "ollama"),
                        "confidence": float(vlm_info.get("confidence", ad.get("confidence", 0.9))),
                        "status": "approved",
                        "recommended_action": "cut_commercial",
                    })
                    existing_ids.add(dj_id)
                    added = True
        if added:
            existing_djs.sort(key=lambda d: (float(d.get("timestamp_sec", 0.0)), 0 if "_start" in str(d.get("id", "")) else 1))
            db.save_decisions(group_id, existing_djs, preserve_resolved=True)
            g = db.load_full_group_state(group_id) or g
    g["live_telemetry"] = get_live_telemetry(group_id)
    v0_path = str(versions[0].get("path") or "") if versions else ""
    src_ok = _is_source_path_available(v0_path)
    g["source_available"] = src_ok
    g["master_available"] = _is_master_available(group_id, g)
    # Req #9: Non-blocking background VRAM pre-warm when user opens a recording so filmstrip,
    # 60s audio waveform, and Test Bench clicks hit hot GPU VRAM in <50ms!
    if src_ok and v0_path:
        def _bg_prewarm(p: str) -> None:
            try:
                st = GpuVideoStore.instance()
                if st.available:
                    st.ingest_file(p)
            except Exception:
                pass
        threading.Thread(target=_bg_prewarm, args=(v0_path,), daemon=True, name=f"prewarm-{group_id[:8]}").start()
    return g


@app.get("/api/groups/{group_id}/runs")
def get_group_runs(group_id: str) -> list[dict[str, Any]]:
    return db.list_runs(group_id)


@app.post("/api/groups/{group_id}/cancel")
def cancel_group(group_id: str) -> dict[str, Any]:
    """Immediately stop all active worker processes started for `group_id`."""
    g = db.load_full_group_state(group_id)
    if not g:
        raise HTTPException(status_code=404, detail=f"Group '{group_id}' not found")
    return cancel_group_processing(group_id, db=db)


@app.delete("/api/groups/{group_id}")
def delete_group(group_id: str, delete_artifacts: bool = True) -> dict[str, Any]:
    """
    Remove a media group from SQLite and delete its processing artifacts (work_dir).
    Source input files are strictly untouched and NEVER deleted.
    """
    g = db.load_full_group_state(group_id)
    if not g:
        raise HTTPException(status_code=404, detail=f"Group '{group_id}' not found")
    cancel_group_processing(group_id, db=db)
    try:
        from vidclean_ai.gpu_store import GpuVideoStore
        GpuVideoStore.instance().release_live_master_stream(group_id)
    except Exception:
        pass
    source_paths = [v["path"] for v in g.get("versions", []) if v.get("path")]
    for sp in source_paths:
        _release_memfd_path(sp)
    artifacts_removed = _safe_remove_work_dir(g.get("work_dir"), source_paths) if delete_artifacts else False
    db.delete_group(group_id)
    return {
        "group_id": group_id,
        "deleted": True,
        "artifacts_removed": artifacts_removed,
        "source_files_untouched": True,
    }


@app.post("/api/groups/{group_id}/archive")
def archive_group(group_id: str, body: ArchiveGroupRequest) -> dict[str, Any]:
    """
    Archive a group's full SQLite state (group_state.json) and processing artifacts (work_dir)
    into a portable .tar.gz bundle. Optionally removes the live group & work_dir afterwards.
    Source input files are strictly untouched and NEVER deleted.
    """
    g = db.load_full_group_state(group_id)
    if not g:
        raise HTTPException(status_code=404, detail=f"Group '{group_id}' not found")
    cancel_group_processing(group_id, db=db)

    dest_dir = Path(body.archive_dir).expanduser() if body.archive_dir.strip() else ARCHIVES_DIR
    dest_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    archive_path = dest_dir / f"{group_id}_{ts}.tar.gz"

    with tempfile.TemporaryDirectory() as td:
        meta_file = Path(td) / "group_state.json"
        meta_file.write_text(json.dumps(g, indent=2))
        with tarfile.open(archive_path, "w:gz") as tf:
            tf.add(meta_file, arcname=f"{group_id}/group_state.json")
            wd = Path(g["work_dir"]) if g.get("work_dir") else None
            if wd and wd.exists() and wd.is_dir():
                tf.add(wd, arcname=f"{group_id}/work_dir")

    removed = False
    if body.remove_after_archive and archive_path.exists() and archive_path.stat().st_size > 0:
        source_paths = [v["path"] for v in g.get("versions", []) if v.get("path")]
        _safe_remove_work_dir(g.get("work_dir"), source_paths)
        db.delete_group(group_id)
        removed = True

    return {
        "group_id": group_id,
        "archive_path": str(archive_path),
        "size_bytes": archive_path.stat().st_size,
        "removed_from_active": removed,
        "source_files_untouched": True,
    }


@app.post("/api/groups/{group_id}/resume")
def resume_group(group_id: str, body: ResumeRequest) -> dict[str, Any]:
    """Resume a stopped, interrupted, or failed group asynchronously from its last SQLite/Stage 1 checkpoint."""
    g = db.load_full_group_state(group_id)
    if not g:
        raise HTTPException(status_code=404, detail=f"Group '{group_id}' not found")
    rec_paths = [v["path"] for v in g["versions"] if v.get("path")]
    if not rec_paths:
        raise HTTPException(status_code=400, detail="No source recordings registered in group")
    if not all(_is_source_path_available(p) for p in rec_paths):
        raise HTTPException(
            status_code=410,
            detail="Source video file is no longer available (memory stream was freed or file moved). Re-open or re-stream the file.",
        )

    from vidclean_ai.pipeline import _CANCEL_EVENTS, _JOB_LOCK
    with _JOB_LOCK:
        ev = _CANCEL_EVENTS.get(group_id)
        if ev is not None:
            ev.clear()

    do_resume = not bool(body.fresh)
    db.update_group_status(group_id, "SCANNING", "stage1_scan", 5.0, last_error=None)

    def _worker() -> None:
        try:
            run_group_pipeline(
                group_id=group_id,
                title=g["title"],
                recording_paths=rec_paths,
                work_dir=Path(g["work_dir"]),
                assembly_mode=body.assembly_mode,
                db=db,
                resume=do_resume,
                pause_before_stage4=True,
            )
        except Exception as exc:
            db.update_group_status(group_id, "FAILED", "failed", 0.0, last_error=str(exc))

    threading.Thread(target=_worker, name=f"vidclean-resume-{group_id}", daemon=True).start()
    return {"group_id": group_id, "status": "SCANNING", "resumed": True, "fresh": bool(body.fresh)}


@app.post("/api/groups/{group_id}/build-master")
def build_master_stage4(group_id: str, body: ResumeRequest | None = None) -> dict[str, Any]:
    """
    Trigger Stage 4 (GPU VRAM Remaster) -> Stage 4b (Automated Lip-Sync & Co-Located Output).
    Clicking Build Master / Approve Cuts explicitly approves any remaining pending commercial cuts.
    """
    g = db.load_full_group_state(group_id)
    if not g:
        raise HTTPException(status_code=404, detail=f"Group '{group_id}' not found")
    # Implicitly approve any remaining pending commercial cuts when user explicitly triggers Build Master
    for dj in g.get("difficult_judgments", []):
        if dj.get("status") == "pending":
            db.resolve_decision(group_id, dj["id"], "approved", float(dj.get("nudge_sec") or 0.0), "approved_on_build")
    rec_paths = [v["path"] for v in g["versions"] if v.get("path")]
    if not rec_paths:
        raise HTTPException(status_code=400, detail="No source recordings registered in group")
    if not all(_is_source_path_available(p) for p in rec_paths):
        raise HTTPException(
            status_code=410,
            detail="Source video file is no longer available (memory stream was freed or file moved). Re-open or re-stream the file.",
        )

    assembly_mode = body.assembly_mode if body is not None else "edl_direct_render"
    output_codec = body.output_codec if body is not None else "h264_nvenc"
    output_container = body.output_container if body is not None else "mp4"
    output_quality = body.output_quality if body is not None else "auto"
    video_bitrate_kbps = body.video_bitrate_kbps if body is not None else 0
    audio_bitrate_kbps = body.audio_bitrate_kbps if body is not None else 0

    from vidclean_ai.pipeline import _CANCEL_EVENTS, _JOB_LOCK, normalize_output_format
    out_fmt = normalize_output_format(
        output_codec, output_container, output_quality,
        video_bitrate_kbps=video_bitrate_kbps,
        audio_bitrate_kbps=audio_bitrate_kbps,
    )
    with _JOB_LOCK:
        ev = _CANCEL_EVENTS.get(group_id)
        if ev is not None:
            ev.clear()

    db.update_group_status(group_id, "ASSEMBLING", "stage4_assemble", 70.0, last_error=None)

    def _worker() -> None:
        try:
            # Start GPU mastering immediately (zero delay!) — commercial indexing & AI clip slicing
            # runs asynchronously AFTER mastering finishes so it never blocks or contends with Stage 4.
            run_group_pipeline(
                group_id=group_id,
                title=g["title"],
                recording_paths=rec_paths,
                work_dir=Path(g["work_dir"]),
                assembly_mode=assembly_mode,
                db=db,
                resume=True,
                pause_before_stage4=False,
                output_codec=out_fmt["codec"],
                output_container=out_fmt["container"],
                output_quality=out_fmt["quality"],
                video_bitrate_kbps=out_fmt["video_bitrate_kbps"],
                audio_bitrate_kbps=out_fmt["audio_bitrate_kbps"],
            )
            # Post-master background indexing of ONLY human-verified commercial cuts into Known Commercial DB
            fresh_g = db.load_full_group_state(group_id) or g
            v0_c = (fresh_g.get("versions") or [{}])[0]
            cuts_rev = bool(v0_c.get("cuts_reviewed_at"))
            raw_ads = list(v0_c.get("commercials") or [])
            verified_ads = raw_ads if cuts_rev else [c for c in raw_ads if bool(c.get("human_verified"))]
            if verified_ads and rec_paths and _is_source_path_available(rec_paths[0]):
                def _index_ads_bg() -> None:
                    try:
                        from vidclean_ai.commercial_fingerprints import index_verified_commercials
                        index_verified_commercials(
                            group_id,
                            rec_paths[0],
                            verified_ads,
                            db,
                            show_title=str(fresh_g.get("title") or ""),
                            enqueue_ai=True,
                            cuts_reviewed=cuts_rev,
                            require_human_verified=True,
                            skip_if_source_indexed=True,
                        )
                    except Exception as idx_exc:
                        print(f"[stage4-post] background commercial indexing warning for {group_id}: {idx_exc}", flush=True)

                threading.Thread(
                    target=_index_ads_bg,
                    name=f"vidclean-ad-index-{group_id}",
                    daemon=True,
                ).start()
        except Exception as exc:
            db.update_group_status(group_id, "FAILED", "failed", 0.0, last_error=str(exc))

    threading.Thread(target=_worker, name=f"vidclean-build-{group_id}", daemon=True).start()
    return {
        "group_id": group_id,
        "status": "ASSEMBLING",
        "started": True,
        "output_codec": out_fmt["codec"],
        "output_container": out_fmt["container"],
        "output_quality": out_fmt["quality"],
        "video_bitrate_kbps": out_fmt["video_bitrate_kbps"],
        "audio_bitrate_kbps": out_fmt["audio_bitrate_kbps"],
    }


@app.get("/api/output-formats")
def get_output_formats():
    """Return supported output video encoders, containers, quality presets, and bitrate ranges."""
    return {
        "codecs": [
            {"id": "h264_nvenc", "label": "H.264 (NVENC GPU)", "backend": "gpu", "note": "Fastest, widest compatibility"},
            {"id": "hevc_nvenc", "label": "H.265 / HEVC (NVENC GPU)", "backend": "gpu", "note": "Smaller files at similar quality (hvc1 tagged)"},
            {"id": "h264_nvenc_lossless", "label": "H.264 Lossless (NVENC GPU)", "backend": "gpu", "note": "Exact qp=0 lossless (very large files)"},
            {"id": "libx264", "label": "H.264 (x264 CPU)", "backend": "cpu", "note": "Software encode, high compression efficiency"},
            {"id": "libx265", "label": "H.265 / HEVC (x265 CPU)", "backend": "cpu", "note": "Software encode, smallest archival files"},
        ],
        "containers": [
            {"id": "mp4", "label": "MP4 (.mp4)", "ext": ".mp4", "note": "Best for web, streaming & most devices"},
            {"id": "mkv", "label": "Matroska (.mkv)", "ext": ".mkv", "note": "Best for AC3/EAC3 5.1 passthrough & broad codec support"},
            {"id": "mov", "label": "QuickTime (.mov)", "ext": ".mov", "note": "Apple / NLE friendly"},
        ],
        "qualities": [
            {"id": "auto", "label": "Auto (Match Source)"},
            {"id": "high", "label": "High (12 Mbps H.264 / 8 Mbps HEVC)"},
            {"id": "balanced", "label": "Balanced (6 Mbps H.264 / 4.2 Mbps HEVC)"},
            {"id": "compact", "label": "Compact (3 Mbps H.264 / 2.2 Mbps HEVC)"},
            {"id": "lossless", "label": "Lossless (qp=0 / CRF 0)"},
        ],
        "video_bitrate_kbps_range": {"min": 250, "max": 100000, "auto_value": 0},
        "audio_bitrate_kbps_presets": [0, 128, 192, 256, 320, 384],
        "audio_bitrate_kbps_range": {"min": 64, "max": 640, "copy_value": 0},
    }


class AddCommercialRequest(BaseModel):
    start_sec: float
    end_sec: float
    note: str = "Added manually in console"


def _rebuild_commercials_edl_and_decisions(
    group_id: str,
    g: dict[str, Any],
    base_v: dict[str, Any],
    new_commercials: list[dict[str, Any]],
    old_decisions: list[dict[str, Any]],
    removed_ad_id: str | None = None,
) -> dict[str, Any]:
    """
    Re-sort & re-index commercial breaks, recompute kept show_segments & splice_plan EDL,
    and update the SQLite decisions queue cleanly (preserving user nudges on untouched cuts).
    """
    dur = float((base_v.get("stream") or {}).get("duration_sec") or 0.0)
    pb = base_v.get("program_boundaries") or {}
    prog_start = float(pb.get("program_start_sec") or 0.0)
    prog_end = float(pb.get("program_end_sec") or dur)
    if prog_end <= prog_start:
        prog_end = dur

    # Sort chronologically and re-index ad_1..ad_N
    sorted_ads = sorted(new_commercials, key=lambda c: float(c.get("start_sec", 0.0)))
    # Map old (start_sec, end_sec) -> old decision status/nudge so untouched user edits survive re-indexing!
    old_by_ts: dict[tuple[str, int], dict[str, Any]] = {}
    for d in old_decisions:
        did = str(d.get("id") or "")
        if removed_ad_id and did.startswith(f"dj_{removed_ad_id}_"):
            continue
        edge = "start" if "_start" in did else ("end" if "_end" in did else "")
        if edge:
            old_by_ts[(edge, int(round(float(d.get("timestamp_sec", 0.0)) * 10)))] = d

    reindexed_ads: list[dict[str, Any]] = []
    new_decisions: list[dict[str, Any]] = [
        d for d in old_decisions if not str(d.get("id") or "").startswith("dj_ad_")
    ]

    for idx, ad in enumerate(sorted_ads, start=1):
        s_t = round(max(0.0, float(ad["start_sec"])), 3)
        e_t = round(min(dur if dur > 0 else float(ad["end_sec"]), float(ad["end_sec"])), 3)
        if e_t <= s_t + 0.5:
            continue
        ad_copy = dict(ad)
        ad_copy["id"] = f"ad_{idx}"
        ad_copy["start_sec"] = s_t
        ad_copy["end_sec"] = e_t
        ad_copy["duration_sec"] = round(e_t - s_t, 3)
        reindexed_ads.append(ad_copy)

        for edge, ts_val, vlm_key in (("start", s_t, "vlm_start"), ("end", e_t, "vlm_end")):
            prev = old_by_ts.get((edge, int(round(ts_val * 10))))
            vlm_info = ad_copy.get(vlm_key) or {}
            is_manual = bool(ad_copy.get("manual"))
            new_decisions.append({
                "id": f"dj_ad_{idx}_{edge}",
                "version_id": base_v["version_id"],
                "version_label": base_v.get("label", ""),
                "category": "commercial_boundary",
                "timestamp_sec": ts_val,
                "end_sec": e_t,
                "severity": (prev or {}).get("severity", "low"),
                "title": f"Break #{idx} — {edge.upper()} ({'Manual' if is_manual else ('Needs Review' if (prev or {}).get('status') == 'pending' else 'AI Converged')})",
                "reasoning": (prev or {}).get("reasoning") or str(vlm_info.get("reasoning") or ("Manually added commercial break." if is_manual else f"Commercial {edge} boundary.")),
                "engine": (prev or {}).get("engine") or str(vlm_info.get("engine") or ("manual" if is_manual else "ollama")),
                "confidence": float((prev or {}).get("confidence", vlm_info.get("confidence", 1.0 if is_manual else 0.9))),
                "status": (prev or {}).get("status", "approved"),
                "recommended_action": "cut_commercial",
                "nudge_sec": float((prev or {}).get("nudge_sec", 0.0)),
                "reviewer_note": str((prev or {}).get("reviewer_note", "")),
            })

    # Recompute inverse kept show_segments & EDL
    show_segments: list[dict[str, Any]] = []
    edl_segments: list[dict[str, Any]] = []
    cursor = prog_start
    show_acc = 0.0
    for idx_s, ad in enumerate(reindexed_ads):
        if ad["start_sec"] - cursor > 0.5:
            seg_dur = round(ad["start_sec"] - cursor, 3)
            show_segments.append({"act": len(show_segments) + 1, "start_sec": round(cursor, 3), "end_sec": ad["start_sec"], "duration_sec": seg_dur})
            edl_segments.append({
                "source_path": base_v["path"],
                "version_id": base_v["version_id"],
                "version_label": base_v.get("label", ""),
                "start_sec": round(cursor, 3),
                "end_sec": ad["start_sec"],
                "show_start": round(show_acc, 3),
                "show_end": round(show_acc + seg_dur, 3),
                "label": f"base_{base_v['version_id']}",
                "is_rescue_splice": False,
            })
            show_acc += seg_dur
        cursor = max(cursor, ad["end_sec"])
    if prog_end - cursor > 0.5:
        seg_dur = round(prog_end - cursor, 3)
        show_segments.append({"act": len(show_segments) + 1, "start_sec": round(cursor, 3), "end_sec": round(prog_end, 3), "duration_sec": seg_dur})
        edl_segments.append({
            "source_path": base_v["path"],
            "version_id": base_v["version_id"],
            "version_label": base_v.get("label", ""),
            "start_sec": round(cursor, 3),
            "end_sec": round(prog_end, 3),
            "show_start": round(show_acc, 3),
            "show_end": round(show_acc + seg_dur, 3),
            "label": f"base_{base_v['version_id']}",
            "is_rescue_splice": False,
        })

    db.update_version_commercials(group_id, base_v["version_id"], reindexed_ads, show_segments, by_person=True)
    splice_plan = dict(g.get("splice_plan") or {})
    edl = dict(splice_plan.get("edl") or {"mode": "smart_boundary", "keyframe_snap_tolerance_sec": 0.12})
    edl["segments"] = edl_segments
    splice_plan["edl"] = edl
    db.save_artifact(group_id, "splice_plan", splice_plan)

    new_decisions.sort(key=lambda d: (float(d.get("timestamp_sec", 0.0)), 0 if "_start" in str(d.get("id", "")) else 1))
    db.save_decisions(group_id, new_decisions, preserve_resolved=False)
    # Restore preserved nudges/notes on matching re-indexed rows
    for d in new_decisions:
        if d.get("status") != "pending" or abs(float(d.get("nudge_sec") or 0.0)) > 1e-4:
            db.resolve_decision(group_id, d["id"], str(d["status"]), float(d.get("nudge_sec") or 0.0), str(d.get("reviewer_note") or ""))

    return {"commercial_count": len(reindexed_ads), "edl_segments": len(edl_segments)}


@app.post("/api/groups/{group_id}/commercials")
def add_commercial_break(group_id: str, body: AddCommercialRequest) -> dict[str, Any]:
    """Manually add a new commercial break (start_sec -> end_sec) and rebuild EDL & cut list."""
    g = db.load_full_group_state(group_id)
    if not g:
        raise HTTPException(status_code=404, detail="Group not found")
    if body.end_sec <= body.start_sec + 1.0:
        raise HTTPException(status_code=400, detail="End time must be at least 1 second after Start time")
    versions = g.get("versions") or []
    base_vid = (g.get("splice_plan") or {}).get("base_version_id")
    base_v = next((v for v in versions if v.get("version_id") == base_vid), versions[0] if versions else None)
    if not base_v:
        raise HTTPException(status_code=400, detail="No base version found in group")

    ads = list(base_v.get("commercials") or [])
    ads.append({
        "id": f"ad_{len(ads) + 1}",
        "start_sec": round(body.start_sec, 3),
        "end_sec": round(body.end_sec, 3),
        "duration_sec": round(body.end_sec - body.start_sec, 3),
        "confidence": 1.0,
        "is_difficult_judgment": False,
        "manual": True,
        "signals": {"manual": True, "note": body.note},
    })
    mark_break_reviewed(ads[-1])
    res = _rebuild_commercials_edl_and_decisions(group_id, g, base_v, ads, g.get("difficult_judgments") or [])
    run_id = db.start_run(group_id, "user_review", "add_commercial", f"User added commercial break {body.start_sec:.1f}s -> {body.end_sec:.1f}s")
    db.finish_run(run_id, "completed", res)
    return {"added": True, **res}


@app.put("/api/groups/{group_id}/commercials/{ad_id}")
def update_commercial_break(group_id: str, ad_id: str, body: AddCommercialRequest) -> dict[str, Any]:
    """Directly update start_sec and end_sec for an existing commercial break and rebuild EDL & cut list."""
    g = db.load_full_group_state(group_id)
    if not g:
        raise HTTPException(status_code=404, detail="Group not found")
    if body.end_sec <= body.start_sec + 0.5:
        raise HTTPException(status_code=400, detail="End time must be at least 0.5 seconds after Start time")
    versions = g.get("versions") or []
    base_vid = (g.get("splice_plan") or {}).get("base_version_id")
    base_v = next((v for v in versions if v.get("version_id") == base_vid), versions[0] if versions else None)
    if not base_v:
        raise HTTPException(status_code=400, detail="No base version found in group")

    ads = [dict(a) for a in (base_v.get("commercials") or [])]
    norm_id = ad_id if ad_id.startswith("ad_") else f"ad_{ad_id}"
    found = False
    for a in ads:
        if str(a.get("id")) == norm_id:
            # The UI's "Continue" re-saves the selected cut unchanged; only a moved mark counts as checked.
            moved = (abs(float(a.get("start_sec") or 0.0) - body.start_sec) > 0.05
                     or abs(float(a.get("end_sec") or 0.0) - body.end_sec) > 0.05)
            a["start_sec"] = round(float(body.start_sec), 3)
            a["end_sec"] = round(float(body.end_sec), 3)
            a["duration_sec"] = round(a["end_sec"] - a["start_sec"], 3)
            a["manual"] = True
            a["confidence"] = 1.0
            a["is_difficult_judgment"] = False
            if moved:
                mark_break_reviewed(a)
            found = True
            break
    if not found:
        raise HTTPException(status_code=404, detail=f"Commercial break '{norm_id}' not found")

    res = _rebuild_commercials_edl_and_decisions(group_id, g, base_v, ads, g.get("difficult_judgments") or [])
    run_id = db.start_run(group_id, "user_review", norm_id, f"User updated {norm_id}: {body.start_sec:.2f}s -> {body.end_sec:.2f}s")
    db.finish_run(run_id, "completed", res)
    return {"updated": norm_id, "start_sec": round(float(body.start_sec), 3), "end_sec": round(float(body.end_sec), 3), **res}


@app.post("/api/groups/{group_id}/review-cuts")
def review_commercial_cuts(group_id: str, body: ReviewCutsRequest) -> dict[str, Any]:
    """Record that a person has checked this file's ad marks, or take that record back."""
    g = db.load_full_group_state(group_id)
    versions = (g or {}).get("versions") or []
    if not versions:
        raise HTTPException(status_code=404, detail="Group or source video not found")
    base_vid = (g.get("splice_plan") or {}).get("base_version_id")
    base_v = next((v for v in versions if v.get("version_id") == base_vid), versions[0])
    res = db.set_cuts_reviewed(group_id, base_v["version_id"], body.reviewed)
    what = "marked the ad cuts reviewed" if body.reviewed else "cleared the reviewed mark"
    run_id = db.start_run(group_id, "user_review", "review_cuts", f"User {what}")
    db.finish_run(run_id, "completed", res)
    if body.reviewed:
        # A checked file is a real answer file for the detector test.
        from vidclean_ai.regression_capture import capture_verified_regression_fixture
        state = db.load_full_group_state(group_id) or {}
        v = next(x for x in state["versions"] if x["version_id"] == base_v["version_id"])
        try:
            capture_verified_regression_fixture(
                source_path=v["path"],
                commercials=v.get("commercials") or [],
                duration_sec=float((v.get("stream") or {}).get("duration_sec") or 0.0),
                work_dir=state.get("work_dir"),
                verified_by="human_review",
            )
        except Exception as exc:
            res["answer_file_warning"] = str(exc)

        # Req #8: Automatically index ONLY human-verified commercial A/V fingerprints in background!
        def _auto_index_verified_fps() -> None:
            try:
                from vidclean_ai.commercial_fingerprints import index_verified_commercials
                index_verified_commercials(
                    group_id,
                    v["path"],
                    v.get("commercials") or [],
                    db,
                    show_title=str(state.get("title") or ""),
                    enqueue_ai=True,
                    cuts_reviewed=True,
                    require_human_verified=True,
                    skip_if_source_indexed=True,
                )
            except Exception as _exc:
                print(f"[auto-fp-index] background error for {group_id}: {_exc}", flush=True)

        threading.Thread(target=_auto_index_verified_fps, daemon=True, name=f"fp-idx-{group_id[:8]}").start()
        res["fingerprint_indexing_started"] = True
    return res


@app.post("/api/groups/{group_id}/save-regression-fixture")
def save_regression_fixture(group_id: str) -> dict[str, Any]:
    """Capture the current human-verified commercial cutlist and portable feature dump into tests/comdetect_truth/."""
    g = db.load_full_group_state(group_id)
    if not g:
        raise HTTPException(status_code=404, detail="Group not found")
    versions = g.get("versions") or []
    if not versions:
        raise HTTPException(status_code=400, detail="No source video in group")
    base_v = versions[0]
    from vidclean_ai.regression_capture import capture_verified_regression_fixture
    dur = float((base_v.get("stream") or {}).get("duration_sec") or 0.0)
    return capture_verified_regression_fixture(
        source_path=base_v["path"],
        commercials=base_v.get("commercials") or [],
        duration_sec=dur,
        work_dir=g.get("work_dir"),
        verified_by="manual_api_capture",
    )


@app.delete("/api/groups/{group_id}/commercials/{ad_id}")
def remove_commercial_break(group_id: str, ad_id: str) -> dict[str, Any]:
    """Remove an AI-suggested or manual commercial break so that span stays in the show."""
    g = db.load_full_group_state(group_id)
    if not g:
        raise HTTPException(status_code=404, detail="Group not found")
    versions = g.get("versions") or []
    base_vid = (g.get("splice_plan") or {}).get("base_version_id")
    base_v = next((v for v in versions if v.get("version_id") == base_vid), versions[0] if versions else None)
    if not base_v:
        raise HTTPException(status_code=400, detail="No base version found in group")

    old_ads = list(base_v.get("commercials") or [])
    norm_id = ad_id if ad_id.startswith("ad_") else f"ad_{ad_id}"
    kept_ads = [a for a in old_ads if str(a.get("id")) != norm_id]
    if len(kept_ads) == len(old_ads):
        raise HTTPException(status_code=404, detail=f"Commercial break '{norm_id}' not found")

    res = _rebuild_commercials_edl_and_decisions(
        group_id, g, base_v, kept_ads, g.get("difficult_judgments") or [], removed_ad_id=norm_id
    )
    run_id = db.start_run(group_id, "user_review", norm_id, f"User removed commercial break {norm_id}")
    db.finish_run(run_id, "completed", res)
    return {"removed": norm_id, **res}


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
    has_master = bool((refreshed.get("lossless_master") or {}).get("assembly_report"))
    if not has_master:
        new_status = "AWAITING_CUT_REVIEW"
    elif pending == 0 and refreshed.get("lipsync_proof", {}).get("overall_passed"):
        new_status = "READY_FOR_SIGNOFF"
    else:
        new_status = "NEEDS_REVIEW"
    db.update_group_status(group_id, new_status)
    return {"judgment": updated, "pending_remaining": pending, "group_status": new_status}


@app.post("/api/groups/{group_id}/restore")
def trigger_restoration(group_id: str, body: RestoreRequest) -> dict[str, Any]:
    g = db.load_full_group_state(group_id)
    if not g:
        raise HTTPException(status_code=404, detail="Group not found")
    # Clear any stale cancel flag and run Stage 5 asynchronously so Stop/Delete stay responsive!
    from vidclean_ai.pipeline import _CANCEL_EVENTS, _JOB_LOCK
    with _JOB_LOCK:
        ev = _CANCEL_EVENTS.get(group_id)
        if ev is not None:
            ev.clear()
    db.update_group_status(group_id, "ASSEMBLING", "stage5_restore", 90.0)

    def _worker() -> None:
        try:
            run_stage5_restoration(g, preset_key=body.preset_key, target_version=body.target_version, db=db)
            fresh = db.load_full_group_state(group_id)
            if fresh and fresh.get("status") == "ASSEMBLING":
                pending = sum(1 for d in fresh.get("difficult_judgments", []) if d.get("status") == "pending")
                sync_ok = bool((fresh.get("lipsync_proof") or {}).get("overall_passed", False))
                final_st = "READY_FOR_SIGNOFF" if (pending == 0 and sync_ok) else "NEEDS_REVIEW"
                db.update_group_status(group_id, final_st, "ready_for_review", 100.0)
        except Exception as exc:
            print(f"[vidclean] Stage 5 restoration error for {group_id}: {exc}")
            fresh = db.load_full_group_state(group_id)
            if fresh and fresh.get("status") == "ASSEMBLING":
                db.update_group_status(group_id, "NEEDS_REVIEW", "stage5_restore", 90.0, last_error=str(exc))

    threading.Thread(target=_worker, name=f"vidclean-restore-{group_id}", daemon=True).start()
    return {"group_id": group_id, "status": "ASSEMBLING", "started": True}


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
    mismatched_vids = {
        mv.get("version_id")
        for mv in (g.get("splice_plan") or {}).get("mismatched_versions", [])
    }
    if body.action == "quarantine":
        QUARANTINE_DIR.mkdir(parents=True, exist_ok=True)
        for v in g.get("versions", []):
            if v.get("version_id") in mismatched_vids:
                continue  # Never quarantine files flagged as not part of the set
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


@app.get("/api/groups/{group_id}/frame-at")
def get_frame_at_timestamp(group_id: str, ts: float, version_id: str | None = None):
    """
    Extract a crisp 640x360 JPEG frame at exact timestamp `ts` directly in memory (zero disk writes)
    for live post-nudge cut-point preview in the Difficult Judgments UI.
    """
    g = db.load_full_group_state(group_id)
    if not g:
        raise HTTPException(status_code=404, detail="Group not found")
    versions = g.get("versions") or []
    base_vid = (g.get("splice_plan") or {}).get("base_version_id")
    target_v = None
    if version_id:
        target_v = next((v for v in versions if v.get("version_id") == version_id), None)
    if target_v is None and base_vid:
        target_v = next((v for v in versions if v.get("version_id") == base_vid), None)
    if target_v is None and versions:
        target_v = versions[0]
    if not target_v or not Path(target_v["path"]).exists():
        raise HTTPException(status_code=404, detail="Source video not found")

    safe_ts = max(0.0, float(ts))
    # Fast GPU-VRAM path (~15 ms, zero ffmpeg subprocesses, zero disk reads once ingested!)
    try:
        from vidclean_ai.gpu_store import GpuVideoStore
        store = GpuVideoStore.instance()
        if store.available:
            jpg = store.extract_frame_jpeg(str(target_v["path"]), safe_ts, width=640, height=360, ingest_if_missing=True)
            if jpg:
                return Response(content=jpg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})
    except Exception:
        pass

    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-ss", f"{safe_ts:.3f}",
        "-i", str(target_v["path"]),
        "-frames:v", "1",
        "-vf", "scale=640:360:force_original_aspect_ratio=decrease",
        "-q:v", "3",
        "-f", "image2pipe", "-vcodec", "mjpeg", "pipe:1",
    ]
    res = subprocess.run(cmd, capture_output=True, timeout=10)
    if res.returncode != 0 or not res.stdout:
        raise HTTPException(status_code=500, detail="Failed to extract preview frame")
    return Response(content=res.stdout, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@app.get("/api/groups/{group_id}/bug-crop")
def get_bug_color_crop(
    group_id: str,
    ts: float,
    x: int,
    y: int,
    w: int,
    h: int,
    pad: int = 20,
    src_w: int = 0,
    src_h: int = 0,
):
    """
    On-demand full-color JPEG crop of the video frame around a detected BUG or Banner bbox
    at timestamp `ts` (zero database storage, served from GPU VRAM cache when ingested).
    """
    import cv2
    import numpy as np

    g = db.load_full_group_state(group_id)
    if not g:
        raise HTTPException(status_code=404, detail="Group not found")
    versions = g.get("versions") or []
    base_vid = (g.get("splice_plan") or {}).get("base_version_id")
    target_v = next((v for v in versions if v.get("version_id") == base_vid), None) if base_vid else None
    if target_v is None and versions:
        target_v = versions[0]
    if not target_v or not Path(target_v["path"]).exists():
        raise HTTPException(status_code=404, detail="Source video not found")

    safe_ts = max(0.0, float(ts))
    jpg_bytes: bytes | None = None
    try:
        from vidclean_ai.gpu_store import GpuVideoStore
        store = GpuVideoStore.instance()
        if store.available:
            jpg_bytes = store.extract_frame_jpeg(
                str(target_v["path"]), safe_ts, width=1920, height=1080, ingest_if_missing=False
            )
    except Exception:
        jpg_bytes = None

    if not jpg_bytes:
        cmd = [
            "ffmpeg", "-y", "-v", "error",
            "-ss", f"{safe_ts:.3f}",
            "-i", str(target_v["path"]),
            "-frames:v", "1",
            "-q:v", "3",
            "-f", "image2pipe", "-vcodec", "mjpeg", "pipe:1",
        ]
        res = subprocess.run(cmd, capture_output=True, timeout=10)
        if res.returncode != 0 or not res.stdout:
            raise HTTPException(status_code=500, detail="Failed to extract frame for crop")
        jpg_bytes = res.stdout

    arr = cv2.imdecode(np.frombuffer(jpg_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    if arr is None or arr.size == 0:
        raise HTTPException(status_code=500, detail="Failed to decode extracted frame")

    fh, fw = arr.shape[:2]
    sx = (float(fw) / float(src_w)) if src_w > 0 else 1.0
    sy = (float(fh) / float(src_h)) if src_h > 0 else 1.0
    pad_px = max(0, min(96, int(pad)))
    x0 = max(0, int(round(x * sx)) - pad_px)
    y0 = max(0, int(round(y * sy)) - pad_px)
    x1 = min(fw, int(round((x + max(1, w)) * sx)) + pad_px)
    y1 = min(fh, int(round((y + max(1, h)) * sy)) + pad_px)
    if x1 <= x0 + 4 or y1 <= y0 + 4:
        x0, y0, x1, y1 = 0, 0, fw, fh

    crop = arr[y0:y1, x0:x1]
    if crop.shape[1] > 720:
        scale = 720.0 / float(crop.shape[1])
        crop = cv2.resize(crop, (720, max(16, int(round(crop.shape[0] * scale)))), interpolation=cv2.INTER_AREA)

    ok, enc = cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    if not ok:
        raise HTTPException(status_code=500, detail="Failed to encode crop JPEG")
    return Response(
        content=enc.tobytes(),
        media_type="image/jpeg",
        headers={"Cache-Control": "public, max-age=3600"},
    )


_FRAME_JPEG_CACHE_LOCK = threading.Lock()
_FRAME_JPEG_CACHE: dict[tuple[str, int, int], str] = {}
_FRAME_JPEG_CACHE_MAX = 800


def _cache_get_jpeg(group_id: str, ts_tenth: int, width: int) -> str | None:
    with _FRAME_JPEG_CACHE_LOCK:
        return _FRAME_JPEG_CACHE.get((group_id, ts_tenth, width))


def _cache_put_jpeg(group_id: str, ts_tenth: int, width: int, b64: str) -> None:
    if not b64:
        return
    with _FRAME_JPEG_CACHE_LOCK:
        if len(_FRAME_JPEG_CACHE) >= _FRAME_JPEG_CACHE_MAX:
            # Evict oldest ~25% (insertion-ordered dict in Python 3.7+)
            for k in list(_FRAME_JPEG_CACHE.keys())[: _FRAME_JPEG_CACHE_MAX // 4]:
                _FRAME_JPEG_CACHE.pop(k, None)
        _FRAME_JPEG_CACHE[(group_id, ts_tenth, width)] = b64


# Bounded in-memory LRU cache for 60s VRAM audio waveform envelopes (~10-15ms miss, <1ms hit)
_WAVEFORM_CACHE: "OrderedDict[tuple[str, int, int, int], dict[str, Any]]" = OrderedDict()
_WAVEFORM_CACHE_LOCK = threading.Lock()


@app.get("/api/groups/{group_id}/audio-waveform")
def get_cut_audio_waveform(
    group_id: str,
    center_sec: float,
    window_sec: float = 60.0,
    bins: int = 480,
) -> dict[str, Any]:
    """
    Fast GPU-VRAM 60-second graphical audio waveform envelope around `center_sec` (Req #15).
    Extracts mono 8 kHz PCM straight from VRAM (zero FFmpeg subprocesses!), computes per-bin
    peak amplitude, RMS dB, and silence flags, and overlays persisted ComSkip cutpoints &
    verified commercial fingerprint hits from SQLite.
    """
    import numpy as _np

    g = db.load_full_group_state(group_id)
    if not g:
        raise HTTPException(status_code=404, detail="Group not found")
    versions = g.get("versions") or []
    src_path = str(versions[0]["path"]) if versions else ""
    dur_sec = float((versions[0].get("stream") or {}).get("duration_sec") or 0.0) if versions else 0.0
    win = max(10.0, min(180.0, float(window_sec)))
    nbins = max(60, min(1200, int(bins)))
    half = 0.5 * win
    t_start = max(0.0, float(center_sec) - half)
    t_end = t_start + win
    if dur_sec > 0 and t_end > dur_sec:
        t_end = dur_sec
        t_start = max(0.0, t_end - win)

    cache_key = (group_id, int(round(t_start * 2)), int(round(win)), nbins)
    with _WAVEFORM_CACHE_LOCK:
        cached = _WAVEFORM_CACHE.get(cache_key)
        if cached is not None:
            _WAVEFORM_CACHE.move_to_end(cache_key)
            # Attach fresh cutpoints/airings cheaply and return
            out = dict(cached)
            out["center_sec"] = round(float(center_sec), 3)
            return out

    pcm = None
    sr = 8000
    if _is_source_path_available(src_path):
        try:
            from vidclean_ai.gpu_store import GpuVideoStore
            store = GpuVideoStore.instance()
            if store.available:
                handle = int(store.ingest_file(src_path)["handle"])
                arr = store.extract_audio_f32(handle, t_start, max(1.0, t_end - t_start), sample_rate=sr)
                if arr is not None and len(arr) > 0:
                    pcm = _np.asarray(arr, dtype=_np.float32)
        except Exception:
            pcm = None

    if pcm is None or len(pcm) < nbins:
        return {
            "group_id": group_id,
            "center_sec": round(float(center_sec), 3),
            "start_sec": round(t_start, 3),
            "end_sec": round(t_end, 3),
            "window_sec": round(t_end - t_start, 3),
            "bins": 0,
            "peaks": [],
            "rms_db": [],
            "silence": [],
            "cutpoints": [],
            "fingerprint_hits": [],
            "source_unavailable": not _is_source_path_available(src_path),
        }

    # Vectorized downsampling into `nbins` amplitude + RMS dB + silence bins (~1 ms in NumPy!)
    usable = (len(pcm) // nbins) * nbins
    mat = pcm[:usable].reshape(nbins, usable // nbins)
    peaks = _np.max(_np.abs(mat), axis=1)
    rms = _np.sqrt(_np.mean(mat * mat, axis=1) + 1e-10)
    rms_db = 20.0 * _np.log10(rms + 1e-8)
    # Normalize peaks relative to 98th percentile so quiet movies still show a readable waveform
    p98 = float(_np.percentile(peaks, 98)) if len(peaks) else 1.0
    norm = max(0.05, p98)
    peaks_norm = _np.clip(peaks / norm, 0.0, 1.0)
    sil_mask = (rms_db <= -44.0).astype(int)

    # Overlay persisted ComSkip cutpoints & verified fingerprint airings in [t_start .. t_end]
    cutpoints_out: list[dict[str, Any]] = []
    fp_hits_out: list[dict[str, Any]] = []
    try:
        evs = db.load_detector_evidence(group_id=group_id, start_sec=t_start, end_sec=t_end)
        for ev in evs:
            if ev.get("kind") in ("cutpoint", "edge") and float(ev.get("confidence", 0)) >= 0.65:
                cutpoints_out.append({
                    "t": round(float(ev["start_sec"]), 3),
                    "detector": ev.get("detector_id", ""),
                    "confidence": round(float(ev.get("confidence", 0.5)), 2),
                    "reason": (ev.get("evidence") or {}).get("reason", ""),
                })
            elif ev.get("detector_id") == "ad_fingerprint" and ev.get("kind") == "interval":
                fp_hits_out.append({
                    "start_sec": round(float(ev["start_sec"]), 3),
                    "end_sec": round(float(ev["end_sec"]), 3),
                    "brand": (ev.get("evidence") or {}).get("brand", ""),
                })
    except Exception:
        pass

    payload = {
        "group_id": group_id,
        "center_sec": round(float(center_sec), 3),
        "start_sec": round(t_start, 3),
        "end_sec": round(t_end, 3),
        "window_sec": round(t_end - t_start, 3),
        "bins": nbins,
        "peaks": [round(float(x), 3) for x in peaks_norm],
        "rms_db": [round(float(x), 1) for x in rms_db],
        "silence": [int(x) for x in sil_mask],
        "cutpoints": cutpoints_out[:80],
        "fingerprint_hits": fp_hits_out[:20],
    }
    with _WAVEFORM_CACHE_LOCK:
        _WAVEFORM_CACHE[cache_key] = payload
        if len(_WAVEFORM_CACHE) > 96:
            _WAVEFORM_CACHE.popitem(last=False)
    return payload


@app.get("/api/groups/{group_id}/frame-strip")
def get_tapered_frame_strip(group_id: str, ts: float, mode: str = "full"):
    """
    Fast GPU-VRAM multi-scale filmstrip around `ts` with in-memory LRU JPEG caching.
    - mode='full' (default): 17 offsets covering both wide context and fine cut precision:
        wide: [-30, -15, -10, -5, +5, +10, +15, +30]
        fine: [-2.0, -1.0, -0.5, -0.1, 0.0, +0.1, +0.5, +1.0, +2.0]
    - mode='scrub': compact 7-frame timeline preview [-15, -5, -1, 0, +1, +5, +15]
    Uses a single compact 10fps NVDEC pass for the fine [-2..+2s] window and parallel
    single-frame NVDEC seeks for wide offsets, with LRU caching for near-instant scrubbing.
    """
    import base64 as _b64
    from concurrent.futures import ThreadPoolExecutor
    import cv2 as _cv2
    import numpy as _np

    g = db.load_full_group_state(group_id)
    if not g:
        raise HTTPException(status_code=404, detail="Group not found")
    versions = g.get("versions") or []
    src_path = str(versions[0]["path"]) if versions else ""
    if not _is_source_path_available(src_path):
        return {"center_ts": round(max(0.0, float(ts)), 2), "frames": [], "source_unavailable": True}

    dur_sec = float((versions[0].get("stream") or {}).get("duration_sec") or 0.0)
    center_ts = max(0.0, float(ts))
    if dur_sec > 0:
        center_ts = min(dur_sec, center_ts)

    if mode == "scrub":
        fine_offsets = [-1.0, 0.0, 1.0]
        wide_offsets = [-15.0, -5.0, 5.0, 15.0]
        all_offsets = [-15.0, -5.0, -1.0, 0.0, 1.0, 5.0, 15.0]
    else:
        fine_offsets = [-2.0, -1.0, -0.5, -0.1, 0.0, 0.1, 0.5, 1.0, 2.0]
        wide_offsets = [-30.0, -15.0, -10.0, -5.0, 5.0, 10.0, 15.0, 30.0]
        all_offsets = [-30.0, -15.0, -10.0, -5.0, -2.0, -1.0, -0.5, -0.1, 0.0, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 15.0, 30.0]

    def _clamp_t(off: float) -> float:
        t = max(0.0, center_ts + off)
        return min(dur_sec, t) if dur_sec > 0 else t

    def _encode_bgr(fr: Any, quality: int) -> str:
        ok, enc = _cv2.imencode(".jpg", fr, [int(_cv2.IMWRITE_JPEG_QUALITY), quality])
        return ("data:image/jpeg;base64," + _b64.b64encode(bytes(enc)).decode("ascii")) if ok else ""

    from vidclean_ai.gpu_store import GpuVideoStore
    store = GpuVideoStore.instance()
    handle = -1
    if store.available:
        try:
            handle = int(store.ingest_file(src_path)["handle"])
        except Exception:
            handle = -1

    results: dict[float, str] = {}

    # 1. Serve any already-cached offsets immediately (0ms!)
    fine_missing: list[float] = []
    for off in fine_offsets:
        tt = _clamp_t(off)
        w_key = 448 if off == 0.0 else 320
        hit = _cache_get_jpeg(group_id, int(round(tt * 10)), w_key)
        if hit:
            results[off] = hit
        else:
            fine_missing.append(off)

    wide_missing: list[float] = []
    for off in wide_offsets:
        tt = _clamp_t(off)
        hit = _cache_get_jpeg(group_id, int(round(tt * 10)), 256)
        if hit:
            results[off] = hit
        else:
            wide_missing.append(off)

    # 2. Decode missing fine offsets in ONE compact 10fps NVDEC pass (~40 frames, <100ms!)
    if fine_missing:
        min_t = min(_clamp_t(o) for o in fine_missing)
        max_t = max(_clamp_t(o) for o in fine_missing)
        win_start = max(0.0, min_t - 0.1)
        win_dur = max(0.25, (max_t - win_start) + 0.15)
        fps = 10.0
        tw, th = 384, 216
        frames = None
        if handle > 0:
            try:
                frames = store.extract_video_bgr24(handle, win_start, win_dur, target_fps=fps, width=tw, height=th, compute_gpu=0)
            except Exception:
                frames = None
        if frames is None or len(frames) == 0:
            cmd = [
                "ffmpeg", "-y", "-v", "error",
                "-ss", f"{win_start:.3f}", "-t", f"{win_dur:.3f}",
                "-i", src_path,
                "-vf", f"fps={fps},scale={tw}:{th}",
                "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1",
            ]
            raw = subprocess.run(cmd, capture_output=True, timeout=15).stdout
            n_f = len(raw) // (tw * th * 3)
            frames = _np.frombuffer(raw[: n_f * tw * th * 3], dtype=_np.uint8).reshape((n_f, th, tw, 3)) if n_f > 0 else _np.zeros((0, th, tw, 3), dtype=_np.uint8)
        n_avail = len(frames)
        for off in fine_missing:
            tt = _clamp_t(off)
            idx = max(0, min(n_avail - 1, int(round((tt - win_start) * fps)))) if n_avail > 0 else -1
            b64 = _encode_bgr(frames[idx], 84 if off == 0.0 else 72) if idx >= 0 else ""
            results[off] = b64
            _cache_put_jpeg(group_id, int(round(tt * 10)), 448 if off == 0.0 else 320, b64)

    # 3. Decode missing wide offsets in parallel (single-frame fast seeks, 256x144!)
    if wide_missing:
        def _fetch_one_wide(off: float) -> tuple[float, str]:
            tt = _clamp_t(off)
            ww, wh = 256, 144
            fr = None
            if handle > 0:
                try:
                    arr = store.extract_video_bgr24(handle, max(0.0, tt - 0.02), 0.12, target_fps=10.0, width=ww, height=wh, compute_gpu=0)
                    if arr is not None and len(arr) > 0:
                        fr = arr[0]
                except Exception:
                    fr = None
            if fr is None:
                cmd = [
                    "ffmpeg", "-y", "-v", "error",
                    "-ss", f"{tt:.3f}", "-i", src_path,
                    "-frames:v", "1", "-vf", f"scale={ww}:{wh}",
                    "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1",
                ]
                raw = subprocess.run(cmd, capture_output=True, timeout=8).stdout
                if len(raw) >= ww * wh * 3:
                    fr = _np.frombuffer(raw[: ww * wh * 3], dtype=_np.uint8).reshape((wh, ww, 3))
            b64 = _encode_bgr(fr, 70) if fr is not None else ""
            _cache_put_jpeg(group_id, int(round(tt * 10)), 256, b64)
            return off, b64

        with ThreadPoolExecutor(max_workers=4) as ex:
            for off, b64 in ex.map(_fetch_one_wide, wide_missing):
                results[off] = b64

    weight_map = {0.0: 1.0, 0.1: 0.56, 0.5: 0.44, 1.0: 0.36, 2.0: 0.30}
    out_frames = []
    for off in all_offsets:
        tt = _clamp_t(off)
        out_frames.append({
            "offset": off,
            "ts": round(tt, 2),
            "tier": "fine" if abs(off) <= 2.0 else "wide",
            "weight": weight_map.get(abs(off), 0.25),
            "img_b64": results.get(off, ""),
        })

    return {"center_ts": round(center_ts, 2), "frames": out_frames}


@app.get("/api/groups/{group_id}/live-taps")
def get_live_processing_taps(group_id: str) -> dict[str, Any]:
    """List all available live pipeline taps (Tap 0: Source .. Tap N: Final) during GPU mastering (Req #16)."""
    from vidclean_ai.diagnostic_taps import get_diagnostic_tap_registry
    from vidclean_ai.gpu_store import GpuVideoStore

    store = GpuVideoStore.instance()
    live = store.get_live_remaster_taps() if store.available else {"valid": False, "pts_sec": 0.0, "taps": []}
    return {
        "group_id": group_id,
        **live,
        "diagnostic_taps": get_diagnostic_tap_registry().list_plugins(),
    }


@app.get("/api/groups/{group_id}/live-diagnostic/{diag_id}")
def get_live_processing_diagnostic(
    group_id: str,
    diag_id: str,
    tap_a: int = 0,
    tap_b: int = -1,
    gain: float = 6.0,
    channel: str = "all",
):
    """Run ANY flexible Diagnostic Tap plugin on ANY (Tap A, Tap B) pair live during GPU mastering (Req #14, #16)."""
    from vidclean_ai.diagnostic_taps import get_diagnostic_tap_registry
    from vidclean_ai.gpu_store import GpuVideoStore

    store = GpuVideoStore.instance()
    if not store.available:
        raise HTTPException(status_code=503, detail="GPU store unavailable")
    fa = store.get_live_remaster_tap_frame_bgr(int(tap_a), width=960, height=540)
    fb = store.get_live_remaster_tap_frame_bgr(int(tap_b), width=960, height=540)
    if fa is None:
        raise HTTPException(status_code=404, detail="Live tap frame not ready")
    try:
        jpg, _metrics = get_diagnostic_tap_registry().render_jpeg(
            diag_id, fa[0], fb[0] if fb is not None else None, params={"gain": gain, "channel": channel}
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    return Response(content=jpg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@app.get("/api/groups/{group_id}/live-frame")
def get_live_processing_frame(group_id: str, which: str = "processed", tap: int | None = None):
    """
    Return the live preview frame where the GPU is currently working:
      - `tap=0..N` (or `-1` for Final): returns ANY exact pipeline stage from `LiveRemasterTapBank` (Req #16)!
      - `which=processed` (default): returns Final tap (-1).
      - `which=original`: returns Tap 0 (Source) at the EXACT same `proc_pts`!
    """
    g = db.load_full_group_state(group_id)
    if not g:
        raise HTTPException(status_code=404, detail="Group not found")
    versions = g.get("versions") or []
    if not versions:
        raise HTTPException(status_code=404, detail="No source video")
    telem = get_live_telemetry(group_id) or {}
    stage = str(telem.get("stage") or "").lower()
    pts = float(telem.get("current_pts_sec") or 0.0)
    from vidclean_ai.gpu_store import GpuVideoStore
    store = GpuVideoStore.instance()

    is_mastering = any(k in stage for k in ("remaster", "master", "stage4", "restor", "lipsync"))
    jpg = None
    live_pts = pts

    if store.available and is_mastering:
        want_tap = int(tap) if tap is not None else (0 if str(which).lower() == "original" else -1)
        live_tap = store.get_live_remaster_tap_frame_jpeg(want_tap, width=960, height=540, quality=86)
        if live_tap is not None:
            jpg, live_pts = live_tap

    if not jpg and store.available:
        w_out = 960 if is_mastering else 480
        h_out = 540 if is_mastering else 270
        jpg = store.extract_frame_jpeg(str(versions[0]["path"]), live_pts, width=w_out, height=h_out, ingest_if_missing=False)
    if not jpg:
        raise HTTPException(status_code=404, detail="Live preview not ready")
    return Response(content=jpg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@app.get("/api/groups/{group_id}/nudge-clip")
def get_nudge_preview_clip(group_id: str, ts: float, version_id: str | None = None):
    """
    Render a playable 4-second video clip centered at the nudged cut point [ts - 2.0s, ts + 2.0s]
    directly in memory (fragmented MP4 via pipe:1, zero disk writes) so the user can watch & hear
    the exact cut transition before applying the nudge.
    """
    g = db.load_full_group_state(group_id)
    if not g:
        raise HTTPException(status_code=404, detail="Group not found")
    versions = g.get("versions") or []
    base_vid = (g.get("splice_plan") or {}).get("base_version_id")
    target_v = None
    if version_id:
        target_v = next((v for v in versions if v.get("version_id") == version_id), None)
    if target_v is None and base_vid:
        target_v = next((v for v in versions if v.get("version_id") == base_vid), None)
    if target_v is None and versions:
        target_v = versions[0]
    if not target_v or not Path(target_v["path"]).exists():
        raise HTTPException(status_code=404, detail="Source video not found")

    safe_ts = max(0.0, float(ts))
    start_sec = max(0.0, safe_ts - 2.0)
    dur_sec = 4.0
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-ss", f"{start_sec:.3f}", "-t", f"{dur_sec:.3f}",
        "-i", str(target_v["path"]),
        "-vf", "scale=640:360:force_original_aspect_ratio=decrease",
        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "24", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "128k",
        "-movflags", "frag_keyframe+empty_moov+faststart",
        "-f", "mp4", "pipe:1",
    ]
    res = subprocess.run(cmd, capture_output=True, timeout=20)
    if res.returncode != 0 or not res.stdout:
        raise HTTPException(status_code=500, detail="Failed to render nudge preview clip")
    return Response(content=res.stdout, media_type="video/mp4", headers={"Cache-Control": "no-store"})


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


@app.post("/api/groups/{group_id}/compare-methods")
def compare_processing_methods(group_id: str, sample_sec: float | None = None):
    """
    M2: Plain-English Source Diagnostics & Exact Same-Frame GPU Processing Comparison Lab.
    Tests candidate GPU methods on a representative 3.5s source clip in GPU VRAM and returns
    identical-frame Original vs. Processed A/B images + artifact reduction metrics.
    """
    g = db.load_full_group_state(group_id)
    if not g:
        raise HTTPException(status_code=404, detail="Group not found")
    versions = g.get("versions") or []
    if not versions:
        raise HTTPException(status_code=400, detail="No source video in group")
    src = versions[0]
    if not _is_source_path_available(src.get("path")):
        raise HTTPException(
            status_code=410,
            detail="Source video file is no longer available (memory stream was freed or file moved). Re-open or re-stream the file.",
        )
    from vidclean_ai.processing_lab import run_same_frame_processing_lab
    analysis = {
        "stream": src.get("stream") or (src.get("analysis") or {}).get("stream") or {},
        "deinterlace": src.get("deinterlace") or (src.get("analysis") or {}).get("deinterlace") or {},
        "quality": src.get("quality") or (src.get("analysis") or {}).get("quality") or {},
    }
    if not analysis["stream"]:
        wf = Path(g["work_dir"]) / f"{src.get('version_id', 'v1')}_analysis.json"
        if wf.exists():
            try:
                analysis = json.loads(wf.read_text())
            except Exception:
                pass
    res = run_same_frame_processing_lab(src["path"], analysis, sample_sec=sample_sec)
    db.save_artifact(group_id, "processing_lab", res)
    return res


@app.post("/api/groups/{group_id}/run-diagnostics")
def run_group_diagnostics(group_id: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
    """
    Run GPU-VRAM Diagnostics Suite (Syntax Scan + Perceptual Fingerprint + Decoded A/V Dropouts
    + Multi-BUG Blueprint Report), persist to SQLite, and write portable JSON sidecar files.
    """
    from vidclean_ai.diagnostics import run_diagnostics_suite

    body = body or {}
    g = db.load_full_group_state(group_id)
    if not g or not (g.get("versions") or []):
        raise HTTPException(status_code=404, detail="Group or source video not found")
    v0 = g["versions"][0]
    src_path = str(v0.get("path") or "")
    if not _is_source_path_available(src_path):
        raise HTTPException(
            status_code=410,
            detail="Source video file is no longer available (memory stream was freed or file moved). Re-open or re-stream the file.",
        )

    return run_diagnostics_suite(
        group_id=group_id,
        video_path=src_path,
        db=db,
        commercials=list(v0.get("commercials") or []),
        run_syntax=bool(body.get("run_syntax", True)),
        run_dropouts=bool(body.get("run_dropouts", True)),
        run_bugs=bool(body.get("run_bugs", True)),
        save_sidecar_files=True,
    )


@app.get("/api/groups/{group_id}/diagnostics")
def get_group_diagnostics(group_id: str) -> dict[str, Any]:
    """Return persisted stream_uid, content_fp, cross-version matches, and all diagnostic reports."""
    g = db.load_full_group_state(group_id)
    if not g:
        raise HTTPException(status_code=404, detail="Group not found")
    fp = db.get_fingerprint_for_group(group_id, role="source")
    matches = (
        db.find_matching_content_versions(fp["stream_uid"], fp.get("video_phashes") or [])
        if fp and fp.get("stream_uid")
        else []
    )
    return {
        "group_id": group_id,
        "stream_uid": (fp or {}).get("stream_uid") or "",
        "content_fp": (fp or {}).get("content_fp") or "",
        "audio_fp": (fp or {}).get("audio_fp") or "",
        "matching_versions": matches,
        "reports": db.get_diagnostic_reports(group_id),
    }


@app.put("/api/groups/{group_id}/bugs/{bug_id}")
def review_detected_bug(group_id: str, bug_id: str, body: dict[str, Any]) -> dict[str, Any]:
    """
    Human (or future AI) review of an auto-detected network BUG in the BUG Blueprint report:
    approve/reject, optionally adjust bbox_px or intervals, and persist back to SQLite + sidecar JSON.
    """
    rec = db.get_diagnostic_report(group_id, "bug_blueprint")
    if not rec:
        raise HTTPException(status_code=404, detail="No BUG Blueprint report found for this group")
    rep = dict(rec["report"] or {})
    bugs = list(rep.get("bugs") or [])
    target = next((b for b in bugs if b.get("bug_id") == bug_id), None)
    if not target:
        raise HTTPException(status_code=404, detail=f"BUG '{bug_id}' not found in report")

    status = str(body.get("review_status") or target.get("review_status") or "approved")
    if status not in ("pending", "approved", "rejected"):
        raise HTTPException(status_code=400, detail=f"Invalid review_status: {status}")
    target["review_status"] = status
    target["reviewed_by"] = str(body.get("reviewed_by") or "human")
    if isinstance(body.get("bbox_px"), list) and len(body["bbox_px"]) == 4:
        target["bbox_px"] = [int(v) for v in body["bbox_px"]]

    rep["bugs"] = bugs
    approved_cnt = sum(1 for b in bugs if b.get("review_status", "approved") == "approved")
    summary = dict(rep.get("summary") or {})
    summary["approved_bugs"] = approved_cnt
    summary["bug_removal_unlocked"] = approved_cnt > 0
    rep["summary"] = summary

    fp_path = rec.get("file_path")
    if fp_path and not str(fp_path).startswith("/proc/"):
        try:
            Path(fp_path).write_text(json.dumps(rep, indent=2))
        except Exception:
            pass
    db.save_diagnostic_report(
        group_id, "bug_blueprint", rec.get("stream_uid") or "",
        summary=summary, report=rep, file_path=fp_path,
    )
    return {"group_id": group_id, "bug_id": bug_id, "review_status": status, "approved_bugs": approved_cnt, "bug_removal_unlocked": approved_cnt > 0}


@app.get("/api/groups/{group_id}/reports/{report_type}")
def download_diagnostic_report(group_id: str, report_type: str):
    """Download a portable JSON diagnostic report (`syntax`, `signal_dropout`, or `bug_blueprint`)."""
    if report_type not in ("syntax", "signal_dropout", "bug_blueprint"):
        raise HTTPException(status_code=400, detail=f"Invalid report_type: {report_type}")
    rec = db.get_diagnostic_report(group_id, report_type)
    if not rec:
        raise HTTPException(status_code=404, detail=f"No '{report_type}' report saved yet for {group_id}")
    suffix_map = {"syntax": "syntax", "signal_dropout": "dropouts", "bug_blueprint": "bugs"}
    fname = f"{group_id}.vidclean.{suffix_map[report_type]}.json"
    return Response(
        content=json.dumps(rec["report"], indent=2),
        media_type="application/json",
        headers={"Content-Disposition": f'attachment; filename="{fname}"'},
    )


@app.post("/api/groups/{group_id}/recheck-commercials")
def recheck_group_commercials(group_id: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
    """
    Re-run GPU VRAM commercial detection on an already-loaded group and validate all
    currently saved (including manually edited) commercial cuts against the fresh signal scan.
    - Does NOT overwrite saved cuts unless `replace_cuts=True`.
    - Explains for each saved cut whether it is confirmed, drifted/warning, or unconfirmed,
      and lists any missed commercial breaks found by the fresh scan.
    """
    from vidclean_ai.comdetect_plugins import DetectorContext, get_comdetect_registry
    from vidclean_ai.gpu_store import GpuVideoStore

    body = body or {}
    replace_cuts = bool(body.get("replace_cuts", False))
    detector_specs = body.get("detector_specs")
    resolver_id = str(body.get("resolver_id") or "ad_resolver")
    resolver_version = str(body.get("resolver_version") or "latest")
    run_parallel = bool(body.get("parallel", True))

    g = db.load_full_group_state(group_id)
    if not g or not (g.get("versions") or []):
        raise HTTPException(status_code=404, detail="Group or source video not found")

    v0 = g["versions"][0]
    src_path = str(v0.get("path") or "")
    if not _is_source_path_available(src_path):
        raise HTTPException(
            status_code=410,
            detail="Source video file is no longer available (memory stream was freed or file moved). Re-open or re-stream the file.",
        )

    saved_cuts = list(v0.get("commercials") or [])
    store = GpuVideoStore.instance()
    if not store.available:
        raise HTTPException(status_code=503, detail="GPU VRAM commercial detector is unavailable")

    dump_path = str(Path(g["work_dir"]) / "comdetect_features.json")
    dur_hint = float((v0.get("stream") or {}).get("duration_sec") or 0.0)
    ctx = DetectorContext(
        video_path=src_path,
        duration_sec=dur_hint if dur_hint > 0 else 7200.0,
        group_id=group_id,
        db=db,
        gpu_id=0,
        dump_features_path=dump_path,
    )
    reg = get_comdetect_registry()
    plugin_res = reg.run_pipeline(
        ctx,
        detector_specs=detector_specs if isinstance(detector_specs, list) and detector_specs else None,
        resolver_id=resolver_id,
        resolver_version=resolver_version,
        persist_reports=True,
        parallel=run_parallel,
    )
    raw = ctx.shared.get("comdetect_raw") or {}
    sf = ctx.shared.get("stream_features")
    detected_breaks = list(plugin_res.get("commercials") or [])
    det_dur = float((sf.duration_sec if sf is not None else 0.0) or raw.get("duration_sec") or dur_hint or 0.0)
    dom_bug = str(raw.get("dominant_bug_name") or "none")
    rmeta = plugin_res.get("resolver_meta") or {}
    fp_match_summary: dict[str, Any] = {
        "snapped_breaks": int(rmeta.get("fp_pinned_breaks") or 0),
        "rescued_breaks": sum(1 for c in detected_breaks if c.get("origin") == "fingerprint"),
        "matched_spots": sum(len(c.get("fp_match_ids") or []) for c in detected_breaks),
    }

    # Compare saved cuts against fresh GPU detections
    matched_det_indices: set[int] = set()
    saved_reports: list[dict[str, Any]] = []
    confirmed_cnt = 0
    warning_cnt = 0
    unconfirmed_cnt = 0

    for idx, sc in enumerate(saved_cuts):
        s_start = float(sc.get("start_sec", 0.0))
        s_end = float(sc.get("end_sec", 0.0))
        s_dur = max(0.0, s_end - s_start)
        cid = str(sc.get("id") or f"ad_{idx + 1}")

        # Geometry sanity checks
        if s_end <= s_start + 1.0:
            unconfirmed_cnt += 1
            saved_reports.append({
                "id": cid, "start_sec": s_start, "end_sec": s_end, "duration_sec": round(s_dur, 2),
                "status": "unconfirmed",
                "explanation": "Invalid cut bounds: end time must be after start time.",
                "matched_detected": None,
            })
            continue
        if det_dur > 0 and s_end > det_dur + 2.0:
            warning_cnt += 1
            saved_reports.append({
                "id": cid, "start_sec": s_start, "end_sec": s_end, "duration_sec": round(s_dur, 2),
                "status": "warning",
                "explanation": f"Cut extends past detected stream duration ({det_dur:.1f}s).",
                "matched_detected": None,
            })
            continue

        # Find best overlapping detected break
        best_di = -1
        best_ov = 0.0
        for di, dbk in enumerate(detected_breaks):
            ds = float(dbk.get("start_sec", 0.0))
            de = float(dbk.get("end_sec", 0.0))
            ov = min(s_end, de) - max(s_start, ds)
            if ov > best_ov:
                best_ov = ov
                best_di = di

        if best_di >= 0:
            matched_det_indices.add(best_di)
            dbk = detected_breaks[best_di]
            ds = float(dbk.get("start_sec", 0.0))
            de = float(dbk.get("end_sec", 0.0))
            d_start = round(s_start - ds, 2)
            d_end = round(s_end - de, 2)
            if abs(d_start) <= 3.0 and abs(d_end) <= 3.0:
                confirmed_cnt += 1
                status = "confirmed"
                expl = f"Confirmed by GPU scan (start Δ {d_start:+.1f}s, end Δ {d_end:+.1f}s, BUG={dom_bug})."
            else:
                warning_cnt += 1
                status = "warning"
                parts = []
                if abs(d_start) > 3.0:
                    parts.append(f"start is {abs(d_start):.1f}s {'later' if d_start > 0 else 'earlier'} than detected ({ds:.1f}s)")
                if abs(d_end) > 3.0:
                    parts.append(f"end is {abs(d_end):.1f}s {'later' if d_end > 0 else 'earlier'} than detected ({de:.1f}s)")
                expl = "Overlaps detected break, but " + " and ".join(parts) + "."
            saved_reports.append({
                "id": cid, "start_sec": s_start, "end_sec": s_end, "duration_sec": round(s_dur, 2),
                "status": status, "explanation": expl,
                "start_delta_sec": d_start, "end_delta_sec": d_end,
                "matched_detected": {
                    "start_sec": ds, "end_sec": de, "duration_sec": round(de - ds, 2),
                    "confidence": dbk.get("confidence", 0.9), "reasoning": dbk.get("reasoning", ""),
                },
            })
        else:
            unconfirmed_cnt += 1
            if s_dur < 35.0:
                expl = f"Short {s_dur:.1f}s cut with no matching GPU commercial signal (likely a scene fade or delayed-BUG act break)."
            elif s_dur > 420.0:
                expl = f"Unusually long {s_dur:.1f}s cut with no matching GPU commercial break (check start/end times)."
            else:
                expl = f"No commercial break detected in this window by GPU signal scan (BUG={dom_bug} remained present or lacked black/silence boundary)."
            saved_reports.append({
                "id": cid, "start_sec": s_start, "end_sec": s_end, "duration_sec": round(s_dur, 2),
                "status": "unconfirmed", "explanation": expl, "matched_detected": None,
            })

    missed_breaks = []
    for di, dbk in enumerate(detected_breaks):
        if di not in matched_det_indices:
            ds = float(dbk.get("start_sec", 0.0))
            de = float(dbk.get("end_sec", 0.0))
            missed_breaks.append({
                "id": f"detected_{di + 1}",
                "start_sec": ds, "end_sec": de, "duration_sec": round(de - ds, 2),
                "confidence": dbk.get("confidence", 0.9),
                "reasoning": dbk.get("reasoning", ""),
            })

    # Optionally replace saved cuts if explicitly requested
    if replace_cuts:
        new_comms = []
        for idx, dbk in enumerate(detected_breaks, start=1):
            ds = float(dbk.get("start_sec", 0.0))
            de = float(dbk.get("end_sec", 0.0))
            new_comms.append({
                "id": f"ad_{idx}",
                "start_sec": ds,
                "end_sec": de,
                "duration_sec": round(de - ds, 3),
                "confidence": float(dbk.get("confidence", 0.9)),
                "origin": dbk.get("origin") or "adjudicated",
                "needs_review": bool(dbk.get("needs_review", False)),
                "detectors_agreed": dbk.get("detectors_agreed") or [],
                "pinned_by": dbk.get("pinned_by") or {},
                "fp_match_ids": dbk.get("fp_match_ids") or [],
                "disagreements": dbk.get("disagreements") or [],
                "adjudication": dbk.get("adjudication") or {},
                "reasoning": dbk.get("reasoning", ""),
                "signals": dbk.get("signals") or {},
            })
        dur_ref = det_dur or float((v0.get("stream") or {}).get("duration_sec") or 0.0)
        segs = []
        cur_t = 0.0
        for c in sorted(new_comms, key=lambda x: x["start_sec"]):
            if c["start_sec"] > cur_t + 0.5:
                segs.append({"start_sec": round(cur_t, 3), "end_sec": round(c["start_sec"], 3)})
            cur_t = max(cur_t, c["end_sec"])
        if dur_ref > cur_t + 0.5:
            segs.append({"start_sec": round(cur_t, 3), "end_sec": round(dur_ref, 3)})
        db.update_version_commercials(group_id, v0["version_id"], new_comms, segs)

    all_ok = (warning_cnt == 0 and unconfirmed_cnt == 0 and len(missed_breaks) == 0)
    det_names = ", ".join(plugin_res.get("participating_break_detectors") or ["comskip_blocks", "ad_dp_solver"])
    if len(saved_cuts) == 0 and len(detected_breaks) == 0:
        headline = f"Verified: 0 commercial breaks detected by parallel ensemble ({det_names}) across {det_dur:.0f}s."
    elif all_ok:
        headline = f"All {confirmed_cnt} saved cuts confirmed by parallel ensemble ({det_names} -> {rmeta.get('resolver', 'ad_resolver@3.0.0')})."
    else:
        headline = (
            f"Parallel ensemble ({det_names}) adjudicated {len(detected_breaks)} breaks: "
            f"{confirmed_cnt} confirmed, {warning_cnt} boundary warnings, {unconfirmed_cnt} unconfirmed, {len(missed_breaks)} missed."
        )

    report = {
        "group_id": group_id,
        "replaced_cuts": replace_cuts,
        "summary": {
            "status": "ok" if all_ok else "issues_found",
            "headline": headline,
            "saved_count": len(saved_cuts),
            "detected_count": len(detected_breaks),
            "confirmed_count": confirmed_cnt,
            "warning_count": warning_cnt,
            "unconfirmed_count": unconfirmed_cnt,
            "missed_count": len(missed_breaks),
            "source_duration_sec": round(det_dur, 2),
            "dominant_bug_corner": dom_bug,
            "elapsed_sec": round(float(plugin_res.get("plugin_pipeline_elapsed_sec") or 0.0), 2),
            "fingerprint_match_summary": fp_match_summary,
            "participating_break_detectors": plugin_res.get("participating_break_detectors") or [],
            "adjudication_counts": rmeta.get("adjudication_counts") or {},
        },
        "saved_cut_reports": saved_reports,
        "missed_breaks": missed_breaks,
        "adjudication_audit": plugin_res.get("adjudication_audit") or [],
        "pending_candidates": plugin_res.get("pending_candidates") or [],
        "detector_runs": plugin_res.get("detector_runs") or [],
        "resolver_meta": rmeta,
    }
    db.save_artifact(group_id, "comdetect_recheck", report)
    return report


@app.post("/api/groups/{group_id}/select-method")
def select_processing_method(group_id: str, body: dict[str, Any]):
    """Save the user's selected versioned GPU processor plugin chain (or legacy method) for Stage 3 remastering."""
    from vidclean_ai.gpu_store import GpuVideoStore

    g = db.load_full_group_state(group_id)
    if not g:
        raise HTTPException(status_code=404, detail="Group not found")

    plugin_chain = body.get("plugin_chain")
    method = str(body.get("method") or "").strip()

    if isinstance(plugin_chain, list):
        store = GpuVideoStore.instance()
        val = store.validate_plugin_chain(plugin_chain)
        if not val.get("valid", False):
            errs = "; ".join(val.get("errors") or ["Incompatible processor plugin chain"])
            raise HTTPException(status_code=400, detail=errs)
        resolved = val.get("resolved_chain") or plugin_chain
        if not method:
            method = (
                "passthrough"
                if not resolved
                else " -> ".join(f"{c['id']}@{c.get('version', 'latest')}" for c in resolved)
            )
        choice = {"method": method, "plugin_chain": resolved}
        db.save_artifact(group_id, "processing_choice", choice)
        return {"group_id": group_id, **choice}

    method = method or "cuda_ela_decomb_deblock"
    if method not in ("passthrough", "cuda_deblock_only", "cuda_ela_decomb_deblock"):
        raise HTTPException(status_code=400, detail=f"Unsupported processing method: {method}")
    if method == "passthrough":
        default_chain: list[dict[str, Any]] = []
    elif method == "cuda_deblock_only":
        default_chain = [{"id": "deblock", "version": "latest", "params": {}}]
    else:
        default_chain = [
            {"id": "deinterlace", "version": "latest", "params": {}},
            {"id": "deblock", "version": "latest", "params": {}},
        ]
    choice = {"method": method, "plugin_chain": default_chain}
    db.save_artifact(group_id, "processing_choice", choice)
    return {"group_id": group_id, **choice}


_MEMFD_LOCK = threading.Lock()
_MEMFD_BY_PATH: dict[str, dict[str, Any]] = {}
_ACTIVE_UPLOADS: dict[str, dict[str, Any]] = {}


def _get_free_memory_bytes() -> int:
    """Return current available host memory in bytes (from /proc/meminfo MemAvailable)."""
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except Exception:
        pass
    return 8 * 1024 * 1024 * 1024


def _release_memfd_path(path: str) -> None:
    entry = None
    with _MEMFD_LOCK:
        entry = _MEMFD_BY_PATH.pop(path, None)
    if entry is not None:
        fd = entry.get("fd")
        if isinstance(fd, int) and fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass


def _pwrite_all(fd: int, data: bytes, offset: int) -> None:
    mv = memoryview(data)
    pos = 0
    total = len(mv)
    while pos < total:
        n = os.pwrite(fd, mv[pos:], offset + pos)
        if n <= 0:
            raise RuntimeError("Short pwrite to upload fd")
        pos += n


@app.post("/api/upload-stream/init")
def upload_stream_init(body: dict[str, Any]) -> dict[str, Any]:
    """
    Initialize a high-throughput parallel chunked upload directly into a pre-sized Linux memfd
    (zero disk touches unless size_bytes > 4x free host memory).
    """
    import uuid as _uuid

    safe_name = Path(str(body.get("filename") or "uploaded_video.mp4")).name or "uploaded_video.mp4"
    size_bytes = max(0, int(body.get("size_bytes") or 0))
    free_mem = _get_free_memory_bytes()
    mem_limit = 4 * free_mem
    use_disk = (size_bytes > mem_limit) if size_bytes > 0 else False

    upload_id = _uuid.uuid4().hex[:12]
    disk_path: Path | None = None

    if not use_disk and hasattr(os, "memfd_create"):
        fd = os.memfd_create(f"vc_{upload_id}_{safe_name[:32]}")
        if size_bytes > 0:
            os.ftruncate(fd, size_bytes)
        proc_path = f"/proc/{os.getpid()}/fd/{fd}"
        storage = "memfd"
    else:
        up_dir = ROOT_DIR / "data" / "uploads"
        up_dir.mkdir(parents=True, exist_ok=True)
        disk_path = up_dir / f"{upload_id}_{safe_name}"
        fd = os.open(str(disk_path), os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o644)
        if size_bytes > 0:
            os.ftruncate(fd, size_bytes)
        proc_path = str(disk_path)
        storage = "disk_spill"

    with _MEMFD_LOCK:
        _ACTIVE_UPLOADS[upload_id] = {
            "upload_id": upload_id,
            "fd": fd,
            "path": proc_path,
            "disk_path": str(disk_path) if disk_path else None,
            "filename": safe_name,
            "size_bytes": size_bytes,
            "storage": storage,
            "cancelled": False,
        }

    return {
        "upload_id": upload_id,
        "path": proc_path,
        "filename": safe_name,
        "size_bytes": size_bytes,
        "storage": storage,
        "chunk_size": 16 * 1024 * 1024,
        "concurrency": 4,
        "free_memory_bytes": free_mem,
    }


@app.put("/api/upload-stream/{upload_id}/chunk")
async def upload_stream_chunk(upload_id: str, offset: int, request: Request) -> dict[str, Any]:
    """Write a single chunk at `offset` via non-blocking os.pwrite (supports parallel 16 MiB uploads)."""
    import asyncio

    with _MEMFD_LOCK:
        entry = _ACTIVE_UPLOADS.get(upload_id)
        if not entry or entry.get("cancelled"):
            raise HTTPException(status_code=409, detail="Upload cancelled or not found")
        fd = int(entry["fd"])

    data = await request.body()
    with _MEMFD_LOCK:
        entry = _ACTIVE_UPLOADS.get(upload_id)
        if not entry or entry.get("cancelled"):
            raise HTTPException(status_code=409, detail="Upload cancelled")
    if data:
        await asyncio.to_thread(_pwrite_all, fd, data, int(offset))
    return {"ok": True, "offset": offset, "written": len(data)}


@app.post("/api/upload-stream/{upload_id}/complete")
def upload_stream_complete(upload_id: str) -> dict[str, Any]:
    """Finalize a parallel chunked upload and register its memfd for GPU VRAM ingest."""
    with _MEMFD_LOCK:
        entry = _ACTIVE_UPLOADS.pop(upload_id, None)
        if not entry or entry.get("cancelled"):
            raise HTTPException(status_code=404, detail="Upload not found or cancelled")
        fd = int(entry["fd"])
        path = str(entry["path"])
        storage = str(entry["storage"])
        filename = str(entry["filename"])
        size_bytes = int(entry["size_bytes"])
        if storage == "memfd":
            os.lseek(fd, 0, os.SEEK_SET)
            _MEMFD_BY_PATH[path] = {
                "fd": fd,
                "filename": filename,
                "size_bytes": size_bytes,
            }
        else:
            os.close(fd)
    return {
        "path": path,
        "filename": filename,
        "size_bytes": size_bytes,
        "storage": storage,
        "remote_stream": True,
    }


@app.delete("/api/upload-stream/{upload_id}")
def upload_stream_cancel(upload_id: str) -> dict[str, Any]:
    """Immediately cancel an in-progress streamed upload and free its memfd / RAM right away."""
    with _MEMFD_LOCK:
        entry = _ACTIVE_UPLOADS.pop(upload_id, None)
        if entry:
            entry["cancelled"] = True
    if entry:
        fd = entry.get("fd")
        if isinstance(fd, int) and fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass
        dp = entry.get("disk_path")
        if dp:
            try:
                Path(dp).unlink(missing_ok=True)
            except OSError:
                pass
        return {"upload_id": upload_id, "cancelled": True}
    return {"upload_id": upload_id, "cancelled": False}


@app.post("/api/upload-stream")
async def upload_stream_file(request: Request) -> dict[str, Any]:
    """
    Stream a remote client's local video file directly into an anonymous Linux memfd
    (`/proc/<pid>/fd/<fd>`) with ZERO disk touches — unless the file size exceeds
    4x the current available free memory, in which case it spills cleanly to `data/uploads/`.
    """
    from urllib.parse import unquote
    import uuid as _uuid

    raw_name = unquote(request.headers.get("x-filename") or "uploaded_video.mp4")
    safe_name = Path(raw_name).name or "uploaded_video.mp4"
    content_len = 0
    try:
        content_len = int(request.headers.get("content-length") or "0")
    except ValueError:
        content_len = 0

    free_mem = _get_free_memory_bytes()
    mem_limit = 4 * free_mem

    use_disk = (content_len > mem_limit) if content_len > 0 else False
    fd = -1
    disk_path: Path | None = None
    disk_fp = None
    total_written = 0

    try:
        if not use_disk and hasattr(os, "memfd_create"):
            fd = os.memfd_create(f"vc_{_uuid.uuid4().hex[:8]}_{safe_name[:32]}")
        else:
            use_disk = True

        if use_disk:
            up_dir = ROOT_DIR / "data" / "uploads"
            up_dir.mkdir(parents=True, exist_ok=True)
            disk_path = up_dir / f"{_uuid.uuid4().hex[:8]}_{safe_name}"
            disk_fp = open(disk_path, "wb")

        async for chunk in request.stream():
            if not chunk:
                continue
            if not use_disk and (total_written + len(chunk)) > mem_limit:
                # Spill memfd cleanly to disk only if stream grows past 4x free memory
                up_dir = ROOT_DIR / "data" / "uploads"
                up_dir.mkdir(parents=True, exist_ok=True)
                disk_path = up_dir / f"{_uuid.uuid4().hex[:8]}_{safe_name}"
                disk_fp = open(disk_path, "wb")
                os.lseek(fd, 0, os.SEEK_SET)
                while True:
                    buf = os.read(fd, 4 * 1024 * 1024)
                    if not buf:
                        break
                    disk_fp.write(buf)
                os.close(fd)
                fd = -1
                use_disk = True

            if use_disk and disk_fp is not None:
                disk_fp.write(chunk)
            else:
                mv = memoryview(chunk)
                pos = 0
                while pos < len(mv):
                    n = os.write(fd, mv[pos:])
                    if n <= 0:
                        raise RuntimeError("Short write to memfd")
                    pos += n
            total_written += len(chunk)

        if use_disk:
            if disk_fp is not None:
                disk_fp.close()
                disk_fp = None
            return {
                "path": str(disk_path),
                "filename": safe_name,
                "size_bytes": total_written,
                "storage": "disk_spill",
                "remote_stream": True,
                "free_memory_bytes": free_mem,
            }

        os.lseek(fd, 0, os.SEEK_SET)
        proc_path = f"/proc/{os.getpid()}/fd/{fd}"
        with _MEMFD_LOCK:
            _MEMFD_BY_PATH[proc_path] = {
                "fd": fd,
                "filename": safe_name,
                "size_bytes": total_written,
            }
        return {
            "path": proc_path,
            "filename": safe_name,
            "size_bytes": total_written,
            "storage": "memfd",
            "remote_stream": True,
            "free_memory_bytes": free_mem,
        }
    except Exception:
        if disk_fp is not None:
            try:
                disk_fp.close()
            except Exception:
                pass
        if fd >= 0:
            try:
                os.close(fd)
            except Exception:
                pass
        raise


@app.get("/api/groups/{group_id}/stream-master")
def stream_master_from_vram(group_id: str):
    """
    Zero-disk HTTP streaming of the rendered master MP4 directly from GPU VRAM / Host RAM
    (available immediately while lipsync analysis runs concurrently in VRAM!).
    Falls back to streaming the on-disk file for local-disk jobs.
    """
    from vidclean_ai.gpu_store import GpuVideoStore

    store = GpuVideoStore.instance()
    live = store.get_live_master_stream(group_id)
    if live and int(live.get("handle", 0)) > 0:
        handle = int(live["handle"])
        fname = str(live.get("filename") or f"{group_id}_vidclean.mp4")
        ext = Path(fname).suffix.lower()
        media_type = "video/x-matroska" if ext == ".mkv" else ("video/quicktime" if ext == ".mov" else "video/mp4")
        size_bytes = int(live.get("size_bytes") or 0)
        headers = {
            "Content-Disposition": f'attachment; filename="{fname}"',
            "X-VidClean-Stream-Tier": "gpu_vram",
        }
        if size_bytes > 0:
            headers["Content-Length"] = str(size_bytes)
        return StreamingResponse(
            store.iter_handle_chunks(handle, chunk_size=4 * 1024 * 1024),
            media_type=media_type,
            headers=headers,
        )

    # Fallback: if a local disk master exists, stream it directly
    g = db.load_full_group_state(group_id)
    if g:
        mp = (g.get("lossless_master") or {}).get("path")
        if mp and not str(mp).startswith("vram://") and Path(mp).exists():
            p = Path(mp)
            ext = p.suffix.lower()
            media_type = "video/x-matroska" if ext == ".mkv" else ("video/quicktime" if ext == ".mov" else "video/mp4")
            return FileResponse(str(p), media_type=media_type, filename=p.name)

    raise HTTPException(status_code=404, detail="Master stream not ready yet")


@app.post("/api/batch")
def create_batch_jobs(body: dict[str, Any]):
    """
    M3: Independent Single-File Batch Processing Queue.
      - mode='auto_conservative' (Mode 1): fully automatic end-to-end with conservative inward shrink
        on uncertain commercial boundaries (no user input required).
      - mode='review_then_auto' (Mode 2): runs commercial detection on each file and pauses at
        AWAITING_CUT_REVIEW; once approved, finishes automatically with no further input.
    """
    files = body.get("files") or []
    file_meta = body.get("file_meta") or {}
    mode = str(body.get("mode") or "review_then_auto")
    processing_method = str(body.get("processing_method") or "auto")
    plugin_chain = body.get("plugin_chain")
    raw_scan_opts = body.get("scan_options") if isinstance(body.get("scan_options"), dict) else {}
    scan_options = {
        "commercials": bool(raw_scan_opts.get("commercials", True)),
        "syntax": bool(raw_scan_opts.get("syntax", False)),
        "dropouts": bool(raw_scan_opts.get("dropouts", False)),
        "bugs": bool(raw_scan_opts.get("bugs", False)),
    }
    if not files:
        raise HTTPException(status_code=400, detail="Provide at least one file path")
    if mode not in ("auto_conservative", "review_then_auto"):
        raise HTTPException(status_code=400, detail=f"Invalid batch mode: {mode}")

    # Validate & resolve versioned GPU processor plugin chain if supplied for the batch
    batch_processing_choice: dict[str, Any] | None = None
    if isinstance(plugin_chain, list):
        from vidclean_ai.gpu_store import GpuVideoStore
        store = GpuVideoStore.instance()
        val = store.validate_plugin_chain(plugin_chain)
        if not val.get("valid", False):
            errs = "; ".join(val.get("errors") or ["Incompatible processor plugin chain"])
            raise HTTPException(status_code=400, detail=errs)
        resolved = val.get("resolved_chain") or plugin_chain
        chain_label = (
            "passthrough"
            if not resolved
            else " -> ".join(f"{c['id']}@{c.get('version', 'latest')}" for c in resolved)
        )
        batch_processing_choice = {"method": chain_label, "plugin_chain": resolved}
    elif processing_method in ("passthrough", "cuda_deblock_only", "cuda_ela_decomb_deblock"):
        batch_processing_choice = {"method": processing_method}

    valid_files: list[str] = []
    for f in files:
        fs = str(f)
        if fs.startswith("/proc/"):
            if os.path.exists(fs):
                valid_files.append(fs)
        else:
            p_exp = Path(fs).expanduser()
            if p_exp.exists():
                valid_files.append(str(p_exp.resolve()))
    if not valid_files:
        raise HTTPException(status_code=404, detail="None of the selected files exist on disk or in memory")

    # Free all previous memory-backed file descriptors (memfd) and stale VRAM buffers
    # not belonging to this newly selected batch/single file!
    freed_memfds = _free_previous_memfd_and_vram(keep_paths=set(valid_files))

    def _display_name_for(fpath: str) -> str:
        meta = file_meta.get(fpath) if isinstance(file_meta, dict) else None
        if isinstance(meta, dict) and meta.get("filename"):
            return str(meta["filename"])
        with _MEMFD_LOCK:
            me = _MEMFD_BY_PATH.get(fpath)
            if me and me.get("filename"):
                return str(me["filename"])
        return Path(fpath).name

    import uuid as _uuid
    batch_id = f"batch_{int(time.time())}_{_uuid.uuid4().hex[:6]}"
    first_stem = Path(_display_name_for(valid_files[0])).stem
    batch_label = first_stem if len(valid_files) == 1 else f"Batch ({len(valid_files)} files)"

    created_ids: list[str] = []
    for idx, fpath in enumerate(valid_files):
        disp_name = _display_name_for(fpath)
        disp_stem = Path(disp_name).stem or "video"
        meta = file_meta.get(fpath) if isinstance(file_meta, dict) else None
        is_remote = bool((meta or {}).get("remote_stream")) or fpath.startswith("/proc/")
        base_id = "".join(c if c.isalnum() else "_" for c in disp_stem.lower()).strip("_")[:48] or "video"
        gid = base_id
        suffix = 2
        while db.load_full_group_state(gid) is not None:
            gid = f"{base_id}_{suffix}"
            suffix += 1
        db.upsert_group(gid, disp_stem, str(ROOT_DIR / "data" / "groups" / gid), assembly_mode="edl_direct_render")
        db.update_group_status(gid, "QUEUED", "queued", 0.0)
        if batch_processing_choice is not None:
            db.save_artifact(gid, "processing_choice", batch_processing_choice)
        db.save_artifact(
            gid,
            "batch_meta",
            {
                "batch_id": batch_id,
                "batch_label": batch_label,
                "batch_size": len(valid_files),
                "batch_index": idx,
                "mode": mode if len(valid_files) > 1 or mode == "auto_conservative" else "single",
                "source_path": fpath,
                "original_filename": disp_name,
                "remote_stream": is_remote,
                "scan_options": scan_options,
            },
        )
        created_ids.append(gid)

    def _is_batch_cancelled() -> bool:
        with _CANCELLED_BATCHES_LOCK:
            return batch_id in _CANCELLED_BATCHES

    def _batch_worker() -> None:
        from vidclean_ai.cutsheet import load_cutsheet_if_present
        for gid, fpath in zip(created_ids, valid_files):
            if _is_batch_cancelled():
                db.update_group_status(gid, "CANCELLED", "cancelled", 0.0, last_error="Batch stopped by user")
                continue
            try:
                p = Path(fpath)
                job_title = Path(_display_name_for(fpath)).stem or p.stem
                if not fpath.startswith("/proc/"):
                    _cs = load_cutsheet_if_present(p)
                run_group_pipeline(
                    group_id=gid,
                    title=job_title,
                    recording_paths=[fpath],
                    work_dir=ROOT_DIR / "data" / "groups" / gid,
                    assembly_mode="edl_direct_render",
                    db=db,
                    resume=False,
                    pause_before_stage4=True,
                )
                if _is_batch_cancelled():
                    db.update_group_status(gid, "CANCELLED", "cancelled", 0.0, last_error="Batch stopped by user")
                    continue

                # Run user-selected diagnostic scanners (Syntax/Fingerprint, Decoded Dropouts, Multi-BUG)
                if scan_options["syntax"] or scan_options["dropouts"] or scan_options["bugs"]:
                    try:
                        from vidclean_ai.diagnostics import run_diagnostics_suite
                        g_cur = db.load_full_group_state(gid)
                        cur_comms = list(((g_cur or {}).get("versions") or [{}])[0].get("commercials") or [])
                        run_diagnostics_suite(
                            group_id=gid,
                            video_path=fpath,
                            db=db,
                            commercials=cur_comms,
                            run_syntax=scan_options["syntax"],
                            run_dropouts=scan_options["dropouts"],
                            run_bugs=scan_options["bugs"],
                            save_sidecar_files=True,
                        )
                    except Exception:
                        pass

                if _is_batch_cancelled():
                    db.update_group_status(gid, "CANCELLED", "cancelled", 0.0, last_error="Batch stopped by user")
                    continue
                if mode == "auto_conservative":
                    # Mode 1: shrink any uncertain commercial boundaries inward, then auto-finish!
                    gstate = db.load_full_group_state(gid)
                    if gstate and gstate.get("versions"):
                        v0 = gstate["versions"][0]
                        dur_s = float((v0.get("stream") or {}).get("duration_sec") or 0.0)
                        from vidclean_ai.commercial_detector import apply_conservative_commercial_shrink
                        shrunk_ads = apply_conservative_commercial_shrink(
                            list(v0.get("commercials") or []),
                            dur_s,
                        )
                        segs = []
                        cur_t = 0.0
                        for c in sorted(shrunk_ads, key=lambda x: float(x.get("start_sec", 0.0))):
                            cs, ce = float(c["start_sec"]), float(c["end_sec"])
                            if cs > cur_t + 0.5:
                                segs.append({"start_sec": round(cur_t, 3), "end_sec": round(cs, 3)})
                            cur_t = max(cur_t, ce)
                        if dur_s > cur_t + 0.5:
                            segs.append({"start_sec": round(cur_t, 3), "end_sec": round(dur_s, 3)})
                        db.update_version_commercials(gid, v0["version_id"], shrunk_ads, segs)
                    if _is_batch_cancelled():
                        db.update_group_status(gid, "CANCELLED", "cancelled", 0.0, last_error="Batch stopped by user")
                        continue
                    run_group_pipeline(
                        group_id=gid,
                        title=job_title,
                        recording_paths=[fpath],
                        work_dir=ROOT_DIR / "data" / "groups" / gid,
                        assembly_mode="edl_direct_render",
                        db=db,
                        resume=True,
                        pause_before_stage4=False,
                    )
                    if not _is_batch_cancelled():
                        db.update_group_status(gid, "COMPLETED", "completed", 100.0)
            except Exception as exc:
                if _is_batch_cancelled():
                    db.update_group_status(gid, "CANCELLED", "cancelled", 0.0, last_error="Batch stopped by user")
                else:
                    db.update_group_status(gid, "FAILED", "failed", 0.0, last_error=str(exc))

    threading.Thread(target=_batch_worker, daemon=True, name=f"vidclean-batch-{batch_id}").start()
    return {
        "batch_id": batch_id,
        "batch_label": batch_label,
        "batch_mode": mode,
        "group_ids": created_ids,
        "count": len(created_ids),
        "processing_choice": batch_processing_choice,
        "freed_previous_memfds": freed_memfds,
    }


# === Engineering Lab & Challenge-Clip Test Bench APIs ===
@app.get("/api/lab/testbench")
def get_lab_testbench() -> dict[str, Any]:
    """Return mined challenge clips, commercial regression truth fixtures, and live GPU telemetry."""
    from vidclean_ai.testbench_miner import load_baselines, load_manifest
    from vidclean_ai.regression_capture import default_truth_dir

    manifest = load_manifest()
    truth_dir = default_truth_dir()
    truths: list[dict[str, Any]] = []
    if truth_dir.exists():
        for tp in sorted(truth_dir.glob("*.truth.json")):
            try:
                t = json.loads(tp.read_text(encoding="utf-8"))
                feat_name = t.get("features_file")
                feat_bytes = (truth_dir / feat_name).stat().st_size if (feat_name and (truth_dir / feat_name).exists()) else 0
                truths.append({
                    "slug": t.get("slug", tp.stem),
                    "source_name": t.get("source_name", ""),
                    "duration_sec": t.get("duration_sec", 0.0),
                    "expected_break_count": t.get("expected_break_count", len(t.get("breaks") or [])),
                    "verified_by": t.get("verified_by", ""),
                    "notes": t.get("notes", ""),
                    "features_file": feat_name,
                    "features_kb": round(feat_bytes / 1024.0, 1),
                    "breaks": t.get("breaks") or [],
                })
            except Exception:
                continue

    gpus: list[dict[str, Any]] = []
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu", "--format=csv,noheader,nounits"],
            text=True,
            timeout=3,
        )
        for line in out.strip().splitlines():
            parts = [x.strip() for x in line.split(",")]
            if len(parts) >= 6:
                gpus.append({
                    "index": int(parts[0]),
                    "name": parts[1],
                    "util_pct": int(parts[2]),
                    "mem_used_mb": int(parts[3]),
                    "mem_total_mb": int(parts[4]),
                    "temp_c": int(parts[5]),
                })
    except Exception:
        pass

    return {
        "clips": manifest.get("clips", []),
        "truth_fixtures": truths,
        "restoration_baselines": load_baselines(),
        "gpus": gpus,
        "plan_path": str(ROOT_DIR / "PLAN_ADVANCED_RESTORATION_LAB.md"),
    }


@app.post("/api/lab/mine-clips")
def lab_mine_challenge_clips(body: dict[str, Any]) -> dict[str, Any]:
    """Mine difficult challenge clips (combing, blocking, progressive traps, BUGs) from 1+ video files."""
    from vidclean_ai.testbench_miner import mine_challenge_clips

    paths = [str(p) for p in (body.get("video_paths") or []) if str(p).strip()]
    if not paths:
        raise HTTPException(status_code=400, detail="Provide at least one video path in video_paths")
    return mine_challenge_clips(
        video_paths=paths,
        clips_per_category=int(body.get("clips_per_category", 2)),
        clip_duration_sec=float(body.get("clip_duration_sec", 5.0)),
        sample_step_sec=float(body.get("sample_step_sec", 30.0)),
    )


@app.get("/api/lab/plugins")
def lab_list_plugins() -> dict[str, Any]:
    """List all discovered versioned GPU processor `.so` plugins, their compatibility rules, and optional param schemas."""
    from vidclean_ai.gpu_store import GpuVideoStore

    store = GpuVideoStore.instance()
    return {"plugins": store.list_plugins()}


@app.post("/api/lab/plugins/validate-chain")
def lab_validate_plugin_chain(body: dict[str, Any]) -> dict[str, Any]:
    """Validate an ordered processor plugin chain for category/version/ordering compatibility."""
    from vidclean_ai.gpu_store import GpuVideoStore

    chain = body.get("plugin_chain")
    if not isinstance(chain, list):
        raise HTTPException(status_code=400, detail="plugin_chain must be a list")
    store = GpuVideoStore.instance()
    return store.validate_plugin_chain(chain)


@app.post("/api/lab/evaluate")
def lab_evaluate_cuda_params(body: dict[str, Any]) -> dict[str, Any]:
    """Evaluate explicit CUDA processing parameters or a versioned plugin chain on a group source or mined testbench clip."""
    from vidclean_ai.testbench_miner import evaluate_video_with_params

    video_path = str(body.get("video_path") or "").strip()
    group_id = str(body.get("group_id") or "").strip()
    if not video_path and group_id:
        g = db.load_full_group_state(group_id)
        if not g or not (g.get("versions") or []):
            raise HTTPException(status_code=404, detail="Group or source video not found")
        video_path = g["versions"][0]["path"]
    if not _is_source_path_available(video_path):
        raise HTTPException(
            status_code=410,
            detail="Source video file is no longer available (memory stream was freed or file moved). Re-open or re-stream the file.",
        )

    plugin_chain = body.get("plugin_chain")
    if plugin_chain is not None and not isinstance(plugin_chain, list):
        raise HTTPException(status_code=400, detail="plugin_chain must be a list")

    # Enrich bug_removal / banner_removal steps with this group's approved bug_blueprint (if available) so
    # corner BUGs AND detected banner hints flow straight into Processing Lab A/B testing!
    if isinstance(plugin_chain, list) and group_id:
        bp_rep = db.get_diagnostic_report(group_id, "bug_blueprint")
        if bp_rep:
            from vidclean_ai.diagnostics import prepare_bug_hints_for_video
            enriched_chain = []
            for st in plugin_chain:
                st_c = dict(st)
                if st_c.get("id") in ("bug_removal", "banner_removal"):
                    p_c = dict(st_c.get("params") or {})
                    if not p_c.get("bug_hints"):
                        hints = prepare_bug_hints_for_video(
                            video_path, bug_blueprint=bp_rep, compute_gpu=int(body.get("gpu_id", 0)), db=db
                        )
                        # Also attach approved promo_banner hints from bug_blueprint so banner_removal works in Lab!
                        if st_c.get("id") == "banner_removal" or float(p_c.get("detect_banners", 1.0)) > 0.5:
                            bp_data = bp_rep.get("report") if isinstance(bp_rep.get("report"), dict) else bp_rep
                            banner_hints: list[dict[str, Any]] = []
                            for b_item in (bp_data.get("bugs") or []):
                                if b_item.get("review_status") == "rejected":
                                    continue
                                if b_item.get("classification") != "promo_banner":
                                    continue
                                hp = b_item.get("hint_paths") or {}
                                bb = b_item.get("bbox_px") or []
                                if len(bb) == 4 and hp.get("mask_path") and Path(str(hp["mask_path"])).exists():
                                    ivs = b_item.get("intervals") or []
                                    iv0 = ivs[0] if ivs and isinstance(ivs[0], dict) else {}
                                    bh_item = {
                                        "x": int(bb[0]),
                                        "y": int(bb[1]),
                                        "w": int(bb[2]),
                                        "h": int(bb[3]),
                                        "alpha": float(b_item.get("estimated_alpha", 0.92)),
                                        "deblendable": 0,
                                        "role": "banner",
                                        "template_kind": "banner_experimental",
                                        "mask_path": str(hp["mask_path"]),
                                        "gx_path": str(hp.get("gx_path") or ""),
                                        "gy_path": str(hp.get("gy_path") or ""),
                                        "s_path": "",
                                        "cy_path": "",
                                    }
                                    if iv0.get("start_sec") is not None and iv0.get("end_sec") is not None:
                                        bh_item["start_sec"] = float(iv0["start_sec"])
                                        bh_item["end_sec"] = float(iv0["end_sec"])
                                    if b_item.get("peak_sec") is not None:
                                        bh_item["peak_sec"] = float(b_item["peak_sec"])
                                    banner_hints.append(bh_item)
                                    hints.append(bh_item)
                            if st_c.get("id") == "banner_removal" and banner_hints and not p_c.get("banner_hints"):
                                p_c["banner_hints"] = banner_hints
                        if hints and st_c.get("id") == "bug_removal":
                            p_c["bug_hints"] = hints
                    st_c["params"] = p_c
                enriched_chain.append(st_c)
            plugin_chain = enriched_chain

    try:
        return evaluate_video_with_params(
            video_path=video_path,
            sample_sec=float(body.get("sample_sec", 120.0)),
            clip_duration_sec=float(body.get("clip_duration_sec", 3.5)),
            enable_decomb=bool(body.get("enable_decomb", True)),
            enable_deblock=bool(body.get("enable_deblock", True)),
            bitrate_kbps=int(body.get("bitrate_kbps", 14000)),
            gpu_id=int(body.get("gpu_id", 0)),
            passthrough=bool(body.get("passthrough", False)),
            plugin_chain=plugin_chain,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/api/commercial-fingerprints")
def list_commercial_fingerprints_endpoint(limit: int = 100) -> dict[str, Any]:
    """List stats, queue summary, and indexed spots in the Known Commercial Fingerprint DB."""
    return {
        "stats": db.get_commercial_fp_stats(),
        "queue": db.get_commercial_ai_queue_status(),
        "spots": db.list_commercial_fingerprints(limit=max(1, min(500, int(limit)))),
    }


@app.patch("/api/commercial-fingerprints/{ad_fp_id}/metadata")
def update_commercial_metadata_endpoint(ad_fp_id: str, body: dict[str, Any]) -> dict[str, Any]:
    """Update human or research metadata (brand, product, category, tagline, summary, network, etc.) on a commercial."""
    ok = db.update_commercial_metadata(ad_fp_id, **body)
    if not ok:
        raise HTTPException(status_code=404, detail="Commercial fingerprint not found or no valid fields supplied")
    return {"ok": True, "ad_fp_id": ad_fp_id}


@app.get("/api/commercial-airings")
def list_commercial_airings_endpoint(
    ad_fp_id: str | None = None,
    broadcast_date: str | None = None,
    network: str | None = None,
    limit: int = 200,
) -> dict[str, Any]:
    """Query individual recorded broadcast airings of commercials (for research & analytics)."""
    airings = db.list_commercial_airings(
        ad_fp_id=ad_fp_id,
        broadcast_date=broadcast_date,
        network=network,
        limit=max(1, min(2000, int(limit))),
    )
    return {"count": len(airings), "airings": airings}


@app.get("/api/commercial-ai-queue")
def get_commercial_ai_queue_endpoint() -> dict[str, Any]:
    """Inspect the idle-only AI commercial summarization queue and host idle status."""
    from vidclean_ai.commercial_ai_worker import is_machine_idle

    idle, reason = is_machine_idle(db)
    return {
        "queue": db.get_commercial_ai_queue_status(),
        "machine_idle": idle,
        "idle_reason": reason,
        "worker_status": _ad_ai_worker.last_status if _ad_ai_worker else "stopped",
        "worker_paused": _ad_ai_worker._paused if _ad_ai_worker else True,
    }


@app.post("/api/commercial-ai-queue/pause")
def pause_commercial_ai_queue_endpoint() -> dict[str, Any]:
    if _ad_ai_worker:
        _ad_ai_worker.set_paused(True)
    return {"ok": True, "paused": True}


@app.post("/api/commercial-ai-queue/resume")
def resume_commercial_ai_queue_endpoint() -> dict[str, Any]:
    if _ad_ai_worker:
        _ad_ai_worker.set_paused(False)
    return {"ok": True, "paused": False}


@app.post("/api/commercial-ai-queue/process-one")
def process_one_commercial_ai_endpoint(force: bool = False) -> dict[str, Any]:
    """Process one pending commercial from the AI summary queue (respects idle gate unless force=true)."""
    from vidclean_ai.commercial_ai_worker import process_one_queued_commercial

    return process_one_queued_commercial(db, force=force)


@app.get("/api/commercial-fingerprints/export")
def export_commercial_fingerprints_endpoint(compress: bool = True):
    """Export the commercial fingerprint DB as a portable, privacy-preserving `.vidclean-ads.json.gz` (or `.json`) pack."""
    from vidclean_ai.commercial_fingerprints import export_commercial_fingerprint_pack_bytes

    payload = export_commercial_fingerprint_pack_bytes(db, compress=compress)
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d")
    if compress:
        fname = f"vidclean-commercial-db-{stamp}.vidclean-ads.json.gz"
        return Response(
            content=payload,
            media_type="application/gzip",
            headers={"Content-Disposition": f'attachment; filename="{fname}"'},
        )
    fname = f"vidclean-commercial-db-{stamp}.vidclean-ads.json"
    return Response(
        content=payload,
        media_type="application/json",
        headers={"Content-Disposition": f'attachment; filename="{fname}"'},
    )


@app.post("/api/commercial-fingerprints/import")
async def import_commercial_fingerprints_endpoint(request: Request, source_tag: str = "imported_pack") -> dict[str, Any]:
    """Import and merge a portable `.vidclean-ads.json.gz` or `.json` commercial fingerprint pack (deduplicated)."""
    from vidclean_ai.commercial_fingerprints import import_commercial_fingerprint_pack

    raw = await request.body()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty fingerprint pack payload")
    try:
        return import_commercial_fingerprint_pack(raw, db, source_tag=source_tag)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to parse commercial fingerprint pack: {e}")


@app.post("/api/groups/{group_id}/index-commercial-fingerprints")
def index_group_commercial_fingerprints(group_id: str) -> dict[str, Any]:
    """Segment this group's human-verified commercial breaks into 10/15/20/30/45/60/90/120s spots and index their A/V fingerprints."""
    from vidclean_ai.commercial_fingerprints import index_verified_commercials

    g = db.load_full_group_state(group_id)
    if not g or not (g.get("versions") or []):
        raise HTTPException(status_code=404, detail="Group or source video not found")
    v0 = g["versions"][0]
    src_path = str(v0.get("path") or "")
    if not _is_source_path_available(src_path):
        raise HTTPException(
            status_code=410,
            detail="Source video file is no longer available (memory stream was freed or file moved).",
        )
    commercials = list(v0.get("commercials") or [])
    if not commercials:
        raise HTTPException(status_code=400, detail="No commercial breaks saved for this group yet")
    cuts_reviewed = bool(v0.get("cuts_reviewed_at"))
    verified_breaks = commercials if cuts_reviewed else [c for c in commercials if bool(c.get("human_verified"))]
    if not verified_breaks:
        raise HTTPException(
            status_code=400,
            detail="Only human-verified commercial cuts can generate new commercial fingerprints. Review and verify the cuts first.",
        )
    return index_verified_commercials(
        group_id,
        src_path,
        verified_breaks,
        db,
        show_title=str(g.get("title") or ""),
        enqueue_ai=True,
        cuts_reviewed=cuts_reviewed,
        require_human_verified=True,
    )


@app.delete("/api/commercial-fingerprints/{ad_fp_id}")
def delete_commercial_fingerprint_endpoint(ad_fp_id: str) -> dict[str, Any]:
    ok = db.delete_commercial_fingerprint(ad_fp_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Commercial fingerprint not found")
    return {"ok": True, "deleted": ad_fp_id, "stats": db.get_commercial_fp_stats()}


@app.delete("/api/commercial-fingerprints")
def clear_commercial_fingerprints_endpoint() -> dict[str, Any]:
    n = db.clear_commercial_fingerprints()
    return {"ok": True, "cleared_spots": n, "stats": db.get_commercial_fp_stats()}


@app.post("/api/system/release-vram")
def release_all_vram_endpoint() -> dict[str, Any]:
    """Release all GPU VRAM buffers (ingested source videos, raw Lab eval sessions, and live master streams)."""
    from vidclean_ai.gpu_store import GpuVideoStore

    store = GpuVideoStore.instance()
    stats = store.release_all_vram(keep_live_streams=False)
    gpus = _query_gpu_telemetry()
    return {
        "ok": True,
        **stats,
        "gpus": gpus,
    }


@app.get("/api/diagnostics/taps")
def list_diagnostic_tap_plugins() -> dict[str, Any]:
    """List all flexible Diagnostic Tap plugins (heatmap, bad-edge comb, color occupancy scope, 8x8 block, seam)."""
    from vidclean_ai.diagnostic_taps import get_diagnostic_tap_registry
    plugs = get_diagnostic_tap_registry().list_plugins()
    return {"count": len(plugs), "plugins": plugs}


@app.get("/api/lab/eval-session/{session_id}/tap/{tap_idx}/{frame_idx}.jpg")
def lab_get_eval_tap_frame(session_id: str, tap_idx: int, frame_idx: int, w: int = 1280):
    """Serve an exact uncompressed frame from ANY pipeline tap (0=Source .. N=Final, -1=Final) in GPU VRAM (Req #13)."""
    from vidclean_ai.testbench_miner import render_raw_eval_tap_jpeg

    jpg = render_raw_eval_tap_jpeg(session_id, tap_idx, frame_idx, max_w=max(320, min(1920, int(w))))
    if not jpg:
        raise HTTPException(status_code=404, detail="Raw VRAM tap frame not found")
    return Response(content=jpg, media_type="image/jpeg", headers={"Cache-Control": "public, max-age=300"})


@app.get("/api/lab/eval-session/{session_id}/diagnostic/{diag_id}/{frame_idx}.jpg")
def lab_get_eval_diagnostic_frame(
    session_id: str,
    diag_id: str,
    frame_idx: int,
    tap_a: int = 0,
    tap_b: int = -1,
    gain: float = 6.0,
    channel: str = "all",
    w: int = 1280,
):
    """Attach ANY Diagnostic Tap plugin to ANY (Tap A, Tap B) pair directly from GPU VRAM (<20ms, Req #14)."""
    from vidclean_ai.testbench_miner import render_raw_eval_diagnostic_jpeg

    try:
        res = render_raw_eval_diagnostic_jpeg(
            session_id,
            diag_id,
            frame_idx,
            tap_a=tap_a,
            tap_b=tap_b,
            params={"gain": gain, "channel": channel},
            max_w=max(320, min(1920, int(w))),
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    if res is None:
        raise HTTPException(status_code=404, detail="Raw VRAM diagnostic frame not found")
    jpg, metrics = res
    return Response(
        content=jpg,
        media_type="image/jpeg",
        headers={
            "Cache-Control": "public, max-age=60",
            "X-VidClean-Metrics": json.dumps(metrics),
        },
    )


@app.get("/api/lab/eval-session/{session_id}/frame/{which}/{frame_idx}.jpg")
def lab_get_eval_raw_frame(session_id: str, which: str, frame_idx: int, w: int = 1280):
    """Serve an exact uncompressed frame (orig, proc, diff, edges) directly from GPU VRAM (<4 ms, zero MP4!)."""
    from vidclean_ai.testbench_miner import render_raw_eval_frame_jpeg

    jpg = render_raw_eval_frame_jpeg(session_id, which, frame_idx, max_w=max(320, min(1920, int(w))))
    if not jpg:
        raise HTTPException(status_code=404, detail="Raw VRAM evaluation frame not found")
    return Response(content=jpg, media_type="image/jpeg", headers={"Cache-Control": "public, max-age=300"})


@app.get("/api/lab/eval-session/{session_id}/{which}.mp4")
def lab_get_eval_video(session_id: str, which: str, request: Request):
    """Stream a frame-exact synchronized evaluation loop video directly from GPU VRAM (zero disk!) or session cache."""
    from vidclean_ai.testbench_miner import get_eval_session_video, get_eval_session_vram_handle

    vram_hit = get_eval_session_vram_handle(session_id, which)
    if vram_hit is not None:
        handle, total_bytes = vram_hit
        store = GpuVideoStore.instance()
        if total_bytes > 0 and store.available:
            range_hdr = request.headers.get("range") or request.headers.get("Range")
            start = 0
            end = total_bytes - 1
            status_code = 200
            if range_hdr and range_hdr.startswith("bytes="):
                try:
                    spec = range_hdr[6:].split(",")[0].strip()
                    s_str, e_str = spec.split("-", 1)
                    if s_str:
                        start = int(s_str)
                    if e_str:
                        end = min(total_bytes - 1, int(e_str))
                    status_code = 206
                except Exception:
                    start, end, status_code = 0, total_bytes - 1, 200
            length = max(0, end - start + 1)

            def _vram_iter():
                pos = start
                rem = length
                chunk_sz = 1024 * 1024
                while rem > 0:
                    take = min(chunk_sz, rem)
                    data = store.read_buffer_at(handle, pos, take)
                    if not data:
                        break
                    yield data
                    pos += len(data)
                    rem -= len(data)

            headers = {
                "Accept-Ranges": "bytes",
                "Content-Length": str(length),
                "Cache-Control": "no-store",
            }
            if status_code == 206:
                headers["Content-Range"] = f"bytes {start}-{end}/{total_bytes}"
            return StreamingResponse(_vram_iter(), status_code=status_code, media_type="video/mp4", headers=headers)

    p = get_eval_session_video(session_id, which)
    if not p:
        raise HTTPException(status_code=404, detail="Evaluation video session not found")
    return FileResponse(p, media_type="video/mp4")


@app.post("/api/lab/accept-baseline")
def lab_accept_restoration_baseline(body: dict[str, Any]) -> dict[str, Any]:
    """Promote an evaluated CUDA restoration result to the accepted regression baseline."""
    from vidclean_ai.testbench_miner import accept_restoration_baseline

    eval_res = body.get("eval_result")
    if not isinstance(eval_res, dict):
        raise HTTPException(status_code=400, detail="Missing eval_result object")
    return accept_restoration_baseline(eval_res, note=str(body.get("note") or ""))


@app.post("/api/lab/run-regression")
def lab_run_comdetect_regression() -> dict[str, Any]:
    """Execute commercial detection + accepted restoration baseline pytest regression suites."""
    py_bin = ROOT_DIR / ".venv" / "bin" / "pytest"
    test_files = [str(ROOT_DIR / "tests" / "test_comdetect_regression.py")]
    rest_test = ROOT_DIR / "tests" / "test_restoration_regression.py"
    if rest_test.exists():
        test_files.append(str(rest_test))
    cmd = [str(py_bin) if py_bin.exists() else "pytest", "-v", *test_files]
    t0 = time.perf_counter()
    res = subprocess.run(cmd, cwd=str(ROOT_DIR), capture_output=True, text=True, check=False, timeout=180)
    return {
        "passed": res.returncode == 0,
        "returncode": res.returncode,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "stdout": res.stdout,
        "stderr": res.stderr,
    }


@app.get("/api/comdetect/plugins")
def list_comdetect_plugins(kind: str | None = None) -> dict[str, Any]:
    """List all dynamically discovered commercial detector and resolver plugins."""
    from vidclean_ai.comdetect_plugins import get_comdetect_registry

    reg = get_comdetect_registry()
    return {
        "plugins": reg.list_plugins(kind=kind),
        "reviewed_weights": db.compute_detector_weights_from_reviewed(),
    }


@app.post("/api/comdetect/plugins/reload")
def reload_comdetect_plugins() -> dict[str, Any]:
    """Hot-reload commercial detector & resolver plugins without rebuilding or restarting the server."""
    from vidclean_ai.comdetect_plugins import get_comdetect_registry

    reg = get_comdetect_registry()
    counts = reg.reload()
    return {"ok": True, "counts": counts, "plugins": reg.list_plugins()}


@app.get("/api/groups/{group_id}/comdetect-reports")
def get_group_comdetect_reports(group_id: str, detector: str | None = None) -> dict[str, Any]:
    """Inspect all persisted raw detector reports for a media group."""
    reports = db.load_comdetect_reports(group_id, detector=detector)
    by_detector: dict[str, int] = {}
    for r in reports:
        by_detector[r["detector"]] = by_detector.get(r["detector"], 0) + 1
    return {
        "group_id": group_id,
        "total_reports": len(reports),
        "by_detector": by_detector,
        "reports": reports,
    }


@app.get("/api/groups/{group_id}/stream-bugs")
def get_group_stream_bugs(group_id: str) -> dict[str, Any]:
    """Inspect the per-stream Known-BUG Table populated by the versioned shared BUG detection library."""
    from vidclean_ai.logo_detect import BUG_DETECT_LIB_VERSION

    bugs = db.load_stream_bugs(group_id)
    return {
        "group_id": group_id,
        "lib_version": BUG_DETECT_LIB_VERSION,
        "bug_count": len(bugs),
        "bugs": bugs,
    }


@app.post("/api/groups/{group_id}/re-resolve")
def re_resolve_group_commercials(group_id: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
    """
    Re-run any commercial adjudicator / resolver plugin (default `ad_resolver@3.0.0`) on a group's
    persisted detector reports in milliseconds WITHOUT rescanning the video!
    Optionally loads persisted `comdetect_features.json` for full automated rubric scoring and
    applies the newly adjudicated cuts when `apply_cuts=True`.
    """
    from vidclean_ai.comdetect_plugins import DetectorContext, DetectorReport, get_comdetect_registry
    from vidclean_ai.comdetect_plugins.feature_bus import StreamFeatures

    opts = body or {}
    g = db.load_full_group_state(group_id)
    if not g or not (g.get("versions") or []):
        raise HTTPException(status_code=404, detail="Media group not found")

    raw_reports = db.load_comdetect_reports(group_id)
    if not raw_reports:
        raise HTTPException(status_code=400, detail="No persisted detector reports for this group yet")

    enabled_detectors = opts.get("detectors")
    participating_break_detectors: list[str] | None = None
    if isinstance(enabled_detectors, list) and enabled_detectors:
        allowed = {str(d) for d in enabled_detectors}
        # Always retain atomic Stage-1 signal cutpoints for rubric boundary scoring
        sig_keep = {"ad_black_fade", "ad_audio_silence_ch", "ad_logo", "ad_aspect_cc", "ad_scene_cadence", "ad_fade_audio"}
        raw_reports = [r for r in raw_reports if r["detector"] in allowed or r["detector"] in sig_keep]
        participating_break_detectors = [d for d in enabled_detectors if d not in sig_keep and d != "ad_fingerprint"]

    v0 = g["versions"][0]
    dur = float((v0.get("stream") or {}).get("duration_sec") or 0.0)
    shared: dict[str, Any] = {}
    if participating_break_detectors is not None:
        shared["participating_break_detectors"] = participating_break_detectors

    # Hydrate cached StreamFeatures if present (instant rubric scoring with zero video decoding!)
    feat_path = Path(g["work_dir"]) / "comdetect_features.json"
    if feat_path.exists():
        try:
            shared["stream_features"] = StreamFeatures.from_file(feat_path)
            if dur <= 0.0:
                dur = float(shared["stream_features"].duration_sec)
        except Exception:
            pass

    ctx = DetectorContext(
        video_path=str(v0.get("path") or ""),
        duration_sec=dur,
        group_id=group_id,
        db=db,
        conservative_mode=bool(opts.get("conservative_mode", False)),
        shared=shared,
        params=dict(opts.get("resolver_params") or {}),
    )
    if isinstance(opts.get("detector_weights"), dict):
        ctx.shared["detector_weights"] = opts["detector_weights"]

    reg = get_comdetect_registry()
    resolved = reg.resolve_reports(
        [DetectorReport.from_dict(r) for r in raw_reports],
        ctx,
        resolver_id=str(opts.get("resolver_id", "ad_resolver")),
        resolver_version=str(opts.get("resolver_version", "latest")),
    )

    if bool(opts.get("apply_cuts", False)):
        comms = list(resolved.get("commercials") or [])
        segs = list(resolved.get("show_segments") or [])
        db.update_version_commercials(group_id, v0["version_id"], comms, segs)

    return {"group_id": group_id, **resolved}


@app.post("/api/groups/{group_id}/adjudicate-break")
def adjudicate_group_break(group_id: str, body: dict[str, Any]) -> dict[str, Any]:
    """
    Tier-3 Human Adjudication endpoint:
      - `action="accept_proposal"`: accept a competing detector's proposal (`detector`, `start_sec`, `end_sec`) on `break_id`
      - `action="accept_candidate"`: promote a rejected/pending single-detector candidate (`start_sec`, `end_sec`) into cuts
      - `action="reject"`: remove `break_id` as a false positive
      - `action="manual"`: set manual (`start_sec`, `end_sec`) on `break_id`
    Persists human verdict, updates SQLite detector accuracy weights, and auto-indexes verified fingerprints!
    """
    g = db.load_full_group_state(group_id)
    if not g or not (g.get("versions") or []):
        raise HTTPException(status_code=404, detail="Media group not found")

    v0 = g["versions"][0]
    dur = float((v0.get("stream") or {}).get("duration_sec") or 0.0)
    comms = [dict(c) for c in (v0.get("commercials") or [])]

    action = str(body.get("action") or "accept_proposal")
    break_id = str(body.get("break_id") or "")
    chosen_detector = str(body.get("detector") or "human")
    start_sec = body.get("start_sec")
    end_sec = body.get("end_sec")

    if action == "reject":
        comms = [c for c in comms if str(c.get("id")) != break_id]
    elif action == "accept_candidate":
        if start_sec is None or end_sec is None or float(end_sec) <= float(start_sec) + 1.0:
            raise HTTPException(status_code=400, detail="Valid start_sec < end_sec required")
        s_f, e_f = round(float(start_sec), 3), round(float(end_sec), 3)
        comms.append({
            "id": f"ad_{len(comms) + 1}",
            "start_sec": s_f,
            "end_sec": e_f,
            "duration_sec": round(e_f - s_f, 3),
            "confidence": 1.0,
            "origin": "human_adjudicated",
            "needs_review": False,
            "reviewed": True,
            "adjudication": {
                "method": "human_adjudicated",
                "verdict": "accepted",
                "chosen_detector": chosen_detector,
                "human_action_required": False,
                "resolution_rationale": f"Human promoted candidate from {chosen_detector} ({s_f:.2f}s -> {e_f:.2f}s)",
            },
            "reasoning": f"Human adjudicated ({chosen_detector})",
        })
    elif action in ("accept_proposal", "manual"):
        if start_sec is None or end_sec is None or float(end_sec) <= float(start_sec) + 1.0:
            raise HTTPException(status_code=400, detail="Valid start_sec < end_sec required")
        s_f, e_f = round(float(start_sec), 3), round(float(end_sec), 3)
        matched = False
        for c in comms:
            if str(c.get("id")) == break_id:
                c["start_sec"] = s_f
                c["end_sec"] = e_f
                c["duration_sec"] = round(e_f - s_f, 3)
                c["confidence"] = 1.0
                c["origin"] = "human_adjudicated"
                c["needs_review"] = False
                c["is_difficult_judgment"] = False
                c["reviewed"] = True
                adj = dict(c.get("adjudication") or {})
                adj["method"] = "human_adjudicated"
                adj["verdict"] = "accepted"
                adj["chosen_detector"] = chosen_detector
                adj["human_action_required"] = False
                adj["resolution_rationale"] = (
                    f"Human selected {chosen_detector} proposal ({s_f:.2f}s -> {e_f:.2f}s)"
                    if action == "accept_proposal"
                    else f"Human adjusted cut manually ({s_f:.2f}s -> {e_f:.2f}s)"
                )
                c["adjudication"] = adj
                c["reasoning"] = adj["resolution_rationale"]
                matched = True
                break
        if not matched:
            raise HTTPException(status_code=404, detail=f"Break not found: {break_id}")
    else:
        raise HTTPException(status_code=400, detail=f"Unsupported adjudication action: {action}")

    comms.sort(key=lambda x: float(x.get("start_sec", 0.0)))
    for i, c in enumerate(comms, start=1):
        c["id"] = f"ad_{i}"

    segs = []
    cur_t = 0.0
    for c in comms:
        cs, ce = float(c["start_sec"]), float(c["end_sec"])
        if cs > cur_t + 0.5:
            segs.append({"start_sec": round(cur_t, 3), "end_sec": round(cs, 3)})
        cur_t = max(cur_t, ce)
    if dur > cur_t + 0.5:
        segs.append({"start_sec": round(cur_t, 3), "end_sec": round(dur, 3)})

    db.update_version_commercials(group_id, v0["version_id"], comms, segs)

    # Record human adjudication into V2 resolver_decisions + recompute detector accuracy weights
    try:
        run_uid = db.create_pipeline_run(
            run_kind="human_adjudication",
            group_id=group_id,
            config_snapshot={"action": action, "break_id": break_id, "detector": chosen_detector},
        )
        db.save_resolver_decisions(
            run_uid=run_uid,
            group_id=group_id,
            resolver_id="human_adjudicator",
            resolver_version="1.0.0",
            commercials=comms,
        )
        db.finish_pipeline_run(run_uid, status="completed", summary={"action": action, "breaks": len(comms)})
    except Exception:
        pass

    # Policy: NEVER auto-index unreviewed commercial breaks when adjudicating a single break!
    # New commercial fingerprints are generated ONLY from explicitly human-verified cuts
    # (when the user clicks "Mark Cuts Reviewed" or "Index Commercial Fingerprints" on verified cuts).
    return {
        "ok": True,
        "group_id": group_id,
        "action": action,
        "commercials": comms,
        "reviewed_weights": db.compute_detector_weights_from_reviewed(),
    }


# ============================================================================
# VidClean V2 Comprehensive Database & Runtime Inspection API (Req #12)
# ============================================================================
@app.get("/api/inspect/summary")
def inspect_db_summary() -> dict[str, Any]:
    from vidclean_ai.db_inspector import VidCleanInspector
    return VidCleanInspector(db.db_path).get_summary()


@app.get("/api/inspect/runs")
def inspect_pipeline_runs(
    group_id: str | None = None,
    run_kind: str | None = None,
    limit: int = 30,
) -> dict[str, Any]:
    from vidclean_ai.db_inspector import VidCleanInspector
    runs = VidCleanInspector(db.db_path).list_runs(group_id=group_id, run_kind=run_kind, limit=limit)
    return {"count": len(runs), "runs": runs}


@app.get("/api/inspect/runs/diff")
def inspect_diff_runs(a: str, b: str) -> dict[str, Any]:
    from vidclean_ai.db_inspector import VidCleanInspector
    return VidCleanInspector(db.db_path).diff_runs(a, b)


@app.get("/api/inspect/runs/{run_uid}")
def inspect_pipeline_run_detail(run_uid: str) -> dict[str, Any]:
    from vidclean_ai.db_inspector import VidCleanInspector
    det = VidCleanInspector(db.db_path).get_run_detail(run_uid)
    if not det:
        raise HTTPException(status_code=404, detail=f"Pipeline run not found: {run_uid}")
    return det


@app.get("/api/inspect/groups/{group_id}/explain")
def inspect_explain_timestamp(
    group_id: str,
    at_sec: float,
    window_sec: float = 30.0,
    run_uid: str | None = None,
) -> dict[str, Any]:
    from vidclean_ai.db_inspector import VidCleanInspector
    return VidCleanInspector(db.db_path).explain_timestamp(
        group_id, at_sec=at_sec, window_sec=window_sec, run_uid=run_uid
    )


@app.get("/api/inspect/templates")
def inspect_stream_templates(stream_key: str | None = None, limit: int = 100) -> dict[str, Any]:
    from vidclean_ai.db_inspector import VidCleanInspector
    return VidCleanInspector(db.db_path).inspect_templates(stream_key=stream_key, limit=limit)


@app.post("/api/inspect/templates/{stream_key}/{template_index}/approval")
def set_template_approval(stream_key: str, template_index: int, body: dict[str, Any]) -> dict[str, Any]:
    approved = bool((body or {}).get("approved", True))
    ok = db.set_stream_template_approval(stream_key, template_index, approved)
    if not ok:
        raise HTTPException(status_code=404, detail="Template not found")
    return {"ok": True, "stream_key": stream_key, "template_index": template_index, "approved": approved}


@app.get("/api/inspect/vram")
def inspect_vram_state() -> dict[str, Any]:
    from vidclean_ai.db_inspector import VidCleanInspector
    return VidCleanInspector(db.db_path).inspect_vram()


@app.get("/api/inspect/semver-audit")
def inspect_semver_audit() -> dict[str, Any]:
    from vidclean_ai.semver_contract import audit_all_installed_plugins
    return audit_all_installed_plugins(db=db)


@app.post("/api/inspect/sql")
def inspect_readonly_sql(body: dict[str, Any]) -> dict[str, Any]:
    from vidclean_ai.db_inspector import VidCleanInspector
    sql = str((body or {}).get("sql") or "")
    limit = int((body or {}).get("limit") or 200)
    res = VidCleanInspector(db.db_path).execute_readonly_sql(sql, limit=limit)
    if "error" in res:
        raise HTTPException(status_code=400, detail=res["error"])
    return res


# === AI TRAINING SYSTEM (BUG/Banner Segmentation + Commercial Multi-Modal Refiner) ===

def _get_training_orchestrator():
    from vidclean_ai.training.orchestrator import AiTrainingOrchestrator
    return AiTrainingOrchestrator.instance(root_dir=ROOT_DIR, db=db)


@app.get("/api/training/status")
def get_training_status() -> dict[str, Any]:
    return _get_training_orchestrator().get_status()


@app.post("/api/training/start")
def start_training_pipeline(body: dict[str, Any] | None = None) -> dict[str, Any]:
    return _get_training_orchestrator().start(config=body or {})


@app.post("/api/training/stop")
def stop_training_pipeline() -> dict[str, Any]:
    return _get_training_orchestrator().stop()


@app.post("/api/training/restart")
def restart_training_pipeline(body: dict[str, Any] | None = None) -> dict[str, Any]:
    return _get_training_orchestrator().restart(config=body or {})


@app.post("/api/training/reprocess")
def reprocess_training_stage(body: dict[str, Any] | None = None) -> dict[str, Any]:
    b = body or {}
    stage = str(b.get("stage") or "all")
    cfg = b.get("config") if isinstance(b.get("config"), dict) else {}
    return _get_training_orchestrator().reprocess(stage=stage, config=cfg)


@app.post("/api/training/clear-cache")
def clear_training_corpus_cache() -> dict[str, Any]:
    return _get_training_orchestrator().clear_corpus_cache()


FRONTEND_LAB_DIST = ROOT_DIR / "frontend-lab" / "dist"
if FRONTEND_LAB_DIST.exists():
    @app.get("/lab")
    def redirect_lab_slash():
        return RedirectResponse(url="/lab/")

    app.mount("/lab", StaticFiles(directory=str(FRONTEND_LAB_DIST), html=True), name="frontend_lab")

FRONTEND_DIST = ROOT_DIR / "frontend" / "dist"
if FRONTEND_DIST.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIST), html=True), name="frontend")
