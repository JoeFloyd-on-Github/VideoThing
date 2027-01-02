"""
Lightweight SQLite (WAL-mode) Persistence & Crash-Recovery Database for VidClean.
Stores:
  - media_groups: workspace state, stage progress, assembly mode, error status
  - versions: immutable source file metadata + Stage 1/2 analysis, deinterlace diagnosis, commercials, lead-in/outro trims
  - defects: queryable per-version baked dropouts, freezes, combing bursts, and promo banners
  - decisions: every AI/aligner decision & Difficult Judgment with user resolution history
  - processing_runs: complete chronological audit log of every stage/action/duration/result + crash interruption recovery
  - artifacts: splice plans, EDLs, assembled masters, Lip-Sync Proof reports, restoration results, and sign-off records
"""

from __future__ import annotations

import datetime
import hashlib
import json
import os
import sqlite3
import uuid
import zlib
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(os.environ.get("VIDCLEAN_ROOT", Path(__file__).resolve().parents[2]))
DEFAULT_DB_PATH = _REPO_ROOT / "data" / "vidclean.db"


def _now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def fast_file_fingerprint(path: str | Path) -> tuple[int, str]:
    """Compute (size_bytes, sha256 of first 64KB + last 64KB) for instant file-change verification."""
    p = Path(path)
    size = p.stat().st_size
    h = hashlib.sha256()
    h.update(str(size).encode())
    with open(p, "rb") as f:
        h.update(f.read(65536))
        if size > 65536:
            f.seek(max(0, size - 65536))
            h.update(f.read(65536))
    return size, h.hexdigest()[:24]


REVIEW_KEYS = ("human_verified", "reviewed_by", "reviewed_at", "reviewed_start_sec", "reviewed_end_sec")


def _same_span(cut: dict[str, Any], start: Any, end: Any) -> bool:
    if start is None or end is None:
        return False
    return (abs(float(cut.get("start_sec") or 0.0) - float(start)) <= 0.05
            and abs(float(cut.get("end_sec") or 0.0) - float(end)) <= 0.05)


def mark_break_reviewed(cut: dict[str, Any], by: str = "human", at: str | None = None) -> None:
    """Record that a person has checked this cut's marks as they stand now."""
    cut["human_verified"] = True
    cut["reviewed_by"] = by
    cut["reviewed_at"] = at or _now_iso()
    cut["reviewed_start_sec"] = float(cut.get("start_sec") or 0.0)
    cut["reviewed_end_sec"] = float(cut.get("end_sec") or 0.0)


def reviewed_breaks(new: list[dict[str, Any]], old: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """A cut counts as reviewed only while its marks are the ones a person looked at."""
    checked = [c for c in old if isinstance(c, dict) and c.get("human_verified")]
    out = []
    for cut in new or []:
        cut = dict(cut)
        if cut.get("human_verified") and not _same_span(cut, cut.get("reviewed_start_sec"), cut.get("reviewed_end_sec")):
            for key in REVIEW_KEYS:
                cut.pop(key, None)
        if not cut.get("human_verified"):
            prior = next((o for o in checked if _same_span(cut, o.get("reviewed_start_sec"), o.get("reviewed_end_sec"))), None)
            if prior:
                cut.update({k: prior[k] for k in REVIEW_KEYS if k in prior})
        out.append(cut)
    return out


def _marks(cuts: list[dict[str, Any]]) -> list[tuple[float, float]]:
    return sorted((round(float(c.get("start_sec") or 0.0), 1), round(float(c.get("end_sec") or 0.0), 1)) for c in cuts)


class VidCleanDB:
    def __init__(self, db_path: str | Path = DEFAULT_DB_PATH):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS media_groups (
                    group_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    work_dir TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'DISCOVERED',
                    current_stage TEXT NOT NULL DEFAULT 'init',
                    progress_pct REAL NOT NULL DEFAULT 0.0,
                    assembly_mode TEXT NOT NULL DEFAULT 'edl_direct_render',
                    base_version_id TEXT,
                    ollama_online INTEGER NOT NULL DEFAULT 0,
                    compute_backend TEXT NOT NULL DEFAULT 'cpu_cpp20',
                    last_error TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS comdetect_reports (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    group_id TEXT NOT NULL,
                    detector TEXT NOT NULL,
                    version TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    start_sec REAL NOT NULL,
                    end_sec REAL NOT NULL,
                    says TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    edge_error_sec REAL NOT NULL DEFAULT 4.0,
                    evidence_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (group_id) REFERENCES media_groups(group_id) ON DELETE CASCADE
                );
                CREATE INDEX IF NOT EXISTS idx_comdetect_reports_group ON comdetect_reports(group_id, detector);

                CREATE TABLE IF NOT EXISTS stream_bugs (
                    stream_key TEXT NOT NULL,
                    bug_index INTEGER NOT NULL,
                    lib_version TEXT NOT NULL,
                    x INTEGER NOT NULL,
                    y INTEGER NOT NULL,
                    w INTEGER NOT NULL,
                    h INTEGER NOT NULL,
                    alpha REAL NOT NULL DEFAULT 0.65,
                    deblendable INTEGER NOT NULL DEFAULT 0,
                    coverage_frac REAL NOT NULL DEFAULT 0.0,
                    hint_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (stream_key, bug_index)
                );
                CREATE INDEX IF NOT EXISTS idx_stream_bugs_key ON stream_bugs(stream_key, lib_version);

                CREATE TABLE IF NOT EXISTS versions (
                    group_id TEXT NOT NULL,
                    version_id TEXT NOT NULL,
                    label TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    file_path TEXT NOT NULL,
                    file_size_bytes INTEGER NOT NULL DEFAULT 0,
                    file_fingerprint TEXT NOT NULL DEFAULT '',
                    scan_status TEXT NOT NULL DEFAULT 'pending',
                    analysis_file_path TEXT,
                    stream_json TEXT,
                    deinterlace_json TEXT,
                    quality_json TEXT,
                    static_bugs_json TEXT,
                    program_boundaries_json TEXT,
                    commercials_json TEXT,
                    show_segments_json TEXT,
                    timeline_preview_json TEXT,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (group_id, version_id),
                    FOREIGN KEY (group_id) REFERENCES media_groups(group_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS defects (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    group_id TEXT NOT NULL,
                    version_id TEXT NOT NULL,
                    defect_type TEXT NOT NULL,
                    start_sec REAL NOT NULL,
                    end_sec REAL NOT NULL,
                    severity REAL NOT NULL,
                    region TEXT NOT NULL,
                    details TEXT NOT NULL,
                    thumbnail TEXT,
                    vlm_check_json TEXT,
                    FOREIGN KEY (group_id, version_id) REFERENCES versions(group_id, version_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS decisions (
                    group_id TEXT NOT NULL,
                    decision_id TEXT NOT NULL,
                    version_id TEXT,
                    version_label TEXT,
                    category TEXT NOT NULL,
                    timestamp_sec REAL NOT NULL,
                    end_sec REAL NOT NULL,
                    severity TEXT NOT NULL,
                    title TEXT NOT NULL,
                    reasoning TEXT NOT NULL,
                    engine TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    recommended_action TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending',
                    nudge_sec REAL NOT NULL DEFAULT 0.0,
                    reviewer_note TEXT DEFAULT '',
                    thumbnail TEXT,
                    compare_thumbnail TEXT,
                    base_label TEXT,
                    donor_label TEXT,
                    created_at TEXT NOT NULL,
                    resolved_at TEXT,
                    PRIMARY KEY (group_id, decision_id),
                    FOREIGN KEY (group_id) REFERENCES media_groups(group_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS processing_runs (
                    run_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    group_id TEXT NOT NULL,
                    stage TEXT NOT NULL,
                    target_ref TEXT NOT NULL,
                    action_summary TEXT NOT NULL,
                    status TEXT NOT NULL,
                    resumed_from_cache INTEGER NOT NULL DEFAULT 0,
                    started_at TEXT NOT NULL,
                    finished_at TEXT,
                    duration_sec REAL,
                    metrics_json TEXT,
                    error_text TEXT,
                    FOREIGN KEY (group_id) REFERENCES media_groups(group_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS artifacts (
                    group_id TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    file_path TEXT,
                    metadata_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (group_id, kind),
                    FOREIGN KEY (group_id) REFERENCES media_groups(group_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS video_fingerprints (
                    stream_uid TEXT PRIMARY KEY,
                    group_id TEXT NOT NULL,
                    role TEXT NOT NULL DEFAULT 'source',
                    content_fp TEXT NOT NULL DEFAULT '',
                    video_phashes_json TEXT NOT NULL DEFAULT '[]',
                    audio_fp TEXT NOT NULL DEFAULT '',
                    parent_stream_uid TEXT,
                    duration_sec REAL NOT NULL DEFAULT 0.0,
                    width INTEGER NOT NULL DEFAULT 0,
                    height INTEGER NOT NULL DEFAULT 0,
                    video_codec TEXT NOT NULL DEFAULT '',
                    audio_codec TEXT NOT NULL DEFAULT '',
                    file_size_bytes INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_vfp_group ON video_fingerprints(group_id);
                CREATE INDEX IF NOT EXISTS idx_vfp_content ON video_fingerprints(content_fp);

                CREATE TABLE IF NOT EXISTS diagnostic_reports (
                    group_id TEXT NOT NULL,
                    report_type TEXT NOT NULL,
                    stream_uid TEXT NOT NULL DEFAULT '',
                    schema_version INTEGER NOT NULL DEFAULT 1,
                    summary_json TEXT NOT NULL,
                    report_json TEXT NOT NULL,
                    file_path TEXT,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (group_id, report_type),
                    FOREIGN KEY (group_id) REFERENCES media_groups(group_id) ON DELETE CASCADE
                );
                CREATE INDEX IF NOT EXISTS idx_diag_stream_uid ON diagnostic_reports(stream_uid);

                CREATE TABLE IF NOT EXISTS commercial_fingerprints (
                    ad_fp_id TEXT PRIMARY KEY,
                    source_group_id TEXT NOT NULL,
                    source_break_idx INTEGER NOT NULL DEFAULT 0,
                    duration_sec REAL NOT NULL,
                    start_in_source_sec REAL NOT NULL,
                    end_in_source_sec REAL NOT NULL,
                    boundary_kind TEXT NOT NULL DEFAULT 'middle',
                    landmark_count INTEGER NOT NULL DEFAULT 0,
                    seen_count INTEGER NOT NULL DEFAULT 1,
                    match_count INTEGER NOT NULL DEFAULT 0,
                    label TEXT NOT NULL DEFAULT '',
                    chromaprint TEXT NOT NULL DEFAULT '',
                    video_hashes_json TEXT NOT NULL DEFAULT '[]',
                    brand TEXT NOT NULL DEFAULT '',
                    product TEXT NOT NULL DEFAULT '',
                    category TEXT NOT NULL DEFAULT '',
                    tagline TEXT NOT NULL DEFAULT '',
                    summary TEXT NOT NULL DEFAULT '',
                    transcript TEXT NOT NULL DEFAULT '',
                    visual_notes TEXT NOT NULL DEFAULT '',
                    network TEXT NOT NULL DEFAULT '',
                    first_aired_date TEXT NOT NULL DEFAULT '',
                    last_aired_date TEXT NOT NULL DEFAULT '',
                    is_promo INTEGER NOT NULL DEFAULT 0,
                    is_local_ad INTEGER NOT NULL DEFAULT 0,
                    ai_status TEXT NOT NULL DEFAULT 'unprocessed',
                    ai_model TEXT NOT NULL DEFAULT '',
                    ai_updated_at TEXT NOT NULL DEFAULT '',
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_comm_fp_group ON commercial_fingerprints(source_group_id);

                CREATE TABLE IF NOT EXISTS commercial_fp_hashes (
                    hash_int INTEGER NOT NULL,
                    ad_fp_id TEXT NOT NULL,
                    offset_bin INTEGER NOT NULL,
                    zone TEXT NOT NULL DEFAULT 'mid',
                    FOREIGN KEY (ad_fp_id) REFERENCES commercial_fingerprints(ad_fp_id) ON DELETE CASCADE
                );
                CREATE INDEX IF NOT EXISTS idx_comm_fp_hash ON commercial_fp_hashes(hash_int);
                CREATE INDEX IF NOT EXISTS idx_comm_fp_hash_cover ON commercial_fp_hashes(hash_int, ad_fp_id, offset_bin, zone);
                CREATE INDEX IF NOT EXISTS idx_comm_fp_ad ON commercial_fp_hashes(ad_fp_id);

                CREATE TABLE IF NOT EXISTS commercial_airings (
                    airing_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ad_fp_id TEXT NOT NULL,
                    group_id TEXT NOT NULL DEFAULT '',
                    show_title TEXT NOT NULL DEFAULT '',
                    network TEXT NOT NULL DEFAULT '',
                    broadcast_date TEXT NOT NULL DEFAULT '',
                    stream_uid TEXT NOT NULL DEFAULT '',
                    break_idx INTEGER NOT NULL DEFAULT 0,
                    start_sec REAL NOT NULL,
                    end_sec REAL NOT NULL,
                    duration_sec REAL NOT NULL,
                    match_mode TEXT NOT NULL DEFAULT 'indexed',
                    confidence REAL NOT NULL DEFAULT 1.0,
                    video_hamming REAL,
                    detected_at TEXT NOT NULL,
                    FOREIGN KEY (ad_fp_id) REFERENCES commercial_fingerprints(ad_fp_id) ON DELETE CASCADE
                );
                CREATE INDEX IF NOT EXISTS idx_comm_air_ad ON commercial_airings(ad_fp_id);
                CREATE INDEX IF NOT EXISTS idx_comm_air_date ON commercial_airings(broadcast_date);
                CREATE INDEX IF NOT EXISTS idx_comm_air_group ON commercial_airings(group_id);

                CREATE TABLE IF NOT EXISTS commercial_ai_queue (
                    ad_fp_id TEXT PRIMARY KEY,
                    clip_path TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending',
                    priority INTEGER NOT NULL DEFAULT 0,
                    attempts INTEGER NOT NULL DEFAULT 0,
                    last_error TEXT NOT NULL DEFAULT '',
                    enqueued_at TEXT NOT NULL,
                    started_at TEXT NOT NULL DEFAULT '',
                    finished_at TEXT NOT NULL DEFAULT '',
                    FOREIGN KEY (ad_fp_id) REFERENCES commercial_fingerprints(ad_fp_id) ON DELETE CASCADE
                );
                CREATE INDEX IF NOT EXISTS idx_comm_aiq_status ON commercial_ai_queue(status, priority DESC, enqueued_at ASC);

                -- ================================================================
                -- VidClean V2 Normalized Control & Metadata Plane
                -- ================================================================
                CREATE TABLE IF NOT EXISTS plugin_catalog (
                    plugin_key TEXT PRIMARY KEY,
                    family TEXT NOT NULL,
                    plugin_id TEXT NOT NULL,
                    version TEXT NOT NULL,
                    major_version INTEGER NOT NULL DEFAULT 1,
                    abi_version INTEGER NOT NULL DEFAULT 1,
                    display_name TEXT NOT NULL DEFAULT '',
                    category TEXT NOT NULL DEFAULT '',
                    description TEXT NOT NULL DEFAULT '',
                    params_schema_json TEXT NOT NULL DEFAULT '[]',
                    compatibility_json TEXT NOT NULL DEFAULT '{}',
                    source_path TEXT NOT NULL DEFAULT '',
                    enabled INTEGER NOT NULL DEFAULT 1,
                    updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_plugin_catalog_family ON plugin_catalog(family, plugin_id, major_version);

                CREATE TABLE IF NOT EXISTS pipeline_runs (
                    run_uid TEXT PRIMARY KEY,
                    group_id TEXT NOT NULL DEFAULT '',
                    run_kind TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'running',
                    config_snapshot_json TEXT NOT NULL DEFAULT '{}',
                    gpu_id INTEGER NOT NULL DEFAULT 0,
                    duration_sec REAL,
                    summary_json TEXT NOT NULL DEFAULT '{}',
                    error_text TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    finished_at TEXT NOT NULL DEFAULT ''
                );
                CREATE INDEX IF NOT EXISTS idx_pipeline_runs_group ON pipeline_runs(group_id, created_at DESC);
                CREATE INDEX IF NOT EXISTS idx_pipeline_runs_kind ON pipeline_runs(run_kind, created_at DESC);

                CREATE TABLE IF NOT EXISTS run_plugin_invocations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_uid TEXT NOT NULL,
                    stage_index INTEGER NOT NULL DEFAULT 0,
                    plugin_family TEXT NOT NULL,
                    plugin_id TEXT NOT NULL,
                    plugin_version TEXT NOT NULL,
                    params_json TEXT NOT NULL DEFAULT '{}',
                    status TEXT NOT NULL DEFAULT 'completed',
                    elapsed_ms REAL NOT NULL DEFAULT 0.0,
                    fps REAL NOT NULL DEFAULT 0.0,
                    vram_mb_peak REAL NOT NULL DEFAULT 0.0,
                    pixels_modified INTEGER NOT NULL DEFAULT 0,
                    summary_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (run_uid) REFERENCES pipeline_runs(run_uid) ON DELETE CASCADE
                );
                CREATE INDEX IF NOT EXISTS idx_rpi_run ON run_plugin_invocations(run_uid, stage_index);
                CREATE INDEX IF NOT EXISTS idx_rpi_plugin ON run_plugin_invocations(plugin_id, plugin_version);

                CREATE TABLE IF NOT EXISTS detector_evidence (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_uid TEXT NOT NULL DEFAULT '',
                    group_id TEXT NOT NULL,
                    detector_id TEXT NOT NULL,
                    detector_version TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    start_sec REAL NOT NULL,
                    end_sec REAL NOT NULL,
                    says TEXT NOT NULL,
                    score REAL NOT NULL DEFAULT 0.0,
                    confidence REAL NOT NULL DEFAULT 0.5,
                    edge_error_sec REAL NOT NULL DEFAULT 4.0,
                    evidence_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_det_ev_group_time ON detector_evidence(group_id, start_sec, end_sec);
                CREATE INDEX IF NOT EXISTS idx_det_ev_run ON detector_evidence(run_uid, detector_id);

                CREATE TABLE IF NOT EXISTS resolver_decisions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_uid TEXT NOT NULL DEFAULT '',
                    group_id TEXT NOT NULL,
                    resolver_id TEXT NOT NULL,
                    resolver_version TEXT NOT NULL,
                    break_index INTEGER NOT NULL DEFAULT 0,
                    start_sec REAL NOT NULL,
                    end_sec REAL NOT NULL,
                    duration_sec REAL NOT NULL,
                    confidence REAL NOT NULL DEFAULT 0.5,
                    needs_review INTEGER NOT NULL DEFAULT 0,
                    start_pinned_by TEXT NOT NULL DEFAULT '',
                    end_pinned_by TEXT NOT NULL DEFAULT '',
                    fp_match_ids_json TEXT NOT NULL DEFAULT '[]',
                    score_breakdown_json TEXT NOT NULL DEFAULT '{}',
                    human_verified INTEGER NOT NULL DEFAULT 0,
                    human_start_sec REAL,
                    human_end_sec REAL,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_res_dec_run ON resolver_decisions(run_uid, break_index);
                CREATE INDEX IF NOT EXISTS idx_res_dec_group ON resolver_decisions(group_id, created_at DESC);

                CREATE TABLE IF NOT EXISTS stream_templates (
                    stream_key TEXT NOT NULL,
                    template_index INTEGER NOT NULL,
                    template_kind TEXT NOT NULL DEFAULT 'corner_bug',
                    detector_version TEXT NOT NULL DEFAULT '1.2.0',
                    x INTEGER NOT NULL,
                    y INTEGER NOT NULL,
                    w INTEGER NOT NULL,
                    h INTEGER NOT NULL,
                    alpha REAL NOT NULL DEFAULT 0.65,
                    deblendable INTEGER NOT NULL DEFAULT 0,
                    coverage_frac REAL NOT NULL DEFAULT 0.0,
                    approved INTEGER NOT NULL DEFAULT 1,
                    mask_blob BLOB,
                    gx_blob BLOB,
                    gy_blob BLOB,
                    alpha_s_blob BLOB,
                    alpha_cy_blob BLOB,
                    meta_json TEXT NOT NULL DEFAULT '{}',
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (stream_key, template_index)
                );
                CREATE INDEX IF NOT EXISTS idx_stream_tpl_key ON stream_templates(stream_key, approved, template_kind);

                CREATE TABLE IF NOT EXISTS tap_metrics (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_uid TEXT NOT NULL,
                    tap_a_index INTEGER NOT NULL DEFAULT 0,
                    tap_b_index INTEGER NOT NULL DEFAULT 0,
                    tap_a_label TEXT NOT NULL DEFAULT 'Tap 0: Source',
                    tap_b_label TEXT NOT NULL DEFAULT 'Tap N: Final',
                    diagnostic_plugin_id TEXT NOT NULL DEFAULT '',
                    sample_sec REAL NOT NULL DEFAULT 0.0,
                    ssim REAL,
                    psnr REAL,
                    sharpness_pct REAL,
                    bad_edge_pct REAL,
                    block_ratio REAL,
                    seam_score REAL,
                    payload_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (run_uid) REFERENCES pipeline_runs(run_uid) ON DELETE CASCADE
                );
                CREATE INDEX IF NOT EXISTS idx_tap_metrics_run ON tap_metrics(run_uid, tap_a_index, tap_b_index);
                """
            )
            conn.execute("PRAGMA user_version = 2;")
            # Safe schema migration for existing DBs
            cols = {r[1] for r in conn.execute("PRAGMA table_info(commercial_fingerprints)").fetchall()}
            migrations = [
                ("chromaprint", "TEXT NOT NULL DEFAULT ''"),
                ("video_hashes_json", "TEXT NOT NULL DEFAULT '[]'"),
                ("brand", "TEXT NOT NULL DEFAULT ''"),
                ("product", "TEXT NOT NULL DEFAULT ''"),
                ("category", "TEXT NOT NULL DEFAULT ''"),
                ("tagline", "TEXT NOT NULL DEFAULT ''"),
                ("summary", "TEXT NOT NULL DEFAULT ''"),
                ("transcript", "TEXT NOT NULL DEFAULT ''"),
                ("visual_notes", "TEXT NOT NULL DEFAULT ''"),
                ("network", "TEXT NOT NULL DEFAULT ''"),
                ("first_aired_date", "TEXT NOT NULL DEFAULT ''"),
                ("last_aired_date", "TEXT NOT NULL DEFAULT ''"),
                ("is_promo", "INTEGER NOT NULL DEFAULT 0"),
                ("is_local_ad", "INTEGER NOT NULL DEFAULT 0"),
                ("ai_status", "TEXT NOT NULL DEFAULT 'unprocessed'"),
                ("ai_model", "TEXT NOT NULL DEFAULT ''"),
                ("ai_updated_at", "TEXT NOT NULL DEFAULT ''"),
                ("metadata_json", "TEXT NOT NULL DEFAULT '{}'"),
            ]
            for col_name, col_def in migrations:
                if col_name not in cols:
                    conn.execute(f"ALTER TABLE commercial_fingerprints ADD COLUMN {col_name} {col_def}")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_comm_fp_brand ON commercial_fingerprints(brand)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_comm_fp_category ON commercial_fingerprints(category)")
            # Human review marks for ad cuts. Everything starts unreviewed.
            for table, col_name, col_def in (
                ("versions", "cuts_reviewed_at", "TEXT NOT NULL DEFAULT ''"),
                ("versions", "cuts_reviewed_by", "TEXT NOT NULL DEFAULT ''"),
                ("commercial_airings", "reviewed", "INTEGER NOT NULL DEFAULT 0"),
                ("commercial_fingerprints", "reviewed", "INTEGER NOT NULL DEFAULT 0"),
            ):
                if col_name not in {r[1] for r in conn.execute(f"PRAGMA table_info({table})")}:
                    conn.execute(f"ALTER TABLE {table} ADD COLUMN {col_name} {col_def}")

    # === Crash / Interruption Recovery Helpers ===
    def mark_interrupted_runs(self, group_id: str | None = None) -> int:
        """Mark any leftover 'running' rows from an abrupt crash/kill as 'interrupted'."""
        now = _now_iso()
        with self._connect() as conn:
            if group_id:
                cur = conn.execute(
                    """
                    UPDATE processing_runs
                    SET status = 'interrupted', finished_at = ?, error_text = COALESCE(error_text, 'Process interrupted before completion')
                    WHERE group_id = ? AND status = 'running'
                    """,
                    (now, group_id),
                )
            else:
                cur = conn.execute(
                    """
                    UPDATE processing_runs
                    SET status = 'interrupted', finished_at = ?, error_text = COALESCE(error_text, 'Process interrupted before completion')
                    WHERE status = 'running'
                    """,
                    (now,),
                )
                # Also recover any commercial AI queue jobs stranded in 'running' across a server restart
                conn.execute(
                    "UPDATE commercial_ai_queue SET status = 'pending', started_at = '' WHERE status = 'running'"
                )
                conn.execute(
                    "UPDATE commercial_fingerprints SET ai_status = 'queued', updated_at = ? WHERE ai_status = 'running'",
                    (now,),
                )
            return cur.rowcount

    def start_run(self, group_id: str, stage: str, target_ref: str, action_summary: str) -> int:
        now = _now_iso()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO processing_runs (group_id, stage, target_ref, action_summary, status, started_at)
                VALUES (?, ?, ?, ?, 'running', ?)
                """,
                (group_id, stage, target_ref, action_summary, now),
            )
            return int(cur.lastrowid)

    def finish_run(
        self,
        run_id: int,
        status: str = "completed",
        metrics: dict[str, Any] | None = None,
        error_text: str | None = None,
        resumed_from_cache: bool = False,
    ) -> None:
        now = _now_iso()
        with self._connect() as conn:
            row = conn.execute("SELECT started_at FROM processing_runs WHERE run_id = ?", (run_id,)).fetchone()
            dur = None
            if row and row["started_at"]:
                try:
                    t0 = datetime.datetime.fromisoformat(row["started_at"])
                    t1 = datetime.datetime.fromisoformat(now)
                    dur = round((t1 - t0).total_seconds(), 3)
                except Exception:
                    dur = None
            conn.execute(
                """
                UPDATE processing_runs
                SET status = ?, finished_at = ?, duration_sec = ?, metrics_json = ?, error_text = ?, resumed_from_cache = ?
                WHERE run_id = ?
                """,
                (
                    status,
                    now,
                    dur,
                    json.dumps(metrics) if metrics is not None else None,
                    error_text,
                    1 if resumed_from_cache else 0,
                    run_id,
                ),
            )

    def log_cached_skip(self, group_id: str, stage: str, target_ref: str, summary: str, metrics: dict[str, Any] | None = None) -> None:
        now = _now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO processing_runs
                    (group_id, stage, target_ref, action_summary, status, resumed_from_cache, started_at, finished_at, duration_sec, metrics_json)
                VALUES (?, ?, ?, ?, 'completed', 1, ?, ?, 0.0, ?)
                """,
                (group_id, stage, target_ref, summary, now, now, json.dumps(metrics) if metrics else None),
            )

    # === Media Group & Version Checkpoints ===
    def upsert_group(
        self,
        group_id: str,
        title: str,
        work_dir: str,
        status: str = "DISCOVERED",
        current_stage: str = "init",
        progress_pct: float = 0.0,
        assembly_mode: str = "edl_direct_render",
        ollama_online: bool = False,
        compute_backend: str = "cpu_cpp20",
        base_version_id: str | None = None,
        last_error: str | None = None,
    ) -> None:
        now = _now_iso()
        with self._connect() as conn:
            existing = conn.execute("SELECT created_at FROM media_groups WHERE group_id = ?", (group_id,)).fetchone()
            created = existing["created_at"] if existing else now
            conn.execute(
                """
                INSERT INTO media_groups (
                    group_id, title, work_dir, status, current_stage, progress_pct,
                    assembly_mode, base_version_id, ollama_online, compute_backend,
                    last_error, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(group_id) DO UPDATE SET
                    title = excluded.title,
                    work_dir = excluded.work_dir,
                    status = excluded.status,
                    current_stage = excluded.current_stage,
                    progress_pct = excluded.progress_pct,
                    assembly_mode = excluded.assembly_mode,
                    base_version_id = COALESCE(excluded.base_version_id, media_groups.base_version_id),
                    ollama_online = excluded.ollama_online,
                    compute_backend = excluded.compute_backend,
                    last_error = excluded.last_error,
                    updated_at = excluded.updated_at
                """,
                (
                    group_id, title, work_dir, status, current_stage, progress_pct,
                    assembly_mode, base_version_id, 1 if ollama_online else 0,
                    compute_backend, last_error, created, now,
                ),
            )

    def update_group_status(
        self,
        group_id: str,
        status: str,
        current_stage: str | None = None,
        progress_pct: float | None = None,
        base_version_id: str | None = None,
        last_error: str | None = None,
    ) -> None:
        now = _now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE media_groups
                SET status = ?,
                    current_stage = COALESCE(?, current_stage),
                    progress_pct = COALESCE(?, progress_pct),
                    base_version_id = COALESCE(?, base_version_id),
                    last_error = ?,
                    updated_at = ?
                WHERE group_id = ?
                """,
                (status, current_stage, progress_pct, base_version_id, last_error, now, group_id),
            )

    def get_version_checkpoint(self, group_id: str, version_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM versions WHERE group_id = ? AND version_id = ?",
                (group_id, version_id),
            ).fetchone()
            return dict(row) if row else None

    def register_pending_version(
        self,
        group_id: str,
        version_id: str,
        label: str,
        filename: str,
        file_path: str,
        file_size: int = 0,
        fingerprint: str = "",
    ) -> None:
        """Register a pending source file in SQLite before scanning starts so cancelled groups remain resumable."""
        now = _now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO versions (
                    group_id, version_id, label, filename, file_path, file_size_bytes, file_fingerprint,
                    scan_status, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 'pending', ?)
                ON CONFLICT(group_id, version_id) DO NOTHING
                """,
                (group_id, version_id, label, filename, file_path, file_size, fingerprint, now),
            )
            conn.commit()

    def save_version_stage1(
        self,
        group_id: str,
        version_id: str,
        label: str,
        filename: str,
        file_path: str,
        file_size: int,
        fingerprint: str,
        analysis_file_path: str,
        analysis: dict[str, Any],
    ) -> None:
        """Checkpoint Stage 1 scan immediately so stopping during Stage 2 resumes directly at Stage 2."""
        now = _now_iso()
        tl = analysis.get("timeline", [])
        tl_thin = tl[:: max(1, len(tl) // 120)] if tl else []
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO versions (
                    group_id, version_id, label, filename, file_path, file_size_bytes, file_fingerprint,
                    scan_status, analysis_file_path, stream_json, deinterlace_json, quality_json,
                    static_bugs_json, timeline_preview_json, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 'stage1_done', ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(group_id, version_id) DO UPDATE SET
                    label = excluded.label,
                    filename = excluded.filename,
                    file_path = excluded.file_path,
                    file_size_bytes = excluded.file_size_bytes,
                    file_fingerprint = excluded.file_fingerprint,
                    scan_status = 'stage1_done',
                    analysis_file_path = excluded.analysis_file_path,
                    stream_json = excluded.stream_json,
                    deinterlace_json = excluded.deinterlace_json,
                    quality_json = excluded.quality_json,
                    static_bugs_json = excluded.static_bugs_json,
                    timeline_preview_json = excluded.timeline_preview_json,
                    updated_at = excluded.updated_at
                """,
                (
                    group_id,
                    version_id,
                    label,
                    filename,
                    file_path,
                    file_size,
                    fingerprint,
                    analysis_file_path,
                    json.dumps(analysis.get("stream", {})),
                    json.dumps(analysis.get("deinterlace", {})),
                    json.dumps(analysis.get("quality", {})),
                    json.dumps(analysis.get("static_bugs", [])),
                    json.dumps(tl_thin),
                    now,
                ),
            )
            conn.commit()

    def save_version_analysis(
        self,
        group_id: str,
        version_id: str,
        label: str,
        filename: str,
        file_path: str,
        file_size: int,
        fingerprint: str,
        analysis_file_path: str,
        analysis: dict[str, Any],
        commercials: dict[str, Any],
    ) -> None:
        now = _now_iso()
        tl = analysis.get("timeline", [])
        tl_thin = tl[:: max(1, len(tl) // 120)] if tl else []

        with self._connect() as conn:
            cut_list = self._apply_review(conn, group_id, version_id, commercials.get("commercials", []))
            conn.execute(
                """
                INSERT INTO versions (
                    group_id, version_id, label, filename, file_path, file_size_bytes, file_fingerprint,
                    scan_status, analysis_file_path, stream_json, deinterlace_json, quality_json,
                    static_bugs_json, program_boundaries_json, commercials_json, show_segments_json,
                    timeline_preview_json, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 'commercials_done', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(group_id, version_id) DO UPDATE SET
                    label = excluded.label,
                    filename = excluded.filename,
                    file_path = excluded.file_path,
                    file_size_bytes = excluded.file_size_bytes,
                    file_fingerprint = excluded.file_fingerprint,
                    scan_status = 'commercials_done',
                    analysis_file_path = excluded.analysis_file_path,
                    stream_json = excluded.stream_json,
                    deinterlace_json = excluded.deinterlace_json,
                    quality_json = excluded.quality_json,
                    static_bugs_json = excluded.static_bugs_json,
                    program_boundaries_json = excluded.program_boundaries_json,
                    commercials_json = excluded.commercials_json,
                    show_segments_json = excluded.show_segments_json,
                    timeline_preview_json = excluded.timeline_preview_json,
                    updated_at = excluded.updated_at
                """,
                (
                    group_id, version_id, label, filename, file_path, file_size, fingerprint,
                    analysis_file_path,
                    json.dumps(analysis["stream"]),
                    json.dumps(analysis["deinterlace"]),
                    json.dumps(analysis["quality"]),
                    json.dumps(analysis.get("static_bugs", [])),
                    json.dumps(commercials.get("program_boundaries", {})),
                    json.dumps(cut_list),
                    json.dumps(commercials.get("show_segments", [])),
                    json.dumps(tl_thin),
                    now,
                ),
            )
            # Replace defects for this version atomically
            conn.execute("DELETE FROM defects WHERE group_id = ? AND version_id = ?", (group_id, version_id))
            for d in analysis.get("defects", []):
                conn.execute(
                    """
                    INSERT INTO defects (group_id, version_id, defect_type, start_sec, end_sec, severity, region, details, thumbnail, vlm_check_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        group_id, version_id, d["type"], d["start_sec"], d["end_sec"],
                        d["severity"], d["region"], d["details"], d.get("thumbnail"),
                        json.dumps(d.get("vlm_check")) if d.get("vlm_check") else None,
                    ),
                )

    def save_decisions(self, group_id: str, judgments: list[dict[str, Any]], preserve_resolved: bool = True) -> None:
        now = _now_iso()
        with self._connect() as conn:
            existing_status: dict[str, tuple[str, float, str, str | None]] = {}
            if preserve_resolved:
                for r in conn.execute("SELECT decision_id, status, nudge_sec, reviewer_note, resolved_at FROM decisions WHERE group_id = ?", (group_id,)):
                    existing_status[r["decision_id"]] = (r["status"], r["nudge_sec"], r["reviewer_note"], r["resolved_at"])

            conn.execute("DELETE FROM decisions WHERE group_id = ?", (group_id,))
            for dj in judgments:
                did = dj["id"]
                st, nudge, note, res_at = existing_status.get(did, (dj.get("status", "pending"), 0.0, "", None))
                conn.execute(
                    """
                    INSERT INTO decisions (
                        group_id, decision_id, version_id, version_label, category,
                        timestamp_sec, end_sec, severity, title, reasoning, engine,
                        confidence, recommended_action, status, nudge_sec, reviewer_note,
                        thumbnail, compare_thumbnail, base_label, donor_label, created_at, resolved_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        group_id, did, dj.get("version_id"), dj.get("version_label"), dj["category"],
                        dj["timestamp_sec"], dj["end_sec"], dj["severity"], dj["title"], dj["reasoning"],
                        dj["engine"], dj["confidence"], dj["recommended_action"], st, nudge, note,
                        dj.get("thumbnail"), dj.get("compare_thumbnail"), dj.get("base_label"),
                        dj.get("donor_label"), now, res_at,
                    ),
                )

    def resolve_decision(self, group_id: str, decision_id: str, decision: str, nudge_sec: float = 0.0, note: str = "") -> dict[str, Any] | None:
        now = _now_iso()
        with self._connect() as conn:
            cur = conn.execute(
                """
                UPDATE decisions
                SET status = ?, nudge_sec = ?, reviewer_note = ?, resolved_at = ?
                WHERE group_id = ? AND decision_id = ?
                """,
                (decision, nudge_sec, note, now, group_id, decision_id),
            )
            if cur.rowcount == 0:
                return None
            row = conn.execute(
                "SELECT * FROM decisions WHERE group_id = ? AND decision_id = ?",
                (group_id, decision_id),
            ).fetchone()
            return self._decision_row_to_dict(row) if row else None

    def update_version_commercials(
        self,
        group_id: str,
        version_id: str,
        commercials: list[dict[str, Any]],
        show_segments: list[dict[str, Any]],
        by_person: bool = False,
    ) -> None:
        now = _now_iso()
        with self._connect() as conn:
            commercials = self._apply_review(conn, group_id, version_id, commercials, by_person)
            conn.execute(
                """
                UPDATE versions
                SET commercials_json = ?, show_segments_json = ?, updated_at = ?
                WHERE group_id = ? AND version_id = ?
                """,
                (json.dumps(commercials), json.dumps(show_segments), now, group_id, version_id),
            )

    def save_artifact(self, group_id: str, kind: str, metadata: dict[str, Any], file_path: str | None = None) -> None:
        now = _now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO artifacts (group_id, kind, file_path, metadata_json, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(group_id, kind) DO UPDATE SET
                    file_path = excluded.file_path,
                    metadata_json = excluded.metadata_json,
                    updated_at = excluded.updated_at
                """,
                (group_id, kind, file_path, json.dumps(metadata), now),
            )

    def get_artifact(self, group_id: str, kind: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT file_path, metadata_json, updated_at FROM artifacts WHERE group_id = ? AND kind = ?",
                (group_id, kind),
            ).fetchone()
            if not row:
                return None
            return {
                "file_path": row["file_path"],
                "metadata": json.loads(row["metadata_json"]),
                "updated_at": row["updated_at"],
            }

    def list_runs(self, group_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM processing_runs WHERE group_id = ? ORDER BY run_id DESC LIMIT 100",
                (group_id,),
            ).fetchall()
            out = []
            for r in rows:
                out.append({
                    "run_id": r["run_id"],
                    "stage": r["stage"],
                    "target_ref": r["target_ref"],
                    "action_summary": r["action_summary"],
                    "status": r["status"],
                    "resumed_from_cache": bool(r["resumed_from_cache"]),
                    "started_at": r["started_at"],
                    "finished_at": r["finished_at"],
                    "duration_sec": r["duration_sec"],
                    "metrics": json.loads(r["metrics_json"]) if r["metrics_json"] else None,
                    "error_text": r["error_text"],
                })
            return out

    # === Human review of ad cuts ===
    def _apply_review(self, conn: sqlite3.Connection, group_id: str, version_id: str, breaks: Any, by_person: bool = False) -> Any:
        """Keep review marks honest when a cut list is rewritten; returns the list to store."""
        if not isinstance(breaks, list):
            return breaks
        row = conn.execute(
            "SELECT commercials_json FROM versions WHERE group_id = ? AND version_id = ?",
            (group_id, version_id),
        ).fetchone()
        old = json.loads(row["commercials_json"] or "[]") if row else []
        new = reviewed_breaks(breaks, old)
        # A person may add or remove cuts in a reviewed file; a program changing the list undoes the review.
        kept = by_person and new and all(c.get("human_verified") for c in new)
        if row and _marks(new) != _marks(old) and not kept:
            conn.execute(
                "UPDATE versions SET cuts_reviewed_at = '', cuts_reviewed_by = '' WHERE group_id = ? AND version_id = ?",
                (group_id, version_id),
            )
        return new

    def set_cuts_reviewed(self, group_id: str, version_id: str, reviewed: bool, reviewed_by: str = "human") -> dict[str, Any] | None:
        """Mark (or unmark) every ad cut of one version as checked by a person."""
        now = _now_iso()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT commercials_json FROM versions WHERE group_id = ? AND version_id = ?",
                (group_id, version_id),
            ).fetchone()
            if row is None:
                return None
            breaks = json.loads(row["commercials_json"] or "[]")
            for cut in breaks:
                if reviewed:
                    mark_break_reviewed(cut, reviewed_by, now)
                else:
                    for key in REVIEW_KEYS:
                        cut.pop(key, None)
            conn.execute(
                "UPDATE versions SET commercials_json = ?, cuts_reviewed_at = ?, cuts_reviewed_by = ?, updated_at = ? "
                "WHERE group_id = ? AND version_id = ?",
                (json.dumps(breaks), now if reviewed else "", reviewed_by if reviewed else "", now, group_id, version_id),
            )
        self.sync_reviewed_flags(group_id)
        return {"group_id": group_id, "reviewed": reviewed, "breaks": len(breaks), "reviewed_at": now if reviewed else ""}

    def sync_reviewed_flags(self, group_id: str) -> None:
        """Copy the review marks of one group onto the ad-database rows that were cut from it."""
        with self._connect() as conn:
            spans = []
            for row in conn.execute("SELECT commercials_json FROM versions WHERE group_id = ?", (group_id,)):
                spans += [
                    (float(c["start_sec"]), float(c["end_sec"]))
                    for c in json.loads(row["commercials_json"] or "[]")
                    if isinstance(c, dict) and c.get("human_verified")
                ]
            airings = conn.execute(
                "SELECT airing_id, ad_fp_id, start_sec, end_sec FROM commercial_airings WHERE group_id = ?", (group_id,)
            ).fetchall()
            for a in airings:
                inside = any(s - 2.0 <= a["start_sec"] and a["end_sec"] <= e + 2.0 for s, e in spans)
                conn.execute("UPDATE commercial_airings SET reviewed = ? WHERE airing_id = ?", (int(inside), a["airing_id"]))
            for ad_fp_id in {a["ad_fp_id"] for a in airings}:
                conn.execute(
                    "UPDATE commercial_fingerprints SET reviewed = "
                    "EXISTS(SELECT 1 FROM commercial_airings WHERE ad_fp_id = ? AND reviewed = 1) WHERE ad_fp_id = ?",
                    (ad_fp_id, ad_fp_id),
                )

    @staticmethod
    def _decision_row_to_dict(r: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": r["decision_id"],
            "version_id": r["version_id"],
            "version_label": r["version_label"],
            "category": r["category"],
            "timestamp_sec": r["timestamp_sec"],
            "end_sec": r["end_sec"],
            "severity": r["severity"],
            "title": r["title"],
            "reasoning": r["reasoning"],
            "engine": r["engine"],
            "confidence": r["confidence"],
            "recommended_action": r["recommended_action"],
            "status": r["status"],
            "nudge_sec": r["nudge_sec"],
            "reviewer_note": r["reviewer_note"],
            "thumbnail": r["thumbnail"],
            "compare_thumbnail": r["compare_thumbnail"],
            "base_label": r["base_label"],
            "donor_label": r["donor_label"],
            "resolved_at": r["resolved_at"],
        }

    def list_groups(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM media_groups ORDER BY updated_at DESC").fetchall()
            out = []
            for r in rows:
                gid = r["group_id"]
                v_cnt = conn.execute("SELECT COUNT(*) FROM versions WHERE group_id = ?", (gid,)).fetchone()[0]
                tot_dj = conn.execute("SELECT COUNT(*) FROM decisions WHERE group_id = ?", (gid,)).fetchone()[0]
                pend_dj = conn.execute("SELECT COUNT(*) FROM decisions WHERE group_id = ? AND status = 'pending'", (gid,)).fetchone()[0]
                ls = self.get_artifact(gid, "lipsync_proof")
                am = self.get_artifact(gid, "assembled_master")
                so = self.get_artifact(gid, "signoff")
                out.append({
                    "group_id": gid,
                    "title": r["title"],
                    "status": r["status"],
                    "current_stage": r["current_stage"],
                    "progress_pct": r["progress_pct"],
                    "assembly_mode": r["assembly_mode"],
                    "version_count": v_cnt,
                    "pending_difficult_judgments": pend_dj,
                    "total_difficult_judgments": tot_dj,
                    "lipsync_passed": bool(ls["metadata"].get("overall_passed")) if ls else False,
                    "max_lipsync_offset_ms": ls["metadata"].get("max_abs_offset_ms", 0.0) if ls else 0.0,
                    "master_quality": round(am["metadata"]["quality"]["overall_score"], 1) if am else 0.0,
                    "lossless_packet_pct": round(am["metadata"]["assembly_report"].get("lossless_packet_pct", 0.0), 1) if am else 0.0,
                    "signed_off": bool(so["metadata"].get("signed_off")) if so else False,
                    "last_error": r["last_error"],
                    "updated_at": r["updated_at"],
                })
            return out

    def load_full_group_state(self, group_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            g = conn.execute("SELECT * FROM media_groups WHERE group_id = ?", (group_id,)).fetchone()
            if not g:
                return None

            v_rows = conn.execute("SELECT * FROM versions WHERE group_id = ? ORDER BY version_id", (group_id,)).fetchall()
            versions = []
            for vr in v_rows:
                d_rows = conn.execute(
                    "SELECT * FROM defects WHERE group_id = ? AND version_id = ? ORDER BY start_sec",
                    (group_id, vr["version_id"]),
                ).fetchall()
                defects = [
                    {
                        "type": d["defect_type"],
                        "start_sec": d["start_sec"],
                        "end_sec": d["end_sec"],
                        "severity": d["severity"],
                        "region": d["region"],
                        "details": d["details"],
                        "thumbnail": d["thumbnail"],
                        "vlm_check": json.loads(d["vlm_check_json"]) if d["vlm_check_json"] else None,
                    }
                    for d in d_rows
                ]
                versions.append({
                    "version_id": vr["version_id"],
                    "label": vr["label"],
                    "filename": vr["filename"],
                    "path": vr["file_path"],
                    "scan_status": vr["scan_status"],
                    "stream": json.loads(vr["stream_json"]) if vr["stream_json"] else {},
                    "deinterlace": json.loads(vr["deinterlace_json"]) if vr["deinterlace_json"] else {},
                    "quality": json.loads(vr["quality_json"]) if vr["quality_json"] else {},
                    "static_bugs": json.loads(vr["static_bugs_json"]) if vr["static_bugs_json"] else [],
                    "defects": defects,
                    "program_boundaries": json.loads(vr["program_boundaries_json"]) if vr["program_boundaries_json"] else {},
                    "commercials": json.loads(vr["commercials_json"]) if vr["commercials_json"] else [],
                    "show_segments": json.loads(vr["show_segments_json"]) if vr["show_segments_json"] else [],
                    "timeline_preview": json.loads(vr["timeline_preview_json"]) if vr["timeline_preview_json"] else [],
                    "cuts_reviewed_at": vr["cuts_reviewed_at"],
                    "cuts_reviewed_by": vr["cuts_reviewed_by"],
                })

            dj_rows = conn.execute("SELECT * FROM decisions WHERE group_id = ? ORDER BY timestamp_sec", (group_id,)).fetchall()
            difficult_judgments = [self._decision_row_to_dict(r) for r in dj_rows]

        sp = self.get_artifact(group_id, "splice_plan")
        am = self.get_artifact(group_id, "assembled_master")
        ls = self.get_artifact(group_id, "lipsync_proof")
        rest = self.get_artifact(group_id, "restoration")
        rest_m = self.get_artifact(group_id, "restoration_master")
        so = self.get_artifact(group_id, "signoff")
        pl = self.get_artifact(group_id, "processing_lab")
        pc = self.get_artifact(group_id, "processing_choice")
        bm = self.get_artifact(group_id, "batch_mode")

        return {
            "group_id": g["group_id"],
            "title": g["title"],
            "status": g["status"],
            "current_stage": g["current_stage"],
            "progress_pct": g["progress_pct"],
            "assembly_mode": g["assembly_mode"],
            "batch_mode": (bm["metadata"].get("mode") if bm and isinstance(bm.get("metadata"), dict) else "single"),
            "processing_lab_done": bool(pl),
            "processing_choice": pc["metadata"] if pc else None,
            "ollama_online": bool(g["ollama_online"]),
            "compute_backend": g["compute_backend"],
            "work_dir": g["work_dir"],
            "last_error": g["last_error"],
            "versions": versions,
            "splice_plan": sp["metadata"] if sp else {},
            "difficult_judgments": difficult_judgments,
            "lossless_master": am["metadata"] if am else {},
            "lipsync_proof": ls["metadata"] if ls else {},
            "restoration": rest["metadata"] if rest else None,
            "restoration_master": rest_m["metadata"] if rest_m else None,
            "signoff": so["metadata"] if so else {
                "signed_off": False,
                "action": None,
                "quarantined_files": [],
                "timestamp": None,
            },
            "processing_runs": self.list_runs(group_id),
        }

    def delete_group(self, group_id: str) -> bool:
        """Atomically remove a media group and all its DB metadata (never touches source files)."""
        with self._connect() as conn:
            row = conn.execute("SELECT 1 FROM media_groups WHERE group_id = ?", (group_id,)).fetchone()
            if not row:
                return False
            for tbl in ("diagnostic_reports", "video_fingerprints", "artifacts", "processing_runs", "decisions", "defects", "versions", "media_groups"):
                conn.execute(f"DELETE FROM {tbl} WHERE group_id = ?", (group_id,))
            conn.commit()
            return True

    # === Content-Addressable Video Fingerprints & Diagnostic Reports ===
    def save_fingerprint(
        self,
        stream_uid: str,
        group_id: str,
        *,
        role: str = "source",
        content_fp: str = "",
        video_phashes: list[str] | None = None,
        audio_fp: str = "",
        parent_stream_uid: str | None = None,
        duration_sec: float = 0.0,
        width: int = 0,
        height: int = 0,
        video_codec: str = "",
        audio_codec: str = "",
        file_size_bytes: int = 0,
    ) -> None:
        now = _now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO video_fingerprints (
                    stream_uid, group_id, role, content_fp, video_phashes_json, audio_fp,
                    parent_stream_uid, duration_sec, width, height, video_codec, audio_codec,
                    file_size_bytes, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    stream_uid, group_id, role, content_fp,
                    json.dumps(video_phashes or []), audio_fp, parent_stream_uid,
                    float(duration_sec), int(width), int(height),
                    str(video_codec), str(audio_codec), int(file_size_bytes), now,
                ),
            )
            conn.commit()

    def get_fingerprint_for_group(self, group_id: str, role: str = "source") -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM video_fingerprints WHERE group_id = ? AND role = ? ORDER BY created_at DESC LIMIT 1",
                (group_id, role),
            ).fetchone()
            if not row:
                return None
            d = dict(row)
            try:
                d["video_phashes"] = json.loads(d.pop("video_phashes_json", "[]") or "[]")
            except Exception:
                d["video_phashes"] = []
            return d

    def find_matching_content_versions(
        self,
        stream_uid: str,
        video_phashes: list[str],
        max_hamming_ratio: float = 0.16,
    ) -> list[dict[str, Any]]:
        """Find other recordings/outputs in SQLite whose perceptual video pHashes match this content."""
        if not video_phashes:
            return []
        try:
            src_ints = [int(h, 16) for h in video_phashes if h]
        except Exception:
            return []
        if not src_ints:
            return []

        matches: list[dict[str, Any]] = []
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT vf.*, mg.title AS group_title
                FROM video_fingerprints vf
                LEFT JOIN media_groups mg ON mg.group_id = vf.group_id
                WHERE vf.stream_uid != ? AND vf.video_phashes_json != '[]'
                """,
                (stream_uid,),
            ).fetchall()
            for r in rows:
                try:
                    other_hex = json.loads(r["video_phashes_json"] or "[]")
                    other_ints = [int(h, 16) for h in other_hex if h]
                except Exception:
                    continue
                if not other_ints:
                    continue
                # Compare every landmark against its closest match in the other fingerprint
                # (robust to commercial-cut vs. uncut duration differences!)
                dists = []
                for a in src_ints[::2]:
                    best = min((a ^ b).bit_count() for b in other_ints)
                    dists.append(best / 64.0)
                if not dists:
                    continue
                dists.sort()
                # Median of best-half landmark distances handles uncut vs. commercial-removed cleanly
                med_ratio = dists[len(dists) // 3]
                if med_ratio <= max_hamming_ratio:
                    matches.append({
                        "stream_uid": r["stream_uid"],
                        "group_id": r["group_id"],
                        "group_title": r["group_title"] or r["group_id"],
                        "role": r["role"],
                        "content_fp": r["content_fp"],
                        "duration_sec": r["duration_sec"],
                        "resolution": f"{r['width']}x{r['height']}",
                        "similarity_pct": round((1.0 - med_ratio) * 100.0, 1),
                    })
        matches.sort(key=lambda x: x["similarity_pct"], reverse=True)
        return matches

    def save_diagnostic_report(
        self,
        group_id: str,
        report_type: str,
        stream_uid: str,
        summary: dict[str, Any],
        report: dict[str, Any],
        file_path: str | None = None,
        schema_version: int = 1,
    ) -> None:
        now = _now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO diagnostic_reports (
                    group_id, report_type, stream_uid, schema_version,
                    summary_json, report_json, file_path, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    group_id, report_type, stream_uid, int(schema_version),
                    json.dumps(summary), json.dumps(report), file_path, now,
                ),
            )
            conn.commit()

    def get_diagnostic_report(self, group_id: str, report_type: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM diagnostic_reports WHERE group_id = ? AND report_type = ?",
                (group_id, report_type),
            ).fetchone()
            if not row:
                return None
            return {
                "group_id": row["group_id"],
                "report_type": row["report_type"],
                "stream_uid": row["stream_uid"],
                "schema_version": row["schema_version"],
                "summary": json.loads(row["summary_json"] or "{}"),
                "report": json.loads(row["report_json"] or "{}"),
                "file_path": row["file_path"],
                "updated_at": row["updated_at"],
            }

    def get_diagnostic_reports(self, group_id: str) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM diagnostic_reports WHERE group_id = ?",
                (group_id,),
            ).fetchall()
            for row in rows:
                out[row["report_type"]] = {
                    "group_id": row["group_id"],
                    "report_type": row["report_type"],
                    "stream_uid": row["stream_uid"],
                    "schema_version": row["schema_version"],
                    "summary": json.loads(row["summary_json"] or "{}"),
                    "report": json.loads(row["report_json"] or "{}"),
                    "file_path": row["file_path"],
                    "updated_at": row["updated_at"],
                }
        return out

    # === Known Commercial Audio Fingerprint Database ===
    def save_commercial_fingerprint(
        self,
        ad_fp_id: str,
        source_group_id: str,
        source_break_idx: int,
        duration_sec: float,
        start_in_source_sec: float,
        end_in_source_sec: float,
        boundary_kind: str,
        hashes: list[tuple[int, int, str]],
        label: str = "",
        chromaprint: str = "",
        seen_count: int = 1,
        video_hashes: list[str] | None = None,
        reviewed: bool = False,
    ) -> None:
        """Persist a known commercial spot, its audio landmarks, and optional 2 fps video dHashes."""
        now = _now_iso()
        vh_json = json.dumps(list(video_hashes or []), separators=(",", ":"))
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO commercial_fingerprints (
                    ad_fp_id, source_group_id, source_break_idx, duration_sec,
                    start_in_source_sec, end_in_source_sec, boundary_kind,
                    landmark_count, seen_count, match_count, label, chromaprint,
                    video_hashes_json, reviewed, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ad_fp_id,
                    source_group_id,
                    int(source_break_idx),
                    float(duration_sec),
                    float(start_in_source_sec),
                    float(end_in_source_sec),
                    str(boundary_kind),
                    len(hashes),
                    max(1, int(seen_count)),
                    str(label),
                    str(chromaprint or ""),
                    vh_json,
                    1 if reviewed else 0,
                    now,
                    now,
                ),
            )
            conn.execute("DELETE FROM commercial_fp_hashes WHERE ad_fp_id = ?", (ad_fp_id,))
            if hashes:
                conn.executemany(
                    "INSERT INTO commercial_fp_hashes (hash_int, ad_fp_id, offset_bin, zone) VALUES (?, ?, ?, ?)",
                    [(int(h), ad_fp_id, int(ob), str(z)) for h, ob, z in hashes],
                )
            conn.commit()

    def increment_commercial_fp_seen(self, ad_fp_id: str) -> None:
        now = _now_iso()
        with self._connect() as conn:
            conn.execute(
                "UPDATE commercial_fingerprints SET seen_count = seen_count + 1, updated_at = ? WHERE ad_fp_id = ?",
                (now, ad_fp_id),
            )
            conn.commit()

    def increment_commercial_fp_match(self, ad_fp_id: str, delta: int = 1) -> None:
        now = _now_iso()
        with self._connect() as conn:
            conn.execute(
                "UPDATE commercial_fingerprints SET match_count = match_count + ?, updated_at = ? WHERE ad_fp_id = ?",
                (int(delta), now, ad_fp_id),
            )
            conn.commit()

    def get_commercial_fp_metadata_map(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM commercial_fingerprints").fetchall()
            for r in rows:
                out[r["ad_fp_id"]] = dict(r)
        return out

    def query_commercial_fp_hashes(self, hash_ints: list[int]) -> list[tuple[int, str, int, str]]:
        """Batch-lookup audio landmark hashes in SQLite (chunks of 900 to stay below SQLite param limit)."""
        if not hash_ints:
            return []
        uniq = list(set(int(h) for h in hash_ints))
        results: list[tuple[int, str, int, str]] = []
        with self._connect() as conn:
            for i in range(0, len(uniq), 900):
                chunk = uniq[i : i + 900]
                placeholders = ",".join("?" * len(chunk))
                rows = conn.execute(
                    f"SELECT hash_int, ad_fp_id, offset_bin, zone FROM commercial_fp_hashes WHERE hash_int IN ({placeholders})",
                    chunk,
                ).fetchall()
                for r in rows:
                    results.append((int(r["hash_int"]), str(r["ad_fp_id"]), int(r["offset_bin"]), str(r["zone"])))
        return results

    def get_commercial_fp_stats(self) -> dict[str, Any]:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_spots,
                    COALESCE(SUM(CASE WHEN reviewed = 1 THEN 1 ELSE 0 END), 0) AS verified_spots,
                    COALESCE(SUM(landmark_count), 0) AS total_hashes,
                    COALESCE(SUM(seen_count), 0) AS total_seen,
                    COALESCE(SUM(match_count), 0) AS total_matches,
                    COUNT(DISTINCT source_group_id) AS source_groups
                FROM commercial_fingerprints
                """
            ).fetchone()
            return dict(row) if row else {
                "total_spots": 0, "verified_spots": 0, "total_hashes": 0, "total_seen": 0, "total_matches": 0, "source_groups": 0,
            }

    def list_commercial_fingerprints(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM commercial_fingerprints
                ORDER BY match_count DESC, seen_count DESC, updated_at DESC
                LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
            return [dict(r) for r in rows]

    def delete_commercial_fingerprint(self, ad_fp_id: str) -> bool:
        with self._connect() as conn:
            conn.execute("DELETE FROM commercial_fp_hashes WHERE ad_fp_id = ?", (ad_fp_id,))
            cur = conn.execute("DELETE FROM commercial_fingerprints WHERE ad_fp_id = ?", (ad_fp_id,))
            conn.commit()
            return cur.rowcount > 0

    def clear_commercial_fingerprints(self) -> int:
        with self._connect() as conn:
            conn.execute("DELETE FROM commercial_fp_hashes")
            cur = conn.execute("DELETE FROM commercial_fingerprints")
            conn.commit()
            return cur.rowcount

    def export_all_commercial_fingerprints(self) -> list[dict[str, Any]]:
        """Export every commercial spot with its compact (hash_int, offset_bin, zone) landmarks and airing records."""
        with self._connect() as conn:
            spot_rows = conn.execute(
                "SELECT * FROM commercial_fingerprints ORDER BY created_at ASC, ad_fp_id ASC"
            ).fetchall()
            hash_rows = conn.execute(
                "SELECT ad_fp_id, hash_int, offset_bin, zone FROM commercial_fp_hashes ORDER BY ad_fp_id, offset_bin"
            ).fetchall()
            air_rows = conn.execute(
                "SELECT ad_fp_id, show_title, network, broadcast_date, break_idx, start_sec, end_sec, duration_sec, match_mode, confidence, detected_at FROM commercial_airings ORDER BY broadcast_date ASC, detected_at ASC"
            ).fetchall()
        by_ad: dict[str, list[list[Any]]] = {}
        for hr in hash_rows:
            by_ad.setdefault(str(hr["ad_fp_id"]), []).append(
                [int(hr["hash_int"]), int(hr["offset_bin"]), str(hr["zone"])]
            )
        air_by_ad: dict[str, list[dict[str, Any]]] = {}
        for ar in air_rows:
            d_ar = dict(ar)
            ad_k = str(d_ar.pop("ad_fp_id"))
            air_by_ad.setdefault(ad_k, []).append(d_ar)
        out: list[dict[str, Any]] = []
        for sr in spot_rows:
            d = dict(sr)
            d["hashes"] = by_ad.get(str(d["ad_fp_id"]), [])
            d["airings"] = air_by_ad.get(str(d["ad_fp_id"]), [])
            out.append(d)
        return out

    # === Commercial Research Metadata, Airings Log & Idle AI Queue Helpers ===

    def update_commercial_metadata(self, ad_fp_id: str, **fields: Any) -> bool:
        """Update human or AI-generated research metadata fields on a commercial spot."""
        allowed = {
            "label", "brand", "product", "category", "tagline", "summary",
            "transcript", "visual_notes", "network", "first_aired_date", "last_aired_date",
            "is_promo", "is_local_ad", "ai_status", "ai_model", "ai_updated_at", "metadata_json",
        }
        updates: list[str] = []
        params: list[Any] = []
        for k, v in fields.items():
            if k not in allowed or v is None:
                continue
            if k == "metadata_json" and not isinstance(v, str):
                v = json.dumps(v, separators=(",", ":"))
            elif k in ("is_promo", "is_local_ad"):
                v = 1 if bool(v) else 0
            updates.append(f"{k} = ?")
            params.append(v)
        if not updates:
            return False
        updates.append("updated_at = ?")
        params.append(_now_iso())
        params.append(ad_fp_id)
        with self._connect() as conn:
            cur = conn.execute(
                f"UPDATE commercial_fingerprints SET {', '.join(updates)} WHERE ad_fp_id = ?",
                params,
            )
            conn.commit()
            return cur.rowcount > 0

    def record_commercial_airing(
        self,
        ad_fp_id: str,
        *,
        group_id: str = "",
        show_title: str = "",
        network: str = "",
        broadcast_date: str = "",
        stream_uid: str = "",
        break_idx: int = 0,
        start_sec: float = 0.0,
        end_sec: float = 0.0,
        duration_sec: float = 0.0,
        match_mode: str = "indexed",
        confidence: float = 1.0,
        video_hamming: float | None = None,
        reviewed: bool = False,
    ) -> int:
        """Record an individual broadcast airing of `ad_fp_id` (idempotent per group+start_sec ±3s)."""
        now = _now_iso()
        with self._connect() as conn:
            existing = conn.execute(
                """
                SELECT airing_id FROM commercial_airings
                WHERE ad_fp_id = ? AND group_id = ? AND ABS(start_sec - ?) <= 3.0
                LIMIT 1
                """,
                (ad_fp_id, str(group_id), float(start_sec)),
            ).fetchone()
            if existing:
                if reviewed:
                    conn.execute("UPDATE commercial_airings SET reviewed = 1 WHERE airing_id = ?", (int(existing["airing_id"]),))
                    conn.execute("UPDATE commercial_fingerprints SET reviewed = 1 WHERE ad_fp_id = ?", (ad_fp_id,))
                    conn.commit()
                return int(existing["airing_id"])
            cur = conn.execute(
                """
                INSERT INTO commercial_airings (
                    ad_fp_id, group_id, show_title, network, broadcast_date, stream_uid,
                    break_idx, start_sec, end_sec, duration_sec, match_mode, confidence,
                    video_hamming, reviewed, detected_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ad_fp_id, str(group_id), str(show_title), str(network), str(broadcast_date),
                    str(stream_uid), int(break_idx), round(float(start_sec), 3), round(float(end_sec), 3),
                    round(float(duration_sec or max(0.0, end_sec - start_sec)), 3),
                    str(match_mode), float(confidence),
                    float(video_hamming) if video_hamming is not None else None,
                    1 if reviewed else 0,
                    now,
                ),
            )
            if reviewed:
                conn.execute("UPDATE commercial_fingerprints SET reviewed = 1 WHERE ad_fp_id = ?", (ad_fp_id,))
            # Update first_aired_date / last_aired_date / network on parent commercial spot
            if broadcast_date:
                row = conn.execute(
                    "SELECT first_aired_date, last_aired_date, network FROM commercial_fingerprints WHERE ad_fp_id = ?",
                    (ad_fp_id,),
                ).fetchone()
                if row:
                    fa = str(row["first_aired_date"] or "")
                    la = str(row["last_aired_date"] or "")
                    net = str(row["network"] or "") or str(network)
                    new_fa = broadcast_date if (not fa or broadcast_date < fa) else fa
                    new_la = broadcast_date if (not la or broadcast_date > la) else la
                    conn.execute(
                        "UPDATE commercial_fingerprints SET first_aired_date = ?, last_aired_date = ?, network = ?, updated_at = ? WHERE ad_fp_id = ?",
                        (new_fa, new_la, net, now, ad_fp_id),
                    )
            conn.commit()
            return int(cur.lastrowid or 0)

    def list_commercial_airings(
        self,
        *,
        ad_fp_id: str | None = None,
        broadcast_date: str | None = None,
        network: str | None = None,
        limit: int = 200,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if ad_fp_id:
            clauses.append("a.ad_fp_id = ?")
            params.append(ad_fp_id)
        if broadcast_date:
            clauses.append("a.broadcast_date LIKE ?")
            params.append(f"{broadcast_date}%")
        if network:
            clauses.append("LOWER(a.network) LIKE LOWER(?)")
            params.append(f"%{network}%")
        where_sql = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        params.append(int(limit))
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT a.*, f.brand, f.product, f.category, f.label, f.summary
                FROM commercial_airings a
                LEFT JOIN commercial_fingerprints f ON a.ad_fp_id = f.ad_fp_id
                {where_sql}
                ORDER BY a.broadcast_date DESC, a.detected_at DESC
                LIMIT ?
                """,
                params,
            ).fetchall()
            return [dict(r) for r in rows]

    def has_commercial_airings_for_source(self, source_path: str) -> bool:
        """Return True if commercial airings have already been indexed for this exact source file."""
        sp = str(source_path or "").strip()
        if not sp:
            return False
        base = Path(sp).name
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT 1
                FROM commercial_airings a
                JOIN versions v ON a.group_id = v.group_id
                WHERE v.path = ? OR v.path LIKE ?
                LIMIT 1
                """,
                (sp, f"%/{base}"),
            ).fetchone()
            return row is not None

    def enqueue_commercial_ai_job(self, ad_fp_id: str, clip_path: str, priority: int = 0) -> None:
        now = _now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO commercial_ai_queue (
                    ad_fp_id, clip_path, status, priority, attempts, last_error, enqueued_at
                ) VALUES (?, ?, 'pending', ?, 0, '', ?)
                """,
                (ad_fp_id, str(clip_path), int(priority), now),
            )
            conn.execute(
                "UPDATE commercial_fingerprints SET ai_status = 'queued', updated_at = ? WHERE ad_fp_id = ? AND ai_status = 'unprocessed'",
                (now, ad_fp_id),
            )
            conn.commit()

    def claim_next_commercial_ai_job(self) -> dict[str, Any] | None:
        now = _now_iso()
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT q.*, f.duration_sec, f.network, f.first_aired_date, f.label
                FROM commercial_ai_queue q
                LEFT JOIN commercial_fingerprints f ON q.ad_fp_id = f.ad_fp_id
                WHERE q.status = 'pending' AND q.attempts < 3
                ORDER BY q.priority DESC, q.enqueued_at ASC
                LIMIT 1
                """
            ).fetchone()
            if not row:
                return None
            ad_id = str(row["ad_fp_id"])
            conn.execute(
                "UPDATE commercial_ai_queue SET status = 'running', attempts = attempts + 1, started_at = ? WHERE ad_fp_id = ?",
                (now, ad_id),
            )
            conn.execute(
                "UPDATE commercial_fingerprints SET ai_status = 'running', updated_at = ? WHERE ad_fp_id = ?",
                (now, ad_id),
            )
            conn.commit()
            return dict(row)

    def complete_commercial_ai_job(self, ad_fp_id: str, status: str = "done", error: str = "") -> None:
        now = _now_iso()
        with self._connect() as conn:
            conn.execute(
                "UPDATE commercial_ai_queue SET status = ?, last_error = ?, finished_at = ? WHERE ad_fp_id = ?",
                (str(status), str(error or ""), now, ad_fp_id),
            )
            conn.execute(
                "UPDATE commercial_fingerprints SET ai_status = ?, updated_at = ? WHERE ad_fp_id = ?",
                (str(status), now, ad_fp_id),
            )
            conn.commit()

    def get_commercial_ai_queue_status(self) -> dict[str, Any]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT status, COUNT(*) AS cnt FROM commercial_ai_queue GROUP BY status"
            ).fetchall()
            counts = {str(r["status"]): int(r["cnt"]) for r in rows}
            airings_cnt = conn.execute("SELECT COUNT(*) FROM commercial_airings").fetchone()[0]
            summarized_cnt = conn.execute(
                "SELECT COUNT(*) FROM commercial_fingerprints WHERE ai_status = 'done'"
            ).fetchone()[0]
            return {
                "pending": counts.get("pending", 0),
                "running": counts.get("running", 0),
                "done": counts.get("done", 0),
                "failed": counts.get("failed", 0),
                "total_airings": int(airings_cnt),
                "summarized_spots": int(summarized_cnt),
            }

    def has_active_vidclean_jobs(self) -> bool:
        """True if any VidClean media group is actively scanning, processing, or mastering."""
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT COUNT(*) FROM media_groups
                WHERE status IN ('SCANNING', 'PROCESSING', 'MASTERING', 'INGESTING', 'RESTORING')
                """
            ).fetchone()
            return bool(row and int(row[0]) > 0)

    # ------------------------------------------------------------------
    # Plugin-Based Commercial Detector Reports & Reviewed Accuracy Weights
    # ------------------------------------------------------------------
    def save_comdetect_reports(self, group_id: str, reports: list[dict[str, Any]]) -> int:
        """Atomically persist all raw detector reports for `group_id` so resolvers can re-run without rescanning."""
        now = _now_iso()
        with self._connect() as conn:
            conn.execute("DELETE FROM comdetect_reports WHERE group_id = ?", (group_id,))
            rows = []
            for r in reports:
                rows.append((
                    group_id,
                    str(r.get("detector", "")),
                    str(r.get("version", "1.0.0")),
                    str(r.get("kind", "interval")),
                    float(r.get("start_sec", 0.0)),
                    float(r.get("end_sec", 0.0)),
                    str(r.get("says", "ad")),
                    float(r.get("confidence", 0.5)),
                    float(r.get("edge_error_sec", 4.0)),
                    json.dumps(r.get("evidence") or {}),
                    now,
                ))
            if rows:
                conn.executemany(
                    """
                    INSERT INTO comdetect_reports (
                        group_id, detector, version, kind, start_sec, end_sec,
                        says, confidence, edge_error_sec, evidence_json, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    rows,
                )
            conn.commit()
            return len(rows)

    def load_comdetect_reports(self, group_id: str, detector: str | None = None) -> list[dict[str, Any]]:
        """Load persisted raw detector reports for `group_id` (optionally filtered by detector id)."""
        with self._connect() as conn:
            if detector:
                rows = conn.execute(
                    """
                    SELECT detector, version, kind, start_sec, end_sec, says,
                           confidence, edge_error_sec, evidence_json, created_at
                    FROM comdetect_reports
                    WHERE group_id = ? AND detector = ?
                    ORDER BY start_sec ASC, end_sec ASC
                    """,
                    (group_id, detector),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT detector, version, kind, start_sec, end_sec, says,
                           confidence, edge_error_sec, evidence_json, created_at
                    FROM comdetect_reports
                    WHERE group_id = ?
                    ORDER BY detector ASC, start_sec ASC, end_sec ASC
                    """,
                    (group_id,),
                ).fetchall()
            out: list[dict[str, Any]] = []
            for r in rows:
                try:
                    ev = json.loads(r["evidence_json"] or "{}")
                except Exception:
                    ev = {}
                out.append({
                    "detector": str(r["detector"]),
                    "version": str(r["version"]),
                    "kind": str(r["kind"]),
                    "start_sec": float(r["start_sec"]),
                    "end_sec": float(r["end_sec"]),
                    "says": str(r["says"]),
                    "confidence": float(r["confidence"]),
                    "edge_error_sec": float(r["edge_error_sec"]),
                    "evidence": ev,
                    "created_at": str(r["created_at"]),
                })
            return out

    def compute_detector_weights_from_reviewed(self) -> dict[str, float]:
        """
        Score each detector's saved interval reports against human-reviewed cuts in SQLite
        and return accuracy-derived resolver weights in [0.40, 1.35].
        Returns {} if fewer than 2 reviewed recordings have saved reports.
        """
        with self._connect() as conn:
            rev_groups = conn.execute(
                """
                SELECT DISTINCT v.group_id, v.commercials_json
                FROM versions v
                JOIN comdetect_reports cr ON cr.group_id = v.group_id
                WHERE v.commercials_json IS NOT NULL
                """
            ).fetchall()
            if len(rev_groups) < 2:
                return {}
            hits: dict[str, int] = {}
            totals: dict[str, int] = {}
            for g in rev_groups:
                gid = str(g["group_id"])
                try:
                    truth_ads = json.loads(g["commercials_json"] or "[]")
                except Exception:
                    continue
                if not any(bool(a.get("reviewed") or a.get("human_verified") or a.get("origin") == "human") for a in truth_ads):
                    continue
                reps = conn.execute(
                    "SELECT detector, start_sec, end_sec FROM comdetect_reports WHERE group_id = ? AND kind = 'interval' AND says = 'ad'",
                    (gid,),
                ).fetchall()
                for r in reps:
                    det = str(r["detector"])
                    rs, re_ = float(r["start_sec"]), float(r["end_sec"])
                    totals[det] = totals.get(det, 0) + 1
                    matched = any(
                        abs(rs - float(a.get("start_sec", -999))) <= 8.0 and abs(re_ - float(a.get("end_sec", -999))) <= 8.0
                        for a in truth_ads
                    )
                    if matched:
                        hits[det] = hits.get(det, 0) + 1
            weights: dict[str, float] = {}
            for det, tot in totals.items():
                if tot >= 3:
                    prec = hits.get(det, 0) / float(tot)
                    weights[det] = round(max(0.40, min(1.35, 0.40 + 0.95 * prec)), 3)
            return weights

    # ------------------------------------------------------------------
    # Per-Stream Known-BUG Table (Shared between bug_scanner, ad_logo & bug_removal)
    # ------------------------------------------------------------------
    def save_stream_bugs(self, stream_key: str, lib_version: str, hints: list[dict[str, Any]]) -> int:
        """Persist all discovered BUG templates for a stream so later passes reuse them with higher sensitivity."""
        now = _now_iso()
        with self._connect() as conn:
            conn.execute("DELETE FROM stream_bugs WHERE stream_key = ?", (stream_key,))
            rows = []
            for idx, h in enumerate(hints):
                rows.append((
                    stream_key,
                    idx,
                    str(lib_version),
                    int(h.get("x", 0)),
                    int(h.get("y", 0)),
                    int(h.get("w", 0)),
                    int(h.get("h", 0)),
                    float(h.get("alpha", 0.65)),
                    int(h.get("deblendable", 0)),
                    float(h.get("coverage_frac", 0.0)),
                    json.dumps(h),
                    now,
                ))
            if rows:
                conn.executemany(
                    """
                    INSERT INTO stream_bugs (
                        stream_key, bug_index, lib_version, x, y, w, h,
                        alpha, deblendable, coverage_frac, hint_json, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    rows,
                )
            conn.commit()
            return len(rows)

    def load_stream_bugs(self, stream_key: str, lib_version: str | None = None) -> list[dict[str, Any]]:
        """Load the per-stream Known-BUG Table (verifying cached binary mask/grad files still exist)."""
        with self._connect() as conn:
            if lib_version:
                rows = conn.execute(
                    "SELECT hint_json FROM stream_bugs WHERE stream_key = ? AND lib_version = ? ORDER BY bug_index ASC",
                    (stream_key, lib_version),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT hint_json FROM stream_bugs WHERE stream_key = ? ORDER BY bug_index ASC",
                    (stream_key,),
                ).fetchall()
            out: list[dict[str, Any]] = []
            for r in rows:
                try:
                    h = json.loads(r["hint_json"])
                    if Path(h.get("mask_path", "")).exists() and Path(h.get("gx_path", "")).exists():
                        out.append(h)
                except Exception:
                    continue
            return out

    # ==================================================================
    # VidClean V2 Control & Metadata Plane APIs
    # ==================================================================

    @staticmethod
    def _parse_major(version: str) -> int:
        try:
            return int(str(version or "1.0.0").split(".")[0])
        except Exception:
            return 1

    def upsert_plugin_catalog(self, entries: list[dict[str, Any]]) -> int:
        """Persist a snapshot of discovered plugins across all families into SQLite."""
        now = _now_iso()
        rows = []
        for e in entries:
            pid = str(e.get("id") or e.get("plugin_id") or "")
            ver = str(e.get("version") or "1.0.0")
            fam = str(e.get("family") or e.get("kind") or "media_processor")
            if not pid:
                continue
            pkey = f"{fam}:{pid}@{ver}"
            rows.append((
                pkey,
                fam,
                pid,
                ver,
                self._parse_major(ver),
                int(e.get("abi_version", 1)),
                str(e.get("display_name") or e.get("name") or pid),
                str(e.get("category") or fam),
                str(e.get("description") or ""),
                json.dumps(e.get("params_schema") or []),
                json.dumps(e.get("compatibility") or {}),
                str(e.get("library_path") or e.get("source_path") or ""),
                1 if e.get("enabled", True) else 0,
                now,
            ))
        with self._connect() as conn:
            if rows:
                conn.executemany(
                    """
                    INSERT INTO plugin_catalog (
                        plugin_key, family, plugin_id, version, major_version, abi_version,
                        display_name, category, description, params_schema_json,
                        compatibility_json, source_path, enabled, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(plugin_key) DO UPDATE SET
                        major_version = excluded.major_version,
                        abi_version = excluded.abi_version,
                        display_name = excluded.display_name,
                        category = excluded.category,
                        description = excluded.description,
                        params_schema_json = excluded.params_schema_json,
                        compatibility_json = excluded.compatibility_json,
                        source_path = excluded.source_path,
                        enabled = excluded.enabled,
                        updated_at = excluded.updated_at
                    """,
                    rows,
                )
            conn.commit()
        return len(rows)

    def list_plugin_catalog(self, family: str | None = None) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if family:
                rows = conn.execute(
                    "SELECT * FROM plugin_catalog WHERE family = ? ORDER BY plugin_id ASC, major_version DESC, version DESC",
                    (family,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM plugin_catalog ORDER BY family ASC, plugin_id ASC, major_version DESC, version DESC"
                ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            try:
                d["params_schema"] = json.loads(d.pop("params_schema_json") or "[]")
            except Exception:
                d["params_schema"] = []
            try:
                d["compatibility"] = json.loads(d.pop("compatibility_json") or "{}")
            except Exception:
                d["compatibility"] = {}
            d["enabled"] = bool(d.get("enabled", 1))
            out.append(d)
        return out

    def create_pipeline_run(
        self,
        *,
        run_kind: str,
        group_id: str = "",
        config_snapshot: dict[str, Any] | None = None,
        gpu_id: int = 0,
        run_uid: str | None = None,
    ) -> str:
        uid = run_uid or f"run_{uuid.uuid4().hex[:16]}"
        now = _now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO pipeline_runs (
                    run_uid, group_id, run_kind, status, config_snapshot_json,
                    gpu_id, duration_sec, summary_json, error_text, created_at, finished_at
                ) VALUES (?, ?, ?, 'running', ?, ?, NULL, '{}', '', ?, '')
                """,
                (uid, str(group_id or ""), str(run_kind), json.dumps(config_snapshot or {}), int(gpu_id), now),
            )
            conn.commit()
        return uid

    def finish_pipeline_run(
        self,
        run_uid: str,
        *,
        status: str = "completed",
        summary: dict[str, Any] | None = None,
        error_text: str = "",
    ) -> None:
        now = _now_iso()
        with self._connect() as conn:
            row = conn.execute("SELECT created_at FROM pipeline_runs WHERE run_uid = ?", (run_uid,)).fetchone()
            dur = None
            if row and row["created_at"]:
                try:
                    t0 = datetime.datetime.fromisoformat(row["created_at"])
                    t1 = datetime.datetime.fromisoformat(now)
                    dur = round((t1 - t0).total_seconds(), 3)
                except Exception:
                    dur = None
            conn.execute(
                """
                UPDATE pipeline_runs
                SET status = ?, duration_sec = ?, summary_json = ?, error_text = ?, finished_at = ?
                WHERE run_uid = ?
                """,
                (str(status), dur, json.dumps(summary or {}), str(error_text or ""), now, run_uid),
            )
            conn.commit()

    def record_plugin_invocation(
        self,
        *,
        run_uid: str,
        stage_index: int,
        plugin_family: str,
        plugin_id: str,
        plugin_version: str,
        params: dict[str, Any] | None = None,
        status: str = "completed",
        elapsed_ms: float = 0.0,
        fps: float = 0.0,
        vram_mb_peak: float = 0.0,
        pixels_modified: int = 0,
        summary: dict[str, Any] | None = None,
    ) -> int:
        now = _now_iso()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO run_plugin_invocations (
                    run_uid, stage_index, plugin_family, plugin_id, plugin_version,
                    params_json, status, elapsed_ms, fps, vram_mb_peak,
                    pixels_modified, summary_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_uid,
                    int(stage_index),
                    str(plugin_family),
                    str(plugin_id),
                    str(plugin_version),
                    json.dumps(params or {}),
                    str(status),
                    round(float(elapsed_ms), 3),
                    round(float(fps), 3),
                    round(float(vram_mb_peak), 2),
                    int(pixels_modified),
                    json.dumps(summary or {}),
                    now,
                ),
            )
            conn.commit()
            return int(cur.lastrowid)

    def save_detector_evidence(
        self,
        *,
        run_uid: str,
        group_id: str,
        reports: list[dict[str, Any]],
        replace_group_latest: bool = False,
    ) -> int:
        """Persist standardized DetectorReport rows linked to a specific `pipeline_runs.run_uid`."""
        now = _now_iso()
        rows = []
        for r in reports:
            ev = r.get("evidence") or {}
            score = float(r.get("score", ev.get("score", ev.get("total_score", r.get("confidence", 0.0)))))
            rows.append((
                str(run_uid or ""),
                str(group_id),
                str(r.get("detector") or r.get("detector_id") or ""),
                str(r.get("version") or r.get("detector_version") or "1.0.0"),
                str(r.get("kind") or "interval"),
                float(r.get("start_sec", 0.0)),
                float(r.get("end_sec", r.get("start_sec", 0.0))),
                str(r.get("says") or "ad"),
                round(score, 4),
                float(r.get("confidence", 0.5)),
                float(r.get("edge_error_sec", 4.0)),
                json.dumps(ev),
                now,
            ))
        with self._connect() as conn:
            if replace_group_latest:
                conn.execute("DELETE FROM detector_evidence WHERE group_id = ? AND run_uid = ?", (group_id, run_uid))
            if rows:
                conn.executemany(
                    """
                    INSERT INTO detector_evidence (
                        run_uid, group_id, detector_id, detector_version, kind,
                        start_sec, end_sec, says, score, confidence,
                        edge_error_sec, evidence_json, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    rows,
                )
            conn.commit()
        return len(rows)

    def load_detector_evidence(
        self,
        *,
        run_uid: str | None = None,
        group_id: str | None = None,
        detector_id: str | None = None,
        start_sec: float | None = None,
        end_sec: float | None = None,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        args: list[Any] = []
        if run_uid:
            clauses.append("run_uid = ?")
            args.append(run_uid)
        if group_id:
            clauses.append("group_id = ?")
            args.append(group_id)
        if detector_id:
            clauses.append("detector_id = ?")
            args.append(detector_id)
        if start_sec is not None:
            clauses.append("end_sec >= ?")
            args.append(float(start_sec))
        if end_sec is not None:
            clauses.append("start_sec <= ?")
            args.append(float(end_sec))
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM detector_evidence {where} ORDER BY start_sec ASC, end_sec ASC, id ASC",
                args,
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            try:
                d["evidence"] = json.loads(d.pop("evidence_json") or "{}")
            except Exception:
                d["evidence"] = {}
            out.append(d)
        return out

    def save_resolver_decisions(
        self,
        *,
        run_uid: str,
        group_id: str,
        resolver_id: str,
        resolver_version: str,
        commercials: list[dict[str, Any]],
    ) -> int:
        now = _now_iso()
        rows = []
        for idx, c in enumerate(commercials):
            s = float(c.get("start_sec", 0.0))
            e = float(c.get("end_sec", s))
            pinned = c.get("pinned_by") or {}
            fp_ids = c.get("fp_match_ids") or c.get("matched_ad_fp_ids") or []
            breakdown = {
                "detectors_agreed": c.get("detectors_agreed") or [],
                "disagreements": c.get("disagreements") or [],
                "reasoning": c.get("reasoning") or "",
                "signals": c.get("signals") or {},
                "origin": c.get("origin") or "auto",
            }
            rows.append((
                str(run_uid or ""),
                str(group_id),
                str(resolver_id),
                str(resolver_version),
                idx,
                round(s, 3),
                round(e, 3),
                round(max(0.0, e - s), 3),
                float(c.get("confidence", 0.5)),
                1 if c.get("needs_review") else 0,
                str(pinned.get("start", "")),
                str(pinned.get("end", "")),
                json.dumps(fp_ids),
                json.dumps(breakdown),
                1 if c.get("human_verified") else 0,
                float(c["reviewed_start_sec"]) if c.get("reviewed_start_sec") is not None else None,
                float(c["reviewed_end_sec"]) if c.get("reviewed_end_sec") is not None else None,
                now,
            ))
        with self._connect() as conn:
            conn.execute("DELETE FROM resolver_decisions WHERE run_uid = ?", (run_uid,))
            if rows:
                conn.executemany(
                    """
                    INSERT INTO resolver_decisions (
                        run_uid, group_id, resolver_id, resolver_version, break_index,
                        start_sec, end_sec, duration_sec, confidence, needs_review,
                        start_pinned_by, end_pinned_by, fp_match_ids_json, score_breakdown_json,
                        human_verified, human_start_sec, human_end_sec, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    rows,
                )
            conn.commit()
        return len(rows)

    def load_resolver_decisions(
        self,
        *,
        run_uid: str | None = None,
        group_id: str | None = None,
    ) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if run_uid:
                rows = conn.execute(
                    "SELECT * FROM resolver_decisions WHERE run_uid = ? ORDER BY break_index ASC",
                    (run_uid,),
                ).fetchall()
            elif group_id:
                latest = conn.execute(
                    "SELECT run_uid FROM resolver_decisions WHERE group_id = ? ORDER BY id DESC LIMIT 1",
                    (group_id,),
                ).fetchone()
                if not latest:
                    return []
                rows = conn.execute(
                    "SELECT * FROM resolver_decisions WHERE run_uid = ? ORDER BY break_index ASC",
                    (latest["run_uid"],),
                ).fetchall()
            else:
                return []
        out = []
        for r in rows:
            d = dict(r)
            try:
                d["fp_match_ids"] = json.loads(d.pop("fp_match_ids_json") or "[]")
            except Exception:
                d["fp_match_ids"] = []
            try:
                d["score_breakdown"] = json.loads(d.pop("score_breakdown_json") or "{}")
            except Exception:
                d["score_breakdown"] = {}
            d["needs_review"] = bool(d.get("needs_review"))
            d["human_verified"] = bool(d.get("human_verified"))
            out.append(d)
        return out

    # ------------------------------------------------------------------
    # Zero-Disk Stream Templates (Zlib-Compressed BLOBs in SQLite -> VRAM)
    # ------------------------------------------------------------------
    @staticmethod
    def _pack_blob(raw: bytes | None) -> bytes | None:
        if raw is None or len(raw) == 0:
            return None
        return zlib.compress(raw, level=3)

    @staticmethod
    def _unpack_blob(blob: bytes | None) -> bytes | None:
        if blob is None or len(blob) == 0:
            return None
        return zlib.decompress(blob)

    def save_stream_templates(
        self,
        stream_key: str,
        detector_version: str,
        templates: list[dict[str, Any]],
        *,
        template_kind: str | None = None,
    ) -> int:
        """
        Persist BUG / banner templates directly as zlib-compressed SQLite BLOBs (ZERO `/tmp/*.bin` disk I/O!).
        Each template dict may supply raw bytes in `mask_bytes`, `gx_bytes`, `gy_bytes`, `s_bytes`, `cy_bytes`
        (or legacy `mask_path`/`gx_path`... which will be read into BLOBs automatically).
        Preserves existing `approved=0` rejections for matching bounding boxes across rescans!
        """
        now = _now_iso()
        with self._connect() as conn:
            # Remember user rejections (`approved = 0`) so rescans never silently resurrect rejected false positives
            prev_rejected = conn.execute(
                "SELECT x, y, w, h, template_kind FROM stream_templates WHERE stream_key = ? AND approved = 0",
                (stream_key,),
            ).fetchall()
            rej_boxes = [(int(r["x"]), int(r["y"]), int(r["w"]), int(r["h"])) for r in prev_rejected]

            if template_kind:
                conn.execute(
                    "DELETE FROM stream_templates WHERE stream_key = ? AND template_kind = ?",
                    (stream_key, template_kind),
                )
            else:
                conn.execute("DELETE FROM stream_templates WHERE stream_key = ?", (stream_key,))

            def _get_raw(t: dict[str, Any], bkey: str, pkey: str) -> bytes | None:
                val = t.get(bkey)
                if isinstance(val, (bytes, bytearray, memoryview)):
                    return bytes(val)
                pth = t.get(pkey)
                if pth and Path(str(pth)).exists():
                    try:
                        return Path(str(pth)).read_bytes()
                    except Exception:
                        return None
                return None

            def _overlaps_rejected(x: int, y: int, w: int, h: int) -> bool:
                area = max(1, w * h)
                for rx, ry, rw, rh in rej_boxes:
                    ox = max(0, min(x + w, rx + rw) - max(x, rx))
                    oy = max(0, min(y + h, ry + rh) - max(y, ry))
                    if (ox * oy) / float(area) >= 0.40:
                        return True
                return False

            rows = []
            # If appending a specific kind, offset template_index cleanly after existing rows
            idx_base = 0
            if template_kind:
                mx = conn.execute(
                    "SELECT COALESCE(MAX(template_index), -1) FROM stream_templates WHERE stream_key = ?",
                    (stream_key,),
                ).fetchone()[0]
                idx_base = int(mx) + 1

            for i, t in enumerate(templates):
                x, y, w, h = int(t.get("x", 0)), int(t.get("y", 0)), int(t.get("w", 0)), int(t.get("h", 0))
                tkind = str(template_kind or t.get("template_kind") or ("banner_experimental" if t.get("role") == "banner" else "corner_bug"))
                approved = 0 if _overlaps_rejected(x, y, w, h) else (1 if t.get("approved", True) else 0)
                meta = {
                    k: v for k, v in t.items()
                    if k not in ("mask_bytes", "gx_bytes", "gy_bytes", "s_bytes", "cy_bytes",
                                 "mask_path", "gx_path", "gy_path", "s_path", "cy_path")
                }
                rows.append((
                    str(stream_key),
                    idx_base + i,
                    tkind,
                    str(detector_version),
                    x, y, w, h,
                    float(t.get("alpha", 0.65)),
                    int(t.get("deblendable", 0)),
                    float(t.get("coverage_frac", 0.0)),
                    approved,
                    self._pack_blob(_get_raw(t, "mask_bytes", "mask_path")),
                    self._pack_blob(_get_raw(t, "gx_bytes", "gx_path")),
                    self._pack_blob(_get_raw(t, "gy_bytes", "gy_path")),
                    self._pack_blob(_get_raw(t, "s_bytes", "s_path")),
                    self._pack_blob(_get_raw(t, "cy_bytes", "cy_path")),
                    json.dumps(meta),
                    now,
                ))
            if rows:
                conn.executemany(
                    """
                    INSERT INTO stream_templates (
                        stream_key, template_index, template_kind, detector_version,
                        x, y, w, h, alpha, deblendable, coverage_frac, approved,
                        mask_blob, gx_blob, gy_blob, alpha_s_blob, alpha_cy_blob,
                        meta_json, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    rows,
                )
            conn.commit()
            return len(rows)

    def load_stream_templates(
        self,
        stream_key: str,
        *,
        approved_only: bool = True,
        template_kind: str | None = None,
        detector_version: str | None = None,
        include_blobs: bool = True,
    ) -> list[dict[str, Any]]:
        clauses = ["stream_key = ?"]
        args: list[Any] = [str(stream_key)]
        if approved_only:
            clauses.append("approved = 1")
        if template_kind:
            clauses.append("template_kind = ?")
            args.append(template_kind)
        if detector_version:
            clauses.append("detector_version = ?")
            args.append(detector_version)
        cols = (
            "stream_key, template_index, template_kind, detector_version, x, y, w, h, "
            "alpha, deblendable, coverage_frac, approved, meta_json, updated_at, "
            "LENGTH(mask_blob) AS mask_zbytes, LENGTH(gx_blob) AS gx_zbytes"
        )
        if include_blobs:
            cols += ", mask_blob, gx_blob, gy_blob, alpha_s_blob, alpha_cy_blob"
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT {cols} FROM stream_templates WHERE {' AND '.join(clauses)} ORDER BY template_index ASC",
                args,
            ).fetchall()
        out = []
        for r in rows:
            d: dict[str, Any] = {
                "stream_key": str(r["stream_key"]),
                "template_index": int(r["template_index"]),
                "template_kind": str(r["template_kind"]),
                "lib_version": str(r["detector_version"]),
                "detector_version": str(r["detector_version"]),
                "x": int(r["x"]),
                "y": int(r["y"]),
                "w": int(r["w"]),
                "h": int(r["h"]),
                "alpha": float(r["alpha"]),
                "deblendable": int(r["deblendable"]),
                "coverage_frac": float(r["coverage_frac"]),
                "approved": bool(r["approved"]),
                "blob_compressed_bytes": int((r["mask_zbytes"] or 0) + (r["gx_zbytes"] or 0)),
                "updated_at": str(r["updated_at"]),
            }
            try:
                meta = json.loads(r["meta_json"] or "{}")
                if isinstance(meta, dict):
                    for k, v in meta.items():
                        d.setdefault(k, v)
            except Exception:
                pass
            if include_blobs:
                d["mask_bytes"] = self._unpack_blob(r["mask_blob"])
                d["gx_bytes"] = self._unpack_blob(r["gx_blob"])
                d["gy_bytes"] = self._unpack_blob(r["gy_blob"])
                d["s_bytes"] = self._unpack_blob(r["alpha_s_blob"])
                d["cy_bytes"] = self._unpack_blob(r["alpha_cy_blob"])
            out.append(d)
        return out

    def set_stream_template_approval(self, stream_key: str, template_index: int, approved: bool) -> bool:
        now = _now_iso()
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE stream_templates SET approved = ?, updated_at = ? WHERE stream_key = ? AND template_index = ?",
                (1 if approved else 0, now, str(stream_key), int(template_index)),
            )
            conn.commit()
            return cur.rowcount > 0

    def record_tap_metrics(
        self,
        *,
        run_uid: str,
        tap_a_index: int,
        tap_b_index: int,
        tap_a_label: str,
        tap_b_label: str,
        diagnostic_plugin_id: str = "",
        sample_sec: float = 0.0,
        ssim: float | None = None,
        psnr: float | None = None,
        sharpness_pct: float | None = None,
        bad_edge_pct: float | None = None,
        block_ratio: float | None = None,
        seam_score: float | None = None,
        payload: dict[str, Any] | None = None,
    ) -> int:
        now = _now_iso()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO tap_metrics (
                    run_uid, tap_a_index, tap_b_index, tap_a_label, tap_b_label,
                    diagnostic_plugin_id, sample_sec, ssim, psnr, sharpness_pct,
                    bad_edge_pct, block_ratio, seam_score, payload_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_uid, int(tap_a_index), int(tap_b_index),
                    str(tap_a_label), str(tap_b_label), str(diagnostic_plugin_id),
                    round(float(sample_sec), 3),
                    ssim, psnr, sharpness_pct, bad_edge_pct, block_ratio, seam_score,
                    json.dumps(payload or {}), now,
                ),
            )
            conn.commit()
            return int(cur.lastrowid)

    def load_tap_metrics(self, run_uid: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM tap_metrics WHERE run_uid = ? ORDER BY id ASC",
                (run_uid,),
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            try:
                d["payload"] = json.loads(d.pop("payload_json") or "{}")
            except Exception:
                d["payload"] = {}
            out.append(d)
        return out
