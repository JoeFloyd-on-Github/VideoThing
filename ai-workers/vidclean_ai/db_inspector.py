"""
Comprehensive Database & Runtime Inspection Engine for VidClean (Req #12).

Shared by:
  - CLI (`scripts/vidclean-inspect`) — scriptable tables & `--json` for user, pytest, and AI
  - REST API (`/api/inspect/*`) — powers Web UI Inspector Tab & test automation
  - Web UI (`DbInspectorTab.tsx`) — interactive visual inspection of runs, evidence, VRAM & SQL

Allows inspecting:
  1. Pipeline run ledger (`pipeline_runs` + `run_plugin_invocations` + `tap_metrics`)
  2. Timestamp evidence drilldown (`explain_timestamp`: every detector's intervals/edges/cutpoints,
     resolver decisions, fingerprint hits, and active stream templates around any `T ± window`)
  3. Side-by-side Run A vs. Run B comparison (`diff_runs`, scored against human-reviewed cuts if available)
  4. Stream BUG/banner template table (`stream_templates` BLOB sizes, approvals, live VRAM residency)
  5. Commercial fingerprint & airing catalog stats
  6. Live GPU VRAM residency (`TieredVideoStore` buffers + `VramBlobPool` blobs + `nvidia-smi` telemetry)
  7. Strict SemVer major-version compatibility audit across all installed plugins
  8. Safe read-only SQLite query runner (`mode=ro`, SELECT/PRAGMA/EXPLAIN only)
"""

from __future__ import annotations

import json
import re
import sqlite3
import subprocess
from pathlib import Path
from typing import Any

from .db import DEFAULT_DB_PATH, VidCleanDB


_ALLOWED_SQL_RE = re.compile(r"^\s*(SELECT|WITH|PRAGMA|EXPLAIN)\b", re.IGNORECASE)
_FORBIDDEN_SQL_RE = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|ATTACH|DETACH|VACUUM|REINDEX|BEGIN|COMMIT|ROLLBACK)\b",
    re.IGNORECASE,
)


def _fmt_bytes(n: int) -> str:
    val = float(max(0, int(n)))
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if val < 1024.0 or unit == "TB":
            return f"{val:.1f} {unit}" if unit != "B" else f"{int(val)} B"
        val /= 1024.0
    return f"{val:.1f} TB"


class VidCleanInspector:
    def __init__(self, db_path: str | Path = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db = VidCleanDB(self.db_path)

    def _connect_ro(self) -> sqlite3.Connection:
        uri = f"file:{self.db_path.resolve()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True, timeout=15.0)
        conn.row_factory = sqlite3.Row
        return conn

    def get_summary(self) -> dict[str, Any]:
        """High-level database health, table row counts, schema version, and recent activity."""
        tables = [
            "media_groups",
            "versions",
            "pipeline_runs",
            "run_plugin_invocations",
            "detector_evidence",
            "resolver_decisions",
            "stream_templates",
            "tap_metrics",
            "plugin_catalog",
            "comdetect_reports",
            "commercial_fingerprints",
            "commercial_fp_hashes",
            "commercial_airings",
            "commercial_ai_queue",
        ]
        counts: dict[str, int] = {}
        schema_ver = 0
        with self._connect_ro() as conn:
            schema_ver = int(conn.execute("PRAGMA user_version").fetchone()[0])
            existing = {
                r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
            }
            for t in tables:
                if t in existing:
                    counts[t] = int(conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0])
                else:
                    counts[t] = 0
            recent_groups = [
                dict(r) for r in conn.execute(
                    "SELECT group_id, title, status, current_stage, updated_at FROM media_groups ORDER BY updated_at DESC LIMIT 12"
                ).fetchall()
            ]
        db_size = self.db_path.stat().st_size if self.db_path.exists() else 0
        return {
            "db_path": str(self.db_path),
            "db_size_bytes": db_size,
            "db_size_human": _fmt_bytes(db_size),
            "schema_user_version": schema_ver,
            "table_counts": counts,
            "recent_groups": recent_groups,
        }

    def list_runs(
        self,
        *,
        group_id: str | None = None,
        run_kind: str | None = None,
        limit: int = 30,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        args: list[Any] = []
        if group_id:
            clauses.append("r.group_id = ?")
            args.append(group_id)
        if run_kind:
            clauses.append("r.run_kind = ?")
            args.append(run_kind)
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        args.append(max(1, min(500, int(limit))))
        with self._connect_ro() as conn:
            rows = conn.execute(
                f"""
                SELECT r.*,
                       (SELECT COUNT(*) FROM run_plugin_invocations p WHERE p.run_uid = r.run_uid) AS plugin_count,
                       (SELECT COUNT(*) FROM detector_evidence e WHERE e.run_uid = r.run_uid) AS evidence_count,
                       (SELECT COUNT(*) FROM resolver_decisions d WHERE d.run_uid = r.run_uid) AS decision_count,
                       (SELECT COUNT(*) FROM tap_metrics tm WHERE tm.run_uid = r.run_uid) AS tap_metric_count
                FROM pipeline_runs r
                {where}
                ORDER BY r.created_at DESC
                LIMIT ?
                """,
                args,
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            for jf, target in (("config_snapshot_json", "config_snapshot"), ("summary_json", "summary")):
                try:
                    d[target] = json.loads(d.pop(jf) or "{}")
                except Exception:
                    d[target] = {}
            out.append(d)
        return out

    def get_run_detail(self, run_uid: str) -> dict[str, Any] | None:
        with self._connect_ro() as conn:
            row = conn.execute("SELECT * FROM pipeline_runs WHERE run_uid = ?", (run_uid,)).fetchone()
            if not row:
                return None
            run = dict(row)
            run["config_snapshot"] = json.loads(run.pop("config_snapshot_json") or "{}")
            run["summary"] = json.loads(run.pop("summary_json") or "{}")

            inv_rows = conn.execute(
                "SELECT * FROM run_plugin_invocations WHERE run_uid = ? ORDER BY stage_index ASC, id ASC",
                (run_uid,),
            ).fetchall()
            invocations = []
            for ir in inv_rows:
                idict = dict(ir)
                idict["params"] = json.loads(idict.pop("params_json") or "{}")
                idict["summary"] = json.loads(idict.pop("summary_json") or "{}")
                invocations.append(idict)

            ev_summary_rows = conn.execute(
                """
                SELECT detector_id, detector_version, kind, says, COUNT(*) AS cnt,
                       AVG(confidence) AS avg_conf
                FROM detector_evidence
                WHERE run_uid = ?
                GROUP BY detector_id, detector_version, kind, says
                ORDER BY detector_id ASC
                """,
                (run_uid,),
            ).fetchall()
            evidence_summary = [dict(r) for r in ev_summary_rows]

        decisions = self.db.load_resolver_decisions(run_uid=run_uid)
        tap_metrics = self.db.load_tap_metrics(run_uid=run_uid)
        return {
            "run": run,
            "plugin_invocations": invocations,
            "evidence_summary": evidence_summary,
            "resolver_decisions": decisions,
            "tap_metrics": tap_metrics,
        }

    def explain_timestamp(
        self,
        group_id: str,
        at_sec: float,
        window_sec: float = 30.0,
        run_uid: str | None = None,
    ) -> dict[str, Any]:
        """
        Return every piece of evidence, decision, fingerprint airing, and active template
        around `[at_sec - window_sec, at_sec + window_sec]` for a recording.
        """
        lo = max(0.0, float(at_sec) - float(window_sec))
        hi = float(at_sec) + float(window_sec)

        with self._connect_ro() as conn:
            grp = conn.execute("SELECT group_id, title, status FROM media_groups WHERE group_id = ?", (group_id,)).fetchone()
            target_run_uid = run_uid
            if not target_run_uid:
                latest_ev = conn.execute(
                    "SELECT run_uid FROM detector_evidence WHERE group_id = ? ORDER BY id DESC LIMIT 1",
                    (group_id,),
                ).fetchone()
                if latest_ev and latest_ev["run_uid"]:
                    target_run_uid = str(latest_ev["run_uid"])

            # Load V2 detector_evidence (or fall back to legacy comdetect_reports)
            ev_rows = self.db.load_detector_evidence(
                run_uid=target_run_uid if target_run_uid else None,
                group_id=group_id,
                start_sec=lo,
                end_sec=hi,
            )
            if not ev_rows:
                legacy = conn.execute(
                    """
                    SELECT detector AS detector_id, version AS detector_version, kind,
                           start_sec, end_sec, says, confidence AS score, confidence,
                           edge_error_sec, evidence_json, created_at
                    FROM comdetect_reports
                    WHERE group_id = ? AND end_sec >= ? AND start_sec <= ?
                    ORDER BY start_sec ASC
                    """,
                    (group_id, lo, hi),
                ).fetchall()
                for lr in legacy:
                    d = dict(lr)
                    d["evidence"] = json.loads(d.pop("evidence_json") or "{}")
                    ev_rows.append(d)

            # Overlapping resolver decisions + active version commercials
            decisions = [
                d for d in self.db.load_resolver_decisions(run_uid=target_run_uid, group_id=group_id)
                if float(d["end_sec"]) >= lo and float(d["start_sec"]) <= hi
            ]
            ver_row = conn.execute(
                "SELECT commercials_json, cuts_reviewed_at, cuts_reviewed_by FROM versions WHERE group_id = ? ORDER BY updated_at DESC LIMIT 1",
                (group_id,),
            ).fetchone()
            current_cuts: list[dict[str, Any]] = []
            if ver_row and ver_row["commercials_json"]:
                try:
                    all_cuts = json.loads(ver_row["commercials_json"])
                    current_cuts = [
                        c for c in all_cuts
                        if float(c.get("end_sec", 0)) >= lo and float(c.get("start_sec", 0)) <= hi
                    ]
                except Exception:
                    pass

            # Overlapping commercial fingerprint airings
            air_rows = conn.execute(
                """
                SELECT a.*, f.brand, f.product, f.category, f.summary, f.is_promo
                FROM commercial_airings a
                LEFT JOIN commercial_fingerprints f ON f.ad_fp_id = a.ad_fp_id
                WHERE a.group_id = ? AND a.end_sec >= ? AND a.start_sec <= ?
                ORDER BY a.start_sec ASC
                """,
                (group_id, lo, hi),
            ).fetchall()
            airings = [dict(r) for r in air_rows]

        # Group evidence cleanly by detector_id
        by_detector: dict[str, list[dict[str, Any]]] = {}
        for ev in ev_rows:
            by_detector.setdefault(str(ev.get("detector_id", "unknown")), []).append(ev)

        in_cut = any(float(c.get("start_sec", 0)) <= at_sec <= float(c.get("end_sec", 0)) for c in current_cuts)
        return {
            "group_id": group_id,
            "title": str(grp["title"]) if grp else group_id,
            "run_uid": target_run_uid or "",
            "at_sec": round(float(at_sec), 3),
            "window": [round(lo, 3), round(hi, 3)],
            "verdict_at_timestamp": "commercial" if in_cut else "show",
            "current_cuts_in_window": current_cuts,
            "resolver_decisions_in_window": decisions,
            "fingerprint_airings_in_window": airings,
            "evidence_by_detector": by_detector,
            "total_evidence_items": len(ev_rows),
        }

    def diff_runs(self, run_uid_a: str, run_uid_b: str) -> dict[str, Any]:
        """Compare two pipeline runs: plugin versions/timings, commercial breaks, tap metrics, and truth accuracy."""
        det_a = self.get_run_detail(run_uid_a)
        det_b = self.get_run_detail(run_uid_b)
        if not det_a or not det_b:
            return {"error": "One or both run_uids not found", "run_a": run_uid_a, "run_b": run_uid_b}

        dec_a = det_a["resolver_decisions"]
        dec_b = det_b["resolver_decisions"]

        # Pair breaks by overlap / nearest center
        matched_pairs: list[dict[str, Any]] = []
        used_b: set[int] = set()
        for a in dec_a:
            best_j = -1
            best_ov = 0.0
            for j, b in enumerate(dec_b):
                if j in used_b:
                    continue
                ov = max(0.0, min(a["end_sec"], b["end_sec"]) - max(a["start_sec"], b["start_sec"]))
                if ov > best_ov:
                    best_ov = ov
                    best_j = j
            if best_j >= 0:
                used_b.add(best_j)
                b = dec_b[best_j]
                matched_pairs.append({
                    "a": [a["start_sec"], a["end_sec"]],
                    "b": [b["start_sec"], b["end_sec"]],
                    "delta_start_sec": round(b["start_sec"] - a["start_sec"], 3),
                    "delta_end_sec": round(b["end_sec"] - a["end_sec"], 3),
                    "pinned_a": [a.get("start_pinned_by"), a.get("end_pinned_by")],
                    "pinned_b": [b.get("start_pinned_by"), b.get("end_pinned_by")],
                })
            else:
                matched_pairs.append({
                    "a": [a["start_sec"], a["end_sec"]],
                    "b": None,
                    "status": "only_in_a",
                })
        for j, b in enumerate(dec_b):
            if j not in used_b:
                matched_pairs.append({
                    "a": None,
                    "b": [b["start_sec"], b["end_sec"]],
                    "status": "only_in_b",
                })

        # If both runs belong to the same group and it has human-reviewed cuts, compute exact error seconds!
        truth_score = None
        gid = det_a["run"].get("group_id") or det_b["run"].get("group_id")
        if gid:
            with self._connect_ro() as conn:
                vrow = conn.execute(
                    "SELECT commercials_json, cuts_reviewed_at FROM versions WHERE group_id = ? ORDER BY updated_at DESC LIMIT 1",
                    (gid,),
                ).fetchone()
            if vrow and vrow["commercials_json"]:
                try:
                    truth = json.loads(vrow["commercials_json"])
                    if any(bool(c.get("human_verified")) for c in truth) or vrow["cuts_reviewed_at"]:
                        truth_spans = [(float(c["start_sec"]), float(c["end_sec"])) for c in truth]
                        truth_score = {
                            "truth_breaks": len(truth_spans),
                            "run_a": self._score_against_truth([(x["start_sec"], x["end_sec"]) for x in dec_a], truth_spans),
                            "run_b": self._score_against_truth([(x["start_sec"], x["end_sec"]) for x in dec_b], truth_spans),
                        }
                except Exception:
                    pass

        return {
            "run_a": {
                "run_uid": run_uid_a,
                "run_kind": det_a["run"]["run_kind"],
                "duration_sec": det_a["run"]["duration_sec"],
                "breaks": len(dec_a),
                "plugins": [
                    f"{p['plugin_id']}@{p['plugin_version']} ({p['elapsed_ms']:.1f}ms)"
                    for p in det_a["plugin_invocations"]
                ],
            },
            "run_b": {
                "run_uid": run_uid_b,
                "run_kind": det_b["run"]["run_kind"],
                "duration_sec": det_b["run"]["duration_sec"],
                "breaks": len(dec_b),
                "plugins": [
                    f"{p['plugin_id']}@{p['plugin_version']} ({p['elapsed_ms']:.1f}ms)"
                    for p in det_b["plugin_invocations"]
                ],
            },
            "break_diffs": matched_pairs,
            "truth_accuracy": truth_score,
        }

    @staticmethod
    def _score_against_truth(
        pred: list[tuple[float, float]],
        truth: list[tuple[float, float]],
    ) -> dict[str, float]:
        """Compute exact seconds of movie wrongly cut (FP) and seconds of ads missed (FN) at 0.5s grid."""
        if not pred and not truth:
            return {"movie_cut_sec": 0.0, "ads_missed_sec": 0.0, "f1": 1.0}
        max_t = max([e for _, e in pred] + [e for _, e in truth] + [1.0])
        step = 0.5
        fp = fn = tp = 0.0
        t = 0.0
        while t < max_t:
            in_p = any(s <= t < e for s, e in pred)
            in_t = any(s <= t < e for s, e in truth)
            if in_p and in_t:
                tp += step
            elif in_p and not in_t:
                fp += step
            elif in_t and not in_p:
                fn += step
            t += step
        denom = 2.0 * tp + fp + fn
        return {
            "movie_cut_sec": round(fp, 1),
            "ads_missed_sec": round(fn, 1),
            "f1": round((2.0 * tp / denom) if denom > 0 else 1.0, 4),
        }

    def inspect_templates(self, stream_key: str | None = None, limit: int = 100) -> dict[str, Any]:
        from .gpu_store import GpuVideoStore

        store = GpuVideoStore.instance()
        vram_keys = {b["key"] for b in (store.vram_blob_list().get("blobs") or [])} if store.available else set()

        with self._connect_ro() as conn:
            if stream_key:
                rows = conn.execute(
                    """
                    SELECT stream_key, template_index, template_kind, detector_version,
                           x, y, w, h, alpha, deblendable, coverage_frac, approved,
                           LENGTH(mask_blob) AS mask_zbytes, LENGTH(gx_blob) AS gx_zbytes,
                           LENGTH(gy_blob) AS gy_zbytes, updated_at
                    FROM stream_templates
                    WHERE stream_key = ?
                    ORDER BY template_index ASC
                    LIMIT ?
                    """,
                    (stream_key, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT stream_key, template_index, template_kind, detector_version,
                           x, y, w, h, alpha, deblendable, coverage_frac, approved,
                           LENGTH(mask_blob) AS mask_zbytes, LENGTH(gx_blob) AS gx_zbytes,
                           LENGTH(gy_blob) AS gy_zbytes, updated_at
                    FROM stream_templates
                    ORDER BY updated_at DESC, stream_key ASC, template_index ASC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()

        items = []
        for r in rows:
            d = dict(r)
            d["approved"] = bool(d["approved"])
            ztotal = int((d.get("mask_zbytes") or 0) + (d.get("gx_zbytes") or 0) + (d.get("gy_zbytes") or 0))
            d["total_blob_bytes"] = ztotal
            d["in_vram"] = f"tpl:{d['stream_key']}:{d['template_index']}:mask" in vram_keys
            items.append(d)
        return {"count": len(items), "templates": items}

    def inspect_vram(self) -> dict[str, Any]:
        from .gpu_store import GpuVideoStore

        store = GpuVideoStore.instance()
        buffers = store.list_resident_buffers() if store.available else {"count": 0, "buffers": []}
        blobs = store.vram_blob_list() if store.available else {"count": 0, "blobs": []}

        gpus: list[dict[str, Any]] = []
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=index,name,memory.used,memory.total,utilization.gpu,temperature.gpu",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=3,
            )
            for line in out.strip().splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 6:
                    gpus.append({
                        "index": int(parts[0]),
                        "name": parts[1],
                        "vram_used_mb": int(parts[2]),
                        "vram_total_mb": int(parts[3]),
                        "gpu_util_pct": int(parts[4]),
                        "temp_c": int(parts[5]),
                    })
        except Exception:
            pass

        return {
            "core_loaded": store.available,
            "gpus": gpus,
            "resident_buffers": buffers,
            "vram_blobs": blobs,
        }

    def execute_readonly_sql(self, sql: str, limit: int = 200) -> dict[str, Any]:
        q = (sql or "").strip().rstrip(";")
        if not q:
            return {"error": "Empty SQL query"}
        if not _ALLOWED_SQL_RE.match(q) or _FORBIDDEN_SQL_RE.search(q):
            return {"error": "Only read-only SELECT / WITH / PRAGMA / EXPLAIN queries are permitted"}
        if ";" in q:
            return {"error": "Multiple statements are not permitted"}
        with self._connect_ro() as conn:
            cur = conn.execute(q)
            cols = [d[0] for d in (cur.description or [])]
            raw_rows = cur.fetchmany(max(1, min(1000, int(limit))))
            rows = []
            for r in raw_rows:
                rec = {}
                for c in cols:
                    v = r[c]
                    if isinstance(v, (bytes, bytearray)):
                        rec[c] = f"<BLOB {len(v)} bytes>"
                    else:
                        rec[c] = v
                rows.append(rec)
        return {"columns": cols, "row_count": len(rows), "truncated": len(rows) >= limit, "rows": rows}
