"""
Dynamic Discovery, Hot-Reload & Parallel Multi-Detector Orchestration Registry for Commercial Detection Plugins.

Discovers plugins from:
  1. Built-in plugins: `ai-workers/vidclean_ai/comdetect_plugins/builtins/*.py`
  2. Optional drop-in plugin dir: `VIDCLEAN_COMDETECT_PLUGIN_DIR` env var

Execution architecture (3-stage parallel pipeline over a single GPU VRAM feature pass):
  - Stage 0 (Pre): `bug_scanner` (if enabled) + single-pass GPU `StreamFeatures` hydration.
  - Stage 1 (Parallel Signals): Atomic signal detectors (`ad_black_fade`, `ad_audio_silence_ch`,
    `ad_logo`, `ad_aspect_cc`, `ad_scene_cadence`, `ad_fingerprint`, `ad_fade_audio`) run
    concurrently via `ThreadPoolExecutor` over shared read-only `StreamFeatures`.
  - Stage 2 (Parallel Independent Commercial Detectors): Multiple independent break-level
    detectors (`comskip_blocks`, `ad_dp_solver`, optional `ad_gpu_scan`, and any custom drop-in
    commercial detectors) run **IN PARALLEL** via `ThreadPoolExecutor`!
  - Stage 3 (Adjudication): The chosen resolver (`ad_resolver@3.0.0` by default) adjudicates all
    competing detector proposals via Tier-1 Ad Fingerprints -> Tier-2 Automated Ambiguity
    Resolution -> Tier-3 Human Action Escalation.
"""

from __future__ import annotations

import importlib
import importlib.util
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from .api import (
    BaseDetectorPlugin,
    BaseResolverPlugin,
    DetectorContext,
    DetectorReport,
    PluginDescriptor,
)

# Execution stage roles (custom/third-party drop-in detectors default to Stage 2 parallel break detectors!)
_PRE_DETECTORS = {"bug_scanner"}
_SIGNAL_DETECTORS = {
    "ad_black_fade",
    "ad_audio_silence_ch",
    "ad_logo",
    "ad_aspect_cc",
    "ad_scene_cadence",
    "ad_fingerprint",
    "ad_fade_audio",
}
_FEATURE_BUS_USERS = {
    "ad_black_fade",
    "ad_audio_silence_ch",
    "ad_logo",
    "ad_aspect_cc",
    "ad_scene_cadence",
    "comskip_blocks",
    "ad_dp_solver",
}


def _semver_key(v: str) -> tuple[int, ...]:
    parts = []
    for p in str(v or "0").split("."):
        try:
            parts.append(int(p))
        except ValueError:
            parts.append(0)
    return tuple(parts)


class ComdetectPluginRegistry:
    """Thread-safe registry for versioned commercial detector & resolver plugins."""

    def __init__(self, extra_dirs: list[Path] | None = None) -> None:
        self._lock = threading.RLock()
        self._detectors: dict[tuple[str, str], type[BaseDetectorPlugin]] = {}
        self._resolvers: dict[tuple[str, str], type[BaseResolverPlugin]] = {}
        self._extra_dirs = list(extra_dirs or [])
        self.reload()

    def _plugin_dirs(self) -> list[Path]:
        dirs = [Path(__file__).resolve().parent / "builtins"]
        env_dir = os.environ.get("VIDCLEAN_COMDETECT_PLUGIN_DIR", "").strip()
        if env_dir:
            for item in env_dir.split(os.pathsep):
                if item:
                    dirs.append(Path(item))
        dirs.extend(self._extra_dirs)
        return [d for d in dirs if d.exists() and d.is_dir()]

    def _register_class(self, cls: Any) -> None:
        if not isinstance(cls, type):
            return
        if issubclass(cls, BaseDetectorPlugin) and cls is not BaseDetectorPlugin:
            desc = cls.describe()
            self._detectors[(desc.id, desc.version)] = cls
        elif issubclass(cls, BaseResolverPlugin) and cls is not BaseResolverPlugin:
            desc = cls.describe()
            self._resolvers[(desc.id, desc.version)] = cls

    def reload(self) -> dict[str, int]:
        """Scan plugin directories and (re)load all detector and resolver plugins."""
        with self._lock:
            self._detectors.clear()
            self._resolvers.clear()
            for pdir in self._plugin_dirs():
                for py_file in sorted(pdir.glob("*.py")):
                    if py_file.name.startswith("_"):
                        continue
                    mod_name = f"vidclean_comdetect_plugin_{pdir.name}_{py_file.stem}"
                    try:
                        spec = importlib.util.spec_from_file_location(mod_name, str(py_file))
                        if spec is None or spec.loader is None:
                            continue
                        mod = importlib.util.module_from_spec(spec)
                        sys.modules[mod_name] = mod
                        spec.loader.exec_module(mod)
                        if hasattr(mod, "register_plugins"):
                            for cls in mod.register_plugins():
                                self._register_class(cls)
                        elif hasattr(mod, "PLUGIN_CLASS"):
                            self._register_class(mod.PLUGIN_CLASS)
                        else:
                            for attr in vars(mod).values():
                                self._register_class(attr)
                    except Exception as exc:
                        print(f"[comdetect_plugins] failed loading {py_file}: {exc}", flush=True)
            return {
                "detectors": len(self._detectors),
                "resolvers": len(self._resolvers),
            }

    def list_plugins(self, kind: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            out: list[dict[str, Any]] = []
            if kind in (None, "detector"):
                for (_, _), cls in sorted(self._detectors.items()):
                    d = cls.describe().to_dict()
                    pid = d["id"]
                    d["role"] = (
                        "pre_scanner" if pid in _PRE_DETECTORS
                        else ("signal_detector" if pid in _SIGNAL_DETECTORS else "break_detector")
                    )
                    out.append(d)
            if kind in (None, "resolver"):
                for (_, _), cls in sorted(self._resolvers.items()):
                    d = cls.describe().to_dict()
                    d["role"] = "adjudicator"
                    out.append(d)
            return out

    def get_detector(self, plugin_id: str, version: str = "latest") -> BaseDetectorPlugin | None:
        with self._lock:
            if version != "latest":
                cls = self._detectors.get((plugin_id, version))
                return cls() if cls else None
            cands = [(ver, cls) for (pid, ver), cls in self._detectors.items() if pid == plugin_id]
            if not cands:
                return None
            cands.sort(key=lambda x: _semver_key(x[0]), reverse=True)
            return cands[0][1]()

    def get_resolver(self, plugin_id: str = "ad_resolver", version: str = "latest") -> BaseResolverPlugin | None:
        with self._lock:
            if version != "latest":
                cls = self._resolvers.get((plugin_id, version))
                return cls() if cls else None
            cands = [(ver, cls) for (pid, ver), cls in self._resolvers.items() if pid == plugin_id]
            if not cands:
                return None
            cands.sort(key=lambda x: _semver_key(x[0]), reverse=True)
            return cands[0][1]()

    @staticmethod
    def _make_worker_ctx(base: DetectorContext, params: dict[str, Any]) -> DetectorContext:
        """Create an isolated per-worker context sharing immutable data & thread-safe shared dict."""
        return DetectorContext(
            video_path=base.video_path,
            duration_sec=base.duration_sec,
            analysis=base.analysis,
            group_id=base.group_id,
            db=base.db,
            gpu_id=base.gpu_id,
            conservative_mode=base.conservative_mode,
            dump_features_path=base.dump_features_path,
            progress_cb=base.progress_cb,
            stream_progress_cb=base.stream_progress_cb,
            cancel_check=base.cancel_check,
            shared=base.shared,
            params=dict(params or {}),
        )

    def _run_detector_group(
        self,
        items: list[tuple[int, dict[str, Any], BaseDetectorPlugin]],
        ctx: DetectorContext,
        stage_name: str,
        *,
        parallel: bool,
        max_workers: int,
    ) -> list[tuple[int, dict[str, Any], list[DetectorReport]]]:
        """Run a stage of detector plugins either sequentially or in parallel worker threads."""
        if not items:
            return []

        def _exec_one(entry: tuple[int, dict[str, Any], BaseDetectorPlugin]) -> tuple[int, dict[str, Any], list[DetectorReport]]:
            orig_i, spec, det = entry
            if ctx.cancel_check:
                ctx.cancel_check()
            desc = det.describe()
            wctx = self._make_worker_ctx(ctx, dict(spec.get("params") or {}))
            dt0 = time.perf_counter()
            try:
                reps = det.run(wctx) or []
                el_ms = round((time.perf_counter() - dt0) * 1000.0, 3)
                run_meta = {
                    "detector": desc.id,
                    "version": desc.version,
                    "stage": stage_name,
                    "parallel": bool(parallel and len(items) > 1),
                    "report_count": len(reps),
                    "elapsed_sec": round(el_ms / 1000.0, 3),
                    "elapsed_ms": el_ms,
                    "status": "ok",
                    "params": dict(spec.get("params") or {}),
                }
                return (orig_i, run_meta, reps)
            except Exception as exc:
                el_ms = round((time.perf_counter() - dt0) * 1000.0, 3)
                run_meta = {
                    "detector": desc.id,
                    "version": desc.version,
                    "stage": stage_name,
                    "parallel": bool(parallel and len(items) > 1),
                    "report_count": 0,
                    "elapsed_sec": round(el_ms / 1000.0, 3),
                    "elapsed_ms": el_ms,
                    "status": "error",
                    "error": str(exc),
                    "params": dict(spec.get("params") or {}),
                }
                return (orig_i, run_meta, [])

        results: list[tuple[int, dict[str, Any], list[DetectorReport]]] = []
        if parallel and len(items) > 1:
            workers = max(2, min(max_workers, len(items)))
            with ThreadPoolExecutor(max_workers=workers, thread_name_prefix=f"vc_{stage_name}") as pool:
                futs = [pool.submit(_exec_one, entry) for entry in items]
                for fut in as_completed(futs):
                    results.append(fut.result())
            results.sort(key=lambda x: x[0])
        else:
            for entry in items:
                results.append(_exec_one(entry))
        return results

    def run_pipeline(
        self,
        ctx: DetectorContext,
        *,
        detector_specs: list[dict[str, Any]] | None = None,
        resolver_id: str = "ad_resolver",
        resolver_version: str = "latest",
        persist_reports: bool = True,
        parallel: bool = True,
        max_workers: int = 6,
    ) -> dict[str, Any]:
        """
        Execute all selected detector plugins across 3 stages:
          - Stage 0: Pre-scanners + single-pass GPU `StreamFeatures` hydration
          - Stage 1: Signal & Fingerprint detectors in parallel
          - Stage 2: Independent Break-Level Commercial Detectors (`comskip_blocks`, `ad_dp_solver`,
                     optional `ad_gpu_scan`, custom drop-ins) **IN PARALLEL**!
        Persists every raw `DetectorReport` into SQLite and invokes the chosen adjudicator/resolver.
        """
        t0 = time.perf_counter()
        if detector_specs is None:
            # Default V3 Parallel Multi-Detector Ensemble:
            #   - Stage 0: Shared corner BUG template learner (`bug_scanner`) + single GPU feature pass
            #   - Stage 1 (parallel): Atomic signals + Verified Commercial Fingerprints
            #   - Stage 2 (parallel): ComSkip (`comskip_blocks@1.0.0`) || Decomposed DP (`ad_dp_solver@2.0.0`)
            #   - Stage 3: 3-Tier Adjudicator (`ad_resolver@3.0.0`)
            detector_specs = [
                {"id": "bug_scanner", "version": "latest"},
                {"id": "ad_black_fade", "version": "2.0.0"},
                {"id": "ad_audio_silence_ch", "version": "2.0.0"},
                {"id": "ad_logo", "version": "2.0.0"},
                {"id": "ad_aspect_cc", "version": "1.0.0"},
                {"id": "ad_scene_cadence", "version": "1.0.0"},
                {"id": "ad_fingerprint", "version": "2.0.0"},
                {"id": "comskip_blocks", "version": "1.0.0"},
                {"id": "ad_dp_solver", "version": "2.0.0"},
            ]

        # Resolve instantiated plugins and partition into stages while preserving deterministic order
        stage0_pre: list[tuple[int, dict[str, Any], BaseDetectorPlugin]] = []
        stage1_sig: list[tuple[int, dict[str, Any], BaseDetectorPlugin]] = []
        stage2_brk: list[tuple[int, dict[str, Any], BaseDetectorPlugin]] = []

        uses_feature_bus = False
        has_legacy_gpu_scan = False
        for idx, spec in enumerate(detector_specs):
            pid = str(spec.get("id", ""))
            ver = str(spec.get("version", "latest"))
            det = self.get_detector(pid, ver)
            if det is None:
                continue
            if pid in _FEATURE_BUS_USERS:
                uses_feature_bus = True
            if pid == "ad_gpu_scan":
                has_legacy_gpu_scan = True

            if pid in _PRE_DETECTORS:
                stage0_pre.append((idx, spec, det))
            elif pid in _SIGNAL_DETECTORS:
                stage1_sig.append((idx, spec, det))
            else:
                stage2_brk.append((idx, spec, det))

        # Record whether legacy ad_gpu_scan breaks are needed; otherwise feature_bus runs
        # fast features_only GPU extraction (skipping redundant legacy C++ DP + 20fps boundary seeks!)
        ctx.shared["need_legacy_comdetect_breaks"] = bool(has_legacy_gpu_scan)

        # Legacy compatibility: if caller explicitly runs `ad_gpu_scan` alongside `ad_logo`/`ad_fade_audio`
        # without `stream_features`, run `ad_gpu_scan` first so `comdetect_raw` is populated for `ad_fade_audio`.
        if has_legacy_gpu_scan and "comdetect_raw" not in ctx.shared and not ctx.shared.get("features_path") and not ctx.shared.get("stream_features"):
            gpu_items = [x for x in stage2_brk if x[2].describe().id == "ad_gpu_scan"]
            stage2_brk = [x for x in stage2_brk if x[2].describe().id != "ad_gpu_scan"]
            stage0_pre.extend(gpu_items)

        # Create a V2 pipeline_runs record whenever SQLite is attached (Req #11 & #12)
        run_uid: str | None = None
        if persist_reports and ctx.db is not None and hasattr(ctx.db, "create_pipeline_run"):
            try:
                run_uid = ctx.db.create_pipeline_run(
                    run_kind="comdetect_scan",
                    group_id=str(ctx.group_id or ""),
                    config_snapshot={
                        "detectors": detector_specs,
                        "resolver_id": resolver_id,
                        "resolver_version": resolver_version,
                        "parallel": parallel,
                        "video_path": ctx.video_path,
                    },
                    gpu_id=int(ctx.gpu_id or 0),
                )
            except Exception:
                run_uid = None

        stage_outputs: list[tuple[int, dict[str, Any], list[DetectorReport]]] = []

        # Stage 0: Pre-scanners (sequential so templates feed into single-pass GPU feature extraction)
        stage_outputs.extend(
            self._run_detector_group(stage0_pre, ctx, "pre", parallel=False, max_workers=1)
        )

        # Hydrate single-pass GPU StreamFeatures ONCE on the main thread before parallel fan-out!
        if uses_feature_bus and "stream_features" not in ctx.shared:
            has_source = bool(ctx.shared.get("features_path")) or (
                bool(ctx.video_path) and ctx.video_path != "/dev/null" and ctx.duration_sec >= 60.0
            )
            if has_source:
                from .feature_bus import ensure_stream_features
                ensure_stream_features(ctx)

        # Stage 1: Signal-level & Verified Fingerprint detectors IN PARALLEL
        t_sig = time.perf_counter()
        s1_out = self._run_detector_group(
            stage1_sig, ctx, "parallel_signals", parallel=parallel, max_workers=max_workers
        )
        stage_outputs.extend(s1_out)
        stage1_reports = [r for _, _, reps in s1_out for r in reps]
        ctx.shared["stage1_reports"] = stage1_reports
        sig_wall_sec = round(time.perf_counter() - t_sig, 3)

        # Stage 2: Independent Break-Level Commercial Detectors IN PARALLEL (e.g. ComSkip || DP Solver || Custom!)
        t_brk = time.perf_counter()
        s2_out = self._run_detector_group(
            stage2_brk, ctx, "parallel_break_detectors", parallel=parallel, max_workers=max_workers
        )
        stage_outputs.extend(s2_out)
        brk_wall_sec = round(time.perf_counter() - t_brk, 3)

        # Record participating break-level detectors (INCLUDING any that returned 0 breaks!)
        participating_break_detectors = [
            meta["detector"]
            for _, meta, _ in (s2_out + [x for x in stage_outputs if x[1]["detector"] == "ad_gpu_scan"])
            if meta.get("status") == "ok"
        ]
        # Preserve order & deduplicate
        seen_bd: set[str] = set()
        ordered_bd: list[str] = []
        for bd in participating_break_detectors:
            if bd not in seen_bd:
                seen_bd.add(bd)
                ordered_bd.append(bd)
        ctx.shared["participating_break_detectors"] = ordered_bd

        # Sort back into deterministic spec order for logging & SQLite persistence
        stage_outputs.sort(key=lambda x: x[0])

        all_reports: list[DetectorReport] = []
        detector_runs: list[dict[str, Any]] = []
        for stage_i, (_orig_i, meta, reps) in enumerate(stage_outputs):
            all_reports.extend(reps)
            run_entry = {k: v for k, v in meta.items() if k not in ("elapsed_ms", "params")}
            detector_runs.append(run_entry)
            if run_uid and ctx.db is not None and hasattr(ctx.db, "record_plugin_invocation"):
                try:
                    ctx.db.record_plugin_invocation(
                        run_uid=run_uid,
                        stage_index=stage_i,
                        plugin_family="analyzer_detector",
                        plugin_id=meta["detector"],
                        plugin_version=meta["version"],
                        params=meta.get("params") or {},
                        status="completed" if meta["status"] == "ok" else "failed",
                        elapsed_ms=float(meta.get("elapsed_ms", 0.0)),
                        summary={
                            "stage": meta["stage"],
                            "parallel": meta["parallel"],
                            "report_count": meta["report_count"],
                            **({"error": meta["error"]} if "error" in meta else {}),
                        },
                    )
                except Exception:
                    pass

        rep_dicts = [r.to_dict() for r in all_reports]
        if persist_reports and ctx.db is not None and ctx.group_id:
            try:
                ctx.db.save_comdetect_reports(ctx.group_id, rep_dicts)
                if run_uid and hasattr(ctx.db, "save_detector_evidence"):
                    ctx.db.save_detector_evidence(run_uid=run_uid, group_id=ctx.group_id, reports=rep_dicts)
            except Exception as exc:
                print(f"[comdetect_plugins] failed saving reports to DB: {exc}", flush=True)

        rt0 = time.perf_counter()
        result = self.resolve_reports(
            all_reports,
            ctx,
            resolver_id=resolver_id,
            resolver_version=resolver_version,
            run_uid=run_uid,
            stage_index=len(stage_outputs),
        )
        if run_uid and ctx.db is not None and hasattr(ctx.db, "finish_pipeline_run"):
            try:
                ctx.db.finish_pipeline_run(
                    run_uid,
                    status="completed",
                    summary={
                        "breaks": len(result.get("commercials") or []),
                        "reports": len(all_reports),
                        "parallel": parallel,
                        "participating_break_detectors": ordered_bd,
                        "signal_stage_sec": sig_wall_sec,
                        "break_stage_sec": brk_wall_sec,
                        "resolve_ms": round((time.perf_counter() - rt0) * 1000.0, 2),
                    },
                )
            except Exception:
                pass
        result["run_uid"] = run_uid or ""
        result["detector_runs"] = detector_runs
        result["participating_break_detectors"] = ordered_bd
        result["parallel_execution"] = {
            "enabled": parallel,
            "signal_stage_sec": sig_wall_sec,
            "break_detector_stage_sec": brk_wall_sec,
            "break_detectors": ordered_bd,
        }
        result["detector_report_count"] = len(all_reports)
        result["plugin_pipeline_elapsed_sec"] = round(time.perf_counter() - t0, 3)
        return result

    def resolve_reports(
        self,
        reports: list[DetectorReport],
        ctx: DetectorContext,
        *,
        resolver_id: str = "ad_resolver",
        resolver_version: str = "latest",
        run_uid: str | None = None,
        stage_index: int = 0,
    ) -> dict[str, Any]:
        """Run a resolver / adjudicator plugin on existing DetectorReports (zero video rescanning!)."""
        resolver = self.get_resolver(resolver_id, resolver_version)
        if resolver is None:
            raise RuntimeError(f"Commercial resolver plugin not found: {resolver_id}@{resolver_version}")
        desc = resolver.describe()
        created_own_run = False
        active_run_uid = run_uid
        if not active_run_uid and ctx.db is not None and ctx.group_id and hasattr(ctx.db, "create_pipeline_run"):
            try:
                active_run_uid = ctx.db.create_pipeline_run(
                    run_kind="re_resolve",
                    group_id=str(ctx.group_id),
                    config_snapshot={"resolver_id": desc.id, "resolver_version": desc.version, "params": ctx.params},
                    gpu_id=int(ctx.gpu_id or 0),
                )
                created_own_run = True
            except Exception:
                active_run_uid = None
        t0 = time.perf_counter()
        out = resolver.resolve(reports, ctx)
        el_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        if active_run_uid and ctx.db is not None:
            try:
                if hasattr(ctx.db, "record_plugin_invocation"):
                    ctx.db.record_plugin_invocation(
                        run_uid=active_run_uid,
                        stage_index=stage_index,
                        plugin_family="resolver",
                        plugin_id=desc.id,
                        plugin_version=desc.version,
                        params=ctx.params,
                        status="completed",
                        elapsed_ms=el_ms,
                        summary={
                            "breaks": len(out.get("commercials") or []),
                            "reports_in": len(reports),
                            "adjudication_counts": (out.get("resolver_meta") or {}).get("adjudication_counts") or {},
                        },
                    )
                if ctx.group_id and hasattr(ctx.db, "save_resolver_decisions"):
                    ctx.db.save_resolver_decisions(
                        run_uid=active_run_uid,
                        group_id=str(ctx.group_id),
                        resolver_id=desc.id,
                        resolver_version=desc.version,
                        commercials=list(out.get("commercials") or []),
                    )
                if created_own_run and hasattr(ctx.db, "finish_pipeline_run"):
                    ctx.db.finish_pipeline_run(
                        active_run_uid,
                        status="completed",
                        summary={"breaks": len(out.get("commercials") or []), "resolve_ms": el_ms},
                    )
            except Exception:
                pass
        out["run_uid"] = active_run_uid or ""
        return out


_GLOBAL_REGISTRY: ComdetectPluginRegistry | None = None
_REG_LOCK = threading.Lock()


def get_comdetect_registry() -> ComdetectPluginRegistry:
    global _GLOBAL_REGISTRY
    with _REG_LOCK:
        if _GLOBAL_REGISTRY is None:
            _GLOBAL_REGISTRY = ComdetectPluginRegistry()
        return _GLOBAL_REGISTRY
