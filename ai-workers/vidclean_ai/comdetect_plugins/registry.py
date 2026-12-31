"""
Dynamic Discovery, Hot-Reload & Orchestration Registry for Commercial Detection Plugins.

Discovers plugins from:
  1. Built-in plugins: `ai-workers/vidclean_ai/comdetect_plugins/builtins/*.py`
  2. Optional drop-in plugin dir: `VIDCLEAN_COMDETECT_PLUGIN_DIR` env var

Plugins can be added, updated, or swapped at runtime via `reload()` without rebuilding
or restarting VidClean.
"""

from __future__ import annotations

import importlib
import importlib.util
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any

from .api import (
    BaseDetectorPlugin,
    BaseResolverPlugin,
    DetectorContext,
    DetectorReport,
    PluginDescriptor,
)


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
                    out.append(cls.describe().to_dict())
            if kind in (None, "resolver"):
                for (_, _), cls in sorted(self._resolvers.items()):
                    out.append(cls.describe().to_dict())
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

    def run_pipeline(
        self,
        ctx: DetectorContext,
        *,
        detector_specs: list[dict[str, Any]] | None = None,
        resolver_id: str = "ad_resolver",
        resolver_version: str = "latest",
        persist_reports: bool = True,
    ) -> dict[str, Any]:
        """
        Execute all selected detector plugins -> persist every raw DetectorReport in SQLite ->
        run the chosen resolver plugin to produce final breaks + review flags.
        """
        t0 = time.perf_counter()
        if detector_specs is None:
            # Default V2 modular ComSkip + Fingerprint-First plugin chain (Req #6, #7, #8).
            # Legacy `ad_gpu_scan@1.0.0` & `ad_resolver@1.0.0` remain installed & selectable for diff-runs!
            detector_specs = [
                {"id": "bug_scanner", "version": "latest"},
                {"id": "ad_black_fade", "version": "2.0.0"},
                {"id": "ad_audio_silence_ch", "version": "2.0.0"},
                {"id": "ad_logo", "version": "2.0.0"},
                {"id": "ad_aspect_cc", "version": "1.0.0"},
                {"id": "ad_scene_cadence", "version": "1.0.0"},
                {"id": "ad_fingerprint", "version": "2.0.0"},
                {"id": "comskip_blocks", "version": "1.0.0"},
            ]

        all_reports: list[DetectorReport] = []
        detector_runs: list[dict[str, Any]] = []

        # Create a V2 pipeline_runs record whenever SQLite is attached (req #11 & #12)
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
                        "video_path": ctx.video_path,
                    },
                    gpu_id=int(ctx.gpu_id or 0),
                )
            except Exception:
                run_uid = None

        for stage_i, spec in enumerate(detector_specs):
            if ctx.cancel_check:
                ctx.cancel_check()
            pid = str(spec.get("id", ""))
            ver = str(spec.get("version", "latest"))
            det = self.get_detector(pid, ver)
            if det is None:
                continue
            desc = det.describe()
            prev_params = ctx.params
            ctx.params = dict(spec.get("params") or {})
            dt0 = time.perf_counter()
            try:
                reps = det.run(ctx) or []
                all_reports.extend(reps)
                el_ms = round((time.perf_counter() - dt0) * 1000.0, 3)
                detector_runs.append({
                    "detector": desc.id,
                    "version": desc.version,
                    "report_count": len(reps),
                    "elapsed_sec": round(el_ms / 1000.0, 3),
                    "status": "ok",
                })
                if run_uid and ctx.db is not None and hasattr(ctx.db, "record_plugin_invocation"):
                    ctx.db.record_plugin_invocation(
                        run_uid=run_uid,
                        stage_index=stage_i,
                        plugin_family="analyzer_detector",
                        plugin_id=desc.id,
                        plugin_version=desc.version,
                        params=ctx.params,
                        status="completed",
                        elapsed_ms=el_ms,
                        summary={"report_count": len(reps)},
                    )
            except Exception as exc:
                el_ms = round((time.perf_counter() - dt0) * 1000.0, 3)
                detector_runs.append({
                    "detector": desc.id,
                    "version": desc.version,
                    "report_count": 0,
                    "elapsed_sec": round(el_ms / 1000.0, 3),
                    "status": "error",
                    "error": str(exc),
                })
                if run_uid and ctx.db is not None and hasattr(ctx.db, "record_plugin_invocation"):
                    ctx.db.record_plugin_invocation(
                        run_uid=run_uid,
                        stage_index=stage_i,
                        plugin_family="analyzer_detector",
                        plugin_id=desc.id,
                        plugin_version=desc.version,
                        params=ctx.params,
                        status="failed",
                        elapsed_ms=el_ms,
                        summary={"error": str(exc)},
                    )
            finally:
                ctx.params = prev_params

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
            stage_index=len(detector_specs),
        )
        if run_uid and ctx.db is not None and hasattr(ctx.db, "finish_pipeline_run"):
            try:
                ctx.db.finish_pipeline_run(
                    run_uid,
                    status="completed",
                    summary={
                        "breaks": len(result.get("commercials") or []),
                        "reports": len(all_reports),
                        "resolve_ms": round((time.perf_counter() - rt0) * 1000.0, 2),
                    },
                )
            except Exception:
                pass
        result["run_uid"] = run_uid or ""
        result["detector_runs"] = detector_runs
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
        """Run a resolver plugin on existing DetectorReports (zero video rescanning!)."""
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
                        summary={"breaks": len(out.get("commercials") or []), "reports_in": len(reports)},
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
    if _GLOBAL_REGISTRY is None:
        with _REG_LOCK:
            if _GLOBAL_REGISTRY is None:
                _GLOBAL_REGISTRY = ComdetectPluginRegistry()
    return _GLOBAL_REGISTRY
