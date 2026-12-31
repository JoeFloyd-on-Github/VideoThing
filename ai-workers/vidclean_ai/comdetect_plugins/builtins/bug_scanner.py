"""
Built-in Optional Scanner Plugin: `bug_scanner@1.0.0`

Runs the versioned shared BUG detection library (`vidclean_ai.logo_detect` +
`vidclean/logo_match.cuh`) during the initial/commercial scan:
  - Finds ALL corner BUGs (primary + swapped secondary BUGs) in the stream using
    the exact same library `bug_removal` uses (zero duplicate detection code!).
  - Persists discovered BUGs into the per-stream Known-BUG Table (`stream_bugs` in SQLite)
    keyed by stream path/group + library version, so both `ad_logo` and downstream
    `bug_removal` immediately reuse the stream's known BUGs with higher sensitivity.
  - Emits a structured `DetectorReport` (`kind="track"`, `says="unknown"`) carrying
    the BUG table & library version metadata for inspection and downstream plugins.
"""

from __future__ import annotations

import json
from typing import Any

from vidclean_ai.comdetect_plugins.api import (
    BaseDetectorPlugin,
    DetectorContext,
    DetectorReport,
    PluginDescriptor,
)
from vidclean_ai.logo_detect import BUG_DETECT_LIB_VERSION, prepare_bug_hints_for_video


class BugScannerPlugin(BaseDetectorPlugin):
    @classmethod
    def describe(cls) -> PluginDescriptor:
        return PluginDescriptor(
            id="bug_scanner",
            version="1.0.0",
            kind="detector",
            name=f"Shared-Library BUG Scanner (lib v{BUG_DETECT_LIB_VERSION})",
            description=(
                "Optional scan plugin using the versioned shared BUG detection library to find all "
                "static/swapped corner BUGs, populate the per-stream Known-BUG Table, and emit a BUG "
                "report for both commercial detection and downstream BUG removal."
            ),
            default_enabled=True,
            default_weight=1.0,
            params_schema=[
                {"name": "use_cached_table", "type": "bool", "default": True, "description": "Reuse per-stream Known-BUG Table if already built with current library version"},
            ],
        )

    def run(self, ctx: DetectorContext) -> list[DetectorReport]:
        desc = self.describe()
        if not ctx.video_path or ctx.duration_sec < 30.0:
            return []

        stream_key = str(ctx.group_id or ctx.video_path)
        use_cached = bool(ctx.params.get("use_cached_table", True))
        hints: list[dict[str, Any]] = []

        if use_cached and ctx.db is not None and hasattr(ctx.db, "load_stream_bugs"):
            try:
                saved = ctx.db.load_stream_bugs(stream_key, lib_version=BUG_DETECT_LIB_VERSION)
                if saved:
                    hints = saved
            except Exception:
                pass

        if not hints:
            if ctx.progress_cb:
                ctx.progress_cb(1, 3, f"Running shared BUG detector (lib v{BUG_DETECT_LIB_VERSION})...")
            hints = prepare_bug_hints_for_video(ctx.video_path, compute_gpu=ctx.gpu_id)
            if hints and ctx.db is not None and hasattr(ctx.db, "save_stream_bugs"):
                try:
                    ctx.db.save_stream_bugs(stream_key, BUG_DETECT_LIB_VERSION, hints)
                except Exception as exc:
                    print(f"[bug_scanner] failed saving stream_bugs: {exc}", flush=True)

        if hints:
            ctx.shared["logo_templates"] = hints
            ctx.shared["logo_templates_json"] = json.dumps(hints)

        return [
            DetectorReport(
                detector=desc.id,
                version=desc.version,
                kind="track",
                start_sec=0.0,
                end_sec=float(ctx.duration_sec),
                says="unknown",
                confidence=1.0 if hints else 0.0,
                edge_error_sec=0.0,
                evidence={
                    "lib_version": BUG_DETECT_LIB_VERSION,
                    "bug_count": len(hints),
                    "bugs": [
                        {
                            "x": h.get("x"),
                            "y": h.get("y"),
                            "w": h.get("w"),
                            "h": h.get("h"),
                            "alpha": h.get("alpha"),
                            "deblendable": h.get("deblendable"),
                            "coverage_frac": h.get("coverage_frac"),
                        }
                        for h in hints
                    ],
                },
            )
        ]


PLUGIN_CLASS = BugScannerPlugin
