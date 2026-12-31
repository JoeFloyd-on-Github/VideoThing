"""
Built-in Detector Plugin: `ad_gpu_scan@1.0.0`

Wraps the zero-copy CUDA `vidclean-core comdetect` GPU scan (using shared `logo_detect.py`
templates) and emits structured `DetectorReport` interval reports with full signal evidence.
Caches raw scan results in `ctx.shared["comdetect_raw"]` so sibling detectors (`ad_logo`,
`ad_fade_audio`) reuse the GPU pass with zero redundant decoding.
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from vidclean_ai.comdetect_plugins.api import (
    BaseDetectorPlugin,
    DetectorContext,
    DetectorReport,
    PluginDescriptor,
)


class AdGpuScanDetector(BaseDetectorPlugin):
    @classmethod
    def describe(cls) -> PluginDescriptor:
        return PluginDescriptor(
            id="ad_gpu_scan",
            version="1.0.0",
            kind="detector",
            name="CUDA GPU Audio+Video Commercial Scanner",
            description="Zero-copy NVDEC + CUDA sm_61 audio/video signal scanner & DP break candidate emitter using shared logo templates.",
            default_enabled=True,
            default_weight=1.0,
            params_schema=[
                {"name": "use_logo_templates", "type": "bool", "default": True, "description": "Use shared logo_detect.py templates"},
            ],
        )

    def run(self, ctx: DetectorContext) -> list[DetectorReport]:
        desc = self.describe()
        if ctx.duration_sec < 180.0 and "comdetect_raw" not in ctx.shared:
            return []

        cd: dict[str, Any] | None = ctx.shared.get("comdetect_raw")
        if cd is None:
            from vidclean_ai.gpu_store import GpuVideoStore

            use_templates = bool(ctx.params.get("use_logo_templates", True))
            logo_templates: str | None = ctx.shared.get("logo_templates_json")
            if use_templates and logo_templates is None:
                try:
                    from vidclean_ai.logo_detect import prepare_bug_hints_for_video
                    if ctx.progress_cb:
                        ctx.progress_cb(1, 3, "Learning this recording's logo templates...")
                    hints = prepare_bug_hints_for_video(ctx.video_path, compute_gpu=ctx.gpu_id)
                    if hints:
                        logo_templates = json.dumps(hints)
                        ctx.shared["logo_templates"] = hints
                        ctx.shared["logo_templates_json"] = logo_templates
                except Exception as exc:
                    print(f"[ad_gpu_scan] no logo templates, using built-in reader: {exc}", flush=True)

            store = GpuVideoStore.instance()
            if store.available:
                if ctx.progress_cb:
                    ctx.progress_cb(1, 3, "Running zero-copy NVDEC CUDA comdetect...")
                if ctx.cancel_check:
                    ctx.cancel_check()
                try:
                    cd = store.comdetect_from_vram(
                        ctx.video_path,
                        compute_gpu=ctx.gpu_id,
                        prefer_storage_gpu=-1,
                        progress_cb=ctx.stream_progress_cb,
                        dump_features_path=ctx.dump_features_path,
                        logo_templates=logo_templates,
                    )
                except Exception:
                    cd = None

            if cd is None:
                repo_root = Path(os.environ.get("VIDCLEAN_ROOT", Path(__file__).resolve().parents[4]))
                core_bin = repo_root / "core-cpp" / "build" / "vidclean-core"
                if core_bin.exists():
                    if ctx.cancel_check:
                        ctx.cancel_check()
                    cmd = [str(core_bin), "comdetect", ctx.video_path, "--gpu", str(ctx.gpu_id)]
                    if ctx.dump_features_path:
                        cmd.extend(["--dump-features", str(ctx.dump_features_path)])
                    logo_file = None
                    if logo_templates:
                        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
                            fh.write(logo_templates)
                            logo_file = fh.name
                        cmd.extend(["--logo-templates", logo_file])
                    try:
                        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
                        cd = json.loads(proc.stdout)
                    except Exception:
                        cd = None
                    finally:
                        if logo_file:
                            try:
                                os.unlink(logo_file)
                            except OSError:
                                pass

            if cd is not None:
                ctx.shared["comdetect_raw"] = cd

        if not cd or "breaks" not in cd:
            return []

        reports: list[DetectorReport] = []
        for b in cd.get("breaks") or []:
            s_sec = float(b["start_sec"])
            e_sec = float(b["end_sec"])
            snapped_s = bool(b.get("snapped_start_black_silence", False))
            snapped_e = bool(b.get("snapped_end_black_silence", False))
            # Edge precision: tight if both ends snapped to black/silence, coarser otherwise
            edge_err = 0.75 if (snapped_s and snapped_e) else (2.0 if (snapped_s or snapped_e) else 4.5)
            reports.append(DetectorReport(
                detector=desc.id,
                version=desc.version,
                kind="interval",
                start_sec=s_sec,
                end_sec=e_sec,
                says="ad",
                confidence=float(b.get("confidence", 0.85)),
                edge_error_sec=edge_err,
                evidence={
                    "break_id": b.get("id"),
                    "total_score": b.get("total_score", 0.0),
                    "start_score": b.get("start_score", 0.0),
                    "end_score": b.get("end_score", 0.0),
                    "bug_drop_delta": b.get("bug_drop_delta", 0.0),
                    "bug_return_delta": b.get("bug_return_delta", 0.0),
                    "loudness_delta_db": b.get("loudness_delta_db", 0.0),
                    "cut_rate_per_min": b.get("cut_rate_per_min", 0.0),
                    "snapped_start_black_silence": snapped_s,
                    "snapped_end_black_silence": snapped_e,
                    "start_fade_score": b.get("start_fade_score", 0.0),
                    "end_fade_score": b.get("end_fade_score", 0.0),
                    "deep_inspected_end": bool(b.get("deep_inspected_end", False)),
                    "needs_review": bool(b.get("needs_review", False)),
                    "reasoning": b.get("reasoning", ""),
                    "dominant_bug_name": cd.get("dominant_bug_name", ""),
                    "dominant_bug_corner": cd.get("dominant_bug_corner", -1),
                },
            ))
        return reports


PLUGIN_CLASS = AdGpuScanDetector
