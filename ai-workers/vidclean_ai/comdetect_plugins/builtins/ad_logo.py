"""
Built-in Detector Plugin: `ad_logo@1.0.0`

Distinct network-logo absence detector built on the shared `logo_detect.py` templates
and `logo_match.cuh` GPU correlation signals. Emits coarse `"interval"` reports
(`edge_error_sec=4.0`, `says="ad"`) wherever the primary network BUG drops out.
"""

from __future__ import annotations

from typing import Any

from vidclean_ai.comdetect_plugins.api import (
    BaseDetectorPlugin,
    DetectorContext,
    DetectorReport,
    PluginDescriptor,
)


class AdLogoDetector(BaseDetectorPlugin):
    @classmethod
    def describe(cls) -> PluginDescriptor:
        return PluginDescriptor(
            id="ad_logo",
            version="1.0.0",
            kind="detector",
            name="Network Logo Absence Detector",
            description="Emits coarse ad-break intervals where the primary network corner BUG disappears and returns (uses shared logo_detect templates).",
            default_enabled=True,
            default_weight=1.0,
            params_schema=[
                {"name": "min_drop_delta", "type": "float", "default": 0.15, "description": "Minimum BUG drop/return delta to emit a logo-absence report"},
            ],
        )

    def run(self, ctx: DetectorContext) -> list[DetectorReport]:
        desc = self.describe()
        min_drop = float(ctx.params.get("min_drop_delta", 0.15))
        cd: dict[str, Any] | None = ctx.shared.get("comdetect_raw")
        if not cd or not cd.get("breaks"):
            return []

        dom_name = str(cd.get("dominant_bug_name") or "unknown")
        dom_corner = int(cd.get("dominant_bug_corner", -1))
        tpl_strength = float(cd.get("bug_template_strength", 0.0))

        reports: list[DetectorReport] = []
        for b in cd.get("breaks") or []:
            drop_d = float(b.get("bug_drop_delta", 0.0))
            ret_d = float(b.get("bug_return_delta", 0.0))
            peak_d = max(drop_d, ret_d)
            if peak_d < min_drop:
                continue
            conf = min(0.95, max(0.35, 0.45 + 0.55 * min(1.0, (drop_d + ret_d) * 0.65)))
            reports.append(DetectorReport(
                detector=desc.id,
                version=desc.version,
                kind="interval",
                start_sec=float(b["start_sec"]),
                end_sec=float(b["end_sec"]),
                says="ad",
                confidence=conf,
                edge_error_sec=4.0,  # Logo fade-out/in is typically +-2..4s around the true cut
                evidence={
                    "template": dom_name,
                    "corner": dom_corner,
                    "template_strength": round(tpl_strength, 3),
                    "bug_drop_delta": round(drop_d, 3),
                    "bug_return_delta": round(ret_d, 3),
                },
            ))
        return reports


PLUGIN_CLASS = AdLogoDetector
