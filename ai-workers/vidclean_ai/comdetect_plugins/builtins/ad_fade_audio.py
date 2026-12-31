"""
Built-in Detector Plugin: `ad_fade_audio@1.0.0`

Distinct black-frame, fade-to-black ramp, and audio silence/loudness boundary detector.
Emits high-precision `"edge"` reports (`edge_error_sec=0.35`) that pin exact commercial
start and end transitions for `ad_resolver`.
"""

from __future__ import annotations

from typing import Any

from vidclean_ai.comdetect_plugins.api import (
    BaseDetectorPlugin,
    DetectorContext,
    DetectorReport,
    PluginDescriptor,
)


class AdFadeAudioDetector(BaseDetectorPlugin):
    @classmethod
    def describe(cls) -> PluginDescriptor:
        return PluginDescriptor(
            id="ad_fade_audio",
            version="1.0.0",
            kind="detector",
            name="Fade-to-Black & Audio Silence/Loudness Edge Detector",
            description="Emits precise boundary edge reports where black/silence gates, fade ramps, or loudness shifts pin commercial transitions.",
            default_enabled=True,
            default_weight=0.85,
            params_schema=[
                {"name": "min_fade_score", "type": "float", "default": 0.25, "description": "Minimum fade ramp score for unsnapped edge reports"},
            ],
        )

    def run(self, ctx: DetectorContext) -> list[DetectorReport]:
        desc = self.describe()
        min_fade = float(ctx.params.get("min_fade_score", 0.25))
        reports: list[DetectorReport] = []

        # 1. Precise start/end edges from GPU audio+video comdetect pass
        cd: dict[str, Any] | None = ctx.shared.get("comdetect_raw")
        if cd and cd.get("breaks"):
            for b in cd.get("breaks") or []:
                s_sec = float(b["start_sec"])
                e_sec = float(b["end_sec"])
                snap_s = bool(b.get("snapped_start_black_silence", False))
                snap_e = bool(b.get("snapped_end_black_silence", False))
                fade_s = float(b.get("start_fade_score", 0.0))
                fade_e = float(b.get("end_fade_score", 0.0))
                loud_db = float(b.get("loudness_delta_db", 0.0))

                if snap_s or fade_s >= min_fade:
                    reports.append(DetectorReport(
                        detector=desc.id,
                        version=desc.version,
                        kind="edge",
                        start_sec=s_sec,
                        end_sec=s_sec,
                        says="ad",
                        confidence=0.90 if snap_s else min(0.80, 0.45 + fade_s * 0.5),
                        edge_error_sec=0.30 if snap_s else 1.25,
                        evidence={
                            "role": "break_start",
                            "snapped_black_silence": snap_s,
                            "fade_score": round(fade_s, 3),
                            "loudness_delta_db": round(loud_db, 2),
                        },
                    ))
                if snap_e or fade_e >= min_fade:
                    reports.append(DetectorReport(
                        detector=desc.id,
                        version=desc.version,
                        kind="edge",
                        start_sec=e_sec,
                        end_sec=e_sec,
                        says="show",
                        confidence=0.90 if snap_e else min(0.80, 0.45 + fade_e * 0.5),
                        edge_error_sec=0.30 if snap_e else 1.25,
                        evidence={
                            "role": "break_end",
                            "snapped_black_silence": snap_e,
                            "fade_score": round(fade_e, 3),
                            "loudness_delta_db": round(loud_db, 2),
                        },
                    ))

        # 2. Fallback / supplemental timeline black gates (useful on short clips without GPU comdetect)
        timeline = (ctx.analysis or {}).get("timeline") or []
        if not reports and timeline:
            in_blk = False
            gs = ge = 0.0
            for fr in timeline:
                if float(fr.get("blk", 0.0)) > 0.55:
                    if not in_blk:
                        in_blk = True
                        gs = float(fr["t"])
                    ge = float(fr["t"])
                else:
                    if in_blk and (ge - gs) >= 0.12:
                        mid = 0.5 * (gs + ge)
                        reports.append(DetectorReport(
                            detector=desc.id,
                            version=desc.version,
                            kind="edge",
                            start_sec=mid,
                            end_sec=mid,
                            says="unknown",
                            confidence=0.70,
                            edge_error_sec=0.5,
                            evidence={"role": "black_gate", "gate_duration_sec": round(ge - gs, 3)},
                        ))
                    in_blk = False
        return reports


PLUGIN_CLASS = AdFadeAudioDetector
