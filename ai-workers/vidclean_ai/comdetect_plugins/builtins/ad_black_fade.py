"""
Independent ComSkip-Style Detector Plugin: `ad_black_fade@2.0.0`

Operates directly on raw GPU `StreamFeatures` luma, fade-ramp, and scene-cut tracks
(ZERO dependency on legacy monolithic `ad_gpu_scan` breaks!).
Emits precise `"cutpoint"` DetectorReports for:
  - Strict ComSkip black frames (`luma <= max_brightness`)
  - Fade-to-black / fade-from-black dark valleys (`luma <= dark_valley_luma` with surrounding drop/rise)
  - Hard scene/luma discontinuity transitions (`scene_diff >= 0.28` with strong luma jump)
"""

from __future__ import annotations

import numpy as np

from vidclean_ai.comdetect_plugins.api import (
    BaseDetectorPlugin,
    DetectorContext,
    DetectorReport,
    PluginDescriptor,
)
from vidclean_ai.comdetect_plugins.feature_bus import ensure_stream_features


class AdBlackFadeDetector(BaseDetectorPlugin):
    @classmethod
    def describe(cls) -> PluginDescriptor:
        return PluginDescriptor(
            id="ad_black_fade",
            version="2.0.0",
            kind="detector",
            name="ComSkip Black Frame & Fade-Ramp Cutpoint Detector",
            description="Independently scans raw GPU luma and scene-change tracks for ComSkip black frames, fade valleys, and sharp brightness transitions.",
            default_enabled=True,
            default_weight=1.0,
            params_schema=[
                {"name": "max_brightness", "type": "float", "default": 24.0, "min": 14.0, "max": 45.0, "description": "ComSkip max_brightness threshold for strict black frames"},
                {"name": "dark_valley_luma", "type": "float", "default": 36.0, "min": 20.0, "max": 60.0, "description": "Local fade-valley brightness threshold"},
                {"name": "min_scene_spike", "type": "float", "default": 0.28, "min": 0.12, "max": 0.65, "description": "Hard scene-cut discontinuity threshold"},
            ],
        )

    def run(self, ctx: DetectorContext) -> list[DetectorReport]:
        desc = self.describe()
        sf = ensure_stream_features(ctx)
        if sf is None or len(sf.v_pts) < 10:
            return []

        max_bright = float(ctx.params.get("max_brightness", 24.0))
        valley_luma = float(ctx.params.get("dark_valley_luma", 36.0))
        min_spike = float(ctx.params.get("min_scene_spike", 0.28))

        pts = sf.v_pts
        luma = sf.luma_mean
        sc = sf.scene_diff
        n = len(pts)

        # Compute adaptive baseline luma (so dark moody movies don't trigger constant false black frames)
        med_luma = float(np.median(luma))
        eff_black = min(max_bright, max(17.5, med_luma * 0.34))

        reports: list[DetectorReport] = []
        i = 0
        while i < n:
            if luma[i] <= eff_black:
                j = i
                while j + 1 < n and luma[j + 1] <= eff_black + 3.0 and (pts[j + 1] - pts[j]) <= 3.5:
                    j += 1
                # Pick darkest point inside black run
                k_min = i + int(np.argmin(luma[i : j + 1]))
                t_c = float(pts[k_min])
                l_min = float(luma[k_min])
                # Measure surrounding brightness contrast (true fade-to-black drops >= 20 luma from neighbors)
                prev_l = float(np.max(luma[max(0, i - 3) : max(1, i)])) if i > 0 else med_luma
                next_l = float(np.max(luma[min(n - 1, j + 1) : min(n, j + 4)])) if j + 1 < n else med_luma
                contrast = max(prev_l - l_min, next_l - l_min)
                strength = min(1.0, max(0.35, (eff_black + 6.0 - l_min) / 14.0) * (1.0 if contrast >= 18.0 else 0.72))
                reports.append(DetectorReport(
                    detector=desc.id,
                    version=desc.version,
                    kind="cutpoint",
                    start_sec=t_c,
                    end_sec=float(pts[j]),
                    says="cutpoint",
                    confidence=round(strength, 4),
                    edge_error_sec=0.35,
                    evidence={
                        "reason": "black_frame",
                        "min_luma": round(l_min, 2),
                        "contrast_luma": round(contrast, 2),
                        "span_sec": round(float(pts[j] - pts[i]), 2),
                    },
                ))
                i = j + 1
                continue

            # Detect local fade-valley (dark dip surrounded by brighter neighbors) or sharp scene/luma step
            if 1 <= i < n - 1:
                is_valley = (
                    luma[i] <= valley_luma
                    and luma[i] < luma[i - 1] - 14.0
                    and luma[i] < luma[i + 1] - 14.0
                )
                luma_jump = abs(float(luma[i] - luma[i - 1]))
                is_hard_cut = (sc[i] >= min_spike and luma_jump >= 35.0)
                if is_valley or is_hard_cut:
                    conf = 0.68 if is_valley else min(0.75, 0.45 + 0.5 * float(sc[i]))
                    reports.append(DetectorReport(
                        detector=desc.id,
                        version=desc.version,
                        kind="cutpoint",
                        start_sec=float(pts[i]),
                        end_sec=float(pts[i]),
                        says="cutpoint",
                        confidence=round(conf, 4),
                        edge_error_sec=0.60,
                        evidence={
                            "reason": "fade_valley" if is_valley else "hard_scene_luma_cut",
                            "luma": round(float(luma[i]), 2),
                            "scene_diff": round(float(sc[i]), 4),
                            "luma_jump": round(luma_jump, 2),
                        },
                    ))
            i += 1
        return reports


PLUGIN_CLASS = AdBlackFadeDetector
