"""
Independent ComSkip-Style Detector Plugin: `ad_scene_cadence@1.0.0`

Measures ComSkip scene-change density (`cuts/min`) and histogram velocity directly on raw
GPU StreamFeatures to identify fast-cut commercial clusters (`> 16 cuts/min`) vs. calmer
drama/movie pacing.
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


class AdSceneCadenceDetector(BaseDetectorPlugin):
    @classmethod
    def describe(cls) -> PluginDescriptor:
        return PluginDescriptor(
            id="ad_scene_cadence",
            version="1.0.0",
            kind="detector",
            name="ComSkip Scene-Change Cadence Detector",
            description="Detects fast-cut commercial clusters via sliding-window scene-cut rate and color-histogram velocity.",
            default_enabled=True,
            default_weight=0.70,
            params_schema=[
                {"name": "window_sec", "type": "float", "default": 30.0, "min": 10.0, "max": 60.0},
                {"name": "cut_threshold", "type": "float", "default": 0.22, "min": 0.10, "max": 0.45},
            ],
        )

    def run(self, ctx: DetectorContext) -> list[DetectorReport]:
        desc = self.describe()
        sf = ensure_stream_features(ctx)
        if sf is None or len(sf.v_pts) < 20 or sf.duration_sec < 60.0:
            return []

        win = float(ctx.params.get("window_sec", 30.0))
        thr = float(ctx.params.get("cut_threshold", 0.22))
        pts = sf.v_pts
        is_cut = (sf.scene_diff >= thr) | (sf.hist_diff >= 0.32)

        # Evaluate 10-second stride cadence across the movie
        dur = sf.duration_sec
        step = 10.0
        n_bins = max(1, int(dur // step))
        rates = np.zeros(n_bins, dtype=np.float32)
        for bi in range(n_bins):
            t_c = (bi + 0.5) * step
            m = (pts >= t_c - 0.5 * win) & (pts <= t_c + 0.5 * win)
            rates[bi] = float(np.sum(is_cut[m])) * (60.0 / win)

        med_rate = float(np.median(rates))
        std_rate = float(np.std(rates)) + 1e-4
        high_thr = max(14.0, med_rate + 0.85 * std_rate)

        reports: list[DetectorReport] = []
        i = 0
        while i < n_bins:
            if rates[i] < high_thr:
                i += 1
                continue
            j = i
            while j + 1 < n_bins and rates[j + 1] >= high_thr * 0.85:
                j += 1
            t0 = i * step
            t1 = min(dur, (j + 1) * step)
            if t1 - t0 >= 20.0:
                mean_r = float(np.mean(rates[i : j + 1]))
                conf = min(0.78, max(0.42, 0.40 + 0.018 * (mean_r - med_rate)))
                reports.append(DetectorReport(
                    detector=desc.id,
                    version=desc.version,
                    kind="interval",
                    start_sec=round(t0, 2),
                    end_sec=round(t1, 2),
                    says="ad",
                    confidence=round(conf, 4),
                    edge_error_sec=6.0,
                    evidence={
                        "reason": "high_scene_cut_rate",
                        "cuts_per_min": round(mean_r, 1),
                        "movie_median_cuts_per_min": round(med_rate, 1),
                    },
                ))
            i = j + 1
        return reports


PLUGIN_CLASS = AdSceneCadenceDetector
