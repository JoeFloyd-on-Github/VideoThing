"""
Independent ComSkip-Style Detector Plugin: `ad_aspect_cc@1.0.0`

Detects broadcast structural clues directly from raw GPU StreamFeatures:
  1. Dynamic aspect-ratio / letterbox shifts (ComSkip `aspect_ratio`).
  2. Top-left TV-Rating boxes (TV-G / TV-PG — appear right at show act resumption after a break!).
  3. EIA-608/708 Closed-Caption presence / gap transitions when present in the stream.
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


class AdAspectClosedCaptionDetector(BaseDetectorPlugin):
    @classmethod
    def describe(cls) -> PluginDescriptor:
        return PluginDescriptor(
            id="ad_aspect_cc",
            version="1.0.0",
            kind="detector",
            name="ComSkip Aspect-Ratio, TV-Rating & Closed-Caption Detector",
            description="Detects dynamic letterbox/aspect shifts, top-left TV-rating resumption markers, and EIA-608/708 closed-caption gaps.",
            default_enabled=True,
            default_weight=0.80,
            params_schema=[
                {"name": "letterbox_delta", "type": "float", "default": 0.25, "min": 0.10, "max": 0.70, "description": "Minimum letterbox shift from show median"},
            ],
        )

    def run(self, ctx: DetectorContext) -> list[DetectorReport]:
        desc = self.describe()
        sf = ensure_stream_features(ctx)
        if sf is None or len(sf.v_pts) < 10:
            return []

        pts = sf.v_pts
        n = len(pts)
        reports: list[DetectorReport] = []

        # 1. Dynamic letterbox / aspect-ratio shifts (e.g. widescreen movie vs 16:9 full-bleed ads)
        if "letterbox_score" in sf.available_metrics or float(np.max(sf.letterbox_score)) > 0.15:
            lb = sf.letterbox_score
            med_lb = float(np.median(lb))
            delta_thr = float(ctx.params.get("letterbox_delta", 0.25))
            if med_lb >= 0.35:
                # Movie is letterboxed; full-bleed spans (lb << med_lb) are strong ad intervals!
                diff_mask = (med_lb - lb) >= delta_thr
                i = 0
                while i < n:
                    if not diff_mask[i]:
                        i += 1
                        continue
                    j = i
                    while j + 1 < n and diff_mask[j + 1]:
                        j += 1
                    dur = float(pts[j] - pts[i])
                    if dur >= 10.0:
                        reports.append(DetectorReport(
                            detector=desc.id,
                            version=desc.version,
                            kind="interval",
                            start_sec=round(float(pts[i]), 3),
                            end_sec=round(float(pts[j]), 3),
                            says="ad",
                            confidence=0.82,
                            edge_error_sec=1.5,
                            evidence={"reason": "aspect_ratio_shift", "show_letterbox": round(med_lb, 3)},
                        ))
                        for edge_t in (float(pts[i]), float(pts[j])):
                            reports.append(DetectorReport(
                                detector=desc.id,
                                version=desc.version,
                                kind="cutpoint",
                                start_sec=round(edge_t, 3),
                                end_sec=round(edge_t, 3),
                                says="cutpoint",
                                confidence=0.80,
                                edge_error_sec=1.0,
                                evidence={"reason": "aspect_ratio_edge"},
                            ))
                    i = j + 1

        # 2. Top-left TV-Rating box (TV-G/TV-PG) — signals SHOW resumption right after a commercial break!
        if "top_left_static" in sf.available_metrics and float(np.max(sf.top_left_static)) > 0.5:
            tl = (sf.top_left_static > 0.5) & (sf.top_left_edge_density > 0.04)
            i = 0
            while i < n:
                if not tl[i]:
                    i += 1
                    continue
                j = i
                while j + 1 < n and tl[j + 1] and (pts[j + 1] - pts[j]) <= 4.0:
                    j += 1
                dur = float(pts[j] - pts[i])
                if 3.0 <= dur <= 22.0:
                    reports.append(DetectorReport(
                        detector=desc.id,
                        version=desc.version,
                        kind="interval",
                        start_sec=round(float(pts[i]), 3),
                        end_sec=round(float(pts[j]), 3),
                        says="show",
                        confidence=0.80,
                        edge_error_sec=2.0,
                        evidence={"reason": "tv_rating_bug_show_resumption", "duration_sec": round(dur, 2)},
                    ))
                i = j + 1

        # 3. Closed-Caption (EIA-608/708) gap tracking when stream carries CC packets
        if len(sf.cc_present) == n and float(np.mean(sf.cc_present > 0)) >= 0.20:
            no_cc = sf.cc_present == 0
            i = 0
            while i < n:
                if not no_cc[i]:
                    i += 1
                    continue
                j = i
                while j + 1 < n and no_cc[j + 1]:
                    j += 1
                dur = float(pts[j] - pts[i])
                if 15.0 <= dur <= 360.0:
                    reports.append(DetectorReport(
                        detector=desc.id,
                        version=desc.version,
                        kind="interval",
                        start_sec=round(float(pts[i]), 3),
                        end_sec=round(float(pts[j]), 3),
                        says="ad",
                        confidence=0.65,
                        edge_error_sec=2.5,
                        evidence={"reason": "closed_caption_gap", "duration_sec": round(dur, 2)},
                    ))
                i = j + 1

        return reports


PLUGIN_CLASS = AdAspectClosedCaptionDetector
