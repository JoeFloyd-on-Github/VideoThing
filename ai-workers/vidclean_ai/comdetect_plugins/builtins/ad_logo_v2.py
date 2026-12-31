"""
Independent ComSkip-Style Detector Plugin: `ad_logo@2.0.0`

Major version 2.0.0 upgrade:
  - Reads raw `corner_bug_corr[0..3]` directly from the shared GPU `StreamFeatures` bus
    (ZERO dependence on legacy monolithic `ad_gpu_scan` breaks!).
  - Supports BOTH single-corner and dual/swapped corner network BUGs (e.g. Hallmark BR +
    Countdown to Christmas BL).
  - Publishes a clean 1 Hz `logo_present(t)` track into `ctx.shared["logo_track_1hz"]` for
    `comskip_blocks@1.0.0`, and emits structured `"interval"` (`says="ad"` / `says="show"`)
    plus `"cutpoint"` reports at logo drop/return transitions.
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

CORNER_NAMES = ("top_left", "top_right", "bottom_left", "bottom_right")


class AdLogoV2Detector(BaseDetectorPlugin):
    @classmethod
    def describe(cls) -> PluginDescriptor:
        return PluginDescriptor(
            id="ad_logo",
            version="2.0.0",
            kind="detector",
            name="ComSkip Multi-Corner Network Logo Detector (v2)",
            description="Independently detects active network BUG corner(s) (including swapped/dual BUGs) directly from raw GPU correlation tracks and emits logo-absence intervals & transitions.",
            default_enabled=True,
            default_weight=1.0,
            params_schema=[
                {"name": "min_presence_frac", "type": "float", "default": 0.14, "min": 0.05, "max": 0.50},
                {"name": "present_corr_thr", "type": "float", "default": 0.24, "min": 0.10, "max": 0.60},
                {"name": "min_gap_sec", "type": "float", "default": 25.0, "min": 8.0, "max": 90.0},
            ],
        )

    def run(self, ctx: DetectorContext) -> list[DetectorReport]:
        desc = self.describe()
        sf = ensure_stream_features(ctx)
        if sf is None or len(sf.v_pts) < 15 or sf.duration_sec < 60.0:
            # Graceful fallback when running on pre-populated `comdetect_raw` (e.g. unit tests / legacy dumps)
            cd = ctx.shared.get("comdetect_raw")
            if isinstance(cd, dict) and cd.get("breaks"):
                out: list[DetectorReport] = []
                for b in cd.get("breaks") or []:
                    drop_d = float(b.get("bug_drop_delta", 0.0))
                    ret_d = float(b.get("bug_return_delta", 0.0))
                    if max(drop_d, ret_d) < 0.15:
                        continue
                    out.append(DetectorReport(
                        detector=desc.id,
                        version=desc.version,
                        kind="interval",
                        start_sec=float(b["start_sec"]),
                        end_sec=float(b["end_sec"]),
                        says="ad",
                        confidence=min(0.95, max(0.45, 0.45 + 0.55 * min(1.0, (drop_d + ret_d) * 0.65))),
                        edge_error_sec=4.0,
                        evidence={"template": cd.get("dominant_bug_name", ""), "fallback_from": "comdetect_raw"},
                    ))
                return out
            return []

        min_pres_frac = float(ctx.params.get("min_presence_frac", 0.14))
        corr_thr = float(ctx.params.get("present_corr_thr", 0.24))
        min_gap_sec = float(ctx.params.get("min_gap_sec", 25.0))

        pts = sf.v_pts
        bug = sf.corner_bug_corr  # (4, N_v)
        dur = sf.duration_sec
        n_sec = max(1, int(np.ceil(dur)))

        # 1. Determine active network BUG corner(s) from interior movie [10% .. 90%]
        mid_mask = (pts >= dur * 0.08) & (pts <= dur * 0.92)
        if not np.any(mid_mask):
            mid_mask = np.ones(len(pts), dtype=bool)

        corner_scores: list[tuple[int, float, float, float]] = []
        for c in range(4):
            vals = bug[c, mid_mask]
            high_frac = float(np.mean(vals >= corr_thr))
            p75 = float(np.percentile(vals, 75)) if len(vals) else 0.0
            p90 = float(np.percentile(vals, 90)) if len(vals) else 0.0
            corner_scores.append((c, high_frac, p75, p90))

        # Primary corner: highest presence among corners (prefer initial_dom_corner if strong)
        corner_scores_sorted = sorted(corner_scores, key=lambda x: (x[1], x[2]), reverse=True)
        active_corners: list[int] = []
        if corner_scores_sorted and corner_scores_sorted[0][1] >= min_pres_frac and corner_scores_sorted[0][2] >= corr_thr:
            primary_c = corner_scores_sorted[0][0]
            # Avoid picking top_left if it's purely a transient TV-rating box while a bottom corner is strong
            if primary_c == 0 and len(corner_scores_sorted) > 1 and corner_scores_sorted[1][1] >= 0.35:
                primary_c = corner_scores_sorted[1][0]
            active_corners.append(primary_c)
            # Only add a secondary corner if it is a genuinely strong, sustained swapped/dual BUG
            # (e.g. BL+BR dual BUG or Hallmark <-> Countdown swap), NOT noisy clutter!
            for c, hf, p75, p90 in corner_scores_sorted:
                if c == primary_c or c == 0:
                    continue
                if hf >= 0.25 and p90 >= 0.45:
                    active_corners.append(c)

        if not active_corners and sf.initial_dom_corner in (0, 1, 2, 3):
            c = sf.initial_dom_corner
            hf = float(np.mean(bug[c, mid_mask] >= corr_thr * 0.75))
            if hf >= 0.12:
                active_corners = [c]

        has_strong_logo = len(active_corners) > 0
        if not has_strong_logo:
            ctx.shared["logo_track_1hz"] = {
                "has_strong_logo": False,
                "active_corners": [],
                "present": np.zeros(n_sec, dtype=np.float32),
                "corr": np.zeros(n_sec, dtype=np.float32),
            }
            return []

        # Combine active corners via max correlation per frame (handles swapped BL <-> BR BUGs seamlessly!)
        comb_corr = np.max(bug[active_corners, :], axis=0)

        # Adaptive threshold based on show's ON-state distribution
        on_vals = comb_corr[comb_corr >= corr_thr * 0.80]
        on_med = float(np.median(on_vals)) if len(on_vals) >= 10 else 0.55
        eff_thr = min(0.35, max(0.18, on_med * 0.38))

        # Resample to 1 Hz grid + 5-second rolling MEDIAN (rejects 1-frame ad flashes cleanly!)
        grid_t = np.arange(n_sec, dtype=np.float64) + 0.5
        corr_1hz = np.interp(grid_t, pts, comb_corr).astype(np.float32)

        pad = 2
        padded = np.pad(corr_1hz, (pad, pad), mode="edge")
        corr_smooth = np.median(np.lib.stride_tricks.sliding_window_view(padded, 5), axis=1)
        present_1hz = (corr_smooth >= eff_thr).astype(np.float32)

        # Fill ONLY brief <= 6s false drops flanked by strong logo presence on BOTH sides
        raw_bin = (present_1hz > 0.5).astype(np.uint8)
        i = 0
        while i < n_sec:
            if raw_bin[i] == 0:
                j = i
                while j + 1 < n_sec and raw_bin[j + 1] == 0:
                    j += 1
                if (j - i + 1) <= 6 and i > 4 and j + 5 < n_sec and np.mean(raw_bin[i - 4 : i]) > 0.7 and np.mean(raw_bin[j + 1 : j + 5]) > 0.7:
                    raw_bin[i : j + 1] = 1
                i = j + 1
            else:
                i += 1
        # Also suppress brief <= 12s isolated logo blips flanked by >= 15s logo-absent gaps on BOTH sides
        i = 0
        while i < n_sec:
            if raw_bin[i] == 1:
                j = i
                while j + 1 < n_sec and raw_bin[j + 1] == 1:
                    j += 1
                if (j - i + 1) <= 12 and i >= 15 and j + 15 < n_sec and np.mean(raw_bin[i - 15 : i]) < 0.15 and np.mean(raw_bin[j + 1 : j + 16]) < 0.15:
                    raw_bin[i : j + 1] = 0
                i = j + 1
            else:
                i += 1
        present_1hz = raw_bin.astype(np.float32)

        ctx.shared["logo_track_1hz"] = {
            "has_strong_logo": True,
            "active_corners": active_corners,
            "active_corner_names": [CORNER_NAMES[c] for c in active_corners],
            "eff_thr": round(eff_thr, 4),
            "on_med": round(on_med, 4),
            "present": present_1hz,
            "corr": corr_1hz,
        }

        # Emit coarse logo-absent intervals (`says="ad"`) and logo drop/return cutpoints
        reports: list[DetectorReport] = []
        i = 0
        while i < n_sec:
            if raw_bin[i] == 0:
                j = i
                while j + 1 < n_sec and raw_bin[j + 1] == 0:
                    j += 1
                gap_dur = float(j - i + 1)
                if gap_dur >= min_gap_sec:
                    mean_c = float(np.mean(corr_1hz[i : j + 1]))
                    conf = min(0.92, max(0.45, 0.55 + 0.40 * max(0.0, 1.0 - mean_c / max(0.15, on_med))))
                    reports.append(DetectorReport(
                        detector=desc.id,
                        version=desc.version,
                        kind="interval",
                        start_sec=float(i),
                        end_sec=min(dur, float(j + 1)),
                        says="ad",
                        confidence=round(conf, 4),
                        edge_error_sec=12.0,  # Logo drops/returns often precede/lag true cuts by 5-40s!
                        evidence={
                            "active_corners": [CORNER_NAMES[c] for c in active_corners],
                            "mean_corr_in_gap": round(mean_c, 4),
                            "show_on_median": round(on_med, 4),
                        },
                    ))
                    # Emit weak logo-edge cutpoints (lower confidence than black+silence!)
                    if i > 2:
                        reports.append(DetectorReport(
                            detector=desc.id,
                            version=desc.version,
                            kind="cutpoint",
                            start_sec=float(i),
                            end_sec=float(i),
                            says="cutpoint",
                            confidence=0.45,
                            edge_error_sec=6.0,
                            evidence={"reason": "logo_drop"},
                        ))
                    if j + 1 < n_sec - 2:
                        reports.append(DetectorReport(
                            detector=desc.id,
                            version=desc.version,
                            kind="cutpoint",
                            start_sec=min(dur, float(j + 1)),
                            end_sec=min(dur, float(j + 1)),
                            says="cutpoint",
                            confidence=0.45,
                            edge_error_sec=6.0,
                            evidence={"reason": "logo_return"},
                        ))
                i = j + 1
            else:
                i += 1
        return reports


PLUGIN_CLASS = AdLogoV2Detector
