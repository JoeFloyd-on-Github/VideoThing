"""
Independent ComSkip-Style Detector Plugin: `ad_audio_silence_ch@2.0.0`

Operates directly on raw 10 Hz GPU audio tracks (`rms_db`, `crest_db`, `is_silence`,
`is_deep_silence`, and AC3/AAC `channels` 5.1 <-> 2.0 layout when present).
Emits:
  - `"cutpoint"` reports for every deep-silence (`-55..-120 dB`) and soft-silence boundary valley
  - `"cutpoint"` + `"interval"` reports for AC3/AAC channel-count transitions (`5.1 <-> 2.0`)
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


class AdAudioSilenceChannelDetector(BaseDetectorPlugin):
    @classmethod
    def describe(cls) -> PluginDescriptor:
        return PluginDescriptor(
            id="ad_audio_silence_ch",
            version="2.0.0",
            kind="detector",
            name="ComSkip Audio Silence & 5.1/2.0 Channel Detector",
            description="Independently extracts silence/deep-silence cutpoints, loudness/crest shifts, and AC3 5.1<->2.0 channel-layout transitions from raw GPU audio tracks.",
            default_enabled=True,
            default_weight=1.0,
            params_schema=[
                {"name": "min_deep_bins", "type": "int", "default": 1, "min": 1, "max": 10, "description": "Minimum 100ms bins for deep silence cutpoint"},
                {"name": "min_soft_bins", "type": "int", "default": 2, "min": 1, "max": 15, "description": "Minimum 100ms bins for soft silence cutpoint"},
                {"name": "relative_dip_db", "type": "float", "default": 16.0, "min": 8.0, "max": 35.0, "description": "Relative loudness dip below local 4s baseline to emit silence cutpoint"},
            ],
        )

    def run(self, ctx: DetectorContext) -> list[DetectorReport]:
        desc = self.describe()
        sf = ensure_stream_features(ctx)
        if sf is None or len(sf.a_rms_db) < 20:
            return []

        hz = max(1.0, sf.audio_hz)
        rms = sf.a_rms_db
        sil = sf.a_is_silence
        dsil = sf.a_is_deep_silence
        n = len(rms)

        min_deep = int(ctx.params.get("min_deep_bins", 1))
        min_soft = int(ctx.params.get("min_soft_bins", 2))
        rel_dip = float(ctx.params.get("relative_dip_db", 16.0))

        # Local 4-second rolling baseline (captures sharp relative silence dips even on noisy analog/TiVo tracks!)
        win = max(11, int(round(4.0 * hz))) | 1
        pad = win // 2
        padded = np.pad(rms, (pad, pad), mode="edge")
        # Fast sliding 75th percentile approximation via strided subsampled median
        local_ref = np.median(np.lib.stride_tricks.sliding_window_view(padded, win)[:, ::4], axis=1)
        dip = local_ref - rms

        # Combine explicit silence flags with strong relative silence dips (rms <= -42 dB and dip >= rel_dip)
        is_sil_any = (dsil > 0) | (sil > 0) | ((rms <= -42.0) & (dip >= rel_dip))

        reports: list[DetectorReport] = []
        i = 0
        while i < n:
            if not is_sil_any[i]:
                i += 1
                continue
            j = i
            while j + 1 < n and is_sil_any[j + 1]:
                j += 1
            run_len = j - i + 1
            has_deep = bool(np.any(dsil[i : j + 1] > 0)) or float(np.min(rms[i : j + 1])) <= -58.0
            min_idx = i + int(np.argmin(rms[i : j + 1]))
            min_db = float(rms[min_idx])
            max_dip = float(np.max(dip[i : j + 1]))
            t_start = i / hz
            t_end = (j + 1) / hz
            t_mid = min_idx / hz

            if has_deep and run_len >= min_deep:
                # Digital zero (-100..-120 dB) is the highest-precision broadcast splice marker in TV!
                is_digital_zero = min_db <= -85.0
                conf = 0.96 if is_digital_zero else min(0.92, 0.78 + 0.015 * min(run_len, 10))
                reports.append(DetectorReport(
                    detector=desc.id,
                    version=desc.version,
                    kind="cutpoint",
                    start_sec=round(t_mid, 3),
                    end_sec=round(t_end, 3),
                    says="cutpoint",
                    confidence=round(conf, 4),
                    edge_error_sec=0.15,
                    evidence={
                        "reason": "digital_zero_silence" if is_digital_zero else "deep_silence",
                        "min_rms_db": round(min_db, 2),
                        "dip_db": round(max_dip, 2),
                        "duration_sec": round(t_end - t_start, 2),
                    },
                ))
            elif run_len >= min_soft and (min_db <= -44.0 or max_dip >= rel_dip):
                conf = min(0.76, 0.50 + 0.012 * max(0.0, max_dip - 10.0) + 0.02 * min(run_len, 8))
                reports.append(DetectorReport(
                    detector=desc.id,
                    version=desc.version,
                    kind="cutpoint",
                    start_sec=round(t_mid, 3),
                    end_sec=round(t_end, 3),
                    says="cutpoint",
                    confidence=round(conf, 4),
                    edge_error_sec=0.25,
                    evidence={
                        "reason": "soft_silence",
                        "min_rms_db": round(min_db, 2),
                        "dip_db": round(max_dip, 2),
                        "duration_sec": round(t_end - t_start, 2),
                    },
                ))
            i = j + 1

        # AC3/AAC 5.1 <-> 2.0 channel-count switch detector (classic ComSkip HDTV clue!)
        if len(sf.a_channels) == n and np.max(sf.a_channels) >= 6 and np.min(sf.a_channels) <= 2:
            ch = sf.a_channels
            is_stereo = (ch <= 2).astype(np.uint8)
            k = 0
            while k < n:
                if is_stereo[k]:
                    m = k
                    while m + 1 < n and is_stereo[m + 1]:
                        m += 1
                    dur = (m - k + 1) / hz
                    if dur >= 8.0:
                        ts, te = k / hz, (m + 1) / hz
                        reports.append(DetectorReport(
                            detector=desc.id,
                            version=desc.version,
                            kind="interval",
                            start_sec=round(ts, 3),
                            end_sec=round(te, 3),
                            says="ad",
                            confidence=0.90,
                            edge_error_sec=0.20,
                            evidence={"reason": "ac3_51_to_20_switch", "channels": 2},
                        ))
                        for edge_t in (ts, te):
                            reports.append(DetectorReport(
                                detector=desc.id,
                                version=desc.version,
                                kind="cutpoint",
                                start_sec=round(edge_t, 3),
                                end_sec=round(edge_t, 3),
                                says="cutpoint",
                                confidence=0.94,
                                edge_error_sec=0.15,
                                evidence={"reason": "audio_channel_transition"},
                            ))
                    k = m + 1
                else:
                    k += 1

        return reports


PLUGIN_CLASS = AdAudioSilenceChannelDetector
