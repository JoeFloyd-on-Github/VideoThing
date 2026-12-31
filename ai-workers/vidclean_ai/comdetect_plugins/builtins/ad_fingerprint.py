"""
Built-in Detector Plugin: `ad_fingerprint@1.0.0`

Distinct Known-Commercial Audio+Video Fingerprint Matcher (`commercial_fingerprints.py`).
Emits high-precision `"interval"` reports (`edge_error_sec=0.5`, `says="ad"`) for every
known commercial spot matched in the database. Learning is restricted strictly to
human-reviewed cuts so unreviewed errors never poison the fingerprint index.
"""

from __future__ import annotations

from typing import Any

from vidclean_ai.comdetect_plugins.api import (
    BaseDetectorPlugin,
    DetectorContext,
    DetectorReport,
    PluginDescriptor,
)


class AdFingerprintDetector(BaseDetectorPlugin):
    @classmethod
    def describe(cls) -> PluginDescriptor:
        return PluginDescriptor(
            id="ad_fingerprint",
            version="1.0.0",
            kind="detector",
            name="Known-Commercial A/V Fingerprint Matcher",
            description="Matches audio+video fingerprints from the portable Known-Commercial DB (learned exclusively from reviewed cuts) to pin exact spot edges.",
            default_enabled=True,
            default_weight=1.15,
            params_schema=[
                {"name": "min_confidence", "type": "float", "default": 0.60, "description": "Minimum fingerprint match confidence"},
            ],
        )

    def run(self, ctx: DetectorContext) -> list[DetectorReport]:
        desc = self.describe()
        if ctx.db is None or not ctx.video_path or ctx.duration_sec < 60.0:
            return []

        min_conf = float(ctx.params.get("min_confidence", 0.60))
        try:
            from vidclean_ai.commercial_fingerprints import scan_video_for_known_commercials
        except Exception:
            return []

        try:
            stats = ctx.db.get_commercial_fp_stats()
            if int((stats or {}).get("total_spots", 0)) <= 0:
                return []
        except Exception:
            return []

        try:
            hits = scan_video_for_known_commercials(
                ctx.video_path,
                ctx.db,
                duration_sec=ctx.duration_sec,
                compute_gpu=ctx.gpu_id,
            ) or []
        except Exception as exc:
            print(f"[ad_fingerprint] scan error: {exc}", flush=True)
            return []

        reports: list[DetectorReport] = []
        for h in hits:
            conf = float(h.get("confidence", 0.85))
            if conf < min_conf:
                continue
            reports.append(DetectorReport(
                detector=desc.id,
                version=desc.version,
                kind="interval",
                start_sec=float(h["start_sec"]),
                end_sec=float(h["end_sec"]),
                says="ad",
                confidence=conf,
                edge_error_sec=0.50,  # Fingerprint matches pin exact spot boundaries!
                evidence={
                    "ad_fp_id": h.get("ad_fp_id"),
                    "brand": h.get("brand"),
                    "product": h.get("product"),
                    "audio_score": h.get("audio_score"),
                    "video_score": h.get("video_score"),
                },
            ))
        return reports


PLUGIN_CLASS = AdFingerprintDetector
