"""
Highest-Authority Commercial Detector Plugin: `ad_fingerprint@2.0.0` (Req #8)

Major version 2.0.0 upgrade:
  - Strictly matches human-verified commercials & network promos (`reviewed=1`) from SQLite
    (`commercial_fingerprints` + `commercial_fp_hashes`) using audio constellation + 2 fps
    video dHash agreement.
  - Emits BOTH exact `"interval"` reports (`edge_error_sec=0.10`, `confidence=0.99`,
    `authority="verified_fingerprint"`) AND exact hard `"cutpoint"` reports at every matched
    spot's start & end boundaries so `comskip_blocks` and `ad_resolver@2.0.0` treat verified
    fingerprints as the highest-authority ground truth!
"""

from __future__ import annotations

from typing import Any

from vidclean_ai.comdetect_plugins.api import (
    BaseDetectorPlugin,
    DetectorContext,
    DetectorReport,
    PluginDescriptor,
)


class AdFingerprintV2Detector(BaseDetectorPlugin):
    @classmethod
    def describe(cls) -> PluginDescriptor:
        return PluginDescriptor(
            id="ad_fingerprint",
            version="2.0.0",
            kind="detector",
            name="Verified A/V Commercial Fingerprint Matcher (Highest Authority)",
            description="Matches human-verified audio+video commercial and promo fingerprints in SQLite to pin exact boundaries (+-0.1s) and rescue breaks unconditionally.",
            default_enabled=True,
            default_weight=2.0,
            params_schema=[
                {"name": "min_confidence", "type": "float", "default": 0.60, "min": 0.20, "max": 0.99},
                {"name": "verified_only", "type": "bool", "default": True, "description": "Restrict authority to human-verified fingerprints"},
            ],
        )

    def run(self, ctx: DetectorContext) -> list[DetectorReport]:
        desc = self.describe()
        min_conf = float(ctx.params.get("min_confidence", 0.60))
        verified_only = bool(ctx.params.get("verified_only", True))

        hits: list[dict[str, Any]] = []
        is_injected = isinstance(ctx.shared.get("injected_fp_hits"), list)
        # Support deterministic injected matches for offline regression/unit testing
        if is_injected:
            hits = list(ctx.shared["injected_fp_hits"])
        elif ctx.db is not None and ctx.video_path and ctx.duration_sec >= 60.0:
            try:
                from vidclean_ai.commercial_fingerprints import scan_video_for_known_commercials

                stats = ctx.db.get_commercial_fp_stats()
                eligible_spots = int((stats or {}).get("verified_spots" if verified_only else "total_spots", 0))
                if eligible_spots > 0:
                    hits = scan_video_for_known_commercials(
                        ctx.video_path,
                        ctx.db,
                        duration_sec=ctx.duration_sec,
                        compute_gpu=ctx.gpu_id,
                        verified_only=verified_only,
                    ) or []
            except Exception as exc:
                print(f"[ad_fingerprint@2.0.0] scan error: {exc}", flush=True)

        reports: list[DetectorReport] = []
        for h in hits:
            conf = float(h.get("confidence", 0.95))
            if conf < min_conf:
                continue
            is_verified = bool(h.get("reviewed", True if is_injected else False))
            if verified_only and not is_verified:
                continue
            s_sec = float(h["start_sec"])
            e_sec = float(h["end_sec"])
            if e_sec <= s_sec + 1.0:
                continue
            ad_fp_id = str(h.get("ad_fp_id") or "")
            is_promo = bool(h.get("is_promo", False))
            reports.append(DetectorReport(
                detector=desc.id,
                version=desc.version,
                kind="interval",
                start_sec=round(s_sec, 3),
                end_sec=round(e_sec, 3),
                says="ad",
                confidence=min(0.995, max(0.85, conf)),
                edge_error_sec=0.10,
                evidence={
                    "authority": "verified_fingerprint",
                    "ad_fp_id": ad_fp_id,
                    "is_promo": is_promo,
                    "brand": h.get("brand") or "",
                    "product": h.get("product") or "",
                    "audio_score": h.get("audio_score"),
                    "video_score": h.get("video_score"),
                },
            ))
            # Emit exact hard cutpoints at both boundaries so ComSkip partitions cleanly on known spots!
            for role, edge_t in (("fp_spot_start", s_sec), ("fp_spot_end", e_sec)):
                reports.append(DetectorReport(
                    detector=desc.id,
                    version=desc.version,
                    kind="cutpoint",
                    start_sec=round(edge_t, 3),
                    end_sec=round(edge_t, 3),
                    says="cutpoint",
                    confidence=0.99,
                    edge_error_sec=0.10,
                    evidence={
                        "reason": role,
                        "authority": "verified_fingerprint",
                        "ad_fp_id": ad_fp_id,
                        "is_promo": is_promo,
                    },
                ))
        return reports


PLUGIN_CLASS = AdFingerprintV2Detector
