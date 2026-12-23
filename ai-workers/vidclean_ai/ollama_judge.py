"""
Local Ollama Vision-Language Model adjudicator for commercial cut boundaries,
baked-in dropout confirmation, and network BUG/promo banner classification.
Designed for Dual Tesla P40 (e.g., qwen3.5:9b fast pass + qwen3-vl:32b escalation)
with a deterministic signal-fusion fallback when Ollama is unreachable.
"""

from __future__ import annotations

import base64
import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import httpx


BOUNDARY_SCHEMA = {
    "type": "object",
    "properties": {
        "classification": {
            "type": "string",
            "enum": ["commercial_start", "commercial_end", "show_continuation", "network_bumper", "uncertain"],
        },
        "confidence": {"type": "number"},
        "is_difficult_judgment": {"type": "boolean"},
        "reasoning": {"type": "string"},
        "suggested_nudge_sec": {"type": "number"},
    },
    "required": ["classification", "confidence", "is_difficult_judgment", "reasoning"],
}

DEFECT_SCHEMA = {
    "type": "object",
    "properties": {
        "confirmed_defect": {"type": "boolean"},
        "defect_category": {
            "type": "string",
            "enum": ["baked_mpeg2_dropout", "promo_banner", "static_bug", "show_graphic_keep", "false_positive"],
        },
        "confidence": {"type": "number"},
        "reasoning": {"type": "string"},
    },
    "required": ["confirmed_defect", "defect_category", "confidence", "reasoning"],
}


class OllamaJudge:
    def __init__(
        self,
        host: str | None = None,
        fast_model: str = "qwen3.5:9b",
        heavy_model: str = "qwen3-vl:32b",
        timeout_sec: float = 25.0,
    ):
        self.host = (host or os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")).rstrip("/")
        self.fast_model = os.environ.get("VIDCLEAN_VLM_FAST", fast_model)
        self.heavy_model = os.environ.get("VIDCLEAN_VLM_HEAVY", heavy_model)
        self.num_ctx = int(os.environ.get("VIDCLEAN_VLM_NUM_CTX", "8192"))
        self.timeout_sec = timeout_sec
        self._available: bool | None = None

    def check_available(self) -> bool:
        if self._available is not None:
            return self._available
        try:
            r = httpx.get(f"{self.host}/api/tags", timeout=2.0)
            self._available = r.status_code == 200
        except Exception:
            self._available = False
        return self._available

    @staticmethod
    def extract_contact_sheet_b64(video_path: str, center_sec: float, offsets: tuple[float, ...] = (-1.0, -0.25, 0.25, 1.0)) -> str | None:
        """Extract a 2x2 labeled contact sheet around center_sec for single-shot VLM inspection."""
        with tempfile.TemporaryDirectory() as td:
            imgs = []
            for idx, off in enumerate(offsets):
                ts = max(0.0, center_sec + off)
                out_jpg = Path(td) / f"f{idx}.jpg"
                cmd = [
                    "ffmpeg", "-y", "-v", "error",
                    "-ss", f"{ts:.3f}", "-i", video_path,
                    "-frames:v", "1", "-vf", "scale=480:-2", "-q:v", "4",
                    str(out_jpg),
                ]
                subprocess.run(cmd, check=False)
                if out_jpg.exists():
                    imgs.append(out_jpg)
            if len(imgs) < 2:
                return None
            sheet = Path(td) / "sheet.jpg"
            # Tile into 2x2 grid
            cmd_tile = [
                "ffmpeg", "-y", "-v", "error",
                "-i", str(imgs[0]),
                "-i", str(imgs[min(1, len(imgs) - 1)]),
                "-i", str(imgs[min(2, len(imgs) - 1)]),
                "-i", str(imgs[min(3, len(imgs) - 1)]),
                "-filter_complex", "[0:v][1:v]hstack=inputs=2[top];[2:v][3:v]hstack=inputs=2[bot];[top][bot]vstack=inputs=2",
                "-q:v", "4", str(sheet),
            ]
            subprocess.run(cmd_tile, check=False)
            if not sheet.exists():
                return None
            return base64.b64encode(sheet.read_bytes()).decode("ascii")

    def _call_ollama_vision(self, model: str, prompt: str, img_b64: str, schema: dict[str, Any]) -> dict[str, Any] | None:
        payload = {
            "model": model,
            "stream": False,
            "think": False,
            "format": schema,
            "options": {"num_ctx": self.num_ctx},
            "messages": [
                {
                    "role": "user",
                    "content": prompt,
                    "images": [img_b64],
                }
            ],
        }
        try:
            r = httpx.post(f"{self.host}/api/chat", json=payload, timeout=self.timeout_sec)
            if r.status_code != 200:
                return None
            content = r.json().get("message", {}).get("content", "")
            return json.loads(content)
        except Exception:
            return None

    def adjudicate_commercial_boundary(
        self,
        video_path: str,
        timestamp_sec: float,
        direction: str,  # "start" or "end"
        signals: dict[str, Any],
    ) -> dict[str, Any]:
        """
        Inspect a candidate commercial cut boundary.
        Uses live Ollama VLM (fast -> heavy escalation) when available,
        else falls back transparently to multi-signal heuristic adjudication.
        """
        if self.check_available():
            img_b64 = self.extract_contact_sheet_b64(video_path, timestamp_sec)
            if img_b64:
                prompt = (
                    f"You are inspecting a 2x2 frame grid around t={timestamp_sec:.2f}s "
                    f"(top-left: t-1.0s, top-right: t-0.25s, bottom-left: t+0.25s, bottom-right: t+1.0s) "
                    f"for a candidate commercial {direction}. "
                    f"Measured signals: {json.dumps(signals)}. "
                    "Determine if this is a clean commercial transition, a network bumper ('We'll be right back'), "
                    "or show content. Flag is_difficult_judgment=true if ambiguous, bumper-adjacent, or split-screen."
                )
                res = self._call_ollama_vision(self.fast_model, prompt, img_b64, BOUNDARY_SCHEMA)
                if res:
                    model_used = self.fast_model
                    # Escalate low-confidence boundaries to the heavier 27B/32B model on P40!
                    if res.get("confidence", 0.0) < 0.80:
                        heavy = self._call_ollama_vision(self.heavy_model, prompt, img_b64, BOUNDARY_SCHEMA)
                        if heavy:
                            res = heavy
                            model_used = self.heavy_model
                    res["engine"] = f"ollama:{model_used}"
                    return res

        # Deterministic signal-fusion fallback (used in cloud testing without local Ollama)
        has_black = signals.get("black_fade", False)
        has_silence = signals.get("audio_silence", False)
        bug_dropped = signals.get("bug_dropped", False)
        loudness_jump = signals.get("loudness_delta_db", 0.0)
        is_mid_gop = signals.get("mid_gop_cut", False)
        has_bumper_cue = signals.get("bumper_cue", False)

        score = 0.45
        reasons = []
        if has_black:
            score += 0.20
            reasons.append("fade-to-black gate")
        if has_silence:
            score += 0.14
            reasons.append("audio silence trough")
        if bug_dropped:
            score += 0.16
            reasons.append("static network BUG disappeared during interval")
        if loudness_jump >= 2.0:
            score += 0.10
            reasons.append(f"+{loudness_jump:.1f} dB commercial loudness jump")

        difficult = False
        diff_reasons = []
        if has_bumper_cue:
            difficult = True
            score = min(score, 0.76)
            diff_reasons.append("possible network bumper ('We'll be right back') inside cut transition")
        if is_mid_gop:
            difficult = True
            diff_reasons.append(
                f"cut falls mid-GOP ({signals.get('nearest_kf_dist_sec', 0.0):.2f}s from IDR keyframe); requires boundary-only smart-cut"
            )
        if score < 0.80:
            difficult = True
            diff_reasons.append("sub-threshold multi-signal confidence")

        cls = "network_bumper" if has_bumper_cue else (f"commercial_{direction}" if score >= 0.65 else "uncertain")
        rationale = f"Signals: {', '.join(reasons) or 'weak transitions'}."
        if diff_reasons:
            rationale += " Flagged for review: " + "; ".join(diff_reasons) + "."

        return {
            "classification": cls,
            "confidence": round(min(0.98, max(0.35, score)), 3),
            "is_difficult_judgment": difficult,
            "reasoning": rationale,
            "suggested_nudge_sec": 0.0,
            "engine": "signal_fusion_fallback (configure OLLAMA_HOST for live P40 VLM)",
        }

    def verify_visual_defect(self, video_path: str, defect: dict[str, Any]) -> dict[str, Any]:
        """Confirm whether a pixel-domain dropout or lower-third banner is a real unwanted artifact."""
        center = 0.5 * (defect["start_sec"] + defect["end_sec"])
        if self.check_available():
            img_b64 = self.extract_contact_sheet_b64(video_path, center, offsets=(-0.8, 0.0, 0.2, 0.8))
            if img_b64:
                prompt = (
                    f"Inspect this 2x2 grid around t={center:.2f}s for a candidate {defect['type']} "
                    f"in region {defect['region']}. Confirm whether it is an unwanted MPEG-2 dropout / "
                    "network promo banner OR legitimate show content (like subtitles or plot graphics)."
                )
                res = self._call_ollama_vision(self.fast_model, prompt, img_b64, DEFECT_SCHEMA)
                if res:
                    res["engine"] = f"ollama:{self.fast_model}"
                    return res

        cat = "baked_mpeg2_dropout" if defect["type"] == "baked_dropout" else (
            "promo_banner" if defect["type"] == "transient_banner" else "static_bug"
        )
        return {
            "confirmed_defect": True,
            "defect_category": cat,
            "confidence": round(min(0.96, 0.72 + 0.24 * float(defect.get("severity", 0.5))), 3),
            "reasoning": f"Pixel-domain {defect['type']} confirmed (severity={defect.get('severity', 0):.2f}, region={defect['region']}).",
            "engine": "signal_fusion_fallback",
        }
