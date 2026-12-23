"""
Local Ollama Vision-Language Model adjudicator for commercial cut boundaries,
baked-in dropout confirmation, and network BUG/promo banner classification.
Designed for Dual Tesla P40 (e.g., qwen3.5:9b fast pass + qwen3-vl:32b escalation)
with a deterministic signal-fusion fallback when Ollama is unreachable.
"""

from __future__ import annotations

import base64
from collections import Counter
import hashlib
import json
import os
import random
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

POINT_SCHEMA = {
    "type": "object",
    "properties": {
        "content_type": {
            "type": "string",
            "enum": ["show", "commercial", "network_bumper", "black_transition", "uncertain"],
        },
        "confidence": {"type": "number"},
        "reasoning": {"type": "string"},
    },
    "required": ["content_type", "confidence", "reasoning"],
}


class OllamaJudge:
    def __init__(
        self,
        host: str | None = None,
        fast_model: str = "qwen3.5:9b",
        heavy_model: str = "qwen3-vl:32b",
        timeout_sec: float = 25.0,
        jitter_passes: int | None = None,
        bisect_max_steps: int | None = None,
    ):
        self.host = (host or os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")).rstrip("/")
        self.fast_model = os.environ.get("VIDCLEAN_VLM_FAST", fast_model)
        self.heavy_model = os.environ.get("VIDCLEAN_VLM_HEAVY", heavy_model)
        self.num_ctx = int(os.environ.get("VIDCLEAN_VLM_NUM_CTX", "8192"))
        self.jitter_passes = max(1, int(jitter_passes if jitter_passes is not None else os.environ.get("VIDCLEAN_VLM_JITTER_PASSES", "3")))
        self.bisect_max_steps = max(3, min(13, int(bisect_max_steps if bisect_max_steps is not None else os.environ.get("VIDCLEAN_VLM_BISECT_MAX_STEPS", "13"))))
        self.timeout_sec = timeout_sec
        self._available: bool | None = None

    @staticmethod
    def _jitter_offsets(
        base_offsets: tuple[float, ...],
        seed_key: str,
        pass_idx: int,
        max_jitter_sec: float = 0.18,
    ) -> tuple[float, ...]:
        """
        Return unbiased jittered frame offsets for multi-pass VLM consensus.
        Pass 0 uses nominal offsets; passes >= 1 apply deterministic pseudo-random
        uniform jitter (+/-max_jitter_sec) while preserving strict chronological order.
        """
        if pass_idx <= 0:
            return tuple(round(x, 3) for x in base_offsets)
        digest = hashlib.sha256(f"{seed_key}:pass={pass_idx}".encode("utf-8")).digest()
        rng = random.Random(int.from_bytes(digest[:8], "little"))
        jittered = [off + rng.uniform(-max_jitter_sec, max_jitter_sec) for off in base_offsets]
        jittered.sort()
        # Ensure at least 0.08s spacing between adjacent frames in the 2x2 grid
        for i in range(1, len(jittered)):
            if jittered[i] - jittered[i - 1] < 0.08:
                jittered[i] = jittered[i - 1] + 0.08
        return tuple(round(x, 3) for x in jittered)

    @staticmethod
    def _fmt_offsets(offsets: tuple[float, ...]) -> str:
        labels = ("top-left", "top-right", "bottom-left", "bottom-right")
        return ", ".join(f"{lbl}: t{off:+.2f}s" for lbl, off in zip(labels, offsets))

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
        """
        Extract a 2x2 contact sheet around center_sec 100% in RAM (zero disk writes):
        decodes frames straight from ffmpeg `pipe:1`, tiles with NumPy/OpenCV in memory,
        and base64-encodes the resulting JPEG for single-shot VLM inspection.
        """
        import cv2
        import numpy as np

        frames: list[np.ndarray] = []
        for off in offsets:
            ts = max(0.0, center_sec + off)
            cmd = [
                "ffmpeg", "-y", "-v", "error",
                "-ss", f"{ts:.3f}", "-i", video_path,
                "-frames:v", "1", "-vf", "scale=480:-2", "-q:v", "4",
                "-f", "image2pipe", "-vcodec", "mjpeg", "pipe:1",
            ]
            res = subprocess.run(cmd, capture_output=True, check=False)
            if res.returncode == 0 and res.stdout:
                arr = np.frombuffer(res.stdout, dtype=np.uint8)
                img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if img is not None and img.size > 0:
                    frames.append(img)
        if len(frames) < 2:
            return None
        th, tw = frames[0].shape[:2]
        slots = [frames[min(i, len(frames) - 1)] for i in range(4)]
        slots = [cv2.resize(f, (tw, th)) if f.shape[:2] != (th, tw) else f for f in slots]
        grid = np.vstack([np.hstack([slots[0], slots[1]]), np.hstack([slots[2], slots[3]])])
        ok, enc = cv2.imencode(".jpg", grid, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if not ok:
            return None
        return base64.b64encode(enc.tobytes()).decode("ascii")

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

    def _classify_point_vlm(
        self,
        video_path: str,
        ts: float,
        direction: str,
        seed_key: str,
        step_idx: int,
    ) -> dict[str, Any] | None:
        """Classify a tight jittered 2x2 contact sheet centered at `ts` as show vs. commercial."""
        offs = self._jitter_offsets((-0.30, -0.10, 0.10, 0.30), seed_key, step_idx, max_jitter_sec=0.06)
        img_b64 = self.extract_contact_sheet_b64(video_path, ts, offsets=offs)
        if not img_b64:
            return None
        prompt = (
            f"You are pinpointing a commercial {direction} cut point via bisecting search. "
            f"This 2x2 frame grid is centered at t={ts:.2f}s ({self._fmt_offsets(offs)}). "
            "Classify whether this moment is main movie/TV 'show' content, a 'commercial' ad, "
            "a 'network_bumper' ('We'll be right back' / promo), a 'black_transition', or 'uncertain'."
        )
        r = self._call_ollama_vision(self.fast_model, prompt, img_b64, POINT_SCHEMA)
        if r:
            r["_offsets"] = list(offs)
        return r

    def refine_cut_point_bisect(
        self,
        video_path: str,
        est_ts: float,
        direction: str,  # "start" (show -> commercial) or "end" (commercial -> show)
        signals: dict[str, Any],
        max_steps: int | None = None,
        initial_margin_sec: float = 5.0,
    ) -> dict[str, Any] | None:
        """
        Outside-in jittered bisecting search (up to 13 steps) to pinpoint a commercial cut boundary.
        Starts strictly outside the expected cut region [est_ts - margin, est_ts + margin] and
        converges onto the exact transition using unbiased jittered binary search.
        """
        if not self.check_available():
            return None
        budget = max(3, min(13, int(max_steps if max_steps is not None else self.bisect_max_steps)))
        seed_key = f"bisect:{Path(video_path).name}:{est_ts:.2f}:{direction}"
        digest = hashlib.sha256(seed_key.encode("utf-8")).digest()
        rng = random.Random(int.from_bytes(digest[:8], "little"))

        left_regime = {"show"} if direction == "start" else {"commercial", "network_bumper"}
        right_regime = {"commercial", "network_bumper"} if direction == "start" else {"show"}

        lo = max(0.35, est_ts - initial_margin_sec)
        hi = est_ts + initial_margin_sec
        steps_trace: list[dict[str, Any]] = []
        step_num = 0

        def _probe(t_val: float, tag: str) -> tuple[str, float, str]:
            nonlocal step_num
            step_num += 1
            r = self._classify_point_vlm(video_path, t_val, direction, seed_key, step_num)
            ctype = str((r or {}).get("content_type", "uncertain"))
            conf = float((r or {}).get("confidence", 0.0))
            reason = str((r or {}).get("reasoning", ""))
            steps_trace.append({
                "step": step_num,
                "probe": tag,
                "ts": round(t_val, 3),
                "lo": round(lo, 3),
                "hi": round(hi, 3),
                "content_type": ctype,
                "confidence": round(conf, 3),
            })
            return ctype, conf, reason

        # Step 1-2: Verify outer bracket endpoints (expand outward once if needed)
        lo_type, lo_conf, _ = _probe(lo, "outer_left")
        if lo_type not in left_regime and lo > 0.5 and step_num < budget - 2:
            lo = max(0.35, lo - initial_margin_sec)
            lo_type, lo_conf, _ = _probe(lo, "expand_left")

        hi_type, hi_conf, _ = _probe(hi, "outer_right")
        if hi_type not in right_regime and step_num < budget - 2:
            hi = hi + initial_margin_sec
            hi_type, hi_conf, _ = _probe(hi, "expand_right")

        bracket_valid = (lo_type in left_regime) and (hi_type in right_regime)
        bumper_seen = (lo_type == "network_bumper") or (hi_type == "network_bumper")
        uncertain_hits = 0
        confs: list[float] = [c for c in (lo_conf, hi_conf) if c > 0.0]

        # Steps 3..13: Converge via jittered bisecting search until width <= 0.25s or budget exhausted
        while bracket_valid and step_num < budget and (hi - lo) > 0.25:
            width = hi - lo
            jitter = rng.uniform(-0.08, 0.08) * width
            mid = max(lo + 0.05, min(hi - 0.05, 0.5 * (lo + hi) + jitter))
            m_type, m_conf, _ = _probe(mid, "bisect")
            if m_conf > 0.0:
                confs.append(m_conf)
            if m_type == "network_bumper":
                bumper_seen = True

            if m_type in left_regime:
                lo = mid
            elif m_type in right_regime:
                hi = mid
            elif m_type == "black_transition":
                # Black gate sits right on the cut; narrow slightly around it
                lo = max(lo, mid - 0.25 * width)
                hi = min(hi, mid + 0.25 * width)
            else:
                uncertain_hits += 1
                if uncertain_hits >= 2:
                    break
                # Nudge slightly off-center on next probe to escape ambiguous frame
                lo = max(lo, mid - 0.35 * width)

        refined_ts = round(0.5 * (lo + hi), 3) if bracket_valid else round(est_ts, 3)
        bracket_width = round(hi - lo, 3)
        mean_conf = round(sum(confs) / max(1, len(confs)), 3) if confs else 0.5
        converged = bracket_valid and bracket_width <= 0.60 and uncertain_hits < 2 and mean_conf >= 0.72

        if bumper_seen:
            cls = "network_bumper"
        elif converged:
            cls = "commercial_start" if direction == "start" else "commercial_end"
        else:
            cls = "uncertain"

        is_diff = (not converged) or bumper_seen or bool(signals.get("mid_gop_cut", False))
        return {
            "classification": cls,
            "confidence": round(min(0.98, mean_conf if converged else min(mean_conf, 0.72)), 3),
            "is_difficult_judgment": is_diff,
            "refined_timestamp_sec": refined_ts,
            "suggested_nudge_sec": round(refined_ts - est_ts, 3),
            "bracket_width_sec": bracket_width,
            "bisect_steps": steps_trace,
            "reasoning": (
                f"[{len(steps_trace)}-step outside-in bisecting search: "
                f"bracket {lo:.2f}s..{hi:.2f}s (Δ={bracket_width:.2f}s), "
                f"refined={refined_ts:.2f}s, nudge={refined_ts - est_ts:+.2f}s"
                f"{', converged' if converged else ', needs human verification'}]"
            ),
            "engine": f"ollama:{self.fast_model} ({len(steps_trace)}-step bisect)",
        }

    def adjudicate_commercial_boundary(
        self,
        video_path: str,
        timestamp_sec: float,
        direction: str,  # "start" or "end"
        signals: dict[str, Any],
    ) -> dict[str, Any]:
        """
        Inspect a candidate commercial cut boundary.
        Uses live Ollama VLM (fast -> outside-in 13-step bisecting refinement on any ambiguous
        or bumper-adjacent cut -> heavy escalation) when available, else falls back transparently
        to multi-signal heuristic adjudication.
        """
        if self.check_available():
            # Run up to 13-step outside-in jittered bisecting search to converge on exact cut point!
            bisect_res = self.refine_cut_point_bisect(
                video_path,
                timestamp_sec,
                direction,
                signals,
                max_steps=self.bisect_max_steps,
            )
            if bisect_res is not None:
                return bisect_res
            base_offsets = (-1.0, -0.25, 0.25, 1.0)
            seed_key = f"{Path(video_path).name}:{timestamp_sec:.2f}:{direction}"
            pass_results: list[dict[str, Any]] = []
            last_prompt = ""
            last_img = ""

            for p_idx in range(self.jitter_passes):
                offs = self._jitter_offsets(base_offsets, seed_key, p_idx, max_jitter_sec=0.18)
                img_b64 = self.extract_contact_sheet_b64(video_path, timestamp_sec, offsets=offs)
                if not img_b64:
                    continue
                prompt = (
                    f"You are inspecting a 2x2 frame grid around t={timestamp_sec:.2f}s "
                    f"({self._fmt_offsets(offs)}) "
                    f"for a candidate commercial {direction}. "
                    f"Measured signals: {json.dumps(signals)}. "
                    "Determine if this is a clean commercial transition, a network bumper ('We'll be right back'), "
                    "or show content. Flag is_difficult_judgment=true if ambiguous, bumper-adjacent, or split-screen."
                )
                r_pass = self._call_ollama_vision(self.fast_model, prompt, img_b64, BOUNDARY_SCHEMA)
                if not r_pass:
                    continue
                r_pass["_offsets"] = list(offs)
                pass_results.append(r_pass)
                last_prompt, last_img = prompt, img_b64

                # Stop early after pass 0 ONLY when the call is unmistakably clear & high-confidence
                is_clear = (
                    p_idx == 0
                    and not r_pass.get("is_difficult_judgment", False)
                    and float(r_pass.get("confidence", 0.0)) >= 0.85
                    and r_pass.get("classification") != "uncertain"
                    and not signals.get("bumper_cue", False)
                    and not signals.get("mid_gop_cut", False)
                )
                if is_clear:
                    break

            if pass_results:
                if len(pass_results) == 1:
                    res = {k: v for k, v in pass_results[0].items() if not k.startswith("_")}
                else:
                    cls_votes = Counter(r.get("classification", "uncertain") for r in pass_results)
                    top_cls, top_cnt = cls_votes.most_common(1)[0]
                    agree_ratio = top_cnt / len(pass_results)
                    winning = [r for r in pass_results if r.get("classification") == top_cls]
                    mean_conf = sum(float(r.get("confidence", 0.5)) for r in winning) / len(winning)
                    # Penalize confidence on split votes across jittered frames
                    adj_conf = round(min(0.98, max(0.25, mean_conf * (0.75 + 0.25 * agree_ratio))), 3)
                    nudges = [float(r.get("suggested_nudge_sec", 0.0) or 0.0) for r in winning]
                    avg_nudge = round(sum(nudges) / len(nudges), 3)
                    diff_votes = sum(1 for r in pass_results if r.get("is_difficult_judgment", False))
                    # Unanimous high-confidence agreement resolves frame-selection ambiguity; split votes stay flagged
                    is_diff = (
                        agree_ratio < 1.0
                        or top_cls == "uncertain"
                        or adj_conf < 0.82
                        or diff_votes > len(pass_results) / 2.0
                    )
                    tally_str = ", ".join(f"{cnt}/{len(pass_results)} {cls}" for cls, cnt in cls_votes.most_common())
                    res = {
                        "classification": top_cls,
                        "confidence": adj_conf,
                        "is_difficult_judgment": is_diff,
                        "reasoning": f"[{len(pass_results)}-pass jittered consensus: {tally_str}] {winning[0].get('reasoning', '')}",
                        "suggested_nudge_sec": avg_nudge,
                        "jitter_passes": [
                            {
                                "offsets": r["_offsets"],
                                "classification": r.get("classification"),
                                "confidence": r.get("confidence"),
                                "is_difficult_judgment": r.get("is_difficult_judgment"),
                            }
                            for r in pass_results
                        ],
                    }

                model_used = self.fast_model
                # Escalate low-confidence boundaries to the heavier 27B/32B model on P40!
                if float(res.get("confidence", 0.0)) < 0.80 and last_img:
                    heavy = self._call_ollama_vision(self.heavy_model, last_prompt, last_img, BOUNDARY_SCHEMA)
                    if heavy:
                        if "jitter_passes" in res:
                            heavy["jitter_passes"] = res["jitter_passes"]
                        res = heavy
                        model_used = self.heavy_model
                res["engine"] = f"ollama:{model_used}" + (f" ({len(pass_results)}x jitter)" if len(pass_results) > 1 else "")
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
            base_offsets = (-0.8, 0.0, 0.2, 0.8)
            seed_key = f"{Path(video_path).name}:defect:{center:.2f}:{defect.get('type', '')}"
            pass_results: list[dict[str, Any]] = []

            for p_idx in range(self.jitter_passes):
                offs = self._jitter_offsets(base_offsets, seed_key, p_idx, max_jitter_sec=0.14)
                img_b64 = self.extract_contact_sheet_b64(video_path, center, offsets=offs)
                if not img_b64:
                    continue
                prompt = (
                    f"Inspect this 2x2 grid around t={center:.2f}s ({self._fmt_offsets(offs)}) "
                    f"for a candidate {defect['type']} in region {defect['region']}. "
                    "Confirm whether it is an unwanted MPEG-2 dropout / network promo banner "
                    "OR legitimate show content (like subtitles or plot graphics)."
                )
                r_pass = self._call_ollama_vision(self.fast_model, prompt, img_b64, DEFECT_SCHEMA)
                if not r_pass:
                    continue
                r_pass["_offsets"] = list(offs)
                pass_results.append(r_pass)
                if p_idx == 0 and float(r_pass.get("confidence", 0.0)) >= 0.85 and r_pass.get("confirmed_defect", True):
                    break

            if pass_results:
                if len(pass_results) == 1:
                    res = {k: v for k, v in pass_results[0].items() if not k.startswith("_")}
                else:
                    cat_votes = Counter(r.get("defect_category", "false_positive") for r in pass_results)
                    top_cat, top_cnt = cat_votes.most_common(1)[0]
                    conf_votes = sum(1 for r in pass_results if r.get("confirmed_defect", False))
                    confirmed = conf_votes >= (len(pass_results) + 1) // 2
                    agree_ratio = top_cnt / len(pass_results)
                    winning = [r for r in pass_results if r.get("defect_category") == top_cat]
                    mean_conf = sum(float(r.get("confidence", 0.5)) for r in winning) / len(winning)
                    tally_str = ", ".join(f"{cnt}/{len(pass_results)} {cat}" for cat, cnt in cat_votes.most_common())
                    res = {
                        "confirmed_defect": confirmed,
                        "defect_category": top_cat,
                        "confidence": round(min(0.98, max(0.25, mean_conf * (0.75 + 0.25 * agree_ratio))), 3),
                        "reasoning": f"[{len(pass_results)}-pass jittered consensus: {tally_str}] {winning[0].get('reasoning', '')}",
                        "jitter_passes": [
                            {
                                "offsets": r["_offsets"],
                                "confirmed_defect": r.get("confirmed_defect"),
                                "defect_category": r.get("defect_category"),
                                "confidence": r.get("confidence"),
                            }
                            for r in pass_results
                        ],
                    }
                res["engine"] = f"ollama:{self.fast_model}" + (f" ({len(pass_results)}x jitter)" if len(pass_results) > 1 else "")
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
