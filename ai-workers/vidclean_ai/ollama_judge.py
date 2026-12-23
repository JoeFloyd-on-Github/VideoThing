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

POINT_SCHEMA_FAST = {
    "type": "object",
    "properties": {
        "clue": {"type": "string"},
        "content_type": {
            "type": "string",
            "enum": ["show", "commercial", "network_bumper", "black_transition", "uncertain"],
        },
        "confidence": {"type": "number"},
    },
    "required": ["clue", "content_type", "confidence"],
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
        # Support multiple GPU-pinned Ollama endpoints (e.g. GPU 0 on :11434 + GPU 1 on :11435)
        env_hosts = os.environ.get("OLLAMA_HOSTS", "").strip()
        if host:
            self._candidate_hosts = [self.host]
        elif env_hosts:
            self._candidate_hosts = [h.strip().rstrip("/") for h in env_hosts.split(",") if h.strip()]
        else:
            self._candidate_hosts = [self.host]
            if self.host in ("http://127.0.0.1:11434", "http://localhost:11434"):
                self._candidate_hosts.append("http://127.0.0.1:11435")
        self.active_hosts: list[str] = []
        self._rr_idx = 0
        import threading as _threading
        self._rr_lock = _threading.Lock()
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
        online: list[str] = []
        for h in self._candidate_hosts:
            try:
                r = httpx.get(f"{h}/api/tags", timeout=2.0)
                if r.status_code == 200:
                    online.append(h)
            except Exception:
                pass
        self.active_hosts = online
        self._available = len(online) > 0
        return self._available

    def _next_host(self) -> str:
        hosts = self.active_hosts or [self.host]
        with self._rr_lock:
            h = hosts[self._rr_idx % len(hosts)]
            self._rr_idx += 1
            return h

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
            target_host = self._next_host()
            r = httpx.post(f"{target_host}/api/chat", json=payload, timeout=self.timeout_sec)
            if r.status_code != 200:
                return None
            content = r.json().get("message", {}).get("content", "")
            return json.loads(content)
        except Exception:
            return None

    @staticmethod
    def _extract_contact_sheet_cap_b64(
        cap: Any,
        center_sec: float,
        offsets: tuple[float, ...] = (-0.30, -0.10, 0.10, 0.30),
        tile_w: int = 320,
        tile_h: int = 180,
    ) -> str | None:
        """
        Ultra-fast in-RAM 640x360 2x2 contact sheet using a persistent open `cv2.VideoCapture`
        handle (~0.10-0.18s vs. 3.8s for 4 cold ffmpeg subprocesses).
        """
        import cv2
        import numpy as np

        frames: list[np.ndarray] = []
        # Seek once to the earliest offset and step forward if offsets are within 1.5s!
        t_start = max(0.0, center_sec + offsets[0])
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        if fps <= 1.0 or fps > 240.0:
            fps = 30.0
        cap.set(cv2.CAP_PROP_POS_MSEC, t_start * 1000.0)
        cur_t = t_start
        for off in offsets:
            target_t = max(0.0, center_sec + off)
            delta_frames = int(round((target_t - cur_t) * fps))
            if delta_frames < 0 or delta_frames > int(fps * 3.0):
                cap.set(cv2.CAP_PROP_POS_MSEC, target_t * 1000.0)
                ok, frame = cap.read()
                cur_t = target_t
            else:
                ok, frame = False, None
                for _ in range(max(1, delta_frames)):
                    ok = cap.grab()
                    if not ok:
                        break
                if ok:
                    ok, frame = cap.retrieve()
                cur_t = target_t
            if ok and frame is not None and frame.size > 0:
                frames.append(cv2.resize(frame, (tile_w, tile_h), interpolation=cv2.INTER_AREA))
        if len(frames) < 2:
            return None
        slots = [frames[min(i, len(frames) - 1)] for i in range(4)]
        grid = np.vstack([np.hstack([slots[0], slots[1]]), np.hstack([slots[2], slots[3]])])
        ok_enc, enc = cv2.imencode(".jpg", grid, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
        if not ok_enc:
            return None
        return base64.b64encode(enc.tobytes()).decode("ascii")

    def _classify_point_vlm(
        self,
        video_path: str,
        ts: float,
        direction: str,
        seed_key: str,
        step_idx: int,
        show_title: str = "",
        cap: Any = None,
        fast_mode: bool = True,
    ) -> dict[str, Any] | None:
        """Classify a tight jittered 2x2 contact sheet centered at `ts` as show vs. commercial."""
        offs = self._jitter_offsets((-0.30, -0.10, 0.10, 0.30), seed_key, step_idx, max_jitter_sec=0.06)
        img_b64 = (
            self._extract_contact_sheet_cap_b64(cap, ts, offsets=offs)
            if cap is not None
            else self.extract_contact_sheet_b64(video_path, ts, offsets=offs)
        )
        if not img_b64:
            return None
        title_hint = f" Program: '{show_title}'." if show_title else ""
        prompt = (
            f"TV broadcast 2x2 grid @ t={ts:.2f}s.{title_hint} "
            "First write a short <=10-word 'clue' noting the scene and whether a corner network watermark "
            "(like 'Family.' or 'Hallmark') is visible. "
            "RULE: A persistent corner network watermark (like 'Family.' or 'Hallmark') on narrative/dialogue scenes means 'show', NOT commercial. "
            "If the corner network watermark is ABSENT (especially with a spokesperson/host, product/brand ad, URL, phone number, disclaimer, or promo), classify 'commercial'; "
            "else 'show', 'network_bumper', 'black_transition', or 'uncertain'."
        )
        schema = POINT_SCHEMA_FAST if fast_mode else POINT_SCHEMA
        r = self._call_ollama_vision(self.fast_model, prompt, img_b64, schema)
        if r:
            r["_offsets"] = list(offs)
        return r

    def bisect_video_commercials(
        self,
        video_path: str,
        duration_sec: float,
        show_title: str = "",
        max_refine_steps: int | None = None,
        progress_cb: Any = None,
        cancel_check: Any = None,
    ) -> dict[str, Any] | None:
        """
        AI-First Recursive Bisection Commercial Detector (zero fixed sample counts or fixed-second grids):
          1. Divide-and-conquer binary search over the entire timeline [0, duration_sec].
             - Prunes any [lo, hi] where both ends are 'commercial' and (hi - lo) <= max_single_break_sec.
             - Prunes any [lo, hi] where both ends are 'show' and (hi - lo) <= min_break_sec
               (cannot contain a full broadcast commercial break).
          2. For every discovered show <-> commercial transition bracket, runs up to `max_refine_steps`
             (default 13) unbiased jittered bisecting steps to converge onto the exact cut frame (<= 0.25s).
        Returns structured `{commercials, difficult_judgments, program_boundaries, total_vlm_probes}`
        or `None` if Ollama is offline.
        """
        if not self.check_available() or duration_sec < 10.0:
            return None

        refine_budget = max(3, min(13, int(max_refine_steps if max_refine_steps is not None else self.bisect_max_steps)))
        # Adaptive minimum break width: 105s for full TV movies/shows (every real 2-5 min ad break is
        # guaranteed to be hit), scaling proportionally for short synthetic test clips.
        is_full_broadcast = duration_sec >= 600.0
        min_break_sec = 105.0 if is_full_broadcast else max(4.0, duration_sec * 0.14)
        # Never skip probing inside a commercial span > 180s (3 min) so we never swallow a show act!
        max_single_break_sec = 180.0 if is_full_broadcast else duration_sec * 0.40
        min_confirmed_ad_sec = 30.0 if is_full_broadcast else 4.0

        seed_key = f"full_bisect:{Path(video_path).name}:{duration_sec:.1f}"
        digest = hashlib.sha256(seed_key.encode("utf-8")).digest()
        rng = random.Random(int.from_bytes(digest[:8], "little"))

        # Thread-safe probe cache + thread-local persistent cv2.VideoCapture handles for 2-worker GPU parallelism
        import concurrent.futures
        import threading
        import cv2

        probe_lock = threading.Lock()
        tls = threading.local()
        opened_caps: list[Any] = []
        probes: dict[float, dict[str, Any]] = {}
        probe_count = 0

        def _get_thread_cap() -> Any:
            c = getattr(tls, "cap", None)
            if c is None:
                c = cv2.VideoCapture(video_path)
                if not c.isOpened():
                    c = False
                tls.cap = c
                if c:
                    with probe_lock:
                        opened_caps.append(c)
            return c if c else None

        def _regime(ctype: str, conf: float) -> str:
            # Low-confidence guesses (<55%) must NEVER flip a binary-search bracket!
            if conf < 0.55:
                return "unknown"
            if ctype == "show":
                return "show"
            if ctype in ("commercial", "network_bumper"):
                return "commercial"
            return "unknown"

        def _probe(ts: float, tag: str) -> dict[str, Any]:
            nonlocal probe_count
            if cancel_check:
                cancel_check()
            t_key = round(max(0.4, min(duration_sec - 0.4, ts)), 2)
            with probe_lock:
                for existing_t, val in probes.items():
                    if abs(existing_t - t_key) <= 0.15:
                        return val
                probe_count += 1
                my_idx = probe_count
            r = self._classify_point_vlm(
                video_path, t_key, tag, seed_key, my_idx,
                show_title=show_title, cap=_get_thread_cap(), fast_mode=True,
            )
            ctype = str((r or {}).get("content_type", "uncertain"))
            conf = float((r or {}).get("confidence", 0.0))
            rec = {
                "ts": t_key,
                "content_type": ctype,
                "regime": _regime(ctype, conf),
                "confidence": round(conf, 3),
                "reasoning": str((r or {}).get("reasoning", "")),
                "tag": tag,
            }
            with probe_lock:
                probes[t_key] = rec
                cur_n = probe_count
            if progress_cb:
                progress_cb(
                    cur_n,
                    f"AI bisect [{tag}] @ {t_key:.1f}s -> {ctype} ({conf:.0%})",
                )
            return rec

        vlm_workers = max(1, int(os.environ.get("VIDCLEAN_VLM_PARALLEL", "4")))
        pool = concurrent.futures.ThreadPoolExecutor(max_workers=vlm_workers)
        try:
            # Phase 1: Level-by-level parallel recursive bisection over [0, duration_sec]
            f_left = pool.submit(_probe, min(5.0, duration_sec * 0.05), "endpoint_start")
            f_right = pool.submit(_probe, max(duration_sec - 5.0, duration_sec * 0.95), "endpoint_end")
            left_ep, right_ep = f_left.result(), f_right.result()

            level: list[tuple[dict[str, Any], dict[str, Any]]] = [(left_ep, right_ep)]
            while level:
                to_split: list[tuple[dict[str, Any], dict[str, Any], float]] = []
                for a, b in level:
                    span = b["ts"] - a["ts"]
                    if span <= min_break_sec:
                        continue
                    if a["regime"] == "commercial" and b["regime"] == "commercial" and span <= max_single_break_sec:
                        continue
                    jitter = rng.uniform(-0.04, 0.04) * span
                    mid_t = a["ts"] + 0.5 * span + jitter
                    to_split.append((a, b, mid_t))
                if not to_split:
                    break
                futs = [(a, b, pool.submit(_probe, mid_t, "discover")) for a, b, mid_t in to_split]
                next_level: list[tuple[dict[str, Any], dict[str, Any]]] = []
                for a, b, fut in futs:
                    m = fut.result()
                    next_level.append((a, m))
                    next_level.append((m, b))
                level = next_level

            # Sort all discovered points chronologically and identify every regime transition
            ordered = sorted(probes.values(), key=lambda x: x["ts"])
            # Filter out transient single 'unknown' points when bracketing transitions
            labeled = [p for p in ordered if p["regime"] in ("show", "commercial")]
            if not labeled:
                return None

            def _refine_transition(
                p_left: dict[str, Any],
                p_right: dict[str, Any],
                direction: str,
            ) -> dict[str, Any]:
                lo_p, hi_p = p_left, p_right
                steps_trace: list[dict[str, Any]] = [
                    {"step": 1, "probe": "bracket_left", "ts": lo_p["ts"], "lo": lo_p["ts"], "hi": hi_p["ts"], "content_type": lo_p["content_type"], "confidence": lo_p["confidence"]},
                    {"step": 2, "probe": "bracket_right", "ts": hi_p["ts"], "lo": lo_p["ts"], "hi": hi_p["ts"], "content_type": hi_p["content_type"], "confidence": hi_p["confidence"]},
                ]
                step_i = 2
                uncertain_hits = 0
                bumper_seen = (lo_p["content_type"] == "network_bumper") or (hi_p["content_type"] == "network_bumper")
                confs = [lo_p["confidence"], hi_p["confidence"]]

                while step_i < refine_budget and (hi_p["ts"] - lo_p["ts"]) > 0.25:
                    width = hi_p["ts"] - lo_p["ts"]
                    jitter = rng.uniform(-0.08, 0.08) * width
                    mid_t = max(lo_p["ts"] + 0.05, min(hi_p["ts"] - 0.05, 0.5 * (lo_p["ts"] + hi_p["ts"]) + jitter))
                    m_p = _probe(mid_t, f"refine_{direction}")
                    step_i += 1
                    steps_trace.append({
                        "step": step_i,
                        "probe": "bisect",
                        "ts": m_p["ts"],
                        "lo": lo_p["ts"],
                        "hi": hi_p["ts"],
                        "content_type": m_p["content_type"],
                        "confidence": m_p["confidence"],
                    })
                    if m_p["confidence"] > 0:
                        confs.append(m_p["confidence"])
                    if m_p["content_type"] == "network_bumper":
                        bumper_seen = True

                    if m_p["regime"] == lo_p["regime"]:
                        lo_p = m_p
                    elif m_p["regime"] == hi_p["regime"]:
                        hi_p = m_p
                    elif m_p["content_type"] == "black_transition":
                        # Black gate sits right on the transition
                        lo_p = {**lo_p, "ts": round(max(lo_p["ts"], m_p["ts"] - 0.25 * width), 3)}
                        hi_p = {**hi_p, "ts": round(min(hi_p["ts"], m_p["ts"] + 0.25 * width), 3)}
                    else:
                        uncertain_hits += 1
                        if uncertain_hits >= 2:
                            break
                        lo_p = {**lo_p, "ts": round(max(lo_p["ts"], m_p["ts"] - 0.35 * width), 3)}

                cut_ts = round(0.5 * (lo_p["ts"] + hi_p["ts"]), 3)
                bw = round(hi_p["ts"] - lo_p["ts"], 3)
                mean_c = round(sum(confs) / max(1, len(confs)), 3)
                converged = bw <= 0.60 and uncertain_hits < 2 and mean_c >= 0.72
                return {
                    "timestamp_sec": cut_ts,
                    "bracket_width_sec": bw,
                    "confidence": round(min(0.98, mean_c if converged else min(mean_c, 0.72)), 3),
                    "is_difficult_judgment": (not converged) or bumper_seen,
                    "classification": "network_bumper" if bumper_seen else (f"commercial_{direction}" if converged else "uncertain"),
                    "bisect_steps": steps_trace,
                    "reasoning": (
                        f"[AI bisect {len(steps_trace)} steps: {lo_p['ts']:.2f}s..{hi_p['ts']:.2f}s "
                        f"(Δ={bw:.2f}s) -> {cut_ts:.2f}s{' (bumper)' if bumper_seen else ''}"
                        f"{', converged' if converged else ', needs human verification'}]"
                    ),
                    "engine": f"ollama:{self.fast_model} ({len(steps_trace)}-step AI bisect)",
                }

            # Pair up every commercial span [show -> commercial ... commercial -> show]
            program_start_sec = 0.0
            program_end_sec = round(duration_sec, 3)
            commercials: list[dict[str, Any]] = []
            difficult_judgments: list[dict[str, Any]] = []

            # Walk transitions in `labeled`
            transitions: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
            for idx in range(len(labeled) - 1):
                a, b = labeled[idx], labeled[idx + 1]
                if a["regime"] == "show" and b["regime"] == "commercial":
                    transitions.append(("start", a, b))
                elif a["regime"] == "commercial" and b["regime"] == "show":
                    transitions.append(("end", a, b))

            # Handle lead-in commercial before the first show frame
            if labeled[0]["regime"] == "commercial" and transitions and transitions[0][0] == "end":
                _, c_l, c_r = transitions.pop(0)
                lead_ref = _refine_transition(c_l, c_r, "end")
                program_start_sec = lead_ref["timestamp_sec"]

            # Handle trailing commercial after the last show frame
            if labeled[-1]["regime"] == "commercial" and transitions and transitions[-1][0] == "start":
                _, c_l, c_r = transitions.pop()
                trail_ref = _refine_transition(c_l, c_r, "start")
                program_end_sec = trail_ref["timestamp_sec"]

            # Pair remaining ("start", ...) with ("end", ...) into candidate breaks
            cand_pairs: list[tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]] = []
            t_i = 0
            while t_i < len(transitions):
                if transitions[t_i][0] != "start":
                    t_i += 1
                    continue
                _, s_l, s_r = transitions[t_i]
                if t_i + 1 < len(transitions) and transitions[t_i + 1][0] == "end":
                    _, e_l, e_r = transitions[t_i + 1]
                    t_i += 2
                    cand_pairs.append((s_l, s_r, e_l, e_r))
                else:
                    t_i += 1

            # Confirm isolated single-probe breaks with 2 interior points (33% & 67%) in parallel
            # so false positives inside the show never become fake commercial breaks!
            confirm_futs: list[tuple[tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]], list[Any]]] = []
            for pair in cand_pairs:
                s_l, s_r, e_l, e_r = pair
                comm_inside = [p for p in labeled if s_r["ts"] - 0.1 <= p["ts"] <= e_l["ts"] + 0.1 and p["regime"] == "commercial"]
                if is_full_broadcast and len(comm_inside) < 2:
                    t_c1 = s_r["ts"] + 20.0 if (s_r["ts"] + 20.0 < e_r["ts"] - 5.0) else max(s_l["ts"] + 5.0, s_r["ts"] - 20.0)
                    t_c2 = max(s_l["ts"] + 5.0, s_r["ts"] - 20.0) if t_c1 > s_r["ts"] else min(e_r["ts"] - 5.0, s_r["ts"] + 20.0)
                    confirm_futs.append((pair, [pool.submit(_probe, t_c1, "confirm_break"), pool.submit(_probe, t_c2, "confirm_break")]))
                else:
                    confirm_futs.append((pair, []))

            confirmed_pairs = []
            for pair, futs in confirm_futs:
                if not futs:
                    confirmed_pairs.append(pair)
                else:
                    res_list = [f.result() for f in futs]
                    # Keep ONLY if at least one confirmation probe is commercial and NOT both show
                    if any(r["regime"] == "commercial" for r in res_list):
                        confirmed_pairs.append(pair)

            # Refine ALL confirmed break start/end boundaries concurrently across all 4 GPU slots!
            refine_futs = [
                (pool.submit(_refine_transition, s_l, s_r, "start"), pool.submit(_refine_transition, e_l, e_r, "end"))
                for s_l, s_r, e_l, e_r in confirmed_pairs
            ]

            ad_idx = 0
            for fut_s, fut_e in refine_futs:
                vlm_s = fut_s.result()
                vlm_e = fut_e.result()
                s_t = vlm_s["timestamp_sec"]
                e_t = vlm_e["timestamp_sec"]
                if e_t - s_t < min_confirmed_ad_sec:
                    continue

                ad_idx += 1
                comb_conf = round(0.5 * (vlm_s["confidence"] + vlm_e["confidence"]), 3)
                is_diff = bool(vlm_s["is_difficult_judgment"] or vlm_e["is_difficult_judgment"] or comb_conf < 0.80)
                commercials.append({
                    "id": f"ad_{ad_idx}",
                    "start_sec": s_t,
                    "end_sec": e_t,
                    "duration_sec": round(e_t - s_t, 3),
                    "confidence": comb_conf,
                    "is_difficult_judgment": is_diff,
                    "requires_smart_cut_boundary": False,
                    "nearest_kf_dist_end_sec": 0.0,
                    "signals": {"ai_bisect_discovered": True, "total_probes": probe_count},
                    "vlm_start": vlm_s,
                    "vlm_end": vlm_e,
                })
                # Always include BOTH Start and End for every commercial break so the user can
                # inspect, preview, and nudge every single cut point in the UI!
                # High-confidence converged edges start as 'approved' (still fully inspectable/editable);
                # uncertain or bumper-adjacent edges start as 'pending' and block Stage 4 until reviewed.
                difficult_judgments.append({
                    "id": f"dj_ad_{ad_idx}_start",
                    "category": "commercial_boundary",
                    "timestamp_sec": s_t,
                    "end_sec": e_t,
                    "severity": "high" if vlm_s["classification"] == "network_bumper" else ("medium" if vlm_s["is_difficult_judgment"] else "low"),
                    "title": f"Break #{ad_idx} — START ({'Network Bumper' if vlm_s['classification'] == 'network_bumper' else ('Needs Review' if vlm_s['is_difficult_judgment'] else 'AI Converged')})",
                    "reasoning": vlm_s["reasoning"],
                    "engine": vlm_s["engine"],
                    "confidence": vlm_s["confidence"],
                    "status": "pending" if vlm_s["is_difficult_judgment"] else "approved",
                    "recommended_action": "cut_commercial",
                })
                difficult_judgments.append({
                    "id": f"dj_ad_{ad_idx}_end",
                    "category": "commercial_boundary",
                    "timestamp_sec": e_t,
                    "end_sec": e_t,
                    "severity": "high" if vlm_e["classification"] == "network_bumper" else ("medium" if vlm_e["is_difficult_judgment"] else "low"),
                    "title": f"Break #{ad_idx} — END ({'Network Bumper' if vlm_e['classification'] == 'network_bumper' else ('Needs Review' if vlm_e['is_difficult_judgment'] else 'AI Converged')})",
                    "reasoning": vlm_e["reasoning"],
                    "engine": vlm_e["engine"],
                    "confidence": vlm_e["confidence"],
                    "status": "pending" if vlm_e["is_difficult_judgment"] else "approved",
                    "recommended_action": "cut_commercial",
                })

            # Compute inverse kept show segments
            show_segments: list[dict[str, Any]] = []
            cursor = program_start_sec
            for idx_c, ad in enumerate(commercials):
                if ad["start_sec"] - cursor > 0.5:
                    show_segments.append({
                        "act": idx_c + 1,
                        "start_sec": round(cursor, 3),
                        "end_sec": round(ad["start_sec"], 3),
                        "duration_sec": round(ad["start_sec"] - cursor, 3),
                    })
                cursor = ad["end_sec"]
            if program_end_sec - cursor > 0.5:
                show_segments.append({
                    "act": len(show_segments) + 1,
                    "start_sec": round(cursor, 3),
                    "end_sec": round(program_end_sec, 3),
                    "duration_sec": round(program_end_sec - cursor, 3),
                })

        finally:
            pool.shutdown(wait=True)
            for c in opened_caps:
                try:
                    c.release()
                except Exception:
                    pass

        return {
            "program_boundaries": {
                "program_start_sec": round(program_start_sec, 3),
                "program_end_sec": round(program_end_sec, 3),
                "lead_in_trim": (
                    {"start_sec": 0.0, "end_sec": round(program_start_sec, 3), "duration_sec": round(program_start_sec, 3), "reason": "AI-detected pre-roll commercials"}
                    if program_start_sec > 1.0
                    else None
                ),
                "post_roll_trim": (
                    {"start_sec": round(program_end_sec, 3), "end_sec": round(duration_sec, 3), "duration_sec": round(duration_sec - program_end_sec, 3), "reason": "AI-detected post-roll commercials"}
                    if (duration_sec - program_end_sec) > 1.0
                    else None
                ),
            },
            "commercials": commercials,
            "show_segments": show_segments,
            "difficult_judgments": difficult_judgments,
            "total_vlm_probes": probe_count,
            "detector_engine": f"ai_recursive_bisection ({self.fast_model})",
        }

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
