"""
Idle-Gated AI Commercial Summarizer & Post-Processing Queue Worker.

Runs completely independently of VidClean's main video processing pipeline:
- Checks that NO VidClean group is actively scanning/processing/mastering AND that
  host CPU load (<30%) and GPU utilization (<15%) are idle before claiming any work.
- Transcribes the queued commercial clip using `whisper.cpp` (from the shared
  `AI-Game-Asset-Creation-Engines` folder when present) or `faster-whisper`.
- Watches 6 evenly spaced keyframes + the transcript using local Ollama multimodal
  vision (`qwen3.5:9b`) to extract structured research metadata:
  brand, product, category, tagline, summary, visual_notes, is_promo, is_local_ad.
- Saves the metadata directly into `commercial_fingerprints` and cleans up the
  temporary queued clip once processed.
"""

from __future__ import annotations

import base64
import json
import os
import re
import subprocess
import tempfile
import threading
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .db import VidCleanDB

ROOT_DIR = Path(os.environ.get("VIDCLEAN_ROOT", Path(__file__).resolve().parents[2]))
DEFAULT_QUEUE_DIR = ROOT_DIR / "data" / "commercial_queue"
OLLAMA_URL = os.environ.get("VIDCLEAN_OLLAMA_URL", "http://127.0.0.1:11434")
DEFAULT_VLM_MODEL = os.environ.get("VIDCLEAN_AD_VLM_MODEL", "qwen3.5:9b")


def _locate_ai_engines_dir() -> Path | None:
    """Locate the shared AI-Game-Asset-Creation-Engines folder per its README/CLAUDE.md contract."""
    env_home = os.environ.get("ENGINES_HOME", "").strip()
    candidates = []
    if env_home:
        candidates.append(Path(env_home))
    candidates.append(ROOT_DIR.parent / "AI-Game-Asset-Creation-Engines")
    candidates.append(Path.home() / "GitHub" / "AI-Game-Asset-Creation-Engines")
    for p in candidates:
        if p.is_dir() and (p / "engines.json").is_file():
            return p
    return None


def is_machine_idle(
    db: VidCleanDB,
    *,
    max_cpu_ratio: float = 0.30,
    max_gpu_util_pct: float = 15.0,
) -> tuple[bool, str]:
    """
    Return `(True, 'idle')` only when:
      1. No VidClean group is actively scanning/processing/mastering/ingesting.
      2. 1-minute CPU load average is below `max_cpu_ratio` of logical cores.
      3. All NVIDIA GPUs report utilization below `max_gpu_util_pct`%.
    """
    try:
        if db.has_active_vidclean_jobs():
            return False, "vidclean_pipeline_active"
    except Exception:
        pass

    try:
        load1 = os.getloadavg()[0]
        ncpu = max(1, os.cpu_count() or 1)
        if (load1 / float(ncpu)) > max_cpu_ratio:
            return False, f"cpu_busy (load1={load1:.2f}/{ncpu})"
    except Exception:
        pass

    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=3,
            check=False,
        )
        if res.returncode == 0 and res.stdout:
            vals = [float(x.strip()) for x in res.stdout.decode("utf-8", errors="ignore").splitlines() if x.strip()]
            if vals and max(vals) > max_gpu_util_pct:
                return False, f"gpu_busy (max={max(vals):.0f}%)"
    except Exception:
        pass

    return True, "idle"


def enqueue_spot_clip_for_ai(
    ad_fp_id: str,
    video_path: str,
    start_sec: float,
    end_sec: float,
    db: VidCleanDB,
    *,
    queue_dir: Path | None = None,
    priority: int = 0,
) -> str | None:
    """
    Save a compact (~1 MB) 480p review clip of a newly discovered commercial into
    `data/commercial_queue/<ad_fp_id>.mp4` and enqueue it for idle-time AI summarization.
    """
    qdir = Path(queue_dir or DEFAULT_QUEUE_DIR)
    qdir.mkdir(parents=True, exist_ok=True)
    clip_path = qdir / f"{ad_fp_id}.mp4"
    dur = max(2.0, float(end_sec) - float(start_sec))
    if not clip_path.exists():
        cmd = [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
            "-ss", f"{max(0.0, float(start_sec)):.3f}",
            "-i", str(video_path),
            "-t", f"{dur:.3f}",
            "-vf", "scale=640:-2",
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "28",
            "-c:a", "aac", "-b:a", "64k", "-ac", "1",
            str(clip_path),
        ]
        try:
            res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=45, check=False)
            if res.returncode != 0 or not clip_path.exists() or clip_path.stat().st_size < 2048:
                return None
        except Exception:
            return None

    db.enqueue_commercial_ai_job(ad_fp_id, str(clip_path), priority=priority)
    return str(clip_path)


def transcribe_commercial_audio(clip_path: str) -> tuple[str, str]:
    """
    Transcribe speech/jingles from a commercial clip.
    Checks shared `AI-Game-Asset-Creation-Engines` `whisper.cpp` first, then falls back
    to `faster-whisper` (if installed in Python). Returns `(transcript, engine_name)`.
    """
    # 1. Try whisper.cpp from AI-Game-Asset-Creation-Engines if installed
    engines_dir = _locate_ai_engines_dir()
    if engines_dir is not None:
        for cli_rel in ("build/whisper.cpp/whisper-cli", "build/whisper.cpp/bin/whisper-cli"):
            cli_path = engines_dir / cli_rel
            models_dir = engines_dir / "models" / "asr"
            if cli_path.is_file() and models_dir.is_dir():
                ggml_models = sorted(models_dir.glob("ggml-*.bin"))
                if ggml_models:
                    with tempfile.TemporaryDirectory() as td:
                        wav_p = Path(td) / "ad.wav"
                        subprocess.run(
                            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", clip_path,
                             "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", str(wav_p)],
                            check=False, timeout=20,
                        )
                        if wav_p.is_file():
                            res = subprocess.run(
                                [str(cli_path), "-m", str(ggml_models[0]), "-f", str(wav_p), "--no-timestamps"],
                                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=60, check=False,
                            )
                            if res.returncode == 0 and res.stdout:
                                txt = " ".join(res.stdout.decode("utf-8", errors="ignore").split())
                                if txt:
                                    return txt, f"whisper.cpp:{ggml_models[0].name}"

    # 2. Fallback to faster-whisper (decode 16kHz float32 directly via FFmpeg to avoid PyAV version issues)
    try:
        import numpy as np
        from faster_whisper import WhisperModel  # type: ignore

        res = subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin",
             "-i", str(clip_path), "-ar", "16000", "-ac", "1", "-f", "f32le", "pipe:1"],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=20, check=False,
        )
        if res.returncode == 0 and len(res.stdout) >= 4 * 8000:
            audio_f32 = np.frombuffer(res.stdout, dtype=np.float32).copy()
            model_name = os.environ.get("VIDCLEAN_WHISPER_MODEL", "base.en")
            # Default to local_files_only=True so we never silently download >50 MB without owner approval
            local_only = os.environ.get("VIDCLEAN_WHISPER_ALLOW_DOWNLOAD", "0") != "1"
            try:
                wmodel = WhisperModel(model_name, device="cpu", compute_type="int8", local_files_only=local_only)
                segs, _ = wmodel.transcribe(audio_f32, vad_filter=True)
                txt = " ".join(s.text.strip() for s in segs if s.text and s.text.strip())
                if txt:
                    return txt, f"faster-whisper:{model_name}"
            except Exception:
                pass
    except Exception:
        pass

    return "", "none"


def _extract_keyframes_b64(clip_path: str, duration_sec: float, n_frames: int = 6) -> list[str]:
    """Extract `n_frames` evenly spaced JPEG keyframes (512px wide) as base64 strings."""
    dur = max(3.0, float(duration_sec or 30.0))
    fracs = [0.08 + (0.84 * i / max(1, n_frames - 1)) for i in range(n_frames)]
    out: list[str] = []
    for f in fracs:
        ts = max(0.2, min(dur - 0.3, dur * f))
        cmd = [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin",
            "-ss", f"{ts:.2f}", "-i", str(clip_path),
            "-frames:v", "1", "-vf", "scale=512:-2",
            "-f", "image2pipe", "-vcodec", "mjpeg", "-q:v", "5", "pipe:1",
        ]
        try:
            res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=15, check=False)
            if res.returncode == 0 and len(res.stdout) > 512:
                out.append(base64.b64encode(res.stdout).decode("ascii"))
        except Exception:
            continue
    return out


def analyze_commercial_with_vlm(
    clip_path: str,
    *,
    transcript: str = "",
    duration_sec: float = 30.0,
    model: str = DEFAULT_VLM_MODEL,
) -> dict[str, Any]:
    """
    Use local Ollama vision model (`qwen3.5:9b`) on 6 sampled keyframes + audio transcript
    to extract structured academic/research metadata about a TV commercial.
    """
    images_b64 = _extract_keyframes_b64(clip_path, duration_sec=duration_sec, n_frames=6)
    if not images_b64:
        raise RuntimeError(f"Could not extract keyframes from {clip_path}")

    prompt = (
        f"You are cataloging a {duration_sec:.1f}-second television commercial for an academic broadcast archive.\n"
        f"You are shown {len(images_b64)} chronological keyframes from start to end of the commercial.\n"
    )
    if transcript:
        prompt += f"Audio transcript: {transcript}\n"
    else:
        prompt += "Audio transcript: (not available — rely on on-screen text, logos, products, and visuals)\n"
    prompt += (
        "\nReturn ONLY a valid JSON object (no markdown fences) with these exact keys:\n"
        '{\n'
        '  "brand": "Brand or company name (or empty string if unclear)",\n'
        '  "product": "Specific product, service, movie, or show advertised",\n'
        '  "category": "One of: Retail, Automotive, Pharma, Food & Beverage, Insurance, Finance, Telecom, Home & Garden, Personal Care, Entertainment, Network Promo, Local Business, PSA, Other",\n'
        '  "tagline": "Main slogan, call-to-action, or URL shown on screen",\n'
        '  "summary": "2-3 sentence factual summary of the commercial narrative, offer, and target audience.",\n'
        '  "visual_notes": "Concise note on key scenes, on-screen text, logos, and visual style.",\n'
        '  "is_promo": false,\n'
        '  "is_local_ad": false\n'
        '}\n'
    )

    body = json.dumps({
        "model": model,
        "stream": False,
        "think": False,
        "format": "json",
        "messages": [
            {
                "role": "user",
                "content": prompt,
                "images": images_b64,
            }
        ],
        "options": {"temperature": 0.2, "num_predict": 512},
    }).encode("utf-8")

    req = urllib.request.Request(
        f"{OLLAMA_URL.rstrip('/')}/api/chat",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        resp_data = json.loads(resp.read().decode("utf-8"))

    content = str(((resp_data.get("message") or {}).get("content")) or "").strip()
    # Strip any accidental markdown code fences
    content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content, flags=re.IGNORECASE | re.DOTALL).strip()
    parsed = json.loads(content)
    if not isinstance(parsed, dict):
        raise ValueError("VLM response was not a JSON object")
    return {
        "brand": str(parsed.get("brand") or "").strip(),
        "product": str(parsed.get("product") or "").strip(),
        "category": str(parsed.get("category") or "Other").strip(),
        "tagline": str(parsed.get("tagline") or "").strip(),
        "summary": str(parsed.get("summary") or "").strip(),
        "visual_notes": str(parsed.get("visual_notes") or "").strip(),
        "is_promo": bool(parsed.get("is_promo", False)),
        "is_local_ad": bool(parsed.get("is_local_ad", False)),
    }


def process_one_queued_commercial(
    db: VidCleanDB,
    *,
    force: bool = False,
    delete_clip_after: bool = True,
    vlm_model: str = DEFAULT_VLM_MODEL,
) -> dict[str, Any]:
    """
    Process a single pending job from `commercial_ai_queue` if the machine is idle (or `force=True`).
    """
    if not force:
        idle, reason = is_machine_idle(db)
        if not idle:
            return {"processed": False, "skipped_reason": reason}

    job = db.claim_next_commercial_ai_job()
    if not job:
        return {"processed": False, "skipped_reason": "queue_empty"}

    ad_id = str(job["ad_fp_id"])
    clip_path = str(job["clip_path"])
    dur_sec = float(job.get("duration_sec") or 30.0)
    t0 = time.perf_counter()

    try:
        if not Path(clip_path).is_file():
            raise FileNotFoundError(f"Queued commercial clip missing: {clip_path}")

        transcript, asr_engine = transcribe_commercial_audio(clip_path)
        meta = analyze_commercial_with_vlm(
            clip_path,
            transcript=transcript,
            duration_sec=dur_sec,
            model=vlm_model,
        )
        ai_model_tag = f"{vlm_model}" + (f"+{asr_engine}" if asr_engine != "none" else "")
        human_label = " — ".join(p for p in (meta["brand"], meta["product"]) if p) or str(job.get("label") or "")

        db.update_commercial_metadata(
            ad_id,
            label=human_label,
            brand=meta["brand"],
            product=meta["product"],
            category=meta["category"],
            tagline=meta["tagline"],
            summary=meta["summary"],
            transcript=transcript,
            visual_notes=meta["visual_notes"],
            is_promo=meta["is_promo"],
            is_local_ad=meta["is_local_ad"],
            ai_status="done",
            ai_model=ai_model_tag,
            ai_updated_at=datetime.now(timezone.utc).isoformat(),
        )
        db.complete_commercial_ai_job(ad_id, status="done")

        if delete_clip_after:
            try:
                Path(clip_path).unlink(missing_ok=True)
            except Exception:
                pass

        return {
            "processed": True,
            "ad_fp_id": ad_id,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
            "ai_model": ai_model_tag,
            "metadata": meta,
            "transcript": transcript,
        }
    except Exception as exc:
        db.complete_commercial_ai_job(ad_id, status="failed", error=str(exc)[:400])
        return {"processed": False, "ad_fp_id": ad_id, "error": str(exc)}


class CommercialAIIdleWorker:
    """Background daemon that processes `commercial_ai_queue` ONLY when the machine is idle."""

    def __init__(self, db: VidCleanDB, poll_interval_sec: float = 30.0) -> None:
        self.db = db
        self.poll_interval_sec = float(poll_interval_sec)
        self._stop_ev = threading.Event()
        self._paused = False
        self._thread: threading.Thread | None = None
        self.last_status: str = "stopped"

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_ev.clear()
        self._thread = threading.Thread(target=self._loop, name="vidclean-ad-ai-idle", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_ev.set()
        self.last_status = "stopped"

    def set_paused(self, paused: bool) -> None:
        self._paused = bool(paused)
        self.last_status = "paused" if self._paused else "watching"

    def _loop(self) -> None:
        self.last_status = "watching"
        while not self._stop_ev.is_set():
            if not self._paused:
                try:
                    res = process_one_queued_commercial(self.db, force=False)
                    if res.get("processed"):
                        self.last_status = f"summarized:{res.get('ad_fp_id')}"
                        # Brief cooldown between spots so we immediately re-check idle state
                        self._stop_ev.wait(2.0)
                        continue
                    self.last_status = f"idle_wait:{res.get('skipped_reason', 'empty')}"
                except Exception as exc:
                    self.last_status = f"error:{exc}"
            self._stop_ev.wait(self.poll_interval_sec)
