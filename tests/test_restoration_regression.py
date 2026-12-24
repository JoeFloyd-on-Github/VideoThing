"""
Automated Restoration Quality Regression Suite.

Verifies every accepted restoration baseline in
`research/testbench/restoration_baselines.json` (promoted via the Engineering Lab
"Accept as Regression Baseline" button) does not regress on:
  - Sharpness retention (anti-softening)
  - Residual combing energy
  - 8x8 blockiness ratio
  - Perceptual SSIM
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pytest

REPO_ROOT = Path(os.environ.get("VIDCLEAN_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(REPO_ROOT / "ai-workers"))

from vidclean_ai.testbench_miner import baselines_path, evaluate_video_with_params  # noqa: E402


def _write_synthetic_clip(out_path: Path, baked_combing: bool, n_frames: int = 60, fps: float = 29.97) -> None:
    """
    Generate a crisp 1280x720 progressive-flagged H.264 test clip containing:
      - Static fine horizontal lines (false-positive trap for naive decombers)
      - Crisp text & diagonal edges
      - A fast-moving high-contrast rectangle (progressively clean OR with baked-in field combing)
    """
    w, h = 1280, 720
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", f"{fps:.4f}",
        "-i", "-",
        "-c:v", "libx264", "-preset", "fast", "-crf", "14", "-pix_fmt", "yuv420p",
        str(out_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    assert proc.stdin is not None

    def _render_scene(frame_idx: float) -> np.ndarray:
        img = np.full((h, w, 3), (32, 38, 46), dtype=np.uint8)
        # Static fine horizontal blinds in top-left (MUST NOT be blurred by deinterlacer!)
        for y in range(40, 220, 4):
            img[y : y + 2, 40:380] = (210, 215, 220)
        # Crisp static text
        cv2.putText(img, "VIDCLEAN PROGRESSIVE TEST", (440, 90), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (235, 240, 245), 2, cv2.LINE_AA)
        # Moving high-contrast box + diagonal stripe
        cx = int(220 + frame_idx * 12) % (w - 260)
        cv2.rectangle(img, (cx, 260), (cx + 180, 560), (235, 235, 235), -1)
        cv2.rectangle(img, (cx + 35, 310), (cx + 145, 510), (40, 90, 200), -1)
        cv2.line(img, (cx + 10, 270), (cx + 170, 550), (20, 20, 20), 6)
        return img

    for i in range(n_frames):
        if not baked_combing:
            fr = _render_scene(float(i))
        else:
            # Progressive-flagged stream with baked-in bad deinterlacing: even rows = t, odd rows = t + 0.5
            f_even = _render_scene(float(i))
            f_odd = _render_scene(float(i) + 0.5)
            fr = f_even.copy()
            fr[1::2, :, :] = f_odd[1::2, :, :]
        proc.stdin.write(fr.tobytes())
    proc.stdin.close()
    proc.wait(timeout=30)


def test_deinterlace_zero_harm_on_progressive():
    """
    Regression Gate: Running deinterlacing ONLY on a true progressive source
    (including static fine horizontal lines & moving objects) must leave the
    output nearly identical to the original (no softening, no artificial combing).
    """
    with tempfile.TemporaryDirectory() as td:
        clip_p = Path(td) / "true_progressive.mp4"
        _write_synthetic_clip(clip_p, baked_combing=False)
        res = evaluate_video_with_params(
            video_path=str(clip_p),
            sample_sec=0.0,
            clip_duration_sec=2.0,
            enable_decomb=True,
            enable_deblock=False,
            bitrate_kbps=16000,
            gpu_id=0,
        )
        m = res["metrics"]
        assert m["sharpness_retention_pct"] >= 96.0, f"Deinterlacer softened true progressive video: {m['sharpness_retention_pct']}%"
        assert m["ssim"] >= 0.975, f"Deinterlacer altered true progressive video: SSIM={m['ssim']}"
        assert m.get("bad_edge_after_pct", 0.0) <= m.get("bad_edge_before_pct", 0.0) + 0.15, (
            f"Deinterlacer introduced artificial bad edges: {m.get('bad_edge_before_pct')}% -> {m.get('bad_edge_after_pct')}%"
        )


def test_deinterlace_repairs_baked_combing():
    """
    Regression Gate: On a progressive-flagged clip with baked-in bad interlacing/combing
    (unknown field parity), the field-agnostic CUDA decomber must substantially reduce
    sawtooth bad edges.
    """
    with tempfile.TemporaryDirectory() as td:
        clip_p = Path(td) / "baked_combed_progressive.mp4"
        _write_synthetic_clip(clip_p, baked_combing=True)
        res = evaluate_video_with_params(
            video_path=str(clip_p),
            sample_sec=0.0,
            clip_duration_sec=2.0,
            enable_decomb=True,
            enable_deblock=False,
            bitrate_kbps=16000,
            gpu_id=0,
        )
        m = res["metrics"]
        before_be = float(m.get("bad_edge_before_pct", 0.0))
        after_be = float(m.get("bad_edge_after_pct", 0.0))
        assert before_be > 3.0, f"Synthetic baked-comb clip did not trigger bad-edge detector ({before_be}%)"
        assert after_be < before_be * 0.45, (
            f"Field-agnostic decomber failed to clean baked combing: {before_be:.2f}% -> {after_be:.2f}%"
        )


def _load_accepted_baselines() -> list[dict]:
    bp = baselines_path()
    if not bp.exists():
        return []
    try:
        return list(json.loads(bp.read_text(encoding="utf-8")).get("baselines") or [])
    except Exception:
        return []


BASELINES = _load_accepted_baselines()


@pytest.mark.parametrize("baseline", BASELINES, ids=[b.get("baseline_id", str(i)) for i, b in enumerate(BASELINES)])
def test_restoration_baseline_no_regression(baseline: dict):
    vp = str(baseline.get("video_path") or "")
    if not vp or not Path(vp).exists():
        pytest.skip(f"Source clip not present on disk: {vp}")

    params = baseline.get("params") or {}
    win = baseline.get("clip_window") or [0.0, 3.5]
    clip_dur = max(1.0, float(win[1]) - float(win[0]))
    start_sec = float(win[0])

    res = evaluate_video_with_params(
        video_path=vp,
        sample_sec=start_sec,
        clip_duration_sec=clip_dur,
        enable_decomb=bool(params.get("enable_decomb", True)),
        enable_deblock=bool(params.get("enable_deblock", True)),
        bitrate_kbps=int(params.get("bitrate_kbps", 14000)),
        gpu_id=int(params.get("gpu_id", 0)),
        passthrough=bool(params.get("passthrough", False)),
    )
    m = res["metrics"]
    bm = baseline.get("metrics") or {}

    assert m["sharpness_retention_pct"] >= float(bm.get("sharpness_retention_pct", 0.0)) - 1.5, (
        f"Sharpness retention regressed: {m['sharpness_retention_pct']}% < {bm.get('sharpness_retention_pct')}% - 1.5%"
    )
    assert m["comb_after"] <= float(bm.get("comb_after", 1.0)) * 1.05 + 0.005, (
        f"Combing regressed: {m['comb_after']} > {bm.get('comb_after')}"
    )
    assert m["block_after"] <= float(bm.get("block_after", 2.0)) * 1.05 + 0.01, (
        f"8x8 blockiness regressed: {m['block_after']} > {bm.get('block_after')}"
    )
    assert m["ssim"] >= float(bm.get("ssim", 0.0)) - 0.02, (
        f"SSIM regressed: {m['ssim']} < {bm.get('ssim')} - 0.02"
    )
