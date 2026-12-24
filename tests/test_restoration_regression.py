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


def test_plugin_discovery_and_compatibility():
    """
    Verify standalone versioned GPU `.so` plugins are discovered dynamically and
    chain compatibility rules (exclusive categories & stage ordering) are enforced.
    """
    from vidclean_ai.gpu_store import GpuVideoStore

    store = GpuVideoStore.instance()
    assert store.available, "libvidclean_core.so must be available"

    plugins = store.list_plugins()
    keys = {p["key"] for p in plugins}
    assert "deinterlace@1.0.0" in keys, f"Missing deinterlace@1.0.0 plugin: {keys}"
    assert "deinterlace@2.0.0" in keys, f"Missing deinterlace@2.0.0 plugin: {keys}"
    assert "deinterlace@3.0.0" in keys, f"Missing deinterlace@3.0.0 plugin: {keys}"
    assert "deinterlace@4.0.0" in keys, f"Missing deinterlace@4.0.0 plugin: {keys}"
    assert "deinterlace@5.0.0" in keys, f"Missing deinterlace@5.0.0 plugin: {keys}"
    assert "deinterlace@6.0.0" in keys, f"Missing deinterlace@6.0.0 plugin: {keys}"
    assert "deinterlace@7.0.0" in keys, f"Missing deinterlace@7.0.0 plugin: {keys}"
    assert "deblock@1.0.0" in keys, f"Missing deblock@1.0.0 plugin: {keys}"
    assert "color_contrast@1.0.0" in keys, f"Missing color_contrast@1.0.0 plugin: {keys}"

    # All built-in plugins should self-calibrate without mandatory user params
    for p in plugins:
        if p["key"] in ("deinterlace@1.0.0", "deinterlace@2.0.0", "deinterlace@3.0.0", "deinterlace@4.0.0", "deinterlace@5.0.0", "deinterlace@6.0.0", "deinterlace@7.0.0", "deblock@1.0.0", "color_contrast@1.0.0"):
            assert p["self_calibrating"] is True

    # Incompatible: stacking two deinterlacers (exclusive category)
    dup = store.validate_plugin_chain([
        {"id": "deinterlace", "version": "1.0.0", "params": {}},
        {"id": "deinterlace", "version": "2.0.0", "params": {}},
    ])
    assert dup["valid"] is False and len(dup["errors"]) >= 1

    # Incompatible order: deblock BEFORE deinterlace
    bad_order = store.validate_plugin_chain([
        {"id": "deblock", "version": "1.0.0", "params": {}},
        {"id": "deinterlace", "version": "2.0.0", "params": {}},
    ])
    assert bad_order["valid"] is False and len(bad_order["errors"]) >= 1
    assert [s["id"] for s in bad_order["suggested_order"]] == ["deinterlace", "deblock"]

    # Valid canonical chain: deinterlace@5.0.0 -> deblock@1.0.0 -> color_contrast@1.0.0
    good = store.validate_plugin_chain([
        {"id": "deinterlace", "version": "5.0.0", "params": {}},
        {"id": "deblock", "version": "1.0.0", "params": {}},
        {"id": "color_contrast", "version": "1.0.0", "params": {}},
    ])
    assert good["valid"] is True and len(good["errors"]) == 0

    # Incompatible: color_contrast BEFORE deinterlace
    bad_color_order = store.validate_plugin_chain([
        {"id": "color_contrast", "version": "1.0.0", "params": {}},
        {"id": "deinterlace", "version": "5.0.0", "params": {}},
    ])
    assert bad_color_order["valid"] is False and len(bad_color_order["errors"]) >= 1
    assert [s["id"] for s in bad_color_order["suggested_order"]] == ["deinterlace", "color_contrast"]


def test_deinterlace_zero_harm_on_progressive():
    """
    Strict Regression Gate: Running deinterlace@2.0.0 ONLY on a true progressive source
    (including static fine horizontal lines & moving objects) must modify ZERO pixels
    in the CUDA kernel and leave lossless output bit-exact (SSIM >= 0.999, sharpness >= 99.5%).
    """
    with tempfile.TemporaryDirectory() as td:
        clip_p = Path(td) / "true_progressive.mp4"
        _write_synthetic_clip(clip_p, baked_combing=False)
        for ver in ("2.0.0", "3.0.0", "4.0.0", "5.0.0", "6.0.0", "7.0.0"):
            res = evaluate_video_with_params(
                video_path=str(clip_p),
                sample_sec=0.0,
                clip_duration_sec=2.0,
                plugin_chain=[{"id": "deinterlace", "version": ver, "params": {}}],
                bitrate_kbps=-1,  # Lossless NVENC (qp=0) to isolate true processor fidelity
                gpu_id=0,
            )
            m = res["metrics"]
            assert res.get("total_pixels_modified", -1) == 0, (
                f"deinterlace@{ver} altered {res.get('total_pixels_modified')} pixels on true progressive video!"
            )
            assert m["sharpness_retention_pct"] >= 99.5, f"deinterlace@{ver} softened true progressive video: {m['sharpness_retention_pct']}%"
            assert m["ssim"] >= 0.999, f"deinterlace@{ver} altered true progressive video: SSIM={m['ssim']}"
            assert m.get("bad_edge_after_pct", 0.0) <= m.get("bad_edge_before_pct", 0.0) + 0.05, (
                f"deinterlace@{ver} introduced artificial bad edges: {m.get('bad_edge_before_pct')}% -> {m.get('bad_edge_after_pct')}%"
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


def test_color_contrast_restores_washed_out_clip():
    """
    Regression Gate: color_contrast@1.0.0 must expand dynamic range & contrast naturally
    on a washed-out (milky blacks, compressed highlights) clip without clipping, softening,
    or introducing banding/blocking artifacts.
    """
    with tempfile.TemporaryDirectory() as td:
        clip_p = Path(td) / "washed_out.mp4"
        w, h, fps, n_frames = 640, 360, 30, 30
        cmd = [
            "ffmpeg", "-y", "-v", "error",
            "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "16", "-pix_fmt", "yuv420p",
            str(clip_p),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        assert proc.stdin is not None
        # Smooth horizontal gradient compressed into washed-out [52..182] range + muted colored patch
        x_grad = np.linspace(52, 182, w, dtype=np.float32)
        base = np.tile(x_grad, (h, 1))
        for i in range(n_frames):
            img = np.stack([base, base, base], axis=2).astype(np.uint8)
            cx = 160 + i * 6
            cv2.rectangle(img, (cx, 100), (cx + 120, 240), (135, 115, 105), -1)
            cv2.circle(img, (440, 180), 50, (90, 120, 145), -1)
            proc.stdin.write(img.tobytes())
        proc.stdin.close()
        proc.wait(timeout=30)

        res = evaluate_video_with_params(
            video_path=str(clip_p),
            sample_sec=0.0,
            clip_duration_sec=1.5,
            plugin_chain=[{"id": "color_contrast", "version": "1.0.0", "params": {}}],
            bitrate_kbps=-1,
            gpu_id=0,
        )
        ct = res["color_tone"]
        m = res["metrics"]
        assert ct["contrast"]["after"] > ct["contrast"]["before"] * 1.15, (
            f"color_contrast@1.0.0 did not improve washed-out contrast: {ct['contrast']}"
        )
        assert ct["contrast"]["range_after"] > ct["contrast"]["range_before"] + 15.0, (
            f"color_contrast@1.0.0 did not expand dynamic range: {ct['contrast']}"
        )
        assert m["sharpness_retention_pct"] >= 99.0, f"color_contrast softened image: {m['sharpness_retention_pct']}%"
        assert m["bad_edge_after_pct"] <= 0.1, f"color_contrast introduced bad edges: {m['bad_edge_after_pct']}%"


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
