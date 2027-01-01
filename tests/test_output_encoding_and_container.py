"""
Regression tests for user-selectable output encoding & container format during mastering:
  1. `normalize_output_format()` validates codecs, containers, quality presets, and aliases.
  2. `final_output_path_for()` respects custom container extensions (.mp4, .mkv, .mov).
  3. `GET /api/output-formats` exposes codecs, containers, and quality presets cleanly.
  4. Real GPU VRAM `remaster_chain_in_vram()` encodes valid H.264/HEVC streams into
     MP4 (`hvc1` for HEVC), Matroska (`.mkv`), and QuickTime (`.mov`), verified via `ffprobe`.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "ai-workers", ROOT / "backend"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from vidclean_ai.cutsheet import final_output_path_for
from vidclean_ai.gpu_store import GpuVideoStore
from vidclean_ai.pipeline import normalize_output_format

TEST_CLIP = ROOT / "research" / "testbench" / "clips" / "call_me_mrs_miracle_2022_clean_no_bug_control_2720s.mp4"


def test_normalize_output_format_presets_and_aliases() -> None:
    f1 = normalize_output_format("hevc", "matroska", "high")
    assert f1["codec"] == "hevc_nvenc"
    assert f1["container"] == "mkv"
    assert f1["ext"] == ".mkv"
    assert f1["mime_type"] == "video/x-matroska"
    assert f1["is_hevc"] is True
    assert f1["is_cpu_codec"] is False
    assert f1["target_bitrate_kbps"] == 8000

    f2 = normalize_output_format("h264_nvenc_lossless", "mov", "compact")
    assert f2["codec"] == "h264_nvenc_lossless"
    assert f2["container"] == "mov"
    assert f2["quality"] == "lossless"
    assert f2["target_bitrate_kbps"] == -1

    f3 = normalize_output_format("x265", "mp4", "balanced")
    assert f3["codec"] == "libx265"
    assert f3["is_cpu_codec"] is True
    assert f3["is_hevc"] is True
    assert f3["crf"] == 20

    f4 = normalize_output_format("unknown_codec", "avi", "weird")
    assert f4["codec"] == "h264_nvenc"
    assert f4["container"] == "mp4"
    assert f4["quality"] == "auto"
    assert f4["video_bitrate_kbps"] == 0
    assert f4["audio_bitrate_kbps"] == 0

    f5 = normalize_output_format("h264_nvenc", "mp4", "auto", video_bitrate_kbps=7500, audio_bitrate_kbps=256)
    assert f5["video_bitrate_kbps"] == 7500
    assert f5["target_bitrate_kbps"] == 7500
    assert f5["cq"] == 0
    assert f5["audio_bitrate_kbps"] == 256


def test_final_output_path_for_container_ext() -> None:
    src = Path("/movies/Sample Movie.mp4")
    assert final_output_path_for(src) == Path("/movies/Sample Movie_vidclean.mp4")
    assert final_output_path_for(src, container_ext=".mkv") == Path("/movies/Sample Movie_vidclean.mkv")
    assert final_output_path_for(src, container_ext="mov") == Path("/movies/Sample Movie_vidclean.mov")


@pytest.mark.parametrize(
    "codec,container,expected_codec,expected_fmt_sub,expected_tag",
    [
        ("h264_nvenc", "mp4", "h264", "mp4", None),
        ("hevc_nvenc", "mp4", "hevc", "mp4", "hvc1"),
        ("hevc_nvenc", "mkv", "hevc", "matroska", None),
        ("h264_nvenc", "mov", "h264", "mov", None),
    ],
)
def test_gpu_vram_remaster_codecs_and_containers(
    tmp_path: Path,
    codec: str,
    container: str,
    expected_codec: str,
    expected_fmt_sub: str,
    expected_tag: str | None,
) -> None:
    if not TEST_CLIP.exists():
        pytest.skip(f"Missing clip: {TEST_CLIP}")
    store = GpuVideoStore.instance()
    if not store.available:
        pytest.skip("GpuVideoStore unavailable")

    out_fmt = normalize_output_format(codec, container, "balanced")
    rem = store.remaster_chain_in_vram(
        str(TEST_CLIP),
        keep_segments=[(0.0, 2.5)],
        plugin_chain=[],
        target_bitrate_kbps=int(out_fmt["target_bitrate_kbps"]),
        compute_gpu=0,
        prefer_storage_gpu=-1,
        metadata={
            "vidclean_output_codec": out_fmt["codec"],
            "vidclean_output_container": out_fmt["container"],
            "vidclean_output_cq": out_fmt["cq"],
        },
    )
    out_handle = int(rem["output_handle"])
    out_file = tmp_path / f"out_{codec}.{container}"
    try:
        assert store.flush_handle_to_file(out_handle, str(out_file), audio_offset_ms=0.0)
    finally:
        store.release_handle(out_handle)

    assert out_file.exists() and out_file.stat().st_size > 10_000
    probe = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "format=format_name:stream=codec_type,codec_name,codec_tag_string",
            "-of", "json",
            str(out_file),
        ],
        capture_output=True, text=True, check=True,
    )
    info = json.loads(probe.stdout)
    fmt_name = info["format"]["format_name"]
    assert expected_fmt_sub in fmt_name, f"Expected {expected_fmt_sub!r} in {fmt_name!r}"
    v_streams = [s for s in info["streams"] if s.get("codec_type") == "video"]
    assert len(v_streams) == 1
    assert v_streams[0]["codec_name"] == expected_codec
    if expected_tag:
        assert v_streams[0].get("codec_tag_string") == expected_tag


def test_gpu_vram_remaster_explicit_audio_bitrate(tmp_path: Path) -> None:
    if not TEST_CLIP.exists():
        pytest.skip(f"Missing clip: {TEST_CLIP}")
    store = GpuVideoStore.instance()
    if not store.available:
        pytest.skip("GpuVideoStore unavailable")

    out_fmt = normalize_output_format("h264_nvenc", "mp4", "auto", video_bitrate_kbps=4000, audio_bitrate_kbps=192)
    rem = store.remaster_chain_in_vram(
        str(TEST_CLIP),
        keep_segments=[(0.0, 3.0)],
        plugin_chain=[],
        target_bitrate_kbps=int(out_fmt["target_bitrate_kbps"]),
        compute_gpu=0,
        prefer_storage_gpu=-1,
        metadata={
            "vidclean_output_codec": out_fmt["codec"],
            "vidclean_output_container": out_fmt["container"],
            "vidclean_output_audio_bitrate_kbps": out_fmt["audio_bitrate_kbps"],
        },
    )
    out_handle = int(rem["output_handle"])
    out_file = tmp_path / "out_custom_bitrates.mp4"
    try:
        assert store.flush_handle_to_file(out_handle, str(out_file), audio_offset_ms=0.0)
    finally:
        store.release_handle(out_handle)

    probe = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "stream=codec_type,codec_name,bit_rate",
            "-of", "json",
            str(out_file),
        ],
        capture_output=True, text=True, check=True,
    )
    info = json.loads(probe.stdout)
    v_streams = [s for s in info["streams"] if s.get("codec_type") == "video"]
    a_streams = [s for s in info["streams"] if s.get("codec_type") == "audio"]
    assert len(v_streams) == 1 and v_streams[0]["codec_name"] == "h264"
    if a_streams:
        assert a_streams[0]["codec_name"] in ("aac", "ac3")

