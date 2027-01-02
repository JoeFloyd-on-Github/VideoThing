"""
Tests for:
1. Unique timestamped output filenames (`<stem>_vidclean_YYYYMMDD_HHMMSS<ext>`)
   so multiple mastering runs on the same source file preserve previous outputs.
2. Rich embedded container metadata (`comment`, `description`, `vidclean_*`)
   recording plugins, commercials removed, BUGs removed, and BANNERS removed
   across both direct VRAM flush and lip-sync resync remuxing (MP4 & MKV).
"""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ai-workers"))

from vidclean_ai.cutsheet import (  # noqa: E402
    _base_stem,
    export_cutsheet,
    final_output_path_for,
    finalize_colocated_output,
    make_run_timestamp,
)
from vidclean_ai.pipeline import build_master_metadata, normalize_output_format  # noqa: E402


def test_unique_timestamped_filename_preserves_previous_runs(tmp_path: Path) -> None:
    src = tmp_path / "My Movie 2025.mp4"
    src.write_bytes(b"orig")

    ts1 = make_run_timestamp(datetime(2027, 1, 2, 14, 30, 5))
    ts2 = make_run_timestamp(datetime(2027, 1, 2, 14, 35, 12))
    assert ts1 == "20270102_143005"

    out1 = final_output_path_for(src, container_ext=".mp4", run_timestamp=ts1, unique=True)
    assert out1.name == "My Movie 2025_vidclean_20270102_143005.mp4"
    out1.write_bytes(b"run1")

    # Same second collision -> appends _1 so prior run is never overwritten
    out1_dup = final_output_path_for(src, container_ext=".mp4", run_timestamp=ts1, unique=True)
    assert out1_dup.name == "My Movie 2025_vidclean_20270102_143005_1.mp4"
    out1_dup.write_bytes(b"run1_dup")

    # Different timestamp -> distinct filename
    out2 = final_output_path_for(src, container_ext=".mkv", run_timestamp=ts2, unique=True)
    assert out2.name == "My Movie 2025_vidclean_20270102_143512.mkv"

    # Base stem strips timestamped _vidclean suffix cleanly
    assert _base_stem(out1) == "My Movie 2025"
    assert _base_stem(out1_dup) == "My Movie 2025"
    assert _base_stem(out2) == "My Movie 2025"

    # finalize_colocated_output places file at exact target_output_path and cutsheet records it
    tmp_blob = tmp_path / ".staged.tmp"
    tmp_blob.write_bytes(b"remastered-mkv")
    info = finalize_colocated_output(src, tmp_blob, container_ext=".mkv", target_output_path=out2)
    assert Path(info["final_output_path"]) == out2
    assert out2.exists() and out2.read_bytes() == b"remastered-mkv"
    assert out1.read_bytes() == b"run1"  # Previous run untouched!

    cs = export_cutsheet(
        src,
        commercials=[{"start_sec": 100.0, "end_sec": 220.0, "confidence": 0.99, "human_verified": True}],
        duration_sec=3600.0,
        clean_output_filename=out2.name,
    )
    cs_data = json.loads(cs.read_text())
    assert cs_data["clean_output_file"] == out2.name


def test_build_master_metadata_contains_plugins_ads_bugs_banners() -> None:
    out_fmt = normalize_output_format("h264_nvenc", "mp4", "high", video_bitrate_kbps=6000, audio_bitrate_kbps=192)
    chain = [
        {"id": "deinterlace", "version": "v1.0.0", "params": {"mode": 1.0}},
        {"id": "deblock", "version": "v1.0.0", "params": {"strength": 0.6}},
        {
            "id": "bug_removal",
            "version": "v2.1.0",
            "params": {"strength": 1.0, "bug_hints": [{"x": 1540, "y": 904, "w": 284, "h": 138, "mask_path": "/tmp/m.bin"}]},
        },
        {
            "id": "banner_removal",
            "version": "v0.1.0",
            "params": {"strength": 1.0, "banner_hints": [{"x": 78, "y": 852, "w": 1272, "h": 189, "mask_path": "/tmp/b.bin"}]},
        },
    ]
    bp = {
        "report": {
            "bugs": [
                {
                    "bug_id": "bug_1",
                    "region": "bottom_right",
                    "classification": "translucent_watermark",
                    "bbox_px": [1540, 904, 284, 138],
                    "presence_pct": 78.4,
                    "review_status": "approved",
                },
                {
                    "bug_id": "bug_3",
                    "region": "banner_bottom",
                    "classification": "promo_banner",
                    "bbox_px": [195, 795, 1071, 207],
                    "peak_sec": 5511.1,
                    "intervals": [{"start_sec": 5500.7, "end_sec": 5520.2}],
                    "review_status": "approved",
                },
                {
                    "bug_id": "bug_rejected",
                    "region": "banner_bottom",
                    "classification": "promo_banner",
                    "bbox_px": [0, 800, 1920, 200],
                    "review_status": "rejected",
                },
            ]
        }
    }
    ads = [
        {"start_sec": 600.0, "end_sec": 780.5, "human_verified": True},
        {"start_sec": 1800.25, "end_sec": 2010.0, "human_verified": True},
    ]
    meta = build_master_metadata(
        source_filename="Nine Lives.mp4",
        output_filename="Nine Lives_vidclean_20270102_143005.mp4",
        out_stream_uid="vc_out:abc123",
        parent_uid="vc_src:xyz789",
        content_fp="fp:deadbeef",
        out_fmt=out_fmt,
        plugin_chain=chain,
        keep_segments=[(0.0, 600.0), (780.5, 1800.25), (2010.0, 5400.0)],
        source_duration_sec=5400.0,
        commercials=ads,
        bug_blueprint=bp,
    )

    # Every value MUST be a string for libavformat / gpu_remaster.cpp
    assert all(isinstance(k, str) and isinstance(v, str) for k, v in meta.items())
    assert meta["vidclean_output_video_bitrate_kbps"] == "6000"
    assert meta["vidclean_output_audio_bitrate_kbps"] == "192"
    if out_fmt["cq"] > 0:
        assert meta["vidclean_output_cq"] == str(out_fmt["cq"])

    plugins = json.loads(meta["vidclean_plugins"])
    assert [p["id"] for p in plugins] == ["deinterlace", "deblock", "bug_removal", "banner_removal"]
    # Binary hint lists stripped from scalar params
    assert "bug_hints" not in plugins[2]["params"]
    assert "banner_hints" not in plugins[3]["params"]

    ads_out = json.loads(meta["vidclean_commercials_removed"])
    assert len(ads_out) == 2
    assert ads_out[0]["start_sec"] == 600.0 and ads_out[0]["end_sec"] == 780.5

    bugs_out = json.loads(meta["vidclean_bugs_removed"])
    assert len(bugs_out) == 1
    assert bugs_out[0]["bug_id"] == "bug_1"

    banners_out = json.loads(meta["vidclean_banners_removed"])
    assert len(banners_out) == 1
    assert banners_out[0]["bug_id"] == "bug_3"
    assert banners_out[0]["start_sec"] == 5500.7

    manifest = json.loads(meta["comment"])
    assert manifest["generator"] == "VidClean"
    assert manifest["commercials_removed_count"] == 2
    assert manifest["bugs_removed_count"] == 1
    assert manifest["banners_removed_count"] == 1


@pytest.mark.parametrize("container", ["mp4", "mkv"])
def test_gpu_remaster_embeds_and_preserves_metadata_on_flush_and_resync(tmp_path: Path, container: str) -> None:
    from vidclean_ai.gpu_store import GpuVideoStore

    gpu = GpuVideoStore.instance()
    if not gpu.available:
        pytest.skip("GPU store unavailable")

    src = tmp_path / "synthetic_src.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=30",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000",
            "-t", "2.0",
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "128k",
            str(src),
        ],
        check=True,
    )

    out_fmt = normalize_output_format("h264_nvenc", container, "balanced")
    meta = build_master_metadata(
        source_filename=src.name,
        output_filename=f"synthetic_src_vidclean_20270102_143005.{container}",
        out_stream_uid="vc_out:test1",
        parent_uid="vc_src:test0",
        content_fp="fp:1234",
        out_fmt=out_fmt,
        plugin_chain=[{"id": "deblock", "version": "v1.0.0", "params": {"strength": 0.5}}],
        keep_segments=[(0.0, 1.5)],
        source_duration_sec=2.0,
        commercials=[{"start_sec": 1.5, "end_sec": 2.0}],
        bug_blueprint={
            "bugs": [
                {
                    "bug_id": "bug_1",
                    "region": "bottom_right",
                    "classification": "translucent_watermark",
                    "bbox_px": [500, 300, 100, 40],
                    "presence_pct": 95.0,
                    "review_status": "approved",
                },
                {
                    "bug_id": "bug_2",
                    "region": "banner_bottom",
                    "classification": "promo_banner",
                    "bbox_px": [40, 280, 560, 70],
                    "peak_sec": 0.8,
                    "intervals": [{"start_sec": 0.4, "end_sec": 1.2}],
                    "review_status": "approved",
                },
            ]
        },
    )

    rem = gpu.remaster_chain_in_vram(
        str(src),
        [(0.0, 1.5)],
        plugin_chain=[{"id": "deblock", "version": "latest", "params": {"strength": 0.5}}],
        target_bitrate_kbps=0,
        compute_gpu=0,
        prefer_storage_gpu=-1,
        metadata=meta,
    )
    h = int(rem["output_handle"])
    try:
        # 1. Direct flush (audio_offset_ms=0.0)
        direct_out = tmp_path / f"direct.{container}"
        assert gpu.flush_handle_to_file(h, str(direct_out), audio_offset_ms=0.0)
        # 2. Lip-sync resync remux (audio_offset_ms=25.0)
        resync_out = tmp_path / f"resync.{container}"
        assert gpu.flush_handle_to_file(h, str(resync_out), audio_offset_ms=25.0)
    finally:
        gpu.release_handle(h)

    for out_file in (direct_out, resync_out):
        probe = subprocess.run(
            ["ffprobe", "-v", "quiet", "-print_format", "json", "-show_format", str(out_file)],
            capture_output=True,
            text=True,
            check=True,
        )
        raw_tags = json.loads(probe.stdout).get("format", {}).get("tags", {})
        # MKV may uppercase tag keys (e.g. COMMENT / VIDCLEAN_PLUGINS), so normalize keys to lowercase
        tags = {k.lower(): v for k, v in raw_tags.items()}
        assert "comment" in tags, f"Missing comment tag in {out_file.name}: {list(tags.keys())}"
        manifest = json.loads(tags["comment"])
        assert manifest["generator"] == "VidClean"
        assert manifest["commercials_removed_count"] == 1
        assert [p["id"] for p in manifest["plugins"]] == ["deblock"]
        assert "vidclean_plugins" in tags
        assert "vidclean_commercials_removed" in tags
        assert json.loads(tags["vidclean_commercials_removed"])[0]["start_sec"] == 1.5
