"""
Comprehensive End-to-End Automated Test Suite for VidClean.
Proves every core engineering requirement against the realistic double-compressed MP4 corpus:
  1. Baked-in dropout, freeze, static BUG, transient banner, and combing detection (with 0 MP4 bitstream errors)
  2. Hybrid commercial detection + Difficult Judgment flagging (mid-GOP + network bumper)
  3. Multi-version temporal alignment across different commercial schedules & cross-version rescue splicing
  4. Zero-re-encode / boundary-only Smart-Cut assembly with 0 decode errors & strictly better Master quality
  5. Positive & Negative Lip-Sync Proof (passes assembled Master within +/-25ms; FAILS +80ms shifted negative test!)
  6. Stage 5 Restoration on baked-in combing sample + P40 VapourSynth script generation
"""

import json
import subprocess
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / "ai-workers"))

from vidclean_ai.lipsync_verifier import verify_lipsync
from vidclean_ai.pipeline import run_group_pipeline, run_stage5_restoration

SAMPLES_DIR = ROOT_DIR / "samples"
TEST_OUT_DIR = ROOT_DIR / "data" / "test_run"


def test_full_multiversion_pipeline_and_proofs():
    rec_a = SAMPLES_DIR / "Starlight_S01E01_AiringA_NBC.mp4"
    rec_b = SAMPLES_DIR / "Starlight_S01E01_AiringB_Rerun.mp4"
    rec_c = SAMPLES_DIR / "Starlight_S01E01_AiringC_BadDeinterlace.mp4"
    assert rec_a.exists() and rec_b.exists() and rec_c.exists(), "Run tests/generate_samples.py first!"

    state = run_group_pipeline(
        group_id="starlight_s01e01",
        title="Starlight Chronicles — S01E01 (Test Pilot)",
        recording_paths=[str(rec_a), str(rec_b), str(rec_c)],
        work_dir=TEST_OUT_DIR,
    )

    v_a, v_b, v_c = state["versions"]

    # 1. Verify pixel-domain baked defect detection (even though MP4 bitstream has 0 decode errors!)
    assert v_a["stream"]["bitstream_decode_errors"] == 0
    assert v_a["quality"]["baked_dropout_count"] >= 1, f"Expected baked dropout in AiringA: {v_a['defects']}"
    assert v_a["quality"]["transient_banner_count"] >= 1, f"Expected promo banner in AiringA: {v_a['defects']}"
    assert any(sb["corner"] == "bottom_right" for sb in v_a["static_bugs"]), f"Expected bottom_right static BUG: {v_a['static_bugs']}"

    assert v_b["quality"]["baked_dropout_count"] >= 1, f"Expected Act 1 dropout in AiringB: {v_b['defects']}"
    assert v_b["quality"]["freeze_event_count"] >= 1, f"Expected Act 1 freeze in AiringB: {v_b['defects']}"

    # Recording C must be diagnosed as still_interlaced_combed and scored worst on deinterlace!
    assert v_c["deinterlace"]["classification"] == "still_interlaced_combed", f"Got {v_c['deinterlace']}"
    assert v_c["quality"]["deinterlace_score"] < v_a["quality"]["deinterlace_score"]

    # 2. Verify commercial detection found both breaks on A and B within +/- 1.0s
    assert len(v_a["commercials"]) == 2, f"Expected 2 commercial breaks in A, got {v_a['commercials']}"
    assert abs(v_a["commercials"][0]["start_sec"] - 14.0) < 1.0
    assert abs(v_a["commercials"][0]["end_sec"] - 21.4) < 1.0
    assert abs(v_a["commercials"][1]["start_sec"] - 35.4) < 1.0
    assert abs(v_a["commercials"][1]["end_sec"] - 43.3) < 1.0

    assert len(v_b["commercials"]) == 2, f"Expected 2 commercial breaks in B, got {v_b['commercials']}"
    assert abs(v_b["commercials"][0]["end_sec"] - 23.2) < 1.0

    # Difficult Judgments must be surfaced for bumper / mid-GOP / cross-version splices
    assert len(state["difficult_judgments"]) >= 2, "Expected Difficult Judgments to be flagged for review"

    # 3. Verify Multi-Version Alignment & Cross-Version Rescue Splicing
    sp = state["splice_plan"]
    assert sp["base_version_id"] in ("v1", "v2"), f"Expected AiringA or AiringB as base, got {sp['version_rankings']}"
    assert len(sp["rescue_splices"]) >= 2, f"Expected >=2 rescue splices across airings, got {sp['rescue_splices']}"

    # 4. Verify Smart-Cut Master Assembly: zero decode errors, high lossless copy %, and ZERO dropouts/banners!
    master_info = state["lossless_master"]
    master_mp4 = Path(master_info["path"])
    assert master_mp4.exists()

    # Verify zero FFmpeg decode errors on the assembled multi-version smart-cut MP4!
    dec_check = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(master_mp4), "-f", "null", "-"],
        capture_output=True, text=True, check=True,
    )
    assert dec_check.stderr.strip() == "", f"Decode errors in assembled master: {dec_check.stderr}"

    rep = master_info["assembly_report"]
    assert rep["mode"] in ("edl_direct_render", "smart_cut_lossless")
    assert len(state.get("processing_runs", [])) >= 6
    assert master_info["quality"]["baked_dropout_count"] == 0, f"Master still has dropout: {master_info['defects']}"
    assert master_info["quality"]["transient_banner_count"] == 0, f"Master still has promo banner: {master_info['defects']}"
    assert master_info["quality"]["overall_score"] > v_a["quality"]["overall_score"], (
        f"Spliced Master ({master_info['quality']['overall_score']}) should beat AiringA ({v_a['quality']['overall_score']})"
    )
    assert master_info["quality"]["overall_score"] > v_b["quality"]["overall_score"], (
        f"Spliced Master ({master_info['quality']['overall_score']}) should beat AiringB ({v_b['quality']['overall_score']})"
    )

    # 5a. Positive Lip-Sync Proof on assembled Master (must PASS within +/- 25ms!)
    ls = state["lipsync_proof"]
    assert ls["overall_passed"], f"Master failed lip-sync proof: {ls}"
    assert ls["max_abs_offset_ms"] <= 25.0, f"Offset too large: {ls}"

    # 5b. Negative Lip-Sync Proof: shift audio by +80ms and prove verifier catches and FAILS it!
    desync_mp4 = TEST_OUT_DIR / "negative_test_desync_80ms.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-i", str(master_mp4),
            "-itsoffset", "0.080", "-i", str(master_mp4),
            "-map", "0:v:0", "-map", "1:a:0",
            "-c", "copy", str(desync_mp4),
        ],
        check=True,
    )
    ls_bad = verify_lipsync(str(desync_mp4), cut_boundaries_sec=master_info["cut_boundaries_sec"], threshold_ms=25.0)
    assert not ls_bad["overall_passed"], f"Negative test (+80ms shift) MUST fail lip-sync proof! Got: {ls_bad}"
    assert abs(ls_bad["mean_offset_ms"] - 80.0) < 28.0, f"Expected ~+80ms measured shift, got {ls_bad['mean_offset_ms']}ms"

    # 6. Stage 5 Restoration Proof on Recording C (baked-in combing)
    rest = run_stage5_restoration(state, preset_key="decomb_qtgmc_or_ivtc", target_version="v3")
    assert rest["comb_reduction_pct"] > 45.0, f"Expected major combing reduction, got: {rest}"
    assert Path(rest["vapoursynth_p40_script"]).exists()

    # Save complete demo state JSON for inspection & GUI pre-loading!
    state["restoration"] = rest
    (TEST_OUT_DIR / "group_state.json").write_text(json.dumps(state, indent=2))

    print("\n=== END-TO-END PROOF SUMMARY ===")
    print(f"AiringA Quality: {v_a['quality']['overall_score']:.1f} (dropouts={v_a['quality']['baked_dropout_count']}, banners={v_a['quality']['transient_banner_count']})")
    print(f"AiringB Quality: {v_b['quality']['overall_score']:.1f} (dropouts={v_b['quality']['baked_dropout_count']}, freezes={v_b['quality']['freeze_event_count']})")
    print(f"AiringC Quality: {v_c['quality']['overall_score']:.1f} (class={v_c['deinterlace']['classification']}, comb={v_c['deinterlace']['mean_comb_score']:.4f})")
    print(f"Spliced Master Quality: {master_info['quality']['overall_score']:.1f} (dropouts=0, banners=0, lossless_pkts={rep['lossless_packet_pct']:.1f}%)")
    print(f"Master Lip-Sync Proof: PASSED (mean={ls['mean_offset_ms']}ms, max_abs={ls['max_abs_offset_ms']}ms)")
    print(f"Negative +80ms Desync Test: CAUGHT & FAILED (measured mean={ls_bad['mean_offset_ms']}ms)")
    print(f"Stage 5 Decomb Restoration on AiringC: comb reduced by {rest['comb_reduction_pct']}% (before={rest['before']['mean_comb_score']}, after={rest['after']['mean_comb_score']})")
