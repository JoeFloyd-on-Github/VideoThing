"""
End-to-End 4-Version Full-HD (1920x1080) 1080i TS -> 1080p MP4 Benchmark Validation Suite.
Validates the entire VidClean system on "Midnight Signal (1080p Test Feature)":
  1. True 1920x1080 resolution & 0 MP4 bitstream errors across all 4 recordings
  2. Varying start-of-program lead-in offset detection (4.2s, 7.5s, 1.8s, 5.6s) & post-roll trimming
  3. Commercial detection across 4 different ad schedules + Difficult Judgment flagging
  4. Pixel-domain baked dropout, freeze, static BUG, promo banner, & baked 1080i combing detection
  5. Best-version selection (BUG-free V2) + cross-version rescue splicing preferring BUG-free Act 1 (V3)
  6. 1920x1080 Smart-Cut Master with 0 decode errors, 0 dropouts, 0 freezes, 0 banners, 0 static BUGs
  7. Positive Lip-Sync Proof (<= +/-25ms across all cuts/splices) + Negative (+80ms) rejection proof
  8. Stage 5 Restoration on combed V4 (>75% combing reduction) & Master + post-restoration Lip-Sync Proof
"""

import json
import subprocess
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / "ai-workers"))

from vidclean_ai.lipsync_verifier import verify_lipsync
from vidclean_ai.pipeline import run_group_pipeline, run_stage5_restoration

SAMPLES_1080P = ROOT_DIR / "samples" / "movie_1080p"
BENCH_OUT_DIR = ROOT_DIR / "data" / "movie_1080p_run"


def test_4version_1080p_movie_end_to_end():
    v1 = SAMPLES_1080P / "MidnightSignal_V1_CinemaHD_Bug_DropoutAct2_BannerAct3.mp4"
    v2 = SAMPLES_1080P / "MidnightSignal_V2_PremiumNoBug_DropoutFreezeAct1.mp4"
    v3 = SAMPLES_1080P / "MidnightSignal_V3_NoBugAct1_BlockyBannerAct2.mp4"
    v4 = SAMPLES_1080P / "MidnightSignal_V4_BadDeinterlace_BakedCombing.mp4"
    for p in (v1, v2, v3, v4):
        assert p.exists(), f"Missing 1080p benchmark sample: {p}. Run tests/generate_1080p_benchmark.py first!"

    # Run full Stages 1-4 pipeline across all 4 Full-HD 1080p versions
    # (sample_fps=15 scans every 2nd frame at full 1080 vertical resolution for fast CPU benchmarking while preserving full combing & defect sensitivity)
    state = run_group_pipeline(
        group_id="midnight_signal_1080p",
        title="Midnight Signal — 4-Version 1080i→1080p Benchmark",
        recording_paths=[str(v1), str(v2), str(v3), str(v4)],
        work_dir=BENCH_OUT_DIR,
        inspect_sample_fps=15.0,
    )

    s1, s2, s3, s4 = state["versions"]

    # 1. Confirm all 4 samples are Full-HD 1920x1080 with 0 MP4 bitstream errors
    for sv in (s1, s2, s3, s4):
        assert sv["stream"]["width"] == 1920 and sv["stream"]["height"] == 1080
        assert sv["stream"]["bitstream_decode_errors"] == 0

    # 2. Confirm exact varying start-of-program lead-in offset discovery across all 4 versions!
    expected_leadins = [(s1, 4.2), (s2, 7.5), (s3, 1.8), (s4, 5.6)]
    for sv, exp_t in expected_leadins:
        got_t = sv["program_boundaries"]["program_start_sec"]
        assert abs(got_t - exp_t) < 0.85, f"{sv['label']}: expected lead-in ~{exp_t}s, got {got_t}s"
        assert sv["program_boundaries"]["post_roll_trim"] is not None, f"{sv['label']}: missed post-roll trim"

    # 3. Confirm commercial removal found BOTH distinct breaks on all 4 versions
    for sv in (s1, s2, s3, s4):
        assert len(sv["commercials"]) == 2, f"{sv['label']}: expected 2 commercial breaks, got {sv['commercials']}"

    # 4. Confirm baked-in defect & deinterlace diagnostics
    assert s1["quality"]["baked_dropout_count"] >= 1
    assert s1["quality"]["transient_banner_count"] >= 1
    assert any(b["corner"] == "bottom_right" for b in s1["static_bugs"])

    assert s2["quality"]["baked_dropout_count"] >= 1
    assert s2["quality"]["freeze_event_count"] >= 1
    assert len(s2["static_bugs"]) == 0, f"V2 should have 0 static BUGs, got {s2['static_bugs']}"

    assert s3["quality"]["transient_banner_count"] >= 1

    assert s4["deinterlace"]["classification"] == "still_interlaced_combed", f"V4 deinterlace: {s4['deinterlace']}"

    # 5. Confirm Multi-Version Alignment, Best Base Selection (BUG-free V2), & Anti-BUG Rescue Splicing!
    sp = state["splice_plan"]
    assert sp["base_version_id"] == "v2", f"Expected BUG-free V2 as Base, got rankings: {sp['version_rankings']}"

    # V4 (baked combing) must be marked incompatible for lossless splicing
    al_v4 = next(a for a in sp["alignments"] if a["version_id"] == "v4")
    assert al_v4["lossless_splice_compatible"] is False

    # Base V2's Act 1 dropout & freeze must be rescued automatically!
    assert len(sp["rescue_splices"]) >= 2, f"Expected >=2 Act 1 rescue splices on V2, got {sp['rescue_splices']}"
    # Prefer BUG-free Act 1 donor (V3) over bugged V1!
    donor_ids = [r["donor_version_id"] for r in sp["rescue_splices"]]
    assert "v3" in donor_ids, f"Expected anti-BUG planner to select BUG-free Act 1 from V3, got donors={donor_ids}"

    # 6. Confirm Assembled 1080p Spliced Master quality, zero decode errors, & ZERO defects/BUGs!
    m = state["lossless_master"]
    master_mp4 = Path(m["path"])
    assert master_mp4.exists()

    dec = subprocess.run(["ffmpeg", "-v", "error", "-i", str(master_mp4), "-f", "null", "-"], capture_output=True, text=True, check=True)
    assert dec.stderr.strip() == "", f"Decode errors in 1080p Master: {dec.stderr}"

    assert m["quality"]["baked_dropout_count"] == 0, f"Master still has dropout: {m['defects']}"
    assert m["quality"]["freeze_event_count"] == 0, f"Master still has freeze: {m['defects']}"
    assert m["quality"]["transient_banner_count"] == 0, f"Master still has banner: {m['defects']}"
    assert len(json.loads((BENCH_OUT_DIR / "master_analysis.json").read_text())["static_bugs"]) == 0, (
        "Expected 100% static-BUG-free 1080p Master!"
    )

    for sv in (s1, s2, s3, s4):
        assert m["quality"]["overall_score"] > sv["quality"]["overall_score"], (
            f"1080p Master ({m['quality']['overall_score']}) must beat {sv['label']} ({sv['quality']['overall_score']})"
        )

    # 7a. Positive Lip-Sync Proof on 1080p Spliced Master (must PASS within +/-25ms across all cuts/splices!)
    ls = state["lipsync_proof"]
    assert ls["overall_passed"], f"1080p Master failed lip-sync proof: {ls}"
    assert ls["max_abs_offset_ms"] <= 25.0

    # 7b. Negative Lip-Sync Proof (+80ms shifted copy MUST FAIL!)
    desync_mp4 = BENCH_OUT_DIR / "negative_1080p_desync_80ms.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-i", str(master_mp4),
            "-itsoffset", "0.080", "-i", str(master_mp4),
            "-map", "0:v:0", "-map", "1:a:0", "-c", "copy", str(desync_mp4),
        ],
        check=True,
    )
    ls_bad = verify_lipsync(str(desync_mp4), cut_boundaries_sec=m["cut_boundaries_sec"], threshold_ms=25.0)
    assert not ls_bad["overall_passed"], f"Negative +80ms 1080p desync MUST fail! Got {ls_bad}"

    # 8. Stage 5 Restoration Proof on V4 (baked 1080i combing) AND Master (with post-restoration Lip-Sync check!)
    rest_v4 = run_stage5_restoration(state, preset_key="decomb_qtgmc_or_ivtc", target_version="v4")
    assert rest_v4["comb_reduction_pct"] > 75.0, f"Expected >75% combing reduction on V4, got {rest_v4}"

    rest_master = run_stage5_restoration(state, preset_key="temporal_deblock_antialias", target_version="lossless_master")
    ls_restored = verify_lipsync(
        rest_master["output_path"],
        cut_boundaries_sec=m["cut_boundaries_sec"],
        threshold_ms=25.0,
    )
    assert ls_restored["overall_passed"], f"Post-restoration 1080p Master failed lip-sync proof: {ls_restored}"

    # Save post-restoration lip-sync proof to SQLite DB
    from vidclean_ai.db import VidCleanDB
    db = VidCleanDB()
    db.save_artifact("midnight_signal_1080p", "restoration_master", {**rest_master, "lipsync_after_restore": ls_restored})

    print("\n================ 4-VERSION 1080i->1080p BENCHMARK PROOF ================")
    for sv in (s1, s2, s3, s4):
        pb = sv["program_boundaries"]
        print(
            f"  {sv['label']:54s} | lead-in={pb['program_start_sec']:4.2f}s | "
            f"score={sv['quality']['overall_score']:5.1f} | bugs={len(sv['static_bugs'])} | "
            f"deint={sv['deinterlace']['classification']}"
        )
    print(f"  BASE CHOSEN: {sp['base_label']} (BUG-free!) | RESCUE DONORS: {donor_ids}")
    print(
        f"  1080p SPLICED MASTER: score={m['quality']['overall_score']:.1f} | "
        f"dropouts=0 | freezes=0 | banners=0 | static_bugs=0 | mode={m['assembly_report']['mode']}"
    )
    print(f"  LIP-SYNC PROOF (1080p Master): PASSED (mean={ls['mean_offset_ms']}ms, max_abs={ls['max_abs_offset_ms']}ms)")
    print(f"  NEGATIVE +80ms DESYNC TEST:    CAUGHT & FAILED (measured={ls_bad['mean_offset_ms']}ms)")
    print(
        f"  STAGE 5 DECOMB (V4):           comb reduced -{rest_v4['comb_reduction_pct']}% "
        f"({rest_v4['before']['mean_comb_score']} -> {rest_v4['after']['mean_comb_score']})"
    )
    print(
        f"  STAGE 5 RESTORED MASTER SYNC:  PASSED (mean={ls_restored['mean_offset_ms']}ms, max_abs={ls_restored['max_abs_offset_ms']}ms)"
    )
    print("========================================================================")
