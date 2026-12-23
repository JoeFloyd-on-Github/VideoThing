# VidClean v0.3.0 — Local AI Commercial Removal, Multi-Version Splicer & 1080i Restoration Console

Built for **Ubuntu 26.04 + Dual NVIDIA Tesla P40 (48 GB VRAM) + Ollama / OpenWebUI**, with full CPU testability, SQLite WAL crash-recovery persistence, and an interactive broadcast mastering web console.

## Architecture Overview

1. **C++20 + CUDA 12.9 (`sm_61`) Core (`core-cpp/`)**
   - `vidclean-core inspect`: Direct `libavformat`/`libavcodec` GOP/keyframe indexer and pixel-domain telemetry scanner (BT.709 studio black `Y=16`, baked-in combing, 8×8 MPEG-2/H.264 blocking, baked-in neon green/magenta macroblock dropouts, freeze frames, static corner network BUG persistence masks, lower-third promo banners, 64-bit perceptual dHash, and frame-aligned audio RMS dBFS).
   - `vidclean-core smartcut`: Optional fast zero-re-encode stream copy + boundary-only smart-cut engine.
   - `cuda/defect_kernels.cu`: Pascal `sm_61` FP32-optimized CUDA kernels (no FP16 on GP102).

2. **SQLite WAL Persistence & Crash Recovery (`ai-workers/vidclean_ai/db.py`)**
   - Single-file zero-config SQLite database (`data/vidclean.db`) storing `media_groups`, `versions`, `defects`, `decisions`, `processing_runs`, and `artifacts`.
   - Automatic crash/interruption recovery: orphaned `running` rows are flagged `interrupted` and resuming (`resume=True`) skips fingerprint-verified completed versions directly from SQLite checkpoints.

3. **Python AI, Alignment, Assembly & Restoration Workers (`ai-workers/vidclean_ai/`)**
   - `ollama_judge.py`: Structured JSON Vision-Language Model client for Ollama (`qwen3.5:9b` fast pass → `qwen3-vl:32b` escalation) using 2×2 boundary contact sheets, with transparent signal-fusion fallback.
   - `commercial_detector.py`: Pre-roll lead-in / post-roll outro boundary trimmer + multi-signal commercial detector + **Difficult Judgments** triage queue.
   - `version_aligner.py`: Perceptual dHash temporal aligner (`±25 s`) across alternate airings with differing start offsets & commercial schedules + anti-BUG **Cross-Version Rescue Splice Planner**.
   - `pipeline.py`: Default **Direct EDL → Single-Pass Frame-Accurate Renderer** (`edl_direct_render`, exact `start_frame`/`end_frame` + sample-locked PCM audio) plus optional `smart_cut_lossless` mode.
   - `lipsync_verifier.py`: Automated **Lip-Sync Proof** across every cut/splice boundary and periodic checkpoints (exports playable 4.5 s verification clips; pairs with SyncNet FP32 on Dual P40).
   - `restorer.py`: Stage 5 deinterlace/deblock restoration (`decomb_qtgmc_or_ivtc`, `ivtc_decimate_23976`, `temporal_deblock_antialias`, `light_archival_denoise`) with `-fps_mode passthrough` + Dual-P40 FP32 VapourSynth `.vpy` script generator.

4. **FastAPI Backend & Web Mastering Console (`backend/`, `frontend/`)**
   - Five views: **Version Matrix & Master**, **Timeline & Difficult Judgments**, **A/B Split-Wipe Comparator & Stage 5 Restore**, **Lip-Sync Proof & Zero-Deletion Sign-Off Gate**, and **DB Processing Log** (with Assembly Engine Mode selector and one-click Resume from Checkpoints).

## Deploying on Ubuntu 26.04 + Dual Tesla P40

```bash
tar -xzf vidclean-src-v0.3.0.tar.gz
cd vidclean
chmod +x deploy/ubuntu2604/setup_p40_vm.sh
./deploy/ubuntu2604/setup_p40_vm.sh
sudo systemctl enable --now vidclean
```

Optional: unpack the preserved 4-version `1920×1080` benchmark test corpus & database into the same directory:

```bash
tar -xzf vidclean-1080p-benchmark-data-v0.3.0.tar.gz -C vidclean/
```

## Running the Full Automated Verification Suite

```bash
.venv/bin/pytest -s -v \
  tests/test_db_crash_recovery.py \
  tests/test_4version_1080p_benchmark.py \
  tests/test_end_to_end.py \
  tests/test_api_safety_gate.py
```
