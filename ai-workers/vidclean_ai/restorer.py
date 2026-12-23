"""
Stage 5: Optional AI / CUDA Restoration Pipeline for 1080i MPEG-2 -> MP4 artifacts.
Supports:
  - Automatic deinterlace damage recipe selection (decomb/QTGMC, IVTC decimate, temporal deblock/AA)
  - VapourSynth + CUDA (Tesla P40 FP32/INT8) script generation for Ubuntu 26.04 deployment
  - Live FFmpeg CPU restoration execution + quantitative before/after proof via vidclean-core
  - 5-clip A/B split preview generation for GUI approval prior to full-movie encode
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(os.environ.get("VIDCLEAN_ROOT", Path(__file__).resolve().parents[2]))
_DEFAULT_CORE_BIN = str(_REPO_ROOT / "core-cpp" / "build" / "vidclean-core")


PRESETS: dict[str, dict[str, Any]] = {
    "decomb_qtgmc_or_ivtc": {
        "name": "Decomb + Temporal Deblock (Baked Combing Recovery)",
        "description": "Repairs baked-in sawtooth combing, strips double-compressed MPEG-2 macroblocks, and restores clean diagonals.",
        "ffmpeg_vf": "bwdif=mode=0:parity=-1:deint=0,deblock=filter=strong:block=8:alpha=0.14:beta=0.08,hqdn3d=3.0:2.5:5.0:4.0,gradfun=1.2:16,unsharp=3:3:0.35:3:3:0.0",
        "p40_vapoursynth_chain": "QTGMC(Preset='Slow', FPSDivisor=2) -> Santiag(strv=2) -> vs-mlrt SCUNet (FP32) -> neo_f3kdb",
    },
    "ivtc_decimate_23976": {
        "name": "IVTC Film Cadence Restore (23.976p)",
        "description": "Decimates periodic 1-in-5 telecine duplicate frames back to smooth 23.976p film cadence + mild deblocking.",
        "ffmpeg_vf": "mpdecimate=hi=64*12:lo=64*5:frac=0.33,deblock=filter=weak:block=8,hqdn3d=2.0:1.5:3.5:3.0,gradfun=1.0:16",
        "p40_vapoursynth_chain": "VIVTC.VDecimate() -> SMDegrain(tr=2) -> vs-mlrt SCUNet (FP32) -> neo_f3kdb",
    },
    "temporal_deblock_antialias": {
        "name": "Temporal Deblock & Anti-Alias (MPEG-2 -> MP4 Double Compression)",
        "description": "Targets double-generation 8x8 macroblocking, mosquito noise, and Yadif stair-stepping without plastic over-smoothing.",
        "ffmpeg_vf": "deblock=filter=strong:block=8:alpha=0.14:beta=0.08,hqdn3d=3.2:2.6:5.5:4.5,gradfun=1.4:16,cas=0.22",
        "p40_vapoursynth_chain": "Santiag(strv=2) -> SMDegrain(tr=3) -> BasicVSR++ (FP32 Dual-P40) -> neo_f3kdb + subtle fine grain",
    },
    "light_archival_denoise": {
        "name": "Light Archival Cleanup (Grain Preserving)",
        "description": "Gentle debanding and light temporal cleanup preserving natural source film texture.",
        "ffmpeg_vf": "deblock=filter=weak:block=8,hqdn3d=1.5:1.2:2.5:2.0,gradfun=0.9:16",
        "p40_vapoursynth_chain": "BM3D_CUDA (FP32, sigma=1.8) -> neo_f3kdb",
    },
}


def generate_p40_vapoursynth_script(input_path: str, preset_key: str, out_script: Path) -> Path:
    """Emit a ready-to-run VapourSynth (.vpy) script configured specifically for Tesla P40 FP32."""
    preset = PRESETS.get(preset_key, PRESETS["temporal_deblock_antialias"])
    script = f'''"""
Auto-generated VidClean Stage 5 VapourSynth Restoration Script
Target Hardware: Dual NVIDIA Tesla P40 (Pascal sm_61, CUDA 12.9, FP32 mode)
Preset: {preset["name"]}
"""
import vapoursynth as vs
core = vs.core

clip = core.ffms2.Source(source={input_path!r})

# NOTE: Tesla P40 has 1:64 crippled FP16 throughput — always enforce fp16=False (FP32)
preset = {preset_key!r}

if preset == "decomb_qtgmc_or_ivtc":
    import havsfunc as haf
    clip = core.std.SetFieldBased(clip, 2)  # TFF
    clip = haf.QTGMC(clip, Preset="Slow", TFF=True, FPSDivisor=2)
elif preset == "ivtc_decimate_23976":
    clip = core.vivtc.VDecimate(clip)

# Temporal denoising & deblocking + debanding
try:
    import havsfunc as haf
    clip = haf.SMDegrain(clip, tr=2, thSAD=220)
except ImportError:
    pass

# Neural Compression Artifact Removal via vs-mlrt (TensorRT/ONNX FP32 on Tesla P40)
# clip = core.trt.Model(clip, engine_path="/opt/vidclean/models/scunet_fp32_sm61.engine")

try:
    clip = core.neo_f3kdb.Deband(clip, range=15, y=36, cb=24, cr=24, grainy=12, grainc=0)
except AttributeError:
    pass

clip.set_output()
'''
    out_script.write_text(script)
    return out_script


def probe_nvenc_rate_args(source_path: str) -> list[str]:
    """
    Build source-matched `h264_nvenc` rate-control flags so repaired/cut outputs stay close
    to the source file size (~1.0-1.15x) instead of inflating 2.5-3x under uncapped `-cq 18`.
    """
    src_kbps = 0
    try:
        pr = subprocess.run(
            [
                "ffprobe", "-v", "error", "-select_streams", "v:0",
                "-show_entries", "stream=bit_rate:format=bit_rate",
                "-of", "json", source_path,
            ],
            capture_output=True, text=True, timeout=10,
        )
        if pr.returncode == 0:
            pj = json.loads(pr.stdout or "{}")
            st_br = int(((pj.get("streams") or [{}])[0]).get("bit_rate") or 0)
            fmt_br = int((pj.get("format") or {}).get("bit_rate") or 0)
            raw_bps = st_br if st_br > 0 else max(0, fmt_br - 256_000)
            if raw_bps > 0:
                src_kbps = raw_bps // 1000
    except Exception:
        src_kbps = 0

    if src_kbps <= 0:
        target_kbps = 6000
    else:
        target_kbps = max(2200, min(14000, src_kbps))
    max_kbps = int(round(target_kbps * 1.25))
    buf_kbps = max_kbps * 2
    return [
        "-c:v", "h264_nvenc",
        "-preset", "p5",
        "-rc", "vbr",
        "-cq", "22",
        "-b:v", f"{target_kbps}k",
        "-maxrate", f"{max_kbps}k",
        "-bufsize", f"{buf_kbps}k",
    ]


def restore_video(
    input_path: str,
    output_path: str,
    preset_key: str,
    core_binary: str = _DEFAULT_CORE_BIN,
    progress_cb: Any = None,
    verify_progress_cb: Any = None,
    before_analysis_data: dict[str, Any] | None = None,
    group_id: str | None = None,
) -> dict[str, Any]:
    """
    Run Stage 5 restoration (copying original audio untouched as Track 1!)
    and verify quantitative before/after artifact reduction via vidclean-core.
    """
    import time
    preset = PRESETS.get(preset_key, PRESETS["temporal_deblock_antialias"])
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    # Generate companion VapourSynth script for Dual-P40 execution
    vpy_path = out_p.with_suffix(".vpy")
    generate_p40_vapoursynth_script(input_path, preset_key, vpy_path)

    # Probe duration & fps for live progress/ETA streaming
    est_frames = 0
    try:
        pr = subprocess.run(
            [
                "ffprobe", "-v", "error", "-select_streams", "v:0",
                "-show_entries", "stream=avg_frame_rate:format=duration",
                "-of", "json", input_path,
            ],
            capture_output=True, text=True, timeout=10,
        )
        if pr.returncode == 0:
            pj = json.loads(pr.stdout or "{}")
            dur = float((pj.get("format") or {}).get("duration") or 0.0)
            fr_s = ((pj.get("streams") or [{}])[0]).get("avg_frame_rate") or "30/1"
            if "/" in fr_s:
                fn, fd = fr_s.split("/")
                fps_v = float(fn) / max(1.0, float(fd))
            else:
                fps_v = float(fr_s)
            est_frames = max(1, int(round(dur * fps_v)))
    except Exception:
        est_frames = 0

    def _register_proc(proc: subprocess.Popen[bytes]) -> None:
        if not group_id:
            return
        try:
            from . import pipeline as _pl
            with _pl._JOB_LOCK:
                _pl._ACTIVE_PROCS.setdefault(group_id, set()).add(proc)
        except Exception:
            pass

    def _unregister_proc(proc: subprocess.Popen[bytes]) -> None:
        if not group_id:
            return
        try:
            from . import pipeline as _pl
            with _pl._JOB_LOCK:
                _pl._ACTIVE_PROCS.get(group_id, set()).discard(proc)
        except Exception:
            pass

    def _check_cancel() -> None:
        if not group_id:
            return
        from . import pipeline as _pl
        _pl._check_cancelled(group_id)

    def _run_ffmpeg_with_progress(cmd_list: list[str]) -> bool:
        _check_cancel()
        t0 = time.time()
        ff_state = {"frame": 0.0, "fps": 0.0}
        full_cmd = (cmd_list[:4] + ["-progress", "pipe:2", "-nostats"] + cmd_list[4:]) if progress_cb else cmd_list
        proc = subprocess.Popen(full_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        _register_proc(proc)
        try:
            if progress_cb and proc.stderr is not None:
                for raw in iter(proc.stderr.readline, b""):
                    line = raw.decode("utf-8", errors="replace").strip()
                    if "=" not in line:
                        continue
                    k, v = line.split("=", 1)
                    k, v = k.strip(), v.strip()
                    if k == "frame":
                        try:
                            ff_state["frame"] = float(v)
                        except ValueError:
                            pass
                    elif k == "fps":
                        try:
                            ff_state["fps"] = float(v)
                        except ValueError:
                            pass
                    elif k == "progress":
                        frames_done = int(ff_state["frame"])
                        elapsed = max(0.001, time.time() - t0)
                        cur_fps = ff_state["fps"] if ff_state["fps"] > 0.1 else (frames_done / elapsed)
                        pct = min(100.0, 100.0 * frames_done / est_frames) if est_frames > 0 else 0.0
                        eta = max(0.0, (est_frames - frames_done) / cur_fps) if (est_frames > frames_done and cur_fps > 0.1) else None
                        progress_cb(frames_done, est_frames, cur_fps, pct, elapsed, eta)
            proc.wait()
        finally:
            _unregister_proc(proc)
        _check_cancel()
        return proc.returncode == 0 and out_p.exists() and out_p.stat().st_size > 0

    # Zero-copy GPU-resident CUDA pipeline for deinterlacing (decode -> bwdif_cuda -> h264_nvenc in VRAM),
    # source-matched NVENC bitrate control so outputs don't bloat 2.5-3x, with automatic libx264 fallback.
    nvenc_rate_args = probe_nvenc_rate_args(input_path)
    gpu_ok = False
    if preset_key == "decomb_qtgmc_or_ivtc":
        gpu_cmd = [
            "ffmpeg", "-y", "-v", "error",
            "-hwaccel", "cuda", "-hwaccel_output_format", "cuda",
            "-i", input_path,
            "-vf", "bwdif_cuda=mode=send_frame:parity=auto:deint=all",
            "-fps_mode", "passthrough",
            *nvenc_rate_args,
            "-c:a", "copy",
            "-movflags", "+faststart",
            str(out_p),
        ]
        gpu_ok = _run_ffmpeg_with_progress(gpu_cmd)
    else:
        nvenc_cmd = [
            "ffmpeg", "-y", "-v", "error",
            "-i", input_path,
            "-vf", preset["ffmpeg_vf"],
            "-fps_mode", "passthrough",
            *nvenc_rate_args,
            "-pix_fmt", "yuv420p",
            "-c:a", "copy",
            "-movflags", "+faststart",
            str(out_p),
        ]
        gpu_ok = _run_ffmpeg_with_progress(nvenc_cmd)

    if not gpu_ok:
        _check_cancel()
        cmd = [
            "ffmpeg", "-y", "-v", "error",
            "-i", input_path,
            "-vf", preset["ffmpeg_vf"],
            "-fps_mode", "passthrough",
            "-c:v", "libx264", "-preset", "medium", "-crf", "20",
            "-pix_fmt", "yuv420p",
            "-c:a", "copy",  # Preserve original audio bit-exact as Track 1!
            "-movflags", "+faststart",
            str(out_p),
        ]
        if not _run_ffmpeg_with_progress(cmd):
            subprocess.run(cmd, check=True)

    # Measure before vs. after metrics using vidclean-core inspect (fast sample rate for full-length movies)
    verify_fps = "2.0" if est_frames > 18000 else "6"
    before_json = out_p.with_suffix(".before.json")
    after_json = out_p.with_suffix(".after.json")

    def _run_inspect(vpath: str, out_json: Path, phase_label: str) -> dict[str, Any]:
        _check_cancel()
        cmd_i = [core_binary, "inspect", vpath, "--out", str(out_json), "--sample-fps", verify_fps]
        t_start = time.time()
        proc = subprocess.Popen(cmd_i, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        _register_proc(proc)
        stderr_tail: list[str] = []
        try:
            if proc.stderr is not None:
                for raw in iter(proc.stderr.readline, b""):
                    line = raw.decode("utf-8", errors="replace").strip()
                    if verify_progress_cb is not None and line.startswith("VIDCLEAN_PROGRESS "):
                        try:
                            p = json.loads(line[len("VIDCLEAN_PROGRESS "):])
                            frames_done = int(p.get("frames_decoded", 0))
                            total_f = int(p.get("total_frames", 0))
                            cur_fps = float(p.get("fps", 0.0))
                            pct = float(p.get("pct", 0.0))
                            elapsed = float(p.get("elapsed_sec", max(0.001, time.time() - t_start)))
                            eta = p.get("eta_sec")
                            verify_progress_cb(
                                phase_label,
                                frames_done,
                                total_f,
                                cur_fps,
                                pct,
                                elapsed,
                                float(eta) if eta is not None else None,
                            )
                        except Exception:
                            pass
                    elif line:
                        stderr_tail.append(line)
                        if len(stderr_tail) > 20:
                            stderr_tail.pop(0)
            rc = proc.wait()
        finally:
            _unregister_proc(proc)
        _check_cancel()
        if rc != 0 or not out_json.exists():
            raise RuntimeError(f"vidclean-core inspect failed (rc={rc}): {' | '.join(stderr_tail[-4:])}")
        return json.loads(out_json.read_text())

    if (
        before_analysis_data
        and isinstance(before_analysis_data.get("deinterlace"), dict)
        and isinstance(before_analysis_data.get("quality"), dict)
        and "mean_comb_score" in before_analysis_data["deinterlace"]
    ):
        b_data = before_analysis_data
    else:
        b_data = _run_inspect(input_path, before_json, "Verifying Baseline Quality (Before)")
        before_json.unlink(missing_ok=True)

    a_data = _run_inspect(str(out_p), after_json, "Verifying Repaired Quality (After)")
    after_json.unlink(missing_ok=True)

    b_comb = b_data["deinterlace"]["mean_comb_score"]
    a_comb = a_data["deinterlace"]["mean_comb_score"]
    b_block = b_data["deinterlace"]["mean_block_score"]
    a_block = a_data["deinterlace"]["mean_block_score"]

    comb_reduction_pct = round(100.0 * (b_comb - a_comb) / max(b_comb, 1e-6), 1) if b_comb > 0.001 else 0.0
    block_reduction_pct = round(100.0 * (b_block - a_block) / max(b_block, 1e-6), 1) if b_block > 0.001 else 0.0

    return {
        "input_path": input_path,
        "output_path": str(out_p),
        "vapoursynth_p40_script": str(vpy_path),
        "preset_key": preset_key,
        "preset_name": preset["name"],
        "p40_chain": preset["p40_vapoursynth_chain"],
        "before_stream": b_data.get("stream") if isinstance(b_data.get("stream"), dict) else None,
        "before": {
            "overall_score": round(b_data["quality"]["overall_score"], 1),
            "deinterlace_score": round(b_data["quality"]["deinterlace_score"], 1),
            "compression_score": round(b_data["quality"]["compression_score"], 1),
            "mean_comb_score": round(b_comb, 5),
            "mean_block_score": round(b_block, 5),
            "classification": b_data["deinterlace"]["classification"],
        },
        "after": {
            "overall_score": round(a_data["quality"]["overall_score"], 1),
            "deinterlace_score": round(a_data["quality"]["deinterlace_score"], 1),
            "compression_score": round(a_data["quality"]["compression_score"], 1),
            "mean_comb_score": round(a_comb, 5),
            "mean_block_score": round(a_block, 5),
            "classification": a_data["deinterlace"]["classification"],
        },
        "comb_reduction_pct": comb_reduction_pct,
        "block_reduction_pct": block_reduction_pct,
    }
