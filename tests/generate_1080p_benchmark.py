#!/usr/bin/env python3
"""
Generate a realistic 4-Version Full-HD (1920x1080) Broadcast Movie Benchmark Set:
  Authentic 1080i Interlaced MPEG-2 Transport Stream (.ts) -> 1080p Long-GOP H.264 MP4 (.mp4)

Movie: "Midnight Signal (1080p Test Feature)" — 45.0s movie content (3 acts of 15.0s each)
All 4 versions contain the EXACT SAME movie content + phase-locked talking-head lip-sync,
but differ realistically in:
  * Start-of-program lead-in offset (pre-roll from previous show / station ID)
  * Trailing post-roll outro length
  * Commercial break durations & positions (with mid-GOP boundaries + network bumpers)
  * Network BUGs (static corner logos vs. BUG-free premium airing + animated lower-third banners)
  * Baked-in MPEG-2 dropouts & freeze glitches (baked into 1080i TS BEFORE MP4 conversion!)
  * Deinterlacing & compression conversion quality (clean yadif vs. low-bitrate blocking vs. baked 1080i combing)

Versions produced in /home/antigravity/vidclean/samples/movie_1080p/:
  1. MidnightSignal_V1_CinemaHD_Bug_DropoutAct2_BannerAct3.mp4
       Lead-in: 4.2s | Ads: 6.8s, 8.1s (bumper) | Post-roll: 3.5s
       Good 1080i->1080p deinterlace (9M TS -> CRF 20), bottom-right "CINEMA-HD" static BUG,
       Act 2 baked dropout (movie 19.0-20.4s), Act 3 scrolling promo banner (movie 34.0-38.8s).
  2. MidnightSignal_V2_PremiumNoBug_DropoutFreezeAct1.mp4
       Lead-in: 7.5s | Ads: 9.4s, 6.3s | Post-roll: 2.0s
       Good 1080i->1080p deinterlace (8.5M TS -> CRF 21), ZERO static network BUG,
       Act 1 baked dropout (movie 4.5-5.9s) + freeze (movie 9.0-10.6s), CLEAN Acts 2 & 3!
  3. MidnightSignal_V3_NoBugAct1_LowBitrateBlockyAct2_3.mp4
       Lead-in: 1.8s | Ads: 5.8s, 7.2s | Post-roll: 4.0s
       Heavily compressed 1080i TS (2.6M -> CRF 27), NO static BUG in Act 1 (clean Act 1 donor!),
       top-right BUG + promo banner in Act 2 (movie 21.0-25.5s).
  4. MidnightSignal_V4_BadDeinterlace_BakedCombing_OpaqueBug.mp4
       Lead-in: 5.6s | Ads: 7.6s, 6.5s | Post-roll: 1.5s
       Low-bitrate 1080i TS (2.4M -> CRF 26) re-encoded WITHOUT deinterlacing (true baked-in 1080i
       sawtooth combing across all motion!) + large opaque bottom-right BUG. Serves as both
       negative ranking test and Stage 5 Restoration benchmark!
"""

import json
import math
import os
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FPS = 30
WIDTH = 1920
HEIGHT = 1080
AUDIO_SR = 48000
MOVIE_DURATION = 45.0  # 3 acts x 15.0s


def _load_font(size: int):
    for p in [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ]:
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


FONT_XL = _load_font(62)
FONT_LG = _load_font(44)
FONT_MD = _load_font(34)
FONT_SM = _load_font(26)

# Precompute coordinate grids for fast vectorized 1920x1080 procedural rendering
_YY = np.linspace(0.0, 1.0, HEIGHT, dtype=np.float32)[:, None]
_XX = np.arange(WIDTH, dtype=np.float32)[None, :]
_BASE_GRADIENTS: dict[int, np.ndarray] = {}
for _act, (_c0, _c1) in {
    1: ((18, 28, 46), (44, 68, 102)),
    2: ((36, 24, 42), (78, 52, 74)),
    3: ((20, 38, 36), (48, 84, 74)),
}.items():
    g = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    for ch in range(3):
        g[:, :, ch] = np.clip(_c0[ch] * (1.0 - _YY) + _c1[ch] * _YY, 0, 255).astype(np.uint8)
    _BASE_GRADIENTS[_act] = g


def mouth_openness(movie_t: float) -> float:
    """Crisp speech-syllable cadence every 2.0s tightly phase-locked with acoustic formants."""
    phase = (movie_t - 0.5) % 2.0
    if 0.0 <= phase <= 0.36:
        env = math.sin(math.pi * phase / 0.36)
        return env * (0.65 + 0.35 * abs(math.sin(2.0 * math.pi * 6.0 * phase)))
    return 0.04


def render_movie_frame(
    movie_t: float,
    static_bug: tuple[str, str, bool] | None = None,  # (label, corner, opaque)
    baked_dropout: bool = False,
    promo_banner: bool = False,
    freeze_t: float | None = None,
) -> np.ndarray:
    """Render one crisp 1920x1080 RGB24 movie frame."""
    t = freeze_t if freeze_t is not None else movie_t
    act = 1 if t < 15.0 else (2 if t < 30.0 else 3)

    bg = _BASE_GRADIENTS[act].copy()

    # High-contrast moving diagonal architecture (computed on 480x270 grid and repeated 4x for 16x faster 1080p synthesis)
    shift = t * 140.0
    yy_s = _YY[::4, :]
    xx_s = _XX[:, ::4]
    diag_s = np.sin(xx_s * 0.018 + yy_s * HEIGHT * 0.014 - shift * 0.045)
    mask_s = (diag_s > 0.72) & (yy_s < 0.74)
    stripe_mask = np.repeat(np.repeat(mask_s, 4, axis=0), 4, axis=1)
    bg[stripe_mask] = np.clip(bg[stripe_mask].astype(np.int32) + 28, 0, 255).astype(np.uint8)

    img = Image.fromarray(bg, mode="RGB")
    draw = ImageDraw.Draw(img)

    # Moving high-contrast geometric skyline element on left half
    bx = int(200 + 340 * (0.5 + 0.5 * math.sin(t * 1.5 + act)))
    by = int(240 + 80 * math.cos(t * 2.0))
    draw.polygon(
        [(bx, by), (bx + 170, by + 230), (bx - 50, by + 270)],
        fill=(196, 166, 114),
        outline=(240, 224, 188),
        width=4,
    )

    # Talking-head actor centered at exact fractional ROI (cx=0.5625*W, cy=0.4722*H) for Lip-Sync Proof!
    cx, cy = int(WIDTH * 0.5625), int(HEIGHT * 0.4722)
    draw.rounded_rectangle(
        [cx - 220, cy + 165, cx + 220, cy + 455],
        radius=68,
        fill=(42, 50, 64),
        outline=(74, 84, 102),
        width=4,
    )
    draw.ellipse(
        [cx - 146, cy - 180, cx + 146, cy + 180],
        fill=(224, 184, 152),
        outline=(168, 130, 100),
        width=4,
    )
    draw.ellipse([cx - 66, cy - 52, cx - 26, cy - 20], fill=(30, 34, 42))
    draw.ellipse([cx + 26, cy - 52, cx + 66, cy - 20], fill=(30, 34, 42))

    # Mouth strictly phase-locked to speech audio
    m_open = mouth_openness(t)
    mh = int(8 + m_open * 52)
    mw = int(54 + m_open * 20)
    draw.ellipse(
        [cx - mw, cy + 64 - mh // 2, cx + mw, cy + 64 + mh // 2],
        fill=(92, 24, 30),
        outline=(152, 72, 68),
        width=4,
    )
    if m_open > 0.35:
        draw.rectangle(
            [cx - mw + 16, cy + 64 - mh // 2 + 4, cx + mw - 16, cy + 64 - mh // 2 + 14],
            fill=(242, 238, 232),
        )

    # Opening cinematic title card only during first 2.5s (not a static corner BUG)
    if t < 2.5:
        draw.text((120, 96), "MIDNIGHT SIGNAL  —  A TEST FEATURE FILM", fill=(235, 240, 248), font=FONT_MD)

    # Static Corner Network BUG (varies per version; V2 has NONE!)
    if static_bug is not None:
        bug_text, corner, opaque = static_bug
        bw, bh = (290, 82) if opaque else (245, 72)
        if corner == "bottom_right":
            x0, y0 = WIDTH - bw - 34, HEIGHT - bh - 30
        elif corner == "top_right":
            x0, y0 = WIDTH - bw - 34, 30
        else:
            x0, y0 = 34, HEIGHT - bh - 30
        fill_c = (245, 245, 250) if opaque else (190, 202, 218)
        draw.rounded_rectangle([x0, y0, x0 + bw, y0 + bh], radius=10, fill=fill_c, outline=(255, 255, 255), width=3)
        draw.text((x0 + 22, y0 + 16), bug_text, fill=(16, 20, 28), font=FONT_MD)

    # Transient Animated Lower-Third Promo Banner ("COMING UP NEXT...")
    if promo_banner:
        scroll_x = int((movie_t * 420) % WIDTH)
        y0, y1 = int(HEIGHT * 0.81), int(HEIGHT * 0.95)
        draw.rectangle([0, y0, WIDTH, y1], fill=(192, 26, 32))
        draw.rectangle([0, y0, WIDTH, y0 + 14], fill=(255, 216, 48))
        draw.text((48, y0 + 34), "COMING UP NEXT AT 11: MIDNIGHT NEWS SPECIAL & LIVE WEATHER!", fill=(255, 255, 255), font=FONT_LG)
        for k in range(0, WIDTH, 180):
            px = (k + scroll_x) % WIDTH
            draw.rectangle([px, y1 - 28, min(WIDTH - 1, px + 84), y1 - 8], fill=(255, 232, 82))

    arr = np.array(img, dtype=np.uint8)

    # Baked-In MPEG-2 Signal Dropout (32x32 neon green/magenta macroblock corruption baked BEFORE MP4 encode!)
    if baked_dropout:
        rng = np.random.default_rng(int(movie_t * 1000) + 77)
        for by_i in range(6, HEIGHT // 32 - 5):
            for bx_i in range(4, WIDTH // 32 - 4):
                if rng.random() < 0.36:
                    y0, y1 = by_i * 32, (by_i + 1) * 32
                    x0, x1 = bx_i * 32, (bx_i + 1) * 32
                    if rng.random() < 0.55:
                        arr[y0:y1, x0:x1] = [20, 252, 24]
                    else:
                        arr[y0:y1, x0:x1] = [250, 18, 244]

    return arr


def render_non_movie_frame(kind: str, local_t: float, seg_dur: float, tag: str, ad_idx: int = 0, bumper: bool = False) -> np.ndarray:
    """Render pre-roll lead-in, post-roll outro, or commercial break frame at 1920x1080."""
    # Studio black fade at edges
    if kind == "commercial" and (local_t < 0.45 or local_t > seg_dur - 0.45):
        return np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    if kind == "lead_in" and local_t > seg_dur - 0.50:
        return np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    if kind == "post_roll" and local_t < 0.50:
        return np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)

    if kind == "lead_in":
        img = Image.new("RGB", (WIDTH, HEIGHT), (32, 46, 78))
        draw = ImageDraw.Draw(img)
        draw.rounded_rectangle([240, 280, 1680, 780], radius=24, fill=(20, 28, 44), outline=(120, 160, 210), width=5)
        draw.text((340, 420), f"PREVIOUS PROGRAM OUTRO / {tag}", fill=(225, 235, 250), font=FONT_LG)
        draw.text((480, 540), f"PRE-ROLL LEAD-IN  {local_t:04.2f}s / {seg_dur:04.2f}s", fill=(160, 195, 235), font=FONT_MD)
        return np.array(img, dtype=np.uint8)

    if kind == "post_roll":
        img = Image.new("RGB", (WIDTH, HEIGHT), (42, 26, 36))
        draw = ImageDraw.Draw(img)
        draw.rounded_rectangle([260, 300, 1660, 760], radius=24, fill=(24, 16, 22), outline=(220, 120, 130), width=5)
        draw.text((380, 430), f"STAY TUNED FOR LATE NEWS — {tag}", fill=(250, 230, 235), font=FONT_LG)
        draw.text((540, 550), "POST-ROLL STATION PROMO", fill=(220, 160, 170), font=FONT_MD)
        return np.array(img, dtype=np.uint8)

    if bumper:
        img = Image.new("RGB", (WIDTH, HEIGHT), (14, 18, 28))
        draw = ImageDraw.Draw(img)
        draw.rounded_rectangle([360, 340, 1560, 710], radius=24, fill=(28, 42, 68), outline=(225, 188, 76), width=5)
        draw.text((520, 450), "WE'LL BE RIGHT BACK", fill=(255, 245, 210), font=FONT_XL)
        draw.text((620, 565), "MIDNIGHT SIGNAL CONTINUES NEXT", fill=(180, 200, 225), font=FONT_MD)
        return np.array(img, dtype=np.uint8)

    # Loud bright fast-cut commercial (no static network BUG)
    scene = int(local_t / 1.4) % 3
    palettes = [
        [(245, 196, 20), (222, 48, 36), (32, 148, 232)],
        [(235, 72, 24), (24, 178, 120), (245, 220, 32)],
    ]
    bg = palettes[ad_idx % 2][scene]
    img = Image.new("RGB", (WIDTH, HEIGHT), bg)
    draw = ImageDraw.Draw(img)
    titles = [
        ("SUPER AUTO CLEARANCE EVENT!", "0% APR FINANCING — CALL 1-800-555-0199"),
        ("SPARK-COLA ZERO SUGAR!", "BUY 2 GET 1 FREE — LIMITED TIME OFFER"),
    ]
    t1, t2 = titles[ad_idx % 2]
    dx = int(36 * math.sin(local_t * 8.0))
    draw.rounded_rectangle([180 + dx, 290, 1740 + dx, 770], radius=32, fill=(255, 255, 255), outline=(20, 20, 20), width=6)
    draw.text((300 + dx, 415), t1, fill=(20, 20, 24), font=FONT_XL)
    draw.text((360 + dx, 570), t2, fill=(192, 28, 24), font=FONT_LG)
    return np.array(img, dtype=np.uint8)


def synth_movie_audio(duration_sec: float, start_movie_t: float) -> np.ndarray:
    n = int(round(duration_sec * AUDIO_SR))
    t = start_movie_t + np.arange(n, dtype=np.float64) / AUDIO_SR
    bed = 0.032 * np.sin(2.0 * np.pi * 110.0 * t) + 0.018 * np.sin(2.0 * np.pi * 165.0 * t)
    phase = (t - 0.5) % 2.0
    active = (phase >= 0.0) & (phase <= 0.36)
    env = np.zeros_like(t)
    env[active] = np.sin(np.pi * phase[active] / 0.36) * (0.65 + 0.35 * np.abs(np.sin(2.0 * np.pi * 6.0 * phase[active])))
    speech = env * (
        0.38 * np.sin(2.0 * np.pi * 240.0 * t)
        + 0.24 * np.sin(2.0 * np.pi * 520.0 * t)
        + 0.14 * np.sin(2.0 * np.pi * 1180.0 * t)
    )
    return np.clip(bed + speech, -0.95, 0.95).astype(np.float32)


def synth_non_movie_audio(kind: str, duration_sec: float) -> np.ndarray:
    n = int(round(duration_sec * AUDIO_SR))
    t = np.arange(n, dtype=np.float64) / AUDIO_SR
    env = np.ones_like(t)
    if kind == "commercial":
        env[t < 0.45] = 0.0
        env[t > (duration_sec - 0.45)] = 0.0
        beat = 0.5 + 0.5 * np.sin(2.0 * np.pi * 4.0 * t)
        sig = env * (0.54 * beat * np.sin(2.0 * np.pi * 440.0 * t) + 0.36 * np.sin(2.0 * np.pi * 660.0 * t))
    elif kind == "lead_in":
        env[t > (duration_sec - 0.50)] = 0.0
        sig = env * (0.18 * np.sin(2.0 * np.pi * 330.0 * t) + 0.12 * np.sin(2.0 * np.pi * 495.0 * t))
    else:
        env[t < 0.50] = 0.0
        sig = env * (0.22 * np.sin(2.0 * np.pi * 392.0 * t) + 0.14 * np.sin(2.0 * np.pi * 587.0 * t))
    return np.clip(sig, -0.95, 0.95).astype(np.float32)


def build_1080i_ts_to_1080p_mp4(
    out_mp4: Path,
    schedule: list[dict],
    ts_bitrate: str,
    h264_crf: int,
    gop_frames: int = 150,
    deinterlace_mode: str = "yadif",  # "yadif" (good 1080p) or "none_baked_combing" (bad conversion!)
    keep_ts: bool = False,
):
    """
    Authentic 2-step 1080i MPEG-2 TS -> 1080p H.264 MP4 pipeline:
      1. Stream 1920x1080 frames + audio directly into an interlaced 1080i MPEG-2 Transport Stream (.ts)
         with -flags +ilme+ildct -top 1 (true interlaced MPEG-2 broadcast capture!).
      2. Re-encode that 1080i .ts to long-GOP 1080p H.264 MP4, simulating either clean deinterlacing
         or broken/omitted deinterlacing (baked-in 1080i sawtooth combing!).
    """
    if out_mp4.exists() and out_mp4.stat().st_size > 1_000_000:
        print(f"  -> Skipping existing {out_mp4.name} ({out_mp4.stat().st_size // 1024} KB)")
        return
    tmp_audio = out_mp4.with_suffix(".f32")
    tmp_ts = out_mp4.with_suffix(".1080i.ts")

    # Pre-synthesize complete audio track to tiny float32 file (~12 MB)
    with open(tmp_audio, "wb") as fa:
        for seg in schedule:
            kind = seg["kind"]
            dur = seg["duration"]
            if kind == "movie":
                fa.write(synth_movie_audio(dur, seg["movie_start"]).tobytes())
            else:
                fa.write(synth_non_movie_audio(kind, dur).tobytes())

    # Step 1: Pipe 1920x1080 RGB24 frames straight into genuine 1080i MPEG-2 Transport Stream (.ts)
    cmd_ts = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{WIDTH}x{HEIGHT}", "-r", str(FPS), "-i", "pipe:0",
        "-f", "f32le", "-ar", str(AUDIO_SR), "-ac", "1", "-i", str(tmp_audio),
        "-c:v", "mpeg2video", "-flags", "+ilme+ildct", "-top", "1",
        "-b:v", ts_bitrate, "-maxrate", ts_bitrate, "-bufsize", "4000k",
        "-g", "15", "-bf", "2", "-pix_fmt", "yuv420p",
        "-c:a", "ac3", "-b:a", "384k", "-ac", "2",
        "-f", "mpegts", str(tmp_ts),
    ]
    proc = subprocess.Popen(cmd_ts, stdin=subprocess.PIPE)
    assert proc.stdin is not None

    bake_combing = (deinterlace_mode == "none_baked_combing")

    for seg in schedule:
        kind = seg["kind"]
        dur = seg["duration"]
        n_frames = int(round(dur * FPS))
        if kind == "movie":
            m_start = seg["movie_start"]
            for i in range(n_frames):
                mt = m_start + i / FPS
                do_drop = any(d0 <= mt <= d1 for d0, d1 in seg.get("dropouts", []))
                do_ban = any(b0 <= mt <= b1 for b0, b1 in seg.get("banners", []))
                frz_t = None
                for f0, f1 in seg.get("freezes", []):
                    if f0 <= mt <= f1:
                        frz_t = f0
                frame = render_movie_frame(
                    mt,
                    static_bug=seg.get("static_bug"),
                    baked_dropout=do_drop,
                    promo_banner=do_ban,
                    freeze_t=frz_t,
                )
                if bake_combing:
                    # True 1080i field weave: top field (even lines) at t, bottom field (odd lines) at t + 0.14s motion
                    f2 = render_movie_frame(
                        mt + 0.14,
                        static_bug=seg.get("static_bug"),
                        baked_dropout=do_drop,
                        promo_banner=do_ban,
                        freeze_t=frz_t,
                    )
                    frame[1::2, :, :] = f2[1::2, :, :]
                proc.stdin.write(frame.tobytes())
        else:
            for i in range(n_frames):
                lt = i / FPS
                is_bump = seg.get("bumper", False) and (0.45 <= lt < 2.05)
                frame = render_non_movie_frame(kind, lt, dur, seg.get("tag", "STATION"), seg.get("ad_idx", 0), is_bump)
                proc.stdin.write(frame.tobytes())

    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"1080i MPEG-2 TS encode failed (rc={rc})")

    # Step 2: Re-encode 1080i MPEG-2 TS -> 1080p Long-GOP H.264 MP4
    vf = "yadif=mode=0:parity=tff:deint=all" if deinterlace_mode == "yadif" else "null"
    cmd_mp4 = [
        "ffmpeg", "-y", "-v", "error",
        "-i", str(tmp_ts),
        "-vf", vf,
        "-c:v", "libx264", "-preset", "veryfast", "-crf", str(h264_crf),
        "-g", str(gop_frames), "-keyint_min", str(gop_frames), "-sc_threshold", "0",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-ar", str(AUDIO_SR), "-ac", "2",
        "-movflags", "+faststart",
        str(out_mp4),
    ]
    subprocess.run(cmd_mp4, check=True)
    tmp_audio.unlink(missing_ok=True)
    if not keep_ts:
        tmp_ts.unlink(missing_ok=True)


def main():
    out_dir = Path(__file__).resolve().parents[1] / "samples" / "movie_1080p"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Version 1: Clean 1080p deinterlace, 4.2s lead-in, bottom-right static BUG, Act 2 dropout, Act 3 promo banner
    v1 = out_dir / "MidnightSignal_V1_CinemaHD_Bug_DropoutAct2_BannerAct3.mp4"
    sched_v1 = [
        {"kind": "lead_in", "duration": 4.2, "tag": "CINEMA-HD"},
        {"kind": "movie", "movie_start": 0.0, "duration": 15.0, "static_bug": ("CINEMA-HD", "bottom_right", False)},
        {"kind": "commercial", "duration": 6.8, "ad_idx": 0, "bumper": False},
        {"kind": "movie", "movie_start": 15.0, "duration": 15.0, "static_bug": ("CINEMA-HD", "bottom_right", False), "dropouts": [(19.0, 20.4)]},
        {"kind": "commercial", "duration": 8.1, "ad_idx": 1, "bumper": True},
        {"kind": "movie", "movie_start": 30.0, "duration": 15.0, "static_bug": ("CINEMA-HD", "bottom_right", False), "banners": [(34.0, 38.8)]},
        {"kind": "post_roll", "duration": 3.5, "tag": "CINEMA-HD"},
    ]
    print(f"[1/4] Building 1080i TS -> 1080p MP4: {v1.name} ...")
    build_1080i_ts_to_1080p_mp4(v1, sched_v1, ts_bitrate="9000k", h264_crf=20, gop_frames=150, deinterlace_mode="yadif")

    # Version 2: Clean 1080p deinterlace, 7.5s lead-in, ZERO static BUG, Act 1 dropout+freeze, CLEAN Acts 2 & 3!
    v2 = out_dir / "MidnightSignal_V2_PremiumNoBug_DropoutFreezeAct1.mp4"
    sched_v2 = [
        {"kind": "lead_in", "duration": 7.5, "tag": "PREMIUM-MOVIES"},
        {"kind": "movie", "movie_start": 0.0, "duration": 15.0, "static_bug": None, "dropouts": [(4.5, 5.9)], "freezes": [(9.0, 10.6)]},
        {"kind": "commercial", "duration": 9.4, "ad_idx": 1, "bumper": False},
        {"kind": "movie", "movie_start": 15.0, "duration": 15.0, "static_bug": None},  # CLEAN + NO BUG!
        {"kind": "commercial", "duration": 6.3, "ad_idx": 0, "bumper": False},
        {"kind": "movie", "movie_start": 30.0, "duration": 15.0, "static_bug": None},  # CLEAN + NO BUG!
        {"kind": "post_roll", "duration": 2.0, "tag": "PREMIUM-MOVIES"},
    ]
    print(f"[2/4] Building 1080i TS -> 1080p MP4: {v2.name} ...")
    build_1080i_ts_to_1080p_mp4(v2, sched_v2, ts_bitrate="8500k", h264_crf=21, gop_frames=150, deinterlace_mode="yadif")

    # Version 3: 1.8s lead-in, NO static BUG in Act 1 (clean Act 1 donor!), heavy low-bitrate blocking + top-right BUG + Act 2 banner
    v3 = out_dir / "MidnightSignal_V3_NoBugAct1_BlockyBannerAct2.mp4"
    sched_v3 = [
        {"kind": "lead_in", "duration": 1.8, "tag": "ACTION-MAX"},
        {"kind": "movie", "movie_start": 0.0, "duration": 15.0, "static_bug": None},  # CLEAN & BUG-FREE Act 1!
        {"kind": "commercial", "duration": 5.8, "ad_idx": 0, "bumper": False},
        {"kind": "movie", "movie_start": 15.0, "duration": 15.0, "static_bug": ("ACTION-MAX", "top_right", True), "banners": [(21.0, 25.5)]},
        {"kind": "commercial", "duration": 7.2, "ad_idx": 1, "bumper": False},
        {"kind": "movie", "movie_start": 30.0, "duration": 15.0, "static_bug": ("ACTION-MAX", "top_right", True)},
        {"kind": "post_roll", "duration": 4.0, "tag": "ACTION-MAX"},
    ]
    print(f"[3/4] Building 1080i TS -> 1080p MP4: {v3.name} ...")
    build_1080i_ts_to_1080p_mp4(v3, sched_v3, ts_bitrate="2600k", h264_crf=27, gop_frames=150, deinterlace_mode="yadif")

    # Version 4: 5.6s lead-in, Bad 1080i->1080p conversion (baked-in sawtooth combing + low-bitrate blocking + large opaque BUG)
    v4 = out_dir / "MidnightSignal_V4_BadDeinterlace_BakedCombing.mp4"
    sched_v4 = [
        {"kind": "lead_in", "duration": 5.6, "tag": "CLASSIC-TV"},
        {"kind": "movie", "movie_start": 0.0, "duration": 15.0, "static_bug": ("CLASSIC-TV", "bottom_right", True)},
        {"kind": "commercial", "duration": 7.6, "ad_idx": 1, "bumper": False},
        {"kind": "movie", "movie_start": 15.0, "duration": 15.0, "static_bug": ("CLASSIC-TV", "bottom_right", True)},
        {"kind": "commercial", "duration": 6.5, "ad_idx": 0, "bumper": False},
        {"kind": "movie", "movie_start": 30.0, "duration": 15.0, "static_bug": ("CLASSIC-TV", "bottom_right", True)},
        {"kind": "post_roll", "duration": 1.5, "tag": "CLASSIC-TV"},
    ]
    print(f"[4/4] Building 1080i TS -> 1080p MP4: {v4.name} ...")
    build_1080i_ts_to_1080p_mp4(v4, sched_v4, ts_bitrate="2400k", h264_crf=26, gop_frames=150, deinterlace_mode="none_baked_combing")

    gt = {
        "movie_title": "Midnight Signal (1080p Test Feature)",
        "resolution": "1920x1080",
        "source_chain": "1080i MPEG-2 TS -> 1080p H.264 MP4",
        "movie_duration_sec": MOVIE_DURATION,
        "versions": {
            v1.name: {
                "path": str(v1),
                "lead_in_sec": 4.2,
                "post_roll_sec": 3.5,
                "commercials_rec_sec": [[19.2, 26.0], [41.0, 49.1]],
                "static_bug": "bottom_right (CINEMA-HD)",
                "in_movie_defects": {"dropout_movie_sec": [19.0, 20.4], "banner_movie_sec": [34.0, 38.8]},
            },
            v2.name: {
                "path": str(v2),
                "lead_in_sec": 7.5,
                "post_roll_sec": 2.0,
                "commercials_rec_sec": [[22.5, 31.9], [46.9, 53.2]],
                "static_bug": None,
                "in_movie_defects": {"dropout_movie_sec": [4.5, 5.9], "freeze_movie_sec": [9.0, 10.6]},
            },
            v3.name: {
                "path": str(v3),
                "lead_in_sec": 1.8,
                "post_roll_sec": 4.0,
                "commercials_rec_sec": [[16.8, 22.6], [37.6, 44.8]],
                "static_bug": "none in Act 1; top_right (ACTION-MAX) in Acts 2-3",
                "in_movie_defects": {"banner_movie_sec": [21.0, 25.5], "heavy_compression": True},
            },
            v4.name: {
                "path": str(v4),
                "lead_in_sec": 5.6,
                "post_roll_sec": 1.5,
                "commercials_rec_sec": [[20.6, 28.2], [43.2, 49.7]],
                "static_bug": "bottom_right opaque (CLASSIC-TV)",
                "in_movie_defects": {"expected_deinterlace_class": "still_interlaced_combed"},
            },
        },
    }
    (out_dir / "ground_truth_1080p.json").write_text(json.dumps(gt, indent=2))
    print("All 4 Full-HD 1080i TS -> 1080p MP4 samples generated cleanly in", out_dir)


if __name__ == "__main__":
    main()
