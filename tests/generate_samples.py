#!/usr/bin/env python3
"""
Generate a realistic multi-version broadcast-to-MP4 test corpus for VidClean.
Produces:
  1. Starlight_S01E01_AiringA_NBC.mp4   - Double-compressed MPEG-2->H.264 MP4 with:
        * 2 commercial breaks (incl. mid-GOP cut boundary + bumper)
        * Static bottom-right network BUG ("NET-HD") during show acts
        * Baked-in MPEG-2 neon-green/magenta macroblock dropout (Act 2)
        * Transient lower-third promo banner ("COMING UP NEXT...") (Act 3)
  2. Starlight_S01E01_AiringB_Rerun.mp4 - Alternate airing with different ad break lengths:
        * Clean during Act 2 dropout & Act 3 promo banner (rescue donor!)
        * Has its own baked-in dropout + freeze in Act 1 (proving splice beats either single source)
  3. Starlight_S01E01_AiringC_BadDeinterlace.mp4 - True baked-in combing + double-compression
        * Proves deinterlace damage classification & Stage 5 restoration improvement
  4. Starlight_S01E01_AiringD_PartialAct2Act3.mp4 - Partial recording starting mid-show (Act 2+3 only)
        * Starts at show_t=18.0s (~50% of full runtime) — proves partial recordings at a different
          timeline offset are KEPT as valid partial matches / rescue donors and NOT discarded!
  5. Unrelated_GalacticChef_S04E09.mp4 - Completely different show (distinct visuals & audio)
        * Proves the set-coherence validator & aligner catch and exclude non-matching files!
  6. ground_truth.json - Exact timestamps of all commercials, defects, BUGs, and sync markers
"""

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FPS = 30
WIDTH = 960
HEIGHT = 540
AUDIO_SR = 48000
SHOW_DURATION = 42.0  # 3 acts of 14s each (0-14, 14-28, 28-42)


def _load_font(size: int):
    for p in [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ]:
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


FONT_LG = _load_font(34)
FONT_MD = _load_font(22)
FONT_SM = _load_font(16)


def mouth_openness(show_t: float) -> float:
    """Deterministic talking-head speech cadence with crisp syllable bursts every 2.0s."""
    # Periodic speech bursts at t = 1.0, 3.0, 5.0, ... (0.35s active syllable pulse)
    phase = (show_t - 0.5) % 2.0
    if 0.0 <= phase <= 0.36:
        # Smooth bell syllable + rapid consonant peak
        env = math.sin(math.pi * phase / 0.36)
        return env * (0.65 + 0.35 * abs(math.sin(2.0 * math.pi * 6.0 * phase)))
    return 0.04


def render_show_frame(
    show_t: float,
    variant: str = "A",
    baked_dropout: bool = False,
    promo_banner: bool = False,
    static_bug: bool = True,
    freeze_t: float | None = None,
) -> np.ndarray:
    """Render one RGB24 frame of the procedural show with animated talking head & diagonal detail."""
    t = freeze_t if freeze_t is not None else show_t
    act = 1 if t < 14.0 else (2 if t < 28.0 else 3)

    # Distinct act color palettes (realistic dramatic show tones)
    palettes = {
        1: ((22, 34, 54), (48, 72, 108)),
        2: ((38, 28, 44), (82, 58, 78)),
        3: ((24, 42, 38), (52, 88, 76)),
    }
    c0, c1 = palettes[act]

    # Smooth vertical gradient background + moving architectural diagonal stripes (tests deinterlacing!)
    yy = np.linspace(0.0, 1.0, HEIGHT, dtype=np.float32)[:, None]
    bg = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    for ch in range(3):
        grad = c0[ch] * (1.0 - yy) + c1[ch] * yy
        bg[:, :, ch] = np.clip(grad, 0, 255).astype(np.uint8)

    # Subtle moving diagonal skyline bars (high contrast diagonals reveal combing/aliasing clearly)
    xx = np.arange(WIDTH, dtype=np.float32)[None, :]
    shift = t * 85.0
    diag = np.sin((xx * 0.035 + yy * HEIGHT * 0.025 - shift * 0.06))
    stripe_mask = (diag > 0.72) & (yy < 0.72)
    bg[stripe_mask] = np.clip(bg[stripe_mask].astype(np.int32) + 26, 0, 255).astype(np.uint8)

    img = Image.fromarray(bg, mode="RGB")
    draw = ImageDraw.Draw(img)

    # Moving scenic pendulum / high-contrast geometric marker (makes combing & alignment unmistakable)
    bx = int(120 + 180 * (0.5 + 0.5 * math.sin(t * 1.4 + act)))
    by = int(130 + 40 * math.cos(t * 2.1))
    draw.polygon([(bx, by), (bx + 85, by + 115), (bx - 25, by + 135)], fill=(195, 165, 115), outline=(235, 220, 185))

    # Stylized studio anchor / actor talking head on right-center (provides clear A/V lip-sync feature!)
    cx, cy = 540, 255
    # Shoulders
    draw.rounded_rectangle([cx - 115, cy + 85, cx + 115, cy + 235], radius=36, fill=(44, 52, 66), outline=(72, 82, 98), width=2)
    # Head oval
    draw.ellipse([cx - 74, cy - 92, cx + 74, cy + 92], fill=(224, 184, 152), outline=(170, 132, 102), width=2)
    # Eyes
    draw.ellipse([cx - 34, cy - 26, cx - 14, cy - 10], fill=(32, 36, 44))
    draw.ellipse([cx + 14, cy - 26, cx + 34, cy - 10], fill=(32, 36, 44))
    # Animated Mouth synced tightly to audio!
    m_open = mouth_openness(t)
    mh = int(4 + m_open * 26)
    mw = int(28 + m_open * 10)
    draw.ellipse([cx - mw, cy + 32 - mh // 2, cx + mw, cy + 32 + mh // 2], fill=(95, 26, 32), outline=(150, 72, 68), width=2)
    if m_open > 0.35:
        draw.rectangle([cx - mw + 8, cy + 32 - mh // 2 + 2, cx + mw - 8, cy + 32 - mh // 2 + 7], fill=(242, 238, 232))

    # Subtle scene label (top-left, moves/changes per act so it's NOT a static BUG)
    draw.text((28, 22), f"STARLIGHT CHRONICLES  |  ACT {act}  |  {t:05.2f}s", fill=(210, 220, 230), font=FONT_SM)

    # Static Corner Network BUG (Bottom-Right)
    if static_bug:
        bug_label = "NET-HD" if variant == "A" else "SYND-TV"
        bx0, by0 = WIDTH - 138, HEIGHT - 54
        draw.rounded_rectangle([bx0, by0, WIDTH - 18, HEIGHT - 16], radius=6, fill=(210, 220, 235), outline=(255, 255, 255), width=2)
        draw.text((bx0 + 14, by0 + 8), bug_label, fill=(18, 24, 34), font=FONT_MD)

    # Transient Lower-Third Animated Promo Banner ("COMING UP NEXT...")
    if promo_banner:
        scroll_x = int((show_t * 220) % WIDTH)
        draw.rectangle([0, int(HEIGHT * 0.81), WIDTH, int(HEIGHT * 0.95)], fill=(195, 28, 34))
        draw.rectangle([0, int(HEIGHT * 0.81), WIDTH, int(HEIGHT * 0.825)], fill=(255, 215, 45))
        draw.text((24, int(HEIGHT * 0.845)), "COMING UP NEXT AT 11: LATE NIGHT NEWS & WEATHER ALERT!", fill=(255, 255, 255), font=FONT_MD)
        # Moving bright accent box for high horizontal edge density
        for k in range(0, WIDTH, 90):
            px = (k + scroll_x) % WIDTH
            draw.rectangle([px, int(HEIGHT * 0.915), min(WIDTH - 1, px + 42), int(HEIGHT * 0.94)], fill=(255, 230, 80))

    arr = np.array(img, dtype=np.uint8)

    # Baked-In MPEG-2 Signal Dropout (16x16 neon green & magenta macroblock corruption!)
    if baked_dropout:
        rng = np.random.default_rng(int(show_t * 1000) + 42)
        for by_i in range(6, HEIGHT // 16 - 5):
            for bx_i in range(4, WIDTH // 16 - 4):
                if rng.random() < 0.38:
                    y0, y1 = by_i * 16, (by_i + 1) * 16
                    x0, x1 = bx_i * 16, (bx_i + 1) * 16
                    if rng.random() < 0.55:
                        arr[y0:y1, x0:x1] = [20, 252, 24]   # Classic MPEG-2 neon green block
                    else:
                        arr[y0:y1, x0:x1] = [250, 18, 244]  # Classic MPEG-2 neon magenta block

    return arr


def render_commercial_frame(ad_t: float, ad_idx: int, is_bumper: bool = False) -> np.ndarray:
    """Render bright, fast-cut commercial or fade-to-black transition (NO static network BUG)."""
    # Fade to black at first 0.45s and last 0.45s
    if ad_t < 0.45:
        return np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)

    if is_bumper:
        img = Image.new("RGB", (WIDTH, HEIGHT), (14, 18, 28))
        draw = ImageDraw.Draw(img)
        draw.rounded_rectangle([180, 175, 780, 355], radius=14, fill=(28, 42, 68), outline=(220, 185, 75), width=3)
        draw.text((235, 230), "WE'LL BE RIGHT BACK", fill=(255, 245, 210), font=FONT_LG)
        draw.text((310, 290), "STAY TUNED FOR ACT 3", fill=(180, 200, 225), font=FONT_MD)
        return np.array(img, dtype=np.uint8)

    # Bright commercial cuts every 1.4 seconds
    scene = int(ad_t / 1.4) % 3
    ad_colors = [
        [(245, 196, 20), (220, 48, 36), (32, 148, 232)],
        [(235, 72, 24), (24, 178, 120), (245, 220, 32)],
    ]
    bg = ad_colors[ad_idx % 2][scene]
    img = Image.new("RGB", (WIDTH, HEIGHT), bg)
    draw = ImageDraw.Draw(img)
    titles = [
        ("MEGA AUTO SAVINGS EVENT!", "0% APR FINANCING - CALL 1-800-555-0199"),
        ("FIZZY-COLA ZERO SUGAR!", "LIMITED TIME OFFER - BUY 2 GET 1 FREE!"),
    ]
    t1, t2 = titles[ad_idx % 2]
    dx = int(20 * math.sin(ad_t * 8.0))
    draw.rounded_rectangle([80 + dx, 140, 880 + dx, 385], radius=20, fill=(255, 255, 255), outline=(20, 20, 20), width=4)
    draw.text((130 + dx, 200), t1, fill=(20, 20, 24), font=FONT_LG)
    draw.text((145 + dx, 285), t2, fill=(190, 28, 24), font=FONT_MD)
    return np.array(img, dtype=np.uint8)


def synth_show_audio(duration_sec: float, start_show_t: float) -> np.ndarray:
    """Synthesize float32 mono audio tightly phase-locked to mouth_openness(show_t)."""
    n = int(round(duration_sec * AUDIO_SR))
    t = start_show_t + np.arange(n, dtype=np.float64) / AUDIO_SR
    # Soft ambient bed (-28 dBFS)
    bed = 0.032 * np.sin(2.0 * np.pi * 110.0 * t) + 0.018 * np.sin(2.0 * np.pi * 165.0 * t)
    # Speech-like formant pulses strictly synced with mouth_openness!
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


def synth_commercial_audio(duration_sec: float) -> np.ndarray:
    """Loud commercial jingle (+7 dB over show dialogue) with silence at fade-to-black edges."""
    n = int(round(duration_sec * AUDIO_SR))
    t = np.arange(n, dtype=np.float64) / AUDIO_SR
    # Silence during leading 0.45s and trailing 0.45s black frames
    env = np.ones_like(t)
    env[t < 0.45] = 0.0
    env[t > (duration_sec - 0.45)] = 0.0
    # Loud energetic commercial chord + beat
    beat = 0.5 + 0.5 * np.sin(2.0 * np.pi * 4.0 * t)
    jingle = env * (0.52 * beat * np.sin(2.0 * np.pi * 440.0 * t) + 0.35 * np.sin(2.0 * np.pi * 660.0 * t))
    return np.clip(jingle, -0.95, 0.95).astype(np.float32)


def encode_raw_to_double_compressed_mp4(
    raw_video_path: Path,
    raw_audio_path: Path,
    out_mp4: Path,
    mpeg2_bitrate: str = "2400k",
    h264_crf: int = 23,
    gop_frames: int = 150,
    bake_combing: bool = False,
):
    """
    Simulate the user's real-world pipeline:
      Raw clean broadcast -> low-bitrate MPEG-2 (1080i style) -> re-encoded to long-GOP H.264 MP4!
    If bake_combing=True, weaves adjacent frames into true sawtooth combing and encodes progressive!
    """
    tmp_mpg = out_mp4.with_suffix(".tmp.mpg")
    if bake_combing:
        # Take alternating fields from frames shifted in time to bake authentic sawtooth interlacing into progressive pixels!
        vf_mpg = "tinterlace=mode=merge,setpts=PTS-STARTPTS"
        r_out = str(FPS)
    else:
        vf_mpg = "null"
        r_out = str(FPS)

    # Step 1: Encode through low-bitrate MPEG-2 to create authentic 8x8 DCT blocking & mosquito noise
    cmd1 = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{WIDTH}x{HEIGHT}", "-r", str(FPS), "-i", str(raw_video_path),
        "-f", "f32le", "-ar", str(AUDIO_SR), "-ac", "1", "-i", str(raw_audio_path),
        "-c:v", "mpeg2video", "-b:v", mpeg2_bitrate, "-maxrate", mpeg2_bitrate, "-bufsize", "1835k",
        "-g", "15", "-bf", "2", "-pix_fmt", "yuv420p",
        "-c:a", "mp2", "-b:a", "192k",
        "-f", "mpegts", str(tmp_mpg),
    ]
    subprocess.run(cmd1, check=True)

    # Step 2: Re-encode MPEG-2 to long-GOP H.264 MP4
    cmd2 = [
        "ffmpeg", "-y", "-v", "error",
        "-i", str(tmp_mpg),
        "-c:v", "libx264", "-preset", "fast", "-crf", str(h264_crf),
        "-g", str(gop_frames), "-keyint_min", str(gop_frames), "-sc_threshold", "0",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "160k", "-ar", str(AUDIO_SR), "-ac", "2",
        "-movflags", "+faststart",
        str(out_mp4),
    ]
    subprocess.run(cmd2, check=True)
    tmp_mpg.unlink(missing_ok=True)


def build_recording(
    out_mp4: Path,
    variant: str,
    schedule: list[dict],
    mpeg2_bitrate: str = "2400k",
    h264_crf: int = 23,
    gop_frames: int = 150,
    bake_combing: bool = False,
):
    raw_v = out_mp4.with_suffix(".rgb")
    raw_a = out_mp4.with_suffix(".f32")

    with open(raw_v, "wb") as fv, open(raw_a, "wb") as fa:
        for seg in schedule:
            kind = seg["kind"]
            dur = seg["duration"]
            n_frames = int(round(dur * FPS))
            if kind == "show":
                show_start = seg["show_start"]
                fa.write(synth_show_audio(dur, show_start).tobytes())
                for i in range(n_frames):
                    st = show_start + i / FPS
                    do_dropout = any(d0 <= st <= d1 for d0, d1 in seg.get("dropouts", []))
                    do_banner = any(b0 <= st <= b1 for b0, b1 in seg.get("banners", []))
                    freeze_t = None
                    for f0, f1 in seg.get("freezes", []):
                        if f0 <= st <= f1:
                            freeze_t = f0
                    frame = render_show_frame(
                        st,
                        variant=variant,
                        baked_dropout=do_dropout,
                        promo_banner=do_banner,
                        static_bug=seg.get("static_bug", True),
                        freeze_t=freeze_t,
                    )
                    if bake_combing:
                        # Authentic 60i weave: even scanlines from field 0 (t), odd scanlines from field 1 (t + 0.14s fast motion)
                        field2 = render_show_frame(
                            st + 0.14,
                            variant=variant,
                            baked_dropout=do_dropout,
                            promo_banner=do_banner,
                            static_bug=seg.get("static_bug", True),
                            freeze_t=freeze_t,
                        )
                        frame[1::2, :, :] = field2[1::2, :, :]
                    fv.write(frame.tobytes())
            elif kind == "commercial":
                fa.write(synth_commercial_audio(dur).tobytes())
                ad_idx = seg.get("ad_idx", 0)
                has_bumper = seg.get("bumper", False)
                for i in range(n_frames):
                    at = i / FPS
                    if at > dur - 0.45:
                        frame = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
                    elif has_bumper and 0.45 <= at < 1.95:
                        frame = render_commercial_frame(at, ad_idx, is_bumper=True)
                    else:
                        frame = render_commercial_frame(at, ad_idx, is_bumper=False)
                    fv.write(frame.tobytes())

    encode_raw_to_double_compressed_mp4(
        raw_v, raw_a, out_mp4,
        mpeg2_bitrate=mpeg2_bitrate,
        h264_crf=h264_crf,
        gop_frames=gop_frames,
        bake_combing=bake_combing,
    )
    raw_v.unlink(missing_ok=True)
    raw_a.unlink(missing_ok=True)


def render_unrelated_show_frame(t: float) -> np.ndarray:
    """
    Render a completely different show ("GALACTIC CHEF — S04E09") with warm bright
    kitchen visuals, checkerboard tiles, horizontal shelves, and a bouncing recipe card
    on the left — zero visual or temporal overlap with Starlight Chronicles.
    """
    yy = np.linspace(0.0, 1.0, HEIGHT, dtype=np.float32)[:, None]
    xx = np.linspace(0.0, 1.0, WIDTH, dtype=np.float32)[None, :]
    bg = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    # Bright warm amber-to-terracotta horizontal gradient (opposite palette & direction)
    bg[:, :, 0] = np.clip(220 - 60 * xx + 25 * np.sin(yy * 10.0 + t * 2.0), 0, 255).astype(np.uint8)
    bg[:, :, 1] = np.clip(145 - 70 * yy + 30 * np.cos(xx * 12.0 - t * 1.7), 0, 255).astype(np.uint8)
    bg[:, :, 2] = np.clip(55 + 45 * (1.0 - xx), 0, 255).astype(np.uint8)

    # Kitchen checkerboard backsplash in top half
    tile_x = ((np.arange(WIDTH)[None, :] + int(t * 40)) // 48) % 2
    tile_y = (np.arange(HEIGHT)[:, None] // 48) % 2
    checker = ((tile_x ^ tile_y) == 1) & (np.arange(HEIGHT)[:, None] < int(HEIGHT * 0.52))
    bg[checker] = np.clip(bg[checker].astype(np.int32) - 45, 0, 255).astype(np.uint8)

    img = Image.fromarray(bg, mode="RGB")
    draw = ImageDraw.Draw(img)

    # Kitchen counter band across bottom third
    draw.rectangle([0, int(HEIGHT * 0.64), WIDTH, HEIGHT], fill=(64, 34, 24))
    draw.rectangle([0, int(HEIGHT * 0.64), WIDTH, int(HEIGHT * 0.67)], fill=(240, 200, 120))

    # Animated cooking pot & rising steam bubbles on the LEFT side
    px = int(170 + 60 * math.cos(t * 1.9))
    draw.rounded_rectangle([px - 80, 260, px + 80, 360], radius=16, fill=(190, 42, 38), outline=(255, 225, 190), width=3)
    for k in range(4):
        sy = int(245 - ((t * 65 + k * 42) % 150))
        sx = px - 45 + k * 30 + int(12 * math.sin(t * 4.0 + k))
        draw.ellipse([sx - 16, sy - 16, sx + 16, sy + 16], fill=(255, 245, 230), outline=(230, 190, 140), width=2)

    # Bright recipe card on the RIGHT side
    draw.rounded_rectangle([540, 90, 910, 310], radius=18, fill=(252, 248, 235), outline=(140, 50, 30), width=4)
    draw.text((570, 118), "GALACTIC CHEF", fill=(165, 34, 24), font=FONT_LG)
    draw.text((570, 170), "S04E09: SOLAR SOUFFLE", fill=(60, 45, 35), font=FONT_MD)
    draw.text((570, 225), f"TIMER: {int(t // 60):02d}:{t % 60:05.2f}", fill=(28, 110, 68), font=FONT_MD)

    return np.array(img, dtype=np.uint8)


def build_unrelated_recording(out_mp4: Path, duration: float = 30.0) -> None:
    """Encode a completely unrelated show recording for negative set-mismatch testing."""
    raw_v = out_mp4.with_suffix(".rgb")
    raw_a = out_mp4.with_suffix(".f32")
    n_frames = int(round(duration * FPS))
    with open(raw_v, "wb") as fv, open(raw_a, "wb") as fa:
        t_arr = np.arange(int(round(duration * AUDIO_SR)), dtype=np.float32) / AUDIO_SR
        # Distinct upbeat pentatonic melody (completely different from Starlight speech cadence)
        freq = 330.0 + 110.0 * np.sin(2.0 * np.pi * 0.7 * t_arr)
        pcm = (0.28 * np.sin(2.0 * np.pi * freq * t_arr) + 0.12 * np.sin(2.0 * np.pi * 660.0 * t_arr)).astype(np.float32)
        fa.write(pcm.tobytes())
        for i in range(n_frames):
            fv.write(render_unrelated_show_frame(i / FPS).tobytes())

    encode_raw_to_double_compressed_mp4(
        raw_v, raw_a, out_mp4,
        mpeg2_bitrate="2400k",
        h264_crf=22,
        gop_frames=150,
        bake_combing=False,
    )
    raw_v.unlink(missing_ok=True)
    raw_a.unlink(missing_ok=True)


def main():
    out_dir = Path(__file__).resolve().parents[1] / "samples"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Recording A: Airing A (NBC style) — Clean Act 1, Dropout in Act 2, Promo Banner in Act 3, 2 Commercial Breaks (mid-GOP!)
    rec_a = out_dir / "Starlight_S01E01_AiringA_NBC.mp4"
    sched_a = [
        {"kind": "show", "show_start": 0.0, "duration": 14.0, "static_bug": True},
        {"kind": "commercial", "duration": 7.4, "ad_idx": 0, "bumper": False},  # Ends at 21.4s (mid-GOP for 5s GOP!)
        {"kind": "show", "show_start": 14.0, "duration": 14.0, "static_bug": True, "dropouts": [(18.5, 19.8)]},
        {"kind": "commercial", "duration": 7.9, "ad_idx": 1, "bumper": True},   # Ends at 43.3s (mid-GOP + bumper!)
        {"kind": "show", "show_start": 28.0, "duration": 14.0, "static_bug": True, "banners": [(31.5, 36.2)]},
    ]
    print(f"Generating {rec_a.name} ...")
    build_recording(rec_a, variant="A", schedule=sched_a, mpeg2_bitrate="2600k", h264_crf=22, gop_frames=150)

    # Recording B: Airing B (Rerun) — Different ad breaks, Dropout+Freeze in Act 1, CLEAN in Act 2 & Act 3!
    rec_b = out_dir / "Starlight_S01E01_AiringB_Rerun.mp4"
    sched_b = [
        {"kind": "show", "show_start": 0.0, "duration": 14.0, "static_bug": True, "dropouts": [(4.5, 5.8)], "freezes": [(8.0, 9.4)]},
        {"kind": "commercial", "duration": 9.2, "ad_idx": 1, "bumper": False},  # Different ad break length!
        {"kind": "show", "show_start": 14.0, "duration": 14.0, "static_bug": True},  # CLEAN Act 2 (rescues A's dropout!)
        {"kind": "commercial", "duration": 6.1, "ad_idx": 0, "bumper": False},
        {"kind": "show", "show_start": 28.0, "duration": 14.0, "static_bug": True},  # CLEAN Act 3 (rescues A's banner!)
    ]
    print(f"Generating {rec_b.name} ...")
    build_recording(rec_b, variant="B", schedule=sched_b, mpeg2_bitrate="2600k", h264_crf=22, gop_frames=150)

    # Recording C: Bad Deinterlace + Heavy MPEG-2 Double Compression (baked-in combing!)
    rec_c = out_dir / "Starlight_S01E01_AiringC_BadDeinterlace.mp4"
    sched_c = [
        {"kind": "show", "show_start": 0.0, "duration": 14.0, "static_bug": True},
        {"kind": "commercial", "duration": 6.0, "ad_idx": 0, "bumper": False},
        {"kind": "show", "show_start": 14.0, "duration": 14.0, "static_bug": True},
    ]
    print(f"Generating {rec_c.name} ...")
    build_recording(rec_c, variant="A", schedule=sched_c, mpeg2_bitrate="1200k", h264_crf=27, gop_frames=150, bake_combing=True)

    # Recording D: Partial recording (DVR started late at show_t=18.0s — captures Act 2 tail + Act 3 only!)
    # Must NOT be discarded as a mismatch; must be recognized as a valid partial match / donor!
    rec_d = out_dir / "Starlight_S01E01_AiringD_PartialAct2Act3.mp4"
    sched_d = [
        {"kind": "show", "show_start": 18.0, "duration": 10.0, "static_bug": False},  # Clean Act 2 tail (18s..28s)
        {"kind": "commercial", "duration": 5.0, "ad_idx": 1, "bumper": False},
        {"kind": "show", "show_start": 28.0, "duration": 14.0, "static_bug": False},  # Clean Act 3 (28s..42s)
    ]
    print(f"Generating {rec_d.name} ...")
    build_recording(rec_d, variant="B", schedule=sched_d, mpeg2_bitrate="2600k", h264_crf=22, gop_frames=150)

    # Non-matching sample video: Completely different show ("Galactic Chef S04E09")
    # Must be caught and rejected/excluded by the set-coherence validator & pipeline aligner!
    rec_unrel = out_dir / "Unrelated_GalacticChef_S04E09.mp4"
    print(f"Generating {rec_unrel.name} (non-matching negative sample) ...")
    build_unrelated_recording(rec_unrel, duration=30.0)

    # Ground truth manifest for automated tests
    gt = {
        "show_title": "Starlight Chronicles - S01E01",
        "show_duration_sec": SHOW_DURATION,
        "recordings": {
            rec_a.name: {
                "path": str(rec_a),
                "commercials": [[14.0, 21.4], [35.4, 43.3]],
                "baked_dropouts_rec_sec": [[25.9, 27.2]],
                "transient_banners_rec_sec": [[46.8, 51.5]],
                "static_bug_corner": "bottom_right",
            },
            rec_b.name: {
                "path": str(rec_b),
                "commercials": [[14.0, 23.2], [37.2, 43.3]],
                "baked_dropouts_rec_sec": [[4.5, 5.8]],
                "freezes_rec_sec": [[8.0, 9.4]],
                "static_bug_corner": "bottom_right",
            },
            rec_c.name: {
                "path": str(rec_c),
                "commercials": [[14.0, 20.0]],
                "expected_deinterlace_class": "still_interlaced_combed",
            },
            rec_d.name: {
                "path": str(rec_d),
                "is_partial_recording": True,
                "show_start_sec": 18.0,
                "commercials": [[10.0, 15.0]],
                "expected_in_set": True,
                "expected_match_type": "partial_match",
            },
            rec_unrel.name: {
                "path": str(rec_unrel),
                "is_unrelated_sample": True,
                "expected_in_set": False,
                "expected_match_type": "mismatch",
            },
        },
    }
    (out_dir / "ground_truth.json").write_text(json.dumps(gt, indent=2))
    print("All sample MP4s generated cleanly in", out_dir)


if __name__ == "__main__":
    main()
