"""
Shared Single-Pass GPU Feature Bus for Modular Commercial Detector Plugins (Req #1, #6, #7).

Decodes a recording ONCE on GPU VRAM (or loads a persisted `.features.json(.gz)` dump for
sub-second regression testing) and exposes compact NumPy time-series tracks in RAM to every
commercial detector plugin (`ad_black_fade`, `ad_audio_silence_ch`, `ad_logo`, `ad_aspect_cc`,
`ad_scene_cadence`, `comskip_blocks`) with ZERO redundant video decoding.
"""

from __future__ import annotations

import gzip
import json
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class StreamFeatures:
    source_name: str
    duration_sec: float
    fps: float
    initial_dom_corner: int
    bug_template_strength: float
    available_metrics: set[str]

    # Video keyframe/sampled tracks (length N_v)
    v_pts: np.ndarray
    luma_mean: np.ndarray
    scene_diff: np.ndarray
    hist_diff: np.ndarray
    letterbox_score: np.ndarray
    corner_bug_corr: np.ndarray      # shape (4, N_v)
    top_left_edge_density: np.ndarray
    top_left_static: np.ndarray

    # Audio 10 Hz bin tracks (length N_a)
    audio_hz: float
    a_rms_db: np.ndarray
    a_peak_db: np.ndarray
    a_crest_db: np.ndarray
    a_high_ratio: np.ndarray
    a_flux: np.ndarray
    a_is_silence: np.ndarray
    a_is_deep_silence: np.ndarray

    # Optional broadcast structural tracks (populated when available)
    a_channels: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int16))
    cc_present: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.uint8))

    @classmethod
    def from_feature_dict(cls, d: dict[str, Any]) -> "StreamFeatures":
        media = d.get("media") or {}
        avail = set(d.get("available_metrics") or [])
        vs = d.get("video_samples") or {}
        ab = d.get("audio_bins") or {}

        v_pts = np.asarray(vs.get("pts_sec") or [], dtype=np.float64)
        nv = len(v_pts)

        def _v(key: str, default: float = 0.0) -> np.ndarray:
            arr = vs.get(key)
            if isinstance(arr, list) and len(arr) == nv:
                return np.asarray(arr, dtype=np.float32)
            return np.full(nv, default, dtype=np.float32)

        raw_bug = vs.get("corner_bug_corr")
        bug_mat = np.zeros((4, nv), dtype=np.float32)
        if isinstance(raw_bug, list):
            for c in range(min(4, len(raw_bug))):
                if isinstance(raw_bug[c], list) and len(raw_bug[c]) == nv:
                    bug_mat[c] = np.asarray(raw_bug[c], dtype=np.float32)

        a_rms = np.asarray(ab.get("rms_db") or [], dtype=np.float32)
        na = len(a_rms)

        def _a(key: str, default: float = 0.0) -> np.ndarray:
            arr = ab.get(key)
            if isinstance(arr, list) and len(arr) == na:
                return np.asarray(arr, dtype=np.float32)
            return np.full(na, default, dtype=np.float32)

        a_ch = np.asarray(ab.get("channels") or [], dtype=np.int16) if ab.get("channels") else np.zeros(0, dtype=np.int16)
        cc = np.asarray(vs.get("cc_present") or [], dtype=np.uint8) if vs.get("cc_present") else np.zeros(0, dtype=np.uint8)

        dur = float(media.get("duration_sec") or (float(v_pts[-1]) if nv > 0 else 0.0))
        return cls(
            source_name=str(media.get("source_name") or ""),
            duration_sec=dur,
            fps=float(media.get("fps") or 29.97),
            initial_dom_corner=int(media.get("initial_dom_corner", -1)),
            bug_template_strength=float(media.get("bug_template_strength", 0.0)),
            available_metrics=avail,
            v_pts=v_pts,
            luma_mean=_v("luma_mean", 80.0),
            scene_diff=_v("scene_diff", 0.0),
            hist_diff=_v("hist_diff", 0.0),
            letterbox_score=_v("letterbox_score", 0.0),
            corner_bug_corr=bug_mat,
            top_left_edge_density=_v("top_left_edge_density", 0.0),
            top_left_static=_v("top_left_static", 0.0),
            audio_hz=float(d.get("audio_bins_hz") or 10.0),
            a_rms_db=a_rms,
            a_peak_db=_a("peak_db", -40.0),
            a_crest_db=_a("crest_db", 12.0),
            a_high_ratio=_a("high_ratio", 0.1),
            a_flux=_a("flux", 0.0),
            a_is_silence=(_a("is_silence", 0.0) > 0.5).astype(np.uint8),
            a_is_deep_silence=(_a("is_deep_silence", 0.0) > 0.5).astype(np.uint8),
            a_channels=a_ch,
            cc_present=cc,
        )

    @classmethod
    def from_file(cls, path: str | Path) -> "StreamFeatures":
        p = Path(path)
        if p.suffix == ".gz":
            with gzip.open(p, "rt", encoding="utf-8") as gz:
                data = json.load(gz)
        else:
            data = json.loads(p.read_text(encoding="utf-8"))
        return cls.from_feature_dict(data)

    def video_slice_mask(self, t0: float, t1: float) -> np.ndarray:
        return (self.v_pts >= t0) & (self.v_pts <= t1)

    def audio_slice_bounds(self, t0: float, t1: float) -> tuple[int, int]:
        n = len(self.a_rms_db)
        i0 = max(0, min(n, int(round(t0 * self.audio_hz))))
        i1 = max(i0, min(n, int(round(t1 * self.audio_hz))))
        return i0, i1


def ensure_stream_features(ctx: Any) -> StreamFeatures | None:
    """
    Guarantee `ctx.shared["stream_features"]` is populated via a SINGLE GPU decode pass
    (or from a pre-loaded `.features.json(.gz)` path in `ctx.shared["features_path"]`).
    """
    existing = ctx.shared.get("stream_features")
    if isinstance(existing, StreamFeatures):
        return existing

    # Fast path 1: pre-dumped feature file (used in tests and offline re-analysis!)
    fpath = ctx.shared.get("features_path")
    if fpath and Path(str(fpath)).exists():
        sf = StreamFeatures.from_file(fpath)
        ctx.shared["stream_features"] = sf
        return sf

    # Fast path 2: live GPU VRAM single-pass feature extraction via libvidclean_core.so
    if not ctx.video_path or ctx.duration_sec < 60.0:
        return None

    from vidclean_ai.gpu_store import GpuVideoStore

    store = GpuVideoStore.instance()
    if not store.available:
        return None

    # Use in-RAM memfd / /dev/shm temp path if caller didn't specify dump_features_path
    own_tmp = False
    dump_path = ctx.dump_features_path
    if not dump_path:
        shm_dir = "/dev/shm" if os.path.isdir("/dev/shm") else None
        fd, dump_path = tempfile.mkstemp(prefix="vc_feat_", suffix=".json", dir=shm_dir)
        os.close(fd)
        own_tmp = True

    logo_templates = ctx.shared.get("logo_templates_json")
    try:
        if ctx.cancel_check:
            ctx.cancel_check()
        cd = store.comdetect_from_vram(
            ctx.video_path,
            compute_gpu=int(ctx.gpu_id or 0),
            prefer_storage_gpu=-1,
            progress_cb=ctx.stream_progress_cb,
            dump_features_path=str(dump_path),
            logo_templates=logo_templates,
            features_only=not bool(ctx.shared.get("need_legacy_comdetect_breaks", False)),
        )
        ctx.shared["comdetect_raw"] = cd
        if Path(str(dump_path)).exists() and Path(str(dump_path)).stat().st_size > 10:
            sf = StreamFeatures.from_file(dump_path)
            ctx.shared["stream_features"] = sf
            return sf
    except Exception as exc:
        print(f"[feature_bus] GPU feature extraction error: {exc}", flush=True)
    finally:
        if own_tmp and dump_path:
            try:
                os.unlink(dump_path)
            except OSError:
                pass
    return None
