"""
In-process GPU-VRAM-First 3-Tier Video Store (`libvidclean_core.so` bridge).

Tier 1: GPU VRAM (`cudaMalloc`, auto-selecting the P40 with most free VRAM, keeping >= 4 GiB headroom)
Tier 2: Host RAM (automatic spill if GPU VRAM is exhausted, keeping >= 3 GiB host headroom)
Tier 3: Direct Disk read-only fallback (last resort only)

Source files are read from disk ONCE and kept resident in GPU VRAM across Stage 2 commercial
detection and downstream GPU stages.
"""

from __future__ import annotations

import ctypes
import json
import os
import threading
from pathlib import Path
from typing import Any


class GpuVideoStore:
    _instance: "GpuVideoStore | None" = None
    _init_lock = threading.Lock()

    def __init__(self) -> None:
        self._lib: ctypes.CDLL | None = None
        self._lock = threading.Lock()
        self._handles: dict[str, int] = {}
        self._load_library()

    @classmethod
    def instance(cls) -> "GpuVideoStore":
        if cls._instance is None:
            with cls._init_lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    def _load_library(self) -> None:
        repo_root = Path(os.environ.get("VIDCLEAN_ROOT", Path(__file__).resolve().parents[2]))
        lib_path = repo_root / "core-cpp" / "build" / "libvidclean_core.so"
        if not lib_path.exists():
            return
        try:
            lib = ctypes.CDLL(str(lib_path))
            lib.vidclean_ingest_file.argtypes = [ctypes.c_char_p, ctypes.c_int]
            lib.vidclean_ingest_file.restype = ctypes.c_int64

            lib.vidclean_get_buffer_info.argtypes = [ctypes.c_int64]
            lib.vidclean_get_buffer_info.restype = ctypes.c_void_p

            lib.vidclean_release_buffer.argtypes = [ctypes.c_int64]
            lib.vidclean_release_buffer.restype = ctypes.c_int

            lib.vidclean_comdetect_handle.argtypes = [ctypes.c_int64, ctypes.c_int]
            lib.vidclean_comdetect_handle.restype = ctypes.c_void_p

            lib.vidclean_remaster_handle.argtypes = [
                ctypes.c_int64,
                ctypes.c_char_p,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
            ]
            lib.vidclean_remaster_handle.restype = ctypes.c_void_p

            lib.vidclean_flush_buffer_to_file.argtypes = [ctypes.c_int64, ctypes.c_char_p, ctypes.c_double]
            lib.vidclean_flush_buffer_to_file.restype = ctypes.c_int

            lib.vidclean_extract_audio_f32.argtypes = [
                ctypes.c_int64, ctypes.c_double, ctypes.c_double, ctypes.c_int,
                ctypes.POINTER(ctypes.c_float), ctypes.c_int64,
            ]
            lib.vidclean_extract_audio_f32.restype = ctypes.c_int64

            lib.vidclean_extract_video_bgr24.argtypes = [
                ctypes.c_int64, ctypes.c_double, ctypes.c_double, ctypes.c_double,
                ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.POINTER(ctypes.c_uint8), ctypes.c_int,
            ]
            lib.vidclean_extract_video_bgr24.restype = ctypes.c_int

            lib.vidclean_free_string.argtypes = [ctypes.c_void_p]
            lib.vidclean_free_string.restype = None

            self._lib = lib
        except Exception:
            self._lib = None

    @property
    def available(self) -> bool:
        return self._lib is not None

    def _take_json_ptr(self, ptr: int | None) -> dict[str, Any]:
        if not ptr or self._lib is None:
            return {"error": "null_response"}
        try:
            raw = ctypes.cast(ptr, ctypes.c_char_p).value
            return json.loads(raw.decode("utf-8")) if raw else {"error": "empty_response"}
        finally:
            self._lib.vidclean_free_string(ptr)

    def ingest_file(self, video_path: str, prefer_storage_gpu: int = -1) -> dict[str, Any]:
        """Read `video_path` from disk ONCE into Tier 1 GPU VRAM (spilling to Host RAM -> Disk)."""
        if not self._lib:
            raise RuntimeError("libvidclean_core.so is not available")
        canon = str(Path(video_path).resolve())
        with self._lock:
            handle = int(self._lib.vidclean_ingest_file(canon.encode("utf-8"), int(prefer_storage_gpu)))
            if handle <= 0:
                raise RuntimeError(f"Failed to ingest {canon} into TieredVideoStore")
            self._handles[canon] = handle
        return self.get_info(handle)

    def get_info(self, handle: int) -> dict[str, Any]:
        if not self._lib:
            return {"error": "library_unavailable"}
        return self._take_json_ptr(self._lib.vidclean_get_buffer_info(int(handle)))

    def release_file(self, video_path: str) -> bool:
        if not self._lib:
            return False
        canon = str(Path(video_path).resolve())
        with self._lock:
            handle = self._handles.pop(canon, None)
        if handle is None:
            return False
        return bool(self._lib.vidclean_release_buffer(int(handle)))

    def comdetect_from_vram(
        self,
        video_path: str,
        compute_gpu: int = 0,
        prefer_storage_gpu: int = -1,
    ) -> dict[str, Any]:
        """Ingest `video_path` once into GPU VRAM (if not already resident) and run zero-copy NVDEC comdetect."""
        info = self.ingest_file(video_path, prefer_storage_gpu=prefer_storage_gpu)
        handle = int(info["handle"])
        res = self._take_json_ptr(self._lib.vidclean_comdetect_handle(handle, int(compute_gpu)))
        if "error" in res:
            raise RuntimeError(f"GPU comdetect failed: {res['error']}")
        res["ingest_info"] = info
        return res

    def remaster_in_vram(
        self,
        video_path: str,
        keep_segments: list[tuple[float, float]],
        enable_decomb: bool = True,
        enable_deblock: bool = True,
        target_bitrate_kbps: int = 0,
        compute_gpu: int = 0,
        prefer_storage_gpu: int = -1,
    ) -> dict[str, Any]:
        """
        Fused Zero-Copy GPU Cut + Artifact Repair (ELA decomb + 8x8 deblock) + NVENC Remaster.
        Reads from VRAM-resident `video_path` and stores remastered MP4 into Tier 1 GPU VRAM
        (spilling to Host RAM -> Disk only if VRAM is exhausted).
        """
        info = self.ingest_file(video_path, prefer_storage_gpu=prefer_storage_gpu)
        src_handle = int(info["handle"])
        seg_json = json.dumps([[float(s), float(e)] for s, e in keep_segments]).encode("utf-8")
        res = self._take_json_ptr(
            self._lib.vidclean_remaster_handle(
                src_handle,
                seg_json,
                1 if enable_decomb else 0,
                1 if enable_deblock else 0,
                int(target_bitrate_kbps),
                int(compute_gpu),
                int(prefer_storage_gpu),
            )
        )
        if "error" in res:
            raise RuntimeError(f"GPU remaster failed: {res['error']}")
        return res

    def release_handle(self, handle: int) -> bool:
        if not self._lib:
            return False
        return bool(self._lib.vidclean_release_buffer(int(handle)))

    def flush_handle_to_file(self, handle: int, out_path: str, audio_offset_ms: float = 0.0) -> bool:
        """Write a resident TieredMemoryBuffer to disk ONCE (with optional lossless audio shift)."""
        if not self._lib:
            return False
        return bool(self._lib.vidclean_flush_buffer_to_file(int(handle), str(out_path).encode("utf-8"), float(audio_offset_ms)))

    def extract_audio_f32(
        self, handle: int, start_sec: float, duration_sec: float, sample_rate: int = 16000
    ) -> Any:
        """Decode mono float32 audio directly from a VRAM-resident buffer (zero ffmpeg subprocesses)."""
        import numpy as np

        if not self._lib:
            return np.zeros(0, dtype=np.float32)
        max_n = int(round(duration_sec * sample_rate)) + sample_rate
        buf = np.empty(max_n, dtype=np.float32)
        got = int(
            self._lib.vidclean_extract_audio_f32(
                int(handle),
                float(start_sec),
                float(duration_sec),
                int(sample_rate),
                buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                int(max_n),
            )
        )
        return buf[: max(0, got)].copy()

    def extract_video_bgr24(
        self,
        handle: int,
        start_sec: float,
        duration_sec: float,
        target_fps: float = 25.0,
        width: int = 640,
        height: int = 360,
        compute_gpu: int = 0,
    ) -> Any:
        """Decode NVDEC + CUDA NV12->BGR24 resized frames directly from a VRAM-resident buffer."""
        import numpy as np

        if not self._lib:
            return np.zeros((0, height, width, 3), dtype=np.uint8)
        max_f = max(1, int(round(duration_sec * target_fps)) + 4)
        buf = np.empty((max_f, height, width, 3), dtype=np.uint8)
        got = int(
            self._lib.vidclean_extract_video_bgr24(
                int(handle),
                float(start_sec),
                float(duration_sec),
                float(target_fps),
                int(width),
                int(height),
                int(compute_gpu),
                buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                int(max_f),
            )
        )
        return buf[: max(0, got)].copy()
