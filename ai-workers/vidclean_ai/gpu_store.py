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
