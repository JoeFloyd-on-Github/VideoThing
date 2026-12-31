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
from typing import Any, Callable

VIDCLEAN_PROGRESS_CB = ctypes.CFUNCTYPE(
    None,
    ctypes.c_int64,   # frames_done
    ctypes.c_int64,   # total_frames
    ctypes.c_double,  # fps
    ctypes.c_double,  # current_pts_sec
    ctypes.c_double,  # duration_sec
    ctypes.c_char_p,  # stage_label
    ctypes.c_void_p,  # user_data
)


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

            if hasattr(lib, "vidclean_list_buffers_json"):
                lib.vidclean_list_buffers_json.argtypes = []
                lib.vidclean_list_buffers_json.restype = ctypes.c_void_p

            if hasattr(lib, "vidclean_audit_plugin_semver"):
                lib.vidclean_audit_plugin_semver.argtypes = []
                lib.vidclean_audit_plugin_semver.restype = ctypes.c_void_p

            if hasattr(lib, "vidclean_vram_blob_put"):
                lib.vidclean_vram_blob_put.argtypes = [
                    ctypes.c_char_p,
                    ctypes.POINTER(ctypes.c_uint8),
                    ctypes.c_size_t,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_int,
                ]
                lib.vidclean_vram_blob_put.restype = ctypes.c_int

            if hasattr(lib, "vidclean_vram_blob_has"):
                lib.vidclean_vram_blob_has.argtypes = [ctypes.c_char_p, ctypes.c_int]
                lib.vidclean_vram_blob_has.restype = ctypes.c_int

            if hasattr(lib, "vidclean_vram_blob_read"):
                lib.vidclean_vram_blob_read.argtypes = [
                    ctypes.c_char_p,
                    ctypes.c_int,
                    ctypes.c_void_p,
                    ctypes.c_size_t,
                ]
                lib.vidclean_vram_blob_read.restype = ctypes.c_int64

            if hasattr(lib, "vidclean_learn_corner_templates_vram"):
                lib.vidclean_learn_corner_templates_vram.argtypes = [
                    ctypes.c_int64,
                    ctypes.c_char_p,
                    ctypes.c_char_p,
                    ctypes.c_int,
                    ctypes.c_int,
                ]
                lib.vidclean_learn_corner_templates_vram.restype = ctypes.c_void_p

            if hasattr(lib, "vidclean_vram_blob_delete"):
                lib.vidclean_vram_blob_delete.argtypes = [ctypes.c_char_p]
                lib.vidclean_vram_blob_delete.restype = ctypes.c_int

            if hasattr(lib, "vidclean_vram_blob_clear_prefix"):
                lib.vidclean_vram_blob_clear_prefix.argtypes = [ctypes.c_char_p]
                lib.vidclean_vram_blob_clear_prefix.restype = ctypes.c_int

            if hasattr(lib, "vidclean_vram_blob_list_json"):
                lib.vidclean_vram_blob_list_json.argtypes = []
                lib.vidclean_vram_blob_list_json.restype = ctypes.c_void_p

            lib.vidclean_release_buffer.argtypes = [ctypes.c_int64]
            lib.vidclean_release_buffer.restype = ctypes.c_int

            lib.vidclean_comdetect_handle.argtypes = [ctypes.c_int64, ctypes.c_int]
            lib.vidclean_comdetect_handle.restype = ctypes.c_void_p

            lib.vidclean_comdetect_handle_ex.argtypes = [
                ctypes.c_int64, ctypes.c_int, VIDCLEAN_PROGRESS_CB, ctypes.c_void_p,
            ]
            lib.vidclean_comdetect_handle_ex.restype = ctypes.c_void_p

            lib.vidclean_comdetect_handle_dump.argtypes = [
                ctypes.c_int64, ctypes.c_int, ctypes.c_char_p, VIDCLEAN_PROGRESS_CB, ctypes.c_void_p,
            ]
            lib.vidclean_comdetect_handle_dump.restype = ctypes.c_void_p

            if hasattr(lib, "vidclean_comdetect_handle_logo"):  # absent in a library built before the split
                lib.vidclean_comdetect_handle_logo.argtypes = [
                    ctypes.c_int64, ctypes.c_int, ctypes.c_char_p, ctypes.c_char_p, VIDCLEAN_PROGRESS_CB, ctypes.c_void_p,
                ]
                lib.vidclean_comdetect_handle_logo.restype = ctypes.c_void_p

            if hasattr(lib, "vidclean_comdetect_handle_v2"):
                lib.vidclean_comdetect_handle_v2.argtypes = [
                    ctypes.c_int64, ctypes.c_int, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int, VIDCLEAN_PROGRESS_CB, ctypes.c_void_p,
                ]
                lib.vidclean_comdetect_handle_v2.restype = ctypes.c_void_p

            if hasattr(lib, "vidclean_sample_frames_bgr24"):
                lib.vidclean_sample_frames_bgr24.argtypes = [
                    ctypes.c_int64,
                    ctypes.POINTER(ctypes.c_double),
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.POINTER(ctypes.c_uint8),
                    ctypes.POINTER(ctypes.c_uint8),
                ]
                lib.vidclean_sample_frames_bgr24.restype = ctypes.c_int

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

            lib.vidclean_remaster_handle_ex.argtypes = [
                ctypes.c_int64,
                ctypes.c_char_p,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                VIDCLEAN_PROGRESS_CB,
                ctypes.c_void_p,
            ]
            lib.vidclean_remaster_handle_ex.restype = ctypes.c_void_p

            lib.vidclean_list_plugins.argtypes = [ctypes.c_char_p]
            lib.vidclean_list_plugins.restype = ctypes.c_void_p

            lib.vidclean_validate_plugin_chain.argtypes = [ctypes.c_char_p]
            lib.vidclean_validate_plugin_chain.restype = ctypes.c_void_p

            lib.vidclean_remaster_handle_chain.argtypes = [
                ctypes.c_int64,
                ctypes.c_char_p,
                ctypes.c_char_p,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                VIDCLEAN_PROGRESS_CB,
                ctypes.c_void_p,
            ]
            lib.vidclean_remaster_handle_chain.restype = ctypes.c_void_p

            if hasattr(lib, "vidclean_remaster_handle_chain_meta"):
                lib.vidclean_remaster_handle_chain_meta.argtypes = [
                    ctypes.c_int64,
                    ctypes.c_char_p,
                    ctypes.c_char_p,
                    ctypes.c_char_p,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_int,
                    VIDCLEAN_PROGRESS_CB,
                    ctypes.c_void_p,
                ]
                lib.vidclean_remaster_handle_chain_meta.restype = ctypes.c_void_p

            if hasattr(lib, "vidclean_scan_syntax_handle"):
                lib.vidclean_scan_syntax_handle.argtypes = [ctypes.c_int64]
                lib.vidclean_scan_syntax_handle.restype = ctypes.c_void_p

            if hasattr(lib, "vidclean_scan_banner_hint_handle"):
                lib.vidclean_scan_banner_hint_handle.argtypes = [
                    ctypes.c_int64,
                    ctypes.c_double,
                    ctypes.c_double,
                    ctypes.c_char_p,
                    ctypes.c_int,
                ]
                lib.vidclean_scan_banner_hint_handle.restype = ctypes.c_void_p

            if hasattr(lib, "vidclean_scan_movie_banners_handle"):
                lib.vidclean_scan_movie_banners_handle.argtypes = [
                    ctypes.c_int64,
                    ctypes.c_char_p,
                    ctypes.c_char_p,
                    ctypes.c_int,
                    ctypes.c_int,
                ]
                lib.vidclean_scan_movie_banners_handle.restype = ctypes.c_void_p

            if hasattr(lib, "vidclean_get_live_remaster_frame_bgr"):
                lib.vidclean_get_live_remaster_frame_bgr.argtypes = [
                    ctypes.POINTER(ctypes.c_uint8),
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.POINTER(ctypes.c_double),
                ]
                lib.vidclean_get_live_remaster_frame_bgr.restype = ctypes.c_int

            if hasattr(lib, "vidclean_get_live_remaster_taps_json"):
                lib.vidclean_get_live_remaster_taps_json.argtypes = []
                lib.vidclean_get_live_remaster_taps_json.restype = ctypes.c_void_p

            if hasattr(lib, "vidclean_get_live_remaster_tap_frame_bgr"):
                lib.vidclean_get_live_remaster_tap_frame_bgr.argtypes = [
                    ctypes.c_int,
                    ctypes.POINTER(ctypes.c_uint8),
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.POINTER(ctypes.c_double),
                ]
                lib.vidclean_get_live_remaster_tap_frame_bgr.restype = ctypes.c_int

            if hasattr(lib, "vidclean_eval_raw_vram"):
                lib.vidclean_eval_raw_vram.argtypes = [
                    ctypes.c_int64,
                    ctypes.c_double,
                    ctypes.c_double,
                    ctypes.c_char_p,
                    ctypes.c_int,
                    ctypes.c_int,
                ]
                lib.vidclean_eval_raw_vram.restype = ctypes.c_void_p

            if hasattr(lib, "vidclean_eval_raw_get_frame_bgr"):
                lib.vidclean_eval_raw_get_frame_bgr.argtypes = [
                    ctypes.c_int64,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.POINTER(ctypes.c_uint8),
                ]
                lib.vidclean_eval_raw_get_frame_bgr.restype = ctypes.c_int

            if hasattr(lib, "vidclean_eval_raw_get_tap_frame_bgr"):
                lib.vidclean_eval_raw_get_tap_frame_bgr.argtypes = [
                    ctypes.c_int64,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.POINTER(ctypes.c_uint8),
                ]
                lib.vidclean_eval_raw_get_tap_frame_bgr.restype = ctypes.c_int

            if hasattr(lib, "vidclean_eval_raw_release"):
                lib.vidclean_eval_raw_release.argtypes = [ctypes.c_int64]
                lib.vidclean_eval_raw_release.restype = None

            if hasattr(lib, "vidclean_eval_raw_release_all"):
                lib.vidclean_eval_raw_release_all.argtypes = []
                lib.vidclean_eval_raw_release_all.restype = None

            if hasattr(lib, "vidclean_release_all_vram"):
                lib.vidclean_release_all_vram.argtypes = []
                lib.vidclean_release_all_vram.restype = None

            lib.vidclean_flush_buffer_to_file.argtypes = [ctypes.c_int64, ctypes.c_char_p, ctypes.c_double]
            lib.vidclean_flush_buffer_to_file.restype = ctypes.c_int

            lib.vidclean_read_buffer_at.argtypes = [
                ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_uint8), ctypes.c_int64,
            ]
            lib.vidclean_read_buffer_at.restype = ctypes.c_int64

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

            lib.vidclean_request_cancel.argtypes = []
            lib.vidclean_request_cancel.restype = None

            lib.vidclean_free_string.argtypes = [ctypes.c_void_p]
            lib.vidclean_free_string.restype = None

            self._lib = lib
            # Register bidirectional Host AI Touch-Up callback (Plugin <-> Host <-> Z-Image/Ollama)
            try:
                from .ai_touchup_host import AiTouchupHost
                self._ai_touchup_host = AiTouchupHost()
                self._ai_touchup_host.register(lib)
            except Exception:
                self._ai_touchup_host = None
        except Exception:
            self._lib = None

    def request_cancel(self) -> None:
        """Immediately abort any active in-process C++/CUDA GPU VRAM remaster loop."""
        if self._lib is not None and hasattr(self._lib, "vidclean_request_cancel"):
            try:
                self._lib.vidclean_request_cancel()
            except Exception:
                pass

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

    @staticmethod
    def _canon_path(video_path: str) -> str:
        # Never call Path.resolve() on Linux /proc/<pid>/fd/<n> memfd paths —
        # resolve() dereferences the magic symlink to "/memfd:... (deleted)"!
        s = str(video_path)
        if s.startswith("/proc/"):
            return s
        return str(Path(s).resolve())

    def ingest_file(self, video_path: str, prefer_storage_gpu: int = -1) -> dict[str, Any]:
        """Read `video_path` from disk ONCE into Tier 1 GPU VRAM (spilling to Host RAM -> Disk)."""
        if not self._lib:
            raise RuntimeError("libvidclean_core.so is not available")
        canon = self._canon_path(video_path)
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
        canon = self._canon_path(video_path)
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
        progress_cb: Callable[[int, int, float, float, float, str], None] | None = None,
        dump_features_path: str | None = None,
        logo_templates: str | None = None,
        features_only: bool = False,
    ) -> dict[str, Any]:
        """Ingest `video_path` once into GPU VRAM (if not already resident) and run zero-copy NVDEC comdetect."""
        info = self.ingest_file(video_path, prefer_storage_gpu=prefer_storage_gpu)
        handle = int(info["handle"])
        dump_b = dump_features_path.encode("utf-8") if dump_features_path else None
        logo_b = logo_templates.encode("utf-8") if logo_templates else None
        if progress_cb is not None:
            def _cb(f: int, tot: int, fps: float, pts: float, dur: float, lbl: bytes, _ud: Any) -> None:
                try:
                    progress_cb(int(f), int(tot), float(fps), float(pts), float(dur), lbl.decode("utf-8", errors="ignore") if lbl else "")
                except Exception:
                    pass
            c_cb = VIDCLEAN_PROGRESS_CB(_cb)
        else:
            c_cb = VIDCLEAN_PROGRESS_CB()
        if hasattr(self._lib, "vidclean_comdetect_handle_v2"):
            ptr = self._lib.vidclean_comdetect_handle_v2(
                handle, int(compute_gpu), dump_b, logo_b, 1 if features_only else 0, c_cb, None
            )
        elif logo_b and hasattr(self._lib, "vidclean_comdetect_handle_logo"):
            ptr = self._lib.vidclean_comdetect_handle_logo(
                handle, int(compute_gpu), dump_b, logo_b, c_cb, None)
        else:
            ptr = self._lib.vidclean_comdetect_handle_dump(handle, int(compute_gpu), dump_b, c_cb, None)
        res = self._take_json_ptr(ptr)
        if "error" in res:
            raise RuntimeError(f"GPU comdetect failed: {res['error']}")
        res["ingest_info"] = info
        return res

    def sample_frames_bgr24(
        self,
        handle: int,
        timestamps_sec: list[float],
        width: int = 640,
        height: int = 360,
    ) -> list[tuple[float, Any]]:
        """Single-session batch keyframe sampler from GPU VRAM (~1-2s for 64 timestamps vs ~75s!)."""
        if not self._lib or not hasattr(self._lib, "vidclean_sample_frames_bgr24") or not timestamps_sec:
            return []
        import numpy as np

        cnt = len(timestamps_sec)
        ts_arr = np.asarray(timestamps_sec, dtype=np.float64)
        out_bgr = np.empty((cnt, int(height), int(width), 3), dtype=np.uint8)
        out_valid = np.zeros(cnt, dtype=np.uint8)
        self._lib.vidclean_sample_frames_bgr24(
            ctypes.c_int64(int(handle)),
            ts_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.c_int(cnt),
            ctypes.c_int(int(width)),
            ctypes.c_int(int(height)),
            out_bgr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            out_valid.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        )
        return [(float(ts_arr[i]), out_bgr[i].copy()) for i in range(cnt) if out_valid[i] > 0]

    def remaster_in_vram(
        self,
        video_path: str,
        keep_segments: list[tuple[float, float]],
        enable_decomb: bool = True,
        enable_deblock: bool = True,
        target_bitrate_kbps: int = 0,
        compute_gpu: int = 0,
        prefer_storage_gpu: int = -1,
        progress_cb: Callable[[int, int, float, float, float, str], None] | None = None,
    ) -> dict[str, Any]:
        """
        Fused Zero-Copy GPU Cut + Artifact Repair (ELA decomb + 8x8 deblock) + NVENC Remaster.
        Reads from VRAM-resident `video_path` and stores remastered MP4 into Tier 1 GPU VRAM
        (spilling to Host RAM -> Disk only if VRAM is exhausted).
        """
        info = self.ingest_file(video_path, prefer_storage_gpu=prefer_storage_gpu)
        src_handle = int(info["handle"])
        seg_json = json.dumps([[float(s), float(e)] for s, e in keep_segments]).encode("utf-8")
        if progress_cb is not None:
            def _cb(f: int, tot: int, fps: float, pts: float, dur: float, lbl: bytes, _ud: Any) -> None:
                try:
                    progress_cb(int(f), int(tot), float(fps), float(pts), float(dur), lbl.decode("utf-8", errors="ignore") if lbl else "")
                except Exception:
                    pass
            c_cb = VIDCLEAN_PROGRESS_CB(_cb)
            ptr = self._lib.vidclean_remaster_handle_ex(
                src_handle, seg_json,
                1 if enable_decomb else 0, 1 if enable_deblock else 0,
                int(target_bitrate_kbps), int(compute_gpu), int(prefer_storage_gpu),
                c_cb, None,
            )
        else:
            ptr = self._lib.vidclean_remaster_handle(
                src_handle, seg_json,
                1 if enable_decomb else 0, 1 if enable_deblock else 0,
                int(target_bitrate_kbps), int(compute_gpu), int(prefer_storage_gpu),
            )
        res = self._take_json_ptr(ptr)
        if "error" in res:
            raise RuntimeError(f"GPU remaster failed: {res['error']}")
        return res

    def list_plugins(self, plugin_dir: str | None = None) -> list[dict[str, Any]]:
        """Discover all versioned GPU processor `.so` plugins."""
        if not self._lib:
            return []
        d_b = plugin_dir.encode("utf-8") if plugin_dir else None
        res = self._take_json_ptr(self._lib.vidclean_list_plugins(d_b))
        return res if isinstance(res, list) else []

    def validate_plugin_chain(self, plugin_chain: list[dict[str, Any]]) -> dict[str, Any]:
        """Validate compatibility and ordering of an ordered processor plugin chain."""
        if not self._lib:
            return {"valid": False, "errors": ["libvidclean_core.so unavailable"], "warnings": []}
        c_b = json.dumps(plugin_chain).encode("utf-8")
        res = self._take_json_ptr(self._lib.vidclean_validate_plugin_chain(c_b))
        return res if isinstance(res, dict) else {"valid": False, "errors": ["invalid_response"]}

    def remaster_chain_in_vram(
        self,
        video_path: str,
        keep_segments: list[tuple[float, float]],
        plugin_chain: list[dict[str, Any]],
        target_bitrate_kbps: int = 0,
        compute_gpu: int = 0,
        prefer_storage_gpu: int = -1,
        progress_cb: Callable[[int, int, float, float, float, str], None] | None = None,
        metadata: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """Execute an ordered chain of versioned GPU processor `.so` plugins purely in GPU VRAM."""
        info = self.ingest_file(video_path, prefer_storage_gpu=prefer_storage_gpu)
        src_handle = int(info["handle"])
        seg_json = json.dumps([[float(s), float(e)] for s, e in keep_segments]).encode("utf-8")

        # Auto-enrich `bug_removal` plugin step with cached full-res VRAM BUG hints (using any approved report as hints)
        # Auto-enrich `bug_removal` from instant SQLite/VRAM cache FIRST (<5ms, zero 60s preview stall!)
        size_bytes = int(info.get("size_bytes") or 0)
        effective_chain = []
        for step in plugin_chain:
            st_copy = dict(step)
            if st_copy.get("id") == "bug_removal":
                params = dict(st_copy.get("params") or {})
                if not params.get("bug_hints"):
                    try:
                        from .logo_detect import BUG_DETECT_LIB_VERSION, prepare_bug_hints_for_video
                        from .template_store import load_or_hydrate_stream_templates, make_stream_template_key
                        skey = make_stream_template_key(video_path, size_bytes, lib_version=BUG_DETECT_LIB_VERSION)
                        hints = load_or_hydrate_stream_templates(skey, template_kind="corner_bug", compute_gpu=compute_gpu)
                        if not hints and bool(params.get("learn_if_missing", True)):
                            hints = prepare_bug_hints_for_video(video_path, compute_gpu=compute_gpu)
                        if hints:
                            params["bug_hints"] = hints
                    except Exception:
                        pass
                st_copy["params"] = params
            elif st_copy.get("id") == "banner_removal":
                params = dict(st_copy.get("params") or {})
                if not params.get("banner_hints") and not params.get("bug_hints"):
                    try:
                        from .logo_detect import BUG_DETECT_LIB_VERSION
                        from .template_store import load_or_hydrate_stream_templates, make_stream_template_key
                        skey = make_stream_template_key(video_path, size_bytes, lib_version=BUG_DETECT_LIB_VERSION)
                        bhints = load_or_hydrate_stream_templates(skey, template_kind="banner_experimental", compute_gpu=compute_gpu)
                        if bhints:
                            params["banner_hints"] = bhints
                    except Exception:
                        pass
                st_copy["params"] = params
            effective_chain.append(st_copy)

        chain_json = json.dumps(effective_chain).encode("utf-8")
        meta_json = json.dumps(metadata).encode("utf-8") if metadata else None
        use_meta = bool(meta_json and hasattr(self._lib, "vidclean_remaster_handle_chain_meta"))
        if progress_cb is not None:
            def _cb(f: int, tot: int, fps: float, pts: float, dur: float, lbl: bytes, _ud: Any) -> None:
                try:
                    progress_cb(int(f), int(tot), float(fps), float(pts), float(dur), lbl.decode("utf-8", errors="ignore") if lbl else "")
                except Exception:
                    pass
            c_cb = VIDCLEAN_PROGRESS_CB(_cb)
            if use_meta:
                ptr = self._lib.vidclean_remaster_handle_chain_meta(
                    src_handle, seg_json, chain_json, meta_json,
                    int(target_bitrate_kbps), int(compute_gpu), int(prefer_storage_gpu),
                    c_cb, None,
                )
            else:
                ptr = self._lib.vidclean_remaster_handle_chain(
                    src_handle, seg_json, chain_json,
                    int(target_bitrate_kbps), int(compute_gpu), int(prefer_storage_gpu),
                    c_cb, None,
                )
        else:
            if use_meta:
                ptr = self._lib.vidclean_remaster_handle_chain_meta(
                    src_handle, seg_json, chain_json, meta_json,
                    int(target_bitrate_kbps), int(compute_gpu), int(prefer_storage_gpu),
                    VIDCLEAN_PROGRESS_CB(), None,
                )
            else:
                ptr = self._lib.vidclean_remaster_handle_chain(
                    src_handle, seg_json, chain_json,
                    int(target_bitrate_kbps), int(compute_gpu), int(prefer_storage_gpu),
                    VIDCLEAN_PROGRESS_CB(), None,
                )
        res = self._take_json_ptr(ptr)
        if "error" in res:
            raise RuntimeError(f"GPU plugin chain remaster failed: {res['error']}")
        return res

    def eval_chain_raw_vram(
        self,
        video_path: str,
        start_sec: float,
        duration_sec: float,
        plugin_chain: list[dict[str, Any]],
        compute_gpu: int = 0,
        max_stored_frames: int = 900,
    ) -> dict[str, Any]:
        """
        Zero-MP4 Test Bench evaluation: NVDEC -> CUDA Plugin Chain -> raw uncompressed NV12
        orig & proc buffers held directly in GPU VRAM (NO NVENC, NO libx264, 0-frame offset!).
        """
        if not self._lib or not hasattr(self._lib, "vidclean_eval_raw_vram"):
            raise RuntimeError("vidclean_eval_raw_vram is not available in libvidclean_core.so")
        info = self.ingest_file(video_path)
        src_handle = int(info["handle"])

        # Auto-enrich `bug_removal` from instant SQLite/VRAM cache FIRST (<5ms, zero 60s preview stall!)
        size_bytes = int(info.get("size_bytes") or 0)
        effective_chain = []
        for step in plugin_chain:
            st_copy = dict(step)
            if st_copy.get("id") == "bug_removal":
                params = dict(st_copy.get("params") or {})
                if not params.get("bug_hints"):
                    try:
                        from .logo_detect import BUG_DETECT_LIB_VERSION, prepare_bug_hints_for_video
                        from .template_store import load_or_hydrate_stream_templates, make_stream_template_key
                        skey = make_stream_template_key(video_path, size_bytes, lib_version=BUG_DETECT_LIB_VERSION)
                        hints = load_or_hydrate_stream_templates(skey, template_kind="corner_bug", compute_gpu=compute_gpu)
                        if not hints and bool(params.get("learn_if_missing", True)):
                            hints = prepare_bug_hints_for_video(video_path, compute_gpu=compute_gpu)
                        if hints:
                            params["bug_hints"] = hints
                    except Exception:
                        pass
                st_copy["params"] = params
            elif st_copy.get("id") == "banner_removal":
                params = dict(st_copy.get("params") or {})
                if not params.get("banner_hints") and not params.get("bug_hints"):
                    try:
                        from .logo_detect import BUG_DETECT_LIB_VERSION
                        from .template_store import load_or_hydrate_stream_templates, make_stream_template_key
                        skey = make_stream_template_key(video_path, size_bytes, lib_version=BUG_DETECT_LIB_VERSION)
                        bhints = load_or_hydrate_stream_templates(skey, template_kind="banner_experimental", compute_gpu=compute_gpu)
                        if bhints:
                            params["banner_hints"] = bhints
                    except Exception:
                        pass
                st_copy["params"] = params
            effective_chain.append(st_copy)

        chain_json = json.dumps(effective_chain).encode("utf-8")
        ptr = self._lib.vidclean_eval_raw_vram(
            ctypes.c_int64(src_handle),
            ctypes.c_double(float(start_sec)),
            ctypes.c_double(float(duration_sec)),
            chain_json,
            ctypes.c_int(int(compute_gpu)),
            ctypes.c_int(int(max_stored_frames)),
        )
        res = self._take_json_ptr(ptr)
        if "error" in res:
            raise RuntimeError(f"Raw VRAM evaluation failed: {res['error']}")
        return res

    def get_raw_eval_frame_bgr(
        self,
        raw_session_id: int,
        frame_idx: int,
        is_proc: bool,
        width: int,
        height: int,
    ):
        """Pull a single uncompressed frame straight from a GPU-VRAM RawEvalSession (<1.5 ms)."""
        if not self._lib or not hasattr(self._lib, "vidclean_eval_raw_get_frame_bgr"):
            return None
        import numpy as np
        buf = np.empty((height, width, 3), dtype=np.uint8)
        ok = self._lib.vidclean_eval_raw_get_frame_bgr(
            ctypes.c_int64(int(raw_session_id)),
            ctypes.c_int(int(frame_idx)),
            ctypes.c_int(1 if is_proc else 0),
            ctypes.c_int(int(width)),
            ctypes.c_int(int(height)),
            buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        )
        return buf if ok else None

    def release_raw_eval_session(self, raw_session_id: int) -> None:
        if self._lib and hasattr(self._lib, "vidclean_eval_raw_release"):
            self._lib.vidclean_eval_raw_release(ctypes.c_int64(int(raw_session_id)))

    def release_all_vram(self, keep_live_streams: bool = False) -> dict[str, Any]:
        """
        Free GPU VRAM buffers (ingested source videos, raw Lab eval sessions, and optionally
        live master download streams) across all GPUs.
        """
        released_sources = 0
        released_streams = 0
        if not self._lib:
            return {"released_sources": 0, "released_streams": 0}

        if not keep_live_streams:
            with self._lock:
                released_sources = len(self._handles)
                released_streams = len(self._live_master_streams)
                self._handles.clear()
                self._handle_meta.clear()
                self._live_master_streams.clear()
            if hasattr(self._lib, "vidclean_release_all_vram"):
                self._lib.vidclean_release_all_vram()
            else:
                if hasattr(self._lib, "vidclean_eval_raw_release_all"):
                    self._lib.vidclean_eval_raw_release_all()
        else:
            # Release all raw eval sessions + all ingested source files, keeping only active remote master streams
            if hasattr(self._lib, "vidclean_eval_raw_release_all"):
                self._lib.vidclean_eval_raw_release_all()
            with self._lock:
                live_handles = {int(v["handle"]) for v in self._live_master_streams.values() if v.get("handle")}
                to_drop = [(p, h) for p, h in list(self._handles.items()) if int(h) not in live_handles]
                for p, h in to_drop:
                    self._handles.pop(p, None)
                    self._handle_meta.pop(int(h), None)
            for _, h in to_drop:
                try:
                    self._lib.vidclean_release_buffer(int(h))
                    released_sources += 1
                except Exception:
                    pass

        try:
            from . import testbench_miner
            testbench_miner._RAW_VRAM_SESSIONS.clear()
            testbench_miner._RAW_VRAM_ORDER.clear()
            testbench_miner._VRAM_EVAL_SESSIONS.clear()
            testbench_miner._VRAM_EVAL_ORDER.clear()
        except Exception:
            pass

        import gc
        gc.collect()
        return {"released_sources": released_sources, "released_streams": released_streams}

    def scan_syntax_from_vram(self, video_path: str, prefer_storage_gpu: int = -1) -> dict[str, Any]:
        """Run zero-disk C++ bitstream syntax + PTS gap scan + deterministic stream_uid from VRAM."""
        if not self._lib or not hasattr(self._lib, "vidclean_scan_syntax_handle"):
            raise RuntimeError("vidclean_scan_syntax_handle is not available in libvidclean_core.so")
        info = self.ingest_file(video_path, prefer_storage_gpu=prefer_storage_gpu)
        handle = int(info["handle"])
        res = self._take_json_ptr(self._lib.vidclean_scan_syntax_handle(ctypes.c_int64(handle)))
        if "error" in res:
            raise RuntimeError(f"Syntax scan failed: {res['error']}")
        return res

    def extract_frame_jpeg(
        self,
        video_path: str,
        ts_sec: float,
        width: int = 640,
        height: int = 360,
        quality: int = 85,
        ingest_if_missing: bool = False,
        compute_gpu: int = 0,
    ) -> bytes | None:
        """Decode a single resized JPEG preview frame directly from GPU VRAM (~15 ms, zero ffmpeg subprocesses!)."""
        if not self._lib:
            return None
        canon = self._canon_path(video_path)
        with self._lock:
            handle = self._handles.get(canon)
        if handle is None:
            if not ingest_if_missing:
                return None
            info = self.ingest_file(canon)
            handle = int(info["handle"])
        frames = self.extract_video_bgr24(
            handle, max(0.0, float(ts_sec)), duration_sec=0.25, target_fps=10.0,
            width=width, height=height, compute_gpu=compute_gpu,
        )
        if frames is None or len(frames) == 0:
            return None
        import cv2
        ok, enc = cv2.imencode(".jpg", frames[0], [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
        return bytes(enc) if ok else None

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

    def get_handle_info(self, handle: int) -> dict[str, Any]:
        if not self._lib or handle <= 0:
            return {}
        return self._take_json_ptr(self._lib.vidclean_get_buffer_info(ctypes.c_int64(int(handle))))

    def iter_handle_chunks(self, handle: int, chunk_size: int = 4 * 1024 * 1024):
        """Stream bytes directly from a VRAM/RAM TieredMemoryBuffer handle with zero disk touches."""
        if not self._lib or handle <= 0 or not hasattr(self._lib, "vidclean_read_buffer_at"):
            return
        info = self.get_handle_info(handle)
        total_size = int(info.get("size_bytes") or 0)
        if total_size <= 0:
            return
        buf = (ctypes.c_uint8 * chunk_size)()
        offset = 0
        while offset < total_size:
            to_read = min(chunk_size, total_size - offset)
            got = int(self._lib.vidclean_read_buffer_at(
                ctypes.c_int64(int(handle)),
                ctypes.c_int64(offset),
                buf,
                ctypes.c_int64(to_read),
            ))
            if got <= 0:
                break
            yield bytes(memoryview(buf)[:got])
            offset += got

    # In-process registry of live VRAM master handles for zero-disk remote streaming
    _live_streams: dict[str, dict[str, Any]] = {}
    _live_streams_lock = threading.Lock()

    def register_live_master_stream(
        self, group_id: str, handle: int, filename: str, size_bytes: int
    ) -> None:
        old_handle: int | None = None
        with self._live_streams_lock:
            prev = self._live_streams.get(group_id)
            if prev and int(prev.get("handle", 0)) != int(handle):
                old_handle = int(prev["handle"])
            self._live_streams[group_id] = {
                "handle": int(handle),
                "filename": filename,
                "size_bytes": int(size_bytes),
            }
        if old_handle and old_handle > 0:
            self.release_handle(old_handle)

    def get_live_master_stream(self, group_id: str) -> dict[str, Any] | None:
        with self._live_streams_lock:
            entry = self._live_streams.get(group_id)
            return dict(entry) if entry else None

    def release_live_master_stream(self, group_id: str) -> None:
        old_handle: int | None = None
        with self._live_streams_lock:
            prev = self._live_streams.pop(group_id, None)
            if prev:
                old_handle = int(prev.get("handle", 0))
        if old_handle and old_handle > 0:
            self.release_handle(old_handle)

    def scan_banner_hint_vram(
        self,
        handle: int,
        start_sec: float,
        duration_sec: float,
        out_dir: str,
        compute_gpu: int = 0,
    ) -> dict[str, Any]:
        """Run GPU-VRAM Edge-Rail Transient Banner Scanner on a resident handle."""
        if not self._lib or not hasattr(self._lib, "vidclean_scan_banner_hint_handle"):
            return {"found": False, "error": "unavailable"}
        ptr = self._lib.vidclean_scan_banner_hint_handle(
            ctypes.c_int64(int(handle)),
            ctypes.c_double(float(start_sec)),
            ctypes.c_double(float(duration_sec)),
            str(out_dir).encode("utf-8"),
            ctypes.c_int(int(compute_gpu)),
        )
        return self._take_json_ptr(ptr)

    def scan_movie_banners_vram(
        self,
        handle: int,
        keep_segments: list[tuple[float, float]] | list[list[float]] | None,
        out_dir: str,
        compute_gpu: int = 0,
        max_candidates: int = 12,
    ) -> dict[str, Any]:
        """Sweep a full movie's kept show segments on GPU 0 and extract all verified banner hints."""
        if not self._lib or not hasattr(self._lib, "vidclean_scan_movie_banners_handle"):
            return {"found_count": 0, "banners": [], "error": "unavailable"}
        segs_json = json.dumps([[float(a), float(b)] for a, b in (keep_segments or [])]).encode("utf-8")
        ptr = self._lib.vidclean_scan_movie_banners_handle(
            ctypes.c_int64(int(handle)),
            segs_json,
            str(out_dir).encode("utf-8"),
            ctypes.c_int(int(compute_gpu)),
            ctypes.c_int(int(max_candidates)),
        )
        return self._take_json_ptr(ptr)

    def get_live_remaster_frame_jpeg(
        self, width: int = 960, height: int = 540, quality: int = 86
    ) -> tuple[bytes, float] | None:
        return self.get_live_remaster_tap_frame_jpeg(-1, width=width, height=height, quality=quality)

    def get_live_remaster_taps(self) -> dict[str, Any]:
        """List all available live taps (Tap 0: Source .. Tap N: Final) during active GPU mastering."""
        if not self._lib or not hasattr(self._lib, "vidclean_get_live_remaster_taps_json"):
            return {"valid": False, "pts_sec": 0.0, "taps": []}
        return self._take_json_ptr(self._lib.vidclean_get_live_remaster_taps_json())

    def get_live_remaster_tap_frame_bgr(
        self, tap_idx: int = -1, width: int = 960, height: int = 540
    ) -> tuple[Any, float] | None:
        """Return `(bgr_ndarray, proc_pts_sec)` for ANY live mastering tap (`0=Source .. N=Final, -1=Final`)."""
        if not self._lib or not hasattr(self._lib, "vidclean_get_live_remaster_tap_frame_bgr"):
            return None
        import numpy as np

        buf = np.empty((height, width, 3), dtype=np.uint8)
        pts = ctypes.c_double(0.0)
        ok = int(self._lib.vidclean_get_live_remaster_tap_frame_bgr(
            ctypes.c_int(int(tap_idx)),
            buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.c_int(width),
            ctypes.c_int(height),
            ctypes.byref(pts),
        ))
        return (buf, float(pts.value)) if ok else None

    def get_live_remaster_tap_frame_jpeg(
        self, tap_idx: int = -1, width: int = 960, height: int = 540, quality: int = 86
    ) -> tuple[bytes, float] | None:
        res = self.get_live_remaster_tap_frame_bgr(tap_idx, width=width, height=height)
        if res is None:
            return None
        import cv2
        buf, pts = res
        enc_ok, enc = cv2.imencode(".jpg", buf, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
        return (bytes(enc), pts) if enc_ok else None

    def get_raw_eval_tap_frame_bgr(
        self,
        raw_session_id: int,
        tap_idx: int,
        frame_idx: int,
        width: int = 960,
        height: int = 540,
    ) -> Any | None:
        """Pull uncompressed frame from ANY pipeline tap (0=Source .. N=Final, -1=Final) in GPU VRAM!"""
        if not self._lib or not hasattr(self._lib, "vidclean_eval_raw_get_tap_frame_bgr"):
            return None
        import numpy as np

        buf = np.empty((height, width, 3), dtype=np.uint8)
        ok = int(self._lib.vidclean_eval_raw_get_tap_frame_bgr(
            ctypes.c_int64(int(raw_session_id)),
            ctypes.c_int(int(tap_idx)),
            ctypes.c_int(int(frame_idx)),
            ctypes.c_int(int(width)),
            ctypes.c_int(int(height)),
            buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        ))
        return buf if ok else None

    def release_all_live_master_streams(self, keep_group_ids: set[str] | None = None) -> int:
        """Release all live VRAM master stream handles not in `keep_group_ids`."""
        keep = keep_group_ids or set()
        to_release: list[int] = []
        with self._live_streams_lock:
            for gid in list(self._live_streams.keys()):
                if gid not in keep:
                    prev = self._live_streams.pop(gid, None)
                    if prev and int(prev.get("handle", 0)) > 0:
                        to_release.append(int(prev["handle"]))
        for h in to_release:
            self.release_handle(h)
        return len(to_release)

    # ------------------------------------------------------------------
    # VidClean V2: VRAM Blob Pool, Buffer Telemetry & SemVer Audit
    # ------------------------------------------------------------------
    def list_resident_buffers(self) -> dict[str, Any]:
        if not self._lib or not hasattr(self._lib, "vidclean_list_buffers_json"):
            return {"count": 0, "total_vram_bytes": 0, "total_ram_bytes": 0, "buffers": []}
        return self._take_json_ptr(self._lib.vidclean_list_buffers_json())

    def audit_plugin_semver(self) -> dict[str, Any]:
        if not self._lib or not hasattr(self._lib, "vidclean_audit_plugin_semver"):
            return {"ok": True, "checked_pairs": 0, "total_plugins": 0, "violations": []}
        return self._take_json_ptr(self._lib.vidclean_audit_plugin_semver())

    def vram_blob_put(
        self,
        key: str,
        raw_bytes: bytes | bytearray | memoryview,
        *,
        width: int = 0,
        height: int = 0,
        stride: int = 0,
        dtype: int = 0,
        device_id: int = 0,
    ) -> bool:
        if not self._lib or not hasattr(self._lib, "vidclean_vram_blob_put") or not raw_bytes:
            return False
        b = bytes(raw_bytes)
        arr = (ctypes.c_uint8 * len(b)).from_buffer_copy(b)
        return bool(self._lib.vidclean_vram_blob_put(
            key.encode("utf-8"),
            arr,
            ctypes.c_size_t(len(b)),
            ctypes.c_int(int(width)),
            ctypes.c_int(int(height)),
            ctypes.c_int(int(stride)),
            ctypes.c_int(int(dtype)),
            ctypes.c_int(int(device_id)),
        ))

    def vram_blob_has(self, key: str, device_id: int = -1) -> bool:
        if not self._lib or not hasattr(self._lib, "vidclean_vram_blob_has"):
            return False
        return bool(self._lib.vidclean_vram_blob_has(key.encode("utf-8"), ctypes.c_int(int(device_id))))

    def vram_blob_read(self, key: str, device_id: int = -1) -> bytes | None:
        if not self._lib or not hasattr(self._lib, "vidclean_vram_blob_read"):
            return None
        kb = key.encode("utf-8")
        sz = int(self._lib.vidclean_vram_blob_read(kb, ctypes.c_int(int(device_id)), None, ctypes.c_size_t(0)))
        if sz <= 0:
            return None
        buf = (ctypes.c_uint8 * sz)()
        got = int(self._lib.vidclean_vram_blob_read(kb, ctypes.c_int(int(device_id)), buf, ctypes.c_size_t(sz)))
        if got != sz:
            return None
        return bytes(memoryview(buf))

    def learn_corner_templates_vram(
        self,
        handle: int,
        stream_key: str,
        approved_boxes: list[tuple[int, int, int, int]] | None = None,
        compute_gpu: int = 0,
        num_samples: int = 48,
    ) -> dict[str, Any]:
        """Run fast GPU CUDA corner BUG template learner directly on a VRAM-resident stream."""
        if not self._lib or not hasattr(self._lib, "vidclean_learn_corner_templates_vram"):
            return {"ok": False, "error": "unavailable"}
        boxes_json = json.dumps([[int(a), int(b), int(c), int(d)] for a, b, c, d in (approved_boxes or [])]).encode("utf-8")
        ptr = self._lib.vidclean_learn_corner_templates_vram(
            ctypes.c_int64(int(handle)),
            str(stream_key).encode("utf-8"),
            boxes_json,
            ctypes.c_int(int(compute_gpu)),
            ctypes.c_int(int(num_samples)),
        )
        return self._take_json_ptr(ptr)

    def vram_blob_delete(self, key: str) -> bool:
        if not self._lib or not hasattr(self._lib, "vidclean_vram_blob_delete"):
            return False
        return bool(self._lib.vidclean_vram_blob_delete(key.encode("utf-8")))

    def vram_blob_clear_prefix(self, prefix: str) -> int:
        if not self._lib or not hasattr(self._lib, "vidclean_vram_blob_clear_prefix"):
            return 0
        return int(self._lib.vidclean_vram_blob_clear_prefix(prefix.encode("utf-8")))

    def vram_blob_list(self) -> dict[str, Any]:
        if not self._lib or not hasattr(self._lib, "vidclean_vram_blob_list_json"):
            return {"count": 0, "total_bytes": 0, "blobs": []}
        return self._take_json_ptr(self._lib.vidclean_vram_blob_list_json())
