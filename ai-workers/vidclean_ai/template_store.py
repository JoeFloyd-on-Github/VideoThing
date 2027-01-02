"""
Zero-Disk Stream Template Store (SQLite BLOBs <-> GPU VRAM Blob Pool <-> RAM memfd).

Replaces all `/tmp/vidclean_bug_priors/*.bin` disk sidecars:
  - Canonical persistence lives as zlib-compressed BLOBs in SQLite `stream_templates`.
  - GPU ABI v2 plugins read immutable templates zero-copy directly from GPU VRAM (`vram_blob_put`).
  - Legacy ABI v1 plugins that call `fopen(mask_path)` receive Linux `memfd_create` RAM-only
    `/proc/<pid>/fd/<n>` paths held in a bounded in-process LRU cache — ZERO disk writes!
"""

from __future__ import annotations

import hashlib
import os
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any

from .db import VidCleanDB
from .gpu_store import GpuVideoStore

VC_BLOB_U8 = 1
VC_BLOB_F32 = 2


class _MemfdCache:
    """Bounded thread-safe LRU cache of Linux RAM-only memfd file descriptors (zero disk I/O)."""

    def __init__(self, max_entries: int = 256) -> None:
        self._lock = threading.Lock()
        self._max = max_entries
        self._fds: OrderedDict[str, tuple[int, str]] = OrderedDict()

    def materialize(self, key: str, data: bytes) -> str:
        with self._lock:
            existing = self._fds.get(key)
            if existing is not None:
                fd, path = existing
                self._fds.move_to_end(key)
                # Ensure file offset is rewound & bytes match length
                try:
                    if os.fstat(fd).st_size == len(data):
                        return path
                except OSError:
                    pass
                self._close_key_locked(key)

            fd = os.memfd_create(f"vc_{hashlib.sha1(key.encode()).hexdigest()[:12]}", 0)
            try:
                view = memoryview(data)
                written = 0
                while written < len(view):
                    n = os.write(fd, view[written:])
                    if n <= 0:
                        break
                    written += n
                os.lseek(fd, 0, os.SEEK_SET)
            except Exception:
                os.close(fd)
                raise

            path = f"/proc/{os.getpid()}/fd/{fd}"
            self._fds[key] = (fd, path)
            while len(self._fds) > self._max:
                old_k, (old_fd, _) = self._fds.popitem(last=False)
                try:
                    os.close(old_fd)
                except OSError:
                    pass
            return path

    def _close_key_locked(self, key: str) -> None:
        val = self._fds.pop(key, None)
        if val is not None:
            try:
                os.close(val[0])
            except OSError:
                pass

    def clear_prefix(self, prefix: str) -> int:
        removed = 0
        with self._lock:
            for k in [k for k in self._fds if k.startswith(prefix)]:
                self._close_key_locked(k)
                removed += 1
        return removed


_MEMFD_CACHE = _MemfdCache(max_entries=384)


def make_stream_template_key(
    video_path: str,
    size_bytes: int,
    approved_boxes: list[tuple[int, int, int, int]] | None = None,
    lib_version: str = "1.2.0",
) -> str:
    canon = str(video_path)
    if not canon.startswith("/proc/"):
        try:
            canon = str(Path(canon).resolve())
        except Exception:
            pass
    raw = f"tpl_v2|lib{lib_version}|{canon}|{int(size_bytes)}|{approved_boxes or []}"
    return "stpl_" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def hydrate_templates_to_vram_and_memfd(
    stream_key: str,
    templates: list[dict[str, Any]],
    *,
    compute_gpu: int = 0,
    upload_vram: bool = True,
) -> list[dict[str, Any]]:
    """
    Given template dicts containing raw bytes (`mask_bytes`, `gx_bytes`, `gy_bytes`,
    optional `s_bytes`, `cy_bytes`), upload them to GPU VRAM (ABI v2) AND materialize
    RAM-only `/proc/<pid>/fd/<n>` memfd paths (ABI v1) so NO files ever touch `/tmp`.
    Returns clean JSON-serializable hint dicts ready for `bug_removal` / `comdetect`.
    """
    store = GpuVideoStore.instance()
    hydrated: list[dict[str, Any]] = []

    field_specs = (
        ("mask_bytes", "mask_path", "mask_vram_key", VC_BLOB_U8, 1),
        ("gx_bytes", "gx_path", "gx_vram_key", VC_BLOB_F32, 4),
        ("gy_bytes", "gy_path", "gy_vram_key", VC_BLOB_F32, 4),
        ("s_bytes", "s_path", "s_vram_key", VC_BLOB_F32, 4),
        ("cy_bytes", "cy_path", "cy_vram_key", VC_BLOB_F32, 4),
    )

    for idx, tpl in enumerate(templates):
        w = int(tpl.get("w", 0))
        h = int(tpl.get("h", 0))
        t_idx = int(tpl.get("template_index", idx))
        out: dict[str, Any] = {
            "x": int(tpl.get("x", 0)),
            "y": int(tpl.get("y", 0)),
            "w": w,
            "h": h,
            "alpha": round(float(tpl.get("alpha", 0.65)), 3),
            "deblendable": int(tpl.get("deblendable", 0)),
            "lib_version": str(tpl.get("lib_version") or tpl.get("detector_version") or "1.2.0"),
            "coverage_frac": round(float(tpl.get("coverage_frac", 0.0)), 3),
            "template_kind": str(tpl.get("template_kind") or ("banner_experimental" if tpl.get("role") == "banner" else "corner_bug")),
            "stream_key": stream_key,
            "template_index": t_idx,
            "storage_mode": "vram+memfd",
        }
        if tpl.get("role"):
            out["role"] = tpl["role"]
        if tpl.get("peak_sec") is not None:
            out["peak_sec"] = tpl["peak_sec"]
        if tpl.get("start_sec") is not None:
            out["start_sec"] = tpl["start_sec"]
        if tpl.get("end_sec") is not None:
            out["end_sec"] = tpl["end_sec"]

        has_core = True
        for bkey, pkey, vkey, dtype, bpp in field_specs:
            raw = tpl.get(bkey)
            if not raw and tpl.get(pkey) and Path(str(tpl[pkey])).exists():
                try:
                    raw = Path(str(tpl[pkey])).read_bytes()
                except Exception:
                    raw = None
            if not raw:
                if bkey in ("mask_bytes", "gx_bytes", "gy_bytes"):
                    has_core = False
                continue

            blob_key = f"tpl:{stream_key}:{t_idx}:{bkey[:-6]}"
            out[vkey] = blob_key
            if upload_vram and store.available:
                if not store.vram_blob_has(blob_key, device_id=compute_gpu):
                    store.vram_blob_put(
                        blob_key,
                        raw,
                        width=w,
                        height=h,
                        stride=w * bpp,
                        dtype=dtype,
                        device_id=compute_gpu,
                    )
            # Zero-disk RAM memfd for backwards compatibility with ABI v1 `.so` plugins
            out[pkey] = _MEMFD_CACHE.materialize(blob_key, raw)

        if has_core:
            hydrated.append(out)
    return hydrated


def load_or_hydrate_stream_templates(
    stream_key: str,
    *,
    db: VidCleanDB | None = None,
    template_kind: str | None = "corner_bug",
    detector_version: str | None = None,
    compute_gpu: int = 0,
) -> list[dict[str, Any]]:
    """Load approved templates from SQLite BLOBs and hydrate into VRAM + RAM memfd."""
    _db = db or VidCleanDB()
    rows = _db.load_stream_templates(
        stream_key,
        approved_only=True,
        template_kind=template_kind,
        detector_version=detector_version,
        include_blobs=True,
    )
    if not rows:
        return []
    return hydrate_templates_to_vram_and_memfd(stream_key, rows, compute_gpu=compute_gpu)


def save_and_hydrate_stream_templates(
    stream_key: str,
    detector_version: str,
    raw_templates: list[dict[str, Any]],
    *,
    db: VidCleanDB | None = None,
    template_kind: str | None = "corner_bug",
    compute_gpu: int = 0,
) -> list[dict[str, Any]]:
    """Persist templates as SQLite BLOBs (preserving user rejections) and hydrate into VRAM + memfd."""
    _db = db or VidCleanDB()
    _db.save_stream_templates(
        stream_key,
        detector_version,
        raw_templates,
        template_kind=template_kind,
    )
    return load_or_hydrate_stream_templates(
        stream_key,
        db=_db,
        template_kind=template_kind,
        detector_version=detector_version,
        compute_gpu=compute_gpu,
    )
