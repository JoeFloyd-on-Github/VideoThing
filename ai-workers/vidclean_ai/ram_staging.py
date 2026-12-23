"""
RAM-First Video Staging Utilities (`memfd_create` + `mmap` & `/dev/shm` tmpfs).

Ensures intermediate video files, frames, and buffers stay strictly in System RAM
(or GPU VRAM) between pipeline stages — never touching SSD disk until the single
final output master is materialized.

Two primitives:
  1. `RamFdBuffer`: Allocates an anonymous RAM-backed file descriptor via Linux
     `os.memfd_create` (with `mmap` access and `/proc/self/fd/<fd>` path for
     third-party CLI tools like `ffmpeg` / `vidclean-core` that require a seekable FD).
  2. `RamWorkspace`: Per-group tmpfs staging directory under `/dev/shm/vidclean/<group_id>`
     with automatic free-RAM checking, atomic final persistence to disk, and guaranteed cleanup.
"""

from __future__ import annotations

import mmap
import os
import shutil
from pathlib import Path
from typing import Any


_SHM_BASE = Path(os.environ.get("VIDCLEAN_RAM_DIR", "/dev/shm/vidclean"))


class RamFdBuffer:
    """
    Anonymous RAM-backed file descriptor using `os.memfd_create` + `mmap`.
    Allows passing a real seekable file descriptor (`/proc/self/fd/<fd>`) to
    third-party tools (`ffmpeg`, `vidclean-core`) with zero disk I/O.
    """

    def __init__(self, name: str = "vidclean_buf") -> None:
        if not hasattr(os, "memfd_create"):
            raise RuntimeError("os.memfd_create is not available on this OS")
        # MFD_CLOEXEC=0 so child subprocesses passed `pass_fds=(self.fd,)` can access `/proc/self/fd/<fd>`
        self.fd: int = os.memfd_create(name, 0)
        self.name = name
        self._closed = False

    @property
    def proc_path(self) -> str:
        """Seekable path valid inside any child process that inherits `self.fd` via `pass_fds`."""
        return f"/proc/self/fd/{self.fd}"

    def size(self) -> int:
        return os.fstat(self.fd).st_size

    def read_bytes(self) -> bytes:
        sz = self.size()
        if sz == 0:
            return b""
        with mmap.mmap(self.fd, sz, access=mmap.ACCESS_READ) as mm:
            return mm[:]

    def write_bytes(self, data: bytes) -> None:
        os.ftruncate(self.fd, len(data))
        if data:
            with mmap.mmap(self.fd, len(data), access=mmap.ACCESS_WRITE) as mm:
                mm[:] = data

    def persist_to_disk(self, dest_path: str | Path) -> Path:
        """Flush the RAM-backed buffer once to final disk destination."""
        dst = Path(dest_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        sz = self.size()
        os.lseek(self.fd, 0, os.SEEK_SET)
        with open(dst, "wb") as out_f:
            if sz > 0:
                with mmap.mmap(self.fd, sz, access=mmap.ACCESS_READ) as mm:
                    out_f.write(mm)
        return dst

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            try:
                os.close(self.fd)
            except OSError:
                pass

    def __enter__(self) -> "RamFdBuffer":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()


def shm_free_bytes() -> int:
    """Return free bytes available in `/dev/shm` (tmpfs RAM filesystem), or 0 if unavailable."""
    try:
        shm_root = _SHM_BASE.parent if _SHM_BASE.parent.exists() else Path("/dev/shm")
        if not shm_root.exists():
            return 0
        st = os.statvfs(str(shm_root))
        return int(st.f_bavail * st.f_frsize)
    except Exception:
        return 0


class RamWorkspace:
    """
    In-RAM (`/dev/shm/vidclean/<group_id>`) staging workspace for intermediate video files.
    Automatically checks available tmpfs RAM before staging; falls back to `disk_fallback_dir`
    only if the estimated video size would exceed safe `/dev/shm` headroom.
    """

    def __init__(
        self,
        group_id: str,
        disk_fallback_dir: Path,
        estimated_bytes: int = 0,
        min_headroom_bytes: int = 1_500_000_000,  # Keep >= 1.5 GB free in /dev/shm
    ) -> None:
        self.group_id = group_id
        self.disk_fallback_dir = Path(disk_fallback_dir)
        free_ram = shm_free_bytes()
        needed = max(estimated_bytes, 256_000_000) + min_headroom_bytes
        self.in_ram: bool = free_ram >= needed
        if self.in_ram:
            self.root = _SHM_BASE / group_id
            self.root.mkdir(parents=True, exist_ok=True)
        else:
            self.root = self.disk_fallback_dir

    def path(self, filename: str) -> Path:
        return self.root / filename

    def persist_final(self, ram_file: Path, final_disk_path: Path) -> Path:
        """
        Write the final finished output from RAM to disk ONCE, then immediately free the RAM copy.
        If `ram_file` is already `final_disk_path` (fallback mode), this is a no-op.
        """
        final_disk_path.parent.mkdir(parents=True, exist_ok=True)
        if ram_file.resolve() == final_disk_path.resolve():
            return final_disk_path
        tmp_dst = final_disk_path.with_suffix(final_disk_path.suffix + ".tmp")
        shutil.copyfile(str(ram_file), str(tmp_dst))
        tmp_dst.replace(final_disk_path)
        ram_file.unlink(missing_ok=True)
        return final_disk_path

    def cleanup(self) -> None:
        if self.in_ram and self.root.exists() and str(self.root).startswith(str(_SHM_BASE)):
            shutil.rmtree(self.root, ignore_errors=True)

    def __enter__(self) -> "RamWorkspace":
        return self

    def __exit__(self, *args: Any) -> None:
        self.cleanup()


def cleanup_group_ram(group_id: str) -> None:
    """Purge any `/dev/shm/vidclean/<group_id>` staging directory immediately (e.g. on cancel/delete)."""
    target = _SHM_BASE / group_id
    if target.exists() and str(target).startswith(str(_SHM_BASE)):
        shutil.rmtree(target, ignore_errors=True)
