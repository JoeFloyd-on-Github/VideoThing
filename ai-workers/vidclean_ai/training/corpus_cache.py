"""
Local SSD Training Corpus Cache with automatic 80% free-disk budget & LRU eviction.

Minimizes network/SMB reads from /mnt/RAID by staging actively used movies once into a
local corpus directory (`data/ai_training/corpus_cache/`), reusing them across BUG/Banner
mining, Commercial timeline extraction, and Reprocess runs, and automatically evicting
least-recently-used staged files whenever cache usage would exceed `max_free_pct` (default 80%)
of available disk space.
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import threading
import time
from pathlib import Path
from typing import Any, Callable

StopFn = Callable[[], bool]
LogFn = Callable[[str], None]


def _safe_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_")[:64] or "video"


class LocalCorpusCache:
    """Thread-safe local disk cache for staging RAID training movies within an 80% free-disk cap."""

    def __init__(self, cache_dir: Path, max_free_pct: float = 0.80) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.max_free_pct = max(0.10, min(0.85, float(max_free_pct)))
        self._lock = threading.Lock()
        self._raid_copies = 0
        self._cache_hits = 0
        self._evictions = 0

    def _is_remote_or_raid(self, path: Path) -> bool:
        s = str(path)
        return s.startswith("/mnt/") or s.startswith("/media/") or s.startswith("//")

    def _cached_entries(self) -> list[tuple[Path, int, float]]:
        """Return [(path, size_bytes, mtime)] for all completed cached video files."""
        entries: list[tuple[Path, int, float]] = []
        if not self.cache_dir.exists():
            return entries
        for p in self.cache_dir.iterdir():
            if not p.is_file() or p.name.endswith(".part") or p.name.startswith("."):
                continue
            try:
                st = p.stat()
                entries.append((p, int(st.st_size), float(st.st_mtime)))
            except OSError:
                continue
        return entries

    def compute_budget_bytes(self) -> tuple[int, int, int]:
        """
        Return `(budget_bytes, cache_used_bytes, disk_free_bytes)`.
        Budget = `max_free_pct` (default 80%) of `(disk_free_bytes + cache_used_bytes)`,
        guaranteeing at least `(1 - max_free_pct)` (20%) of available space stays free!
        """
        entries = self._cached_entries()
        cache_used = sum(sz for _, sz, _ in entries)
        usage = shutil.disk_usage(self.cache_dir)
        disk_free = int(usage.free)
        pool = disk_free + cache_used
        budget = int(pool * self.max_free_pct)
        return budget, cache_used, disk_free

    def _evict_for_need(self, need_bytes: int, log_cb: LogFn | None = None) -> bool:
        """Evict least-recently-used cached files until `need_bytes` fits within the 80% budget."""
        budget, cache_used, _ = self.compute_budget_bytes()
        if need_bytes > budget:
            return False
        if cache_used + need_bytes <= budget:
            return True
        entries = sorted(self._cached_entries(), key=lambda e: e[2])  # oldest mtime first (LRU)
        for p, sz, _ in entries:
            if cache_used + need_bytes <= budget:
                break
            try:
                p.unlink(missing_ok=True)
                cache_used -= sz
                self._evictions += 1
                if log_cb:
                    log_cb(f"[corpus_cache] Evicted LRU staged file {p.name} ({sz / (1024**3):.2f} GB)")
            except OSError:
                continue
        return (cache_used + need_bytes) <= budget

    def ensure_local(
        self,
        src_path: str,
        stop_cb: StopFn | None = None,
        log_cb: LogFn | None = None,
    ) -> str:
        """
        Return a local path for `src_path`.
        - If `src_path` is already on local disk (not /mnt/), returns `src_path` directly.
        - If `src_path` is on /mnt/RAID:
            * Returns existing cached copy immediately if present with matching size (0 RAID reads).
            * Otherwise evicts LRU files to stay <= 80% free-disk cap and copies sequentially
              in 4 MB chunks (cooperatively honoring `stop_cb`).
        """
        src = Path(src_path)
        if not src.exists():
            return src_path
        if not self._is_remote_or_raid(src):
            return src_path

        try:
            src_size = int(src.stat().st_size)
        except OSError:
            return src_path

        cid = hashlib.sha1(str(src).encode("utf-8")).hexdigest()[:12]
        dst = self.cache_dir / f"{cid}_{_safe_name(src.stem)}{src.suffix.lower()}"

        with self._lock:
            if dst.exists():
                try:
                    if dst.stat().st_size == src_size:
                        os.utime(dst, None)  # refresh LRU timestamp
                        self._cache_hits += 1
                        return str(dst)
                except OSError:
                    pass

            if not self._evict_for_need(src_size, log_cb=log_cb):
                if log_cb:
                    log_cb(f"[corpus_cache] File {src.name} ({src_size / (1024**3):.2f} GB) exceeds 80% local disk budget; reading from source.")
                return src_path

        # Sequential chunked copy outside lock so status polls never block
        part = dst.with_suffix(dst.suffix + ".part")
        if log_cb:
            log_cb(f"[corpus_cache] Staging {src.name} ({src_size / (1024**3):.2f} GB) from RAID -> local SSD...")
        t0 = time.time()
        try:
            with open(src, "rb") as fin, open(part, "wb") as fout:
                while True:
                    if stop_cb and stop_cb():
                        part.unlink(missing_ok=True)
                        return src_path
                    buf = fin.read(4 * 1024 * 1024)
                    if not buf:
                        break
                    fout.write(buf)
            part.replace(dst)
            with self._lock:
                self._raid_copies += 1
            if log_cb:
                dt = max(0.01, time.time() - t0)
                mbps = (src_size / (1024 * 1024)) / dt
                log_cb(f"[corpus_cache] Staged {dst.name} in {dt:.1f}s ({mbps:.0f} MB/s)")
            return str(dst)
        except Exception as e:
            part.unlink(missing_ok=True)
            if log_cb:
                log_cb(f"[corpus_cache] Copy failed for {src.name} ({e}); falling back to source.")
            return src_path

    def clear(self) -> int:
        """Delete all staged video files in the local corpus cache. Returns count removed."""
        removed = 0
        with self._lock:
            for p in list(self.cache_dir.iterdir()):
                if p.is_file():
                    try:
                        p.unlink(missing_ok=True)
                        removed += 1
                    except OSError:
                        pass
        return removed

    def get_stats(self) -> dict[str, Any]:
        with self._lock:
            entries = self._cached_entries()
            budget, cache_used, disk_free = self.compute_budget_bytes()
            return {
                "cache_dir": str(self.cache_dir),
                "max_free_pct": round(self.max_free_pct * 100.0, 1),
                "cached_files": len(entries),
                "cache_used_gb": round(cache_used / (1024**3), 2),
                "budget_gb": round(budget / (1024**3), 2),
                "disk_free_gb": round(disk_free / (1024**3), 2),
                "raid_copies": self._raid_copies,
                "cache_hits": self._cache_hits,
                "evictions": self._evictions,
            }
