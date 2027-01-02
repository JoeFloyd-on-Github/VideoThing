"""
Portable Cutsheet Export/Import & Co-Located Output Placement (M3).

Rules:
- Local `data/` is strictly a scratchpad + SQLite DB.
- Original input file `<dir>/<stem><ext>` is NEVER modified, renamed, or deleted.
- Final remastered output is placed in the EXACT SAME DIRECTORY as the input file with a postfix:
    `<dir>/<stem>_vidclean<ext>`
- A portable JSON cutsheet `<dir>/<stem>.vidclean.cutsheet.json` is saved alongside the input file
  so commercial removal can be re-edited and redone later without re-scanning.
"""

from __future__ import annotations

import json
import os
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ORIG_POSTFIX = "_processed_orig"
OUTPUT_POSTFIX = "_vidclean"
CUTSHEET_SUFFIX = ".vidclean.cutsheet.json"
_VIDCLEAN_STAMP_RE = re.compile(r"_vidclean(?:_\d{8}_\d{6}(?:_\d+)?)?$")


def make_run_timestamp(now: datetime | None = None) -> str:
    """Return a filesystem-safe local date/time stamp: YYYYMMDD_HHMMSS."""
    dt = now if now is not None else datetime.now()
    return dt.strftime("%Y%m%d_%H%M%S")


def _base_stem(path: Path) -> str:
    stem = path.stem
    stem = _VIDCLEAN_STAMP_RE.sub("", stem)
    if stem.endswith(ORIG_POSTFIX):
        return stem[: -len(ORIG_POSTFIX)]
    return stem


def cutsheet_path_for(source_path: str | Path) -> Path:
    p = Path(source_path)
    return p.parent / f"{_base_stem(p)}{CUTSHEET_SUFFIX}"


def preserved_original_path_for(source_path: str | Path) -> Path:
    # Original file is NEVER renamed or modified!
    return Path(source_path)


def final_output_path_for(
    source_path: str | Path,
    container_ext: str | None = None,
    run_timestamp: str | None = None,
    unique: bool = False,
) -> Path:
    p = Path(source_path)
    ext = p.suffix
    if container_ext:
        ext = container_ext if container_ext.startswith(".") else f".{container_ext}"
    stamp = run_timestamp if run_timestamp is not None else (make_run_timestamp() if unique else "")
    base = _base_stem(p)
    if stamp:
        cand = p.parent / f"{base}{OUTPUT_POSTFIX}_{stamp}{ext}"
        if unique and cand.exists():
            idx = 1
            while True:
                alt = p.parent / f"{base}{OUTPUT_POSTFIX}_{stamp}_{idx}{ext}"
                if not alt.exists():
                    return alt
                idx += 1
        return cand
    return p.parent / f"{base}{OUTPUT_POSTFIX}{ext}"


def export_cutsheet(
    source_path: str | Path,
    commercials: list[dict[str, Any]],
    duration_sec: float,
    processing_method: str = "cuda_ela_decomb_deblock",
    batch_mode: str = "review_then_auto",
    lipsync_report: dict[str, Any] | None = None,
    clean_output_filename: str | None = None,
) -> Path:
    """Save a portable JSON cutsheet right alongside the input file."""
    src = Path(source_path)
    cs_path = cutsheet_path_for(src)
    if isinstance(commercials, dict):
        commercials = list(commercials.get("commercials") or [])
    comm_list = [c for c in (commercials or []) if isinstance(c, dict) and "start_sec" in c and "end_sec" in c]
    payload = {
        "schema_version": 2,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "original_file": preserved_original_path_for(src).name,
        "clean_output_file": clean_output_filename or final_output_path_for(src).name,
        "duration_sec": round(float(duration_sec), 3),
        "batch_mode": batch_mode,
        "processing_method": processing_method,
        "commercials": [
            {
                "id": str(c.get("id") or f"ad_{i + 1}"),
                "start_sec": round(float(c["start_sec"]), 3),
                "end_sec": round(float(c["end_sec"]), 3),
                "duration_sec": round(float(c["end_sec"]) - float(c["start_sec"]), 3),
                "confidence": round(float(c.get("confidence", 0.9)), 3),
                "origin": "human" if c.get("human_verified") else str(c.get("origin") or "auto"),
            }
            for i, c in enumerate(comm_list)
            if float(c["end_sec"]) > float(c["start_sec"]) + 0.5
        ],
        "lipsync_summary": {
            "pre_offset_ms": (lipsync_report or {}).get("pre_resync_mean_offset_ms", (lipsync_report or {}).get("mean_offset_ms")),
            "applied_shift_ms": (lipsync_report or {}).get("auto_resync_applied_ms", 0.0),
            "post_offset_ms": (lipsync_report or {}).get("post_resync_mean_offset_ms", (lipsync_report or {}).get("mean_offset_ms")),
        } if lipsync_report else None,
    }
    cs_path.write_text(json.dumps(payload, indent=2))
    return cs_path


def load_cutsheet_if_present(source_path: str | Path) -> dict[str, Any] | None:
    """If a companion `.vidclean.cutsheet.json` exists alongside `source_path`, load and return it."""
    cs_path = cutsheet_path_for(source_path)
    if not cs_path.exists():
        return None
    try:
        data = json.loads(cs_path.read_text())
        if isinstance(data, dict) and isinstance(data.get("commercials"), list):
            data["_cutsheet_path"] = str(cs_path)
            return data
    except Exception:
        return None
    return None


def finalize_colocated_output(
    source_path: str | Path,
    temp_output_path: str | Path,
    container_ext: str | None = None,
    target_output_path: str | Path | None = None,
    run_timestamp: str | None = None,
) -> dict[str, str]:
    """
    Atomically place `temp_output_path` alongside `source_path` as
    `<dir>/<stem>_vidclean_YYYYMMDD_HHMMSS<ext>` (or `target_output_path` when provided).
    The original input file `<dir>/<stem><ext>` is NEVER renamed, modified, or deleted.
    """
    src = Path(source_path)
    tmp_out = Path(temp_output_path)
    if not tmp_out.exists() or tmp_out.stat().st_size <= 0:
        raise RuntimeError(f"Temp remastered output missing or empty: {tmp_out}")

    if target_output_path is not None:
        final_clean = Path(target_output_path)
    else:
        final_clean = final_output_path_for(
            src,
            container_ext=container_ext,
            run_timestamp=run_timestamp,
            unique=True,
        )

    # Ensure temp file is on the same filesystem as destination for atomic rename
    staged_tmp = final_clean.parent / f".{final_clean.name}.vidclean.tmp"
    if tmp_out.resolve() != staged_tmp.resolve():
        try:
            os.replace(str(tmp_out), str(staged_tmp))
        except OSError:
            shutil.copy2(str(tmp_out), str(staged_tmp))
            tmp_out.unlink(missing_ok=True)

    # Atomically move clean remastered output into its unique timestamped path (original untouched!)
    os.replace(str(staged_tmp), str(final_clean))
    return {
        "final_output_path": str(final_clean),
        "preserved_original_path": str(src),
    }
