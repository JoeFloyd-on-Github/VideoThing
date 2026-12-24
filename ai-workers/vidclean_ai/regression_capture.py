"""
VidClean Commercial-Detection Regression Fixture Capture.

Whenever a movie/show's commercial cuts are manually verified in the UI,
captures BOTH:
  1. `tests/comdetect_truth/<slug>.truth.json` — human-verified cutlist + tolerances
  2. `tests/comdetect_truth/<slug>.features.json.gz` — implementation-independent,
     schema-versioned physical audio/video feature dataset (reusable with
     `vidclean-core comdetect --eval-features` in <0.2s without the raw 5 GB MP4).
"""

from __future__ import annotations

import gzip
import json
import os
import re
import shutil
import time
from pathlib import Path
from typing import Any


def _repo_root() -> Path:
    return Path(os.environ.get("VIDCLEAN_ROOT", Path(__file__).resolve().parents[2]))


def default_truth_dir() -> Path:
    return _repo_root() / "tests" / "comdetect_truth"


def _slugify(name: str) -> str:
    stem = Path(name).stem
    stem = re.sub(r"_processed_orig$", "", stem, flags=re.IGNORECASE)
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", stem).strip("_").lower()
    return slug or "unnamed_media"


def capture_verified_regression_fixture(
    source_path: str | Path,
    commercials: list[dict[str, Any]],
    duration_sec: float,
    work_dir: str | Path | None = None,
    features_json_path: str | Path | None = None,
    truth_dir: str | Path | None = None,
    verified_by: str = "human_review",
    notes: str = "",
) -> dict[str, Any]:
    """
    Persist a human-verified commercial truth table + gzipped portable feature dump
    into `tests/comdetect_truth/`.
    """
    out_dir = Path(truth_dir) if truth_dir else default_truth_dir()
    out_dir.mkdir(parents=True, exist_ok=True)

    src_p = Path(source_path)
    slug = _slugify(src_p.name)
    truth_path = out_dir / f"{slug}.truth.json"
    feat_gz_path = out_dir / f"{slug}.features.json.gz"

    # Locate raw dumped features from Stage 2 work_dir (or explicit path)
    cand_feat: Path | None = None
    if features_json_path and Path(features_json_path).exists():
        cand_feat = Path(features_json_path)
    elif work_dir and (Path(work_dir) / "comdetect_features.json").exists():
        cand_feat = Path(work_dir) / "comdetect_features.json"

    has_features = False
    if cand_feat is not None:
        if cand_feat.suffix == ".gz":
            shutil.copy2(cand_feat, feat_gz_path)
        else:
            with cand_feat.open("rb") as f_in, gzip.open(feat_gz_path, "wb", compresslevel=6) as f_out:
                shutil.copyfileobj(f_in, f_out)
        has_features = True
    elif feat_gz_path.exists():
        has_features = True

    clean_breaks = []
    for i, c in enumerate(sorted(commercials, key=lambda x: float(x.get("start_sec", 0.0))), start=1):
        s = round(float(c.get("start_sec", 0.0)), 3)
        e = round(float(c.get("end_sec", 0.0)), 3)
        if e <= s:
            continue
        clean_breaks.append({
            "break": i,
            "start_sec": s,
            "end_sec": e,
            "duration_sec": round(e - s, 3),
        })

    payload = {
        "schema_version": 1,
        "slug": slug,
        "source_name": src_p.name,
        "duration_sec": round(float(duration_sec), 3),
        "verified_by": verified_by,
        "verified_at_unix": int(time.time()),
        "notes": notes,
        "features_file": feat_gz_path.name if has_features else None,
        "expected_break_count": len(clean_breaks),
        "breaks": clean_breaks,
    }
    truth_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return {
        "slug": slug,
        "truth_path": str(truth_path),
        "features_path": str(feat_gz_path) if has_features else None,
        "break_count": len(clean_breaks),
    }
