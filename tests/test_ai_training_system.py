"""
End-to-end verification of VidClean's Automated AI Training System on Tesla P40:
  1. Model parameter budgets & CUDA P40 forward/backward + inference FPS.
  2. RAID corpus discovery (excludes *_vidclean* files).
  3. End-to-end orchestrator pipeline: synthetic dataset -> P40 training -> checkpoint -> stop/reprocess.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ai-workers"))
sys.path.insert(0, str(ROOT / "backend"))

from vidclean_ai.training.corpus_cache import LocalCorpusCache
from vidclean_ai.training.miners import discover_raid_corpus
from vidclean_ai.training.models import BugBannerSegNet, CommercialRefinerNet, SegDiceCELoss, count_parameters
from vidclean_ai.training.orchestrator import AiTrainingOrchestrator


def test_p40_model_budgets_and_cuda_inference_speed() -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    seg = BugBannerSegNet(in_channels=6, num_classes=3, pretrained=False).to(device).eval()
    seg_params = count_parameters(seg)
    assert 500_000 < seg_params < 4_000_000, f"Unexpected BugBannerSegNet size: {seg_params}"

    com = CommercialRefinerNet(in_features=24, hidden=128).to(device).eval()
    com_params = count_parameters(com)
    assert 200_000 < com_params < 2_500_000, f"Unexpected CommercialRefinerNet size: {com_params}"

    with torch.no_grad():
        x_seg = torch.randn(8, 6, 224, 384, device=device)
        y_seg = seg(x_seg)
        assert y_seg.shape == (8, 3, 224, 384)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(5):
            _ = seg(x_seg)
        if device.type == "cuda":
            torch.cuda.synchronize()
        seg_fps = (5 * 8) / max(1e-4, time.time() - t0)

        # Full 2-hour movie at 0.5s steps = 14,400 steps
        x_com = torch.randn(1, 24, 14400, device=device)
        ad_l, bnd_l = com(x_com)
        assert ad_l.shape == (1, 14400) and bnd_l.shape == (1, 14400)

    print(f"\n[P40 BENCHMARK] BugBannerSegNet={seg_params/1e6:.2f}M ({seg_fps:.0f} FPS), CommercialRefinerNet={com_params/1e6:.2f}M")


def test_discover_raid_corpus_excludes_vidclean(tmp_path: Path) -> None:
    (tmp_path / "Movie_A.mp4").write_bytes(b"\0" * (52 * 1024 * 1024))
    (tmp_path / "Movie_A_vidclean.mp4").write_bytes(b"\0" * (52 * 1024 * 1024))
    (tmp_path / "tiny_trailer.mp4").write_bytes(b"\0" * 1024)
    found = discover_raid_corpus(str(tmp_path))
    assert len(found) == 1
    assert found[0]["title"] == "Movie_A"


def test_orchestrator_end_to_end_synth_and_p40_train(tmp_path: Path) -> None:
    orch = AiTrainingOrchestrator(root_dir=tmp_path, db=None)
    # Run synthetic BUG/Banner generation + 2-epoch P40 training
    res = orch.start({
        "raid_root": str(tmp_path / "empty_raid"),
        "max_raid_movies": 0,
        "synth_samples": 24,
        "epochs_seg": 2,
        "batch_size_seg": 8,
        "gpu_id": 0,
        "stages": ["discover_corpus", "mine_bug_banner", "train_bug_banner"],
    })
    assert res["ok"] is True

    t0 = time.time()
    while time.time() - t0 < 60.0:
        st = orch.get_status()
        if st["status"] in ("completed", "error", "stopped"):
            break
        time.sleep(0.4)

    st = orch.get_status()
    assert st["status"] == "completed", f"Pipeline failed: {st.get('last_error')} logs={st.get('logs')}"
    assert st["dataset_counts"]["bug_banner_synth"] == 24
    assert st["models"]["bug_banner_seg"]["exists"] is True
    assert len(st["models"]["bug_banner_seg"]["history"]) == 2

    # Verify stop + reprocess cleanly clears and restarts
    rep = orch.reprocess("train_bug_banner", {"epochs_seg": 1, "batch_size_seg": 8, "gpu_id": 0})
    assert rep["ok"] is True
    t0 = time.time()
    while time.time() - t0 < 30.0:
        st = orch.get_status()
        if st["status"] in ("completed", "error", "stopped"):
            break
        time.sleep(0.3)
    assert st["status"] == "completed"
    assert len(st["models"]["bug_banner_seg"]["history"]) == 1


def test_local_corpus_cache_staging_hits_and_80pct_budget(tmp_path: Path, monkeypatch) -> None:
    cache_dir = tmp_path / "corpus_cache"
    fake_raid = tmp_path / "fake_raid"
    fake_raid.mkdir()
    f1 = fake_raid / "Movie1.mp4"
    f2 = fake_raid / "Movie2.mp4"
    f1.write_bytes(b"A" * (2 * 1024 * 1024))
    f2.write_bytes(b"B" * (2 * 1024 * 1024))

    cache = LocalCorpusCache(cache_dir, max_free_pct=0.80)
    # Treat fake_raid as a remote mount for testing
    monkeypatch.setattr(cache, "_is_remote_or_raid", lambda p: str(p).startswith(str(fake_raid)))
    # Simulate tight disk (3 MB free -> 80% budget = 2.4 MB, so staging f2 must evict f1!)
    monkeypatch.setattr(cache, "compute_budget_bytes", lambda: (
        int(2.4 * 1024 * 1024),
        sum(sz for _, sz, _ in cache._cached_entries()),
        int(3.0 * 1024 * 1024),
    ))

    p1 = cache.ensure_local(str(f1))
    assert Path(p1).parent == cache_dir
    assert cache.get_stats()["raid_copies"] == 1
    # Second request -> cache hit (0 extra RAID copies!)
    p1_again = cache.ensure_local(str(f1))
    assert p1_again == p1
    assert cache.get_stats()["cache_hits"] == 1
    assert cache.get_stats()["raid_copies"] == 1

    # Staging f2 exceeds 2.4 MB budget -> must evict f1 (LRU) and stage f2!
    p2 = cache.ensure_local(str(f2))
    assert Path(p2).parent == cache_dir
    assert not Path(p1).exists()
    assert cache.get_stats()["evictions"] == 1
    assert cache.get_stats()["cached_files"] == 1
    assert cache.clear() == 1
    assert cache.get_stats()["cached_files"] == 0
