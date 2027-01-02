"""
Persistent, thread-safe AI Training Orchestrator for VidClean (Dual Tesla P40).

Manages the 5-stage automated training chain:
  1. discover_corpus   — index /mnt/RAID/My_Christmas_Movies
  2. mine_bug_banner   — synthetic exact-GT pairs + approved DB blueprints + RAID GPU scan
  3. mine_commercials  — strictly high-certainty 24-ch raw audio+visual+heuristic timelines
  4. train_bug_banner  — train BugBannerSegNet (MobileNetV3-Small FPN/UNet) on Tesla P40
  5. train_commercials — train CommercialRefinerNet (1D Dilated TCN) on Tesla P40

Supports Start, cooperative Stop, Restart, and per-stage Reprocess via REST API & UI.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import threading
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .corpus_cache import LocalCorpusCache
from .miners import (
    discover_raid_corpus,
    generate_synthetic_bug_banner_samples,
    mine_high_certainty_commercials,
    mine_real_bug_banner_samples,
)
from .models import BugBannerSegNet, CommercialRefinerNet, SegDiceCELoss, count_parameters

ALL_STAGES = [
    "discover_corpus",
    "mine_bug_banner",
    "mine_commercials",
    "train_bug_banner",
    "train_commercials",
]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _query_gpus() -> list[dict[str, Any]]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=3,
        )
        gpus = []
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 6:
                gpus.append({
                    "index": int(parts[0]),
                    "name": parts[1],
                    "util_pct": int(parts[2]),
                    "mem_used_mb": int(parts[3]),
                    "mem_total_mb": int(parts[4]),
                    "temp_c": int(parts[5]),
                })
        return gpus
    except Exception:
        return []


class _SegNpzDataset(Dataset):
    def __init__(self, paths: list[Path], augment: bool = False) -> None:
        self.paths = paths
        self.augment = augment

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        d = np.load(self.paths[idx])
        x = d["x"].astype(np.float32) / 255.0   # (6, H, W)
        y = d["y"].astype(np.int64)             # (H, W)
        if self.augment and np.random.rand() < 0.5:
            x = np.ascontiguousarray(x[:, :, ::-1])
            y = np.ascontiguousarray(y[:, ::-1])
        return torch.from_numpy(x), torch.from_numpy(y)


class _CommercialWindowDataset(Dataset):
    def __init__(self, timelines: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]], win_len: int = 128) -> None:
        self.samples: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        stride = max(16, win_len // 2)
        for feats, ad_y, bnd_y, valid_m in timelines:
            T = feats.shape[1]
            if T < win_len:
                pad = win_len - T
                f_p = np.pad(feats, ((0, 0), (0, pad)))
                a_p = np.pad(ad_y, (0, pad))
                b_p = np.pad(bnd_y, (0, pad))
                v_p = np.pad(valid_m, (0, pad))
                self.samples.append((f_p, a_p, b_p, v_p))
            else:
                for s in range(0, T - win_len + 1, stride):
                    e = s + win_len
                    self.samples.append((feats[:, s:e], ad_y[s:e], bnd_y[s:e], valid_m[s:e]))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        f, a, b, v = self.samples[idx]
        return (
            torch.from_numpy(f.astype(np.float32)),
            torch.from_numpy(a.astype(np.float32)),
            torch.from_numpy(b.astype(np.float32)),
            torch.from_numpy(v.astype(np.float32)),
        )


class AiTrainingOrchestrator:
    """Singleton orchestrator managing dataset mining, P40 model training, and live UI telemetry."""

    _instance: AiTrainingOrchestrator | None = None
    _inst_lock = threading.Lock()

    def __init__(self, root_dir: Path, db: Any = None) -> None:
        self.root_dir = root_dir
        self.db = db
        self.work_dir = root_dir / "data" / "ai_training"
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.state_path = self.work_dir / "training_state.json"
        self.corpus_path = self.work_dir / "corpus_index.json"
        self.models_dir = self.work_dir / "models"
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.corpus_cache_dir = self.work_dir / "corpus_cache"
        self.corpus_cache = LocalCorpusCache(self.corpus_cache_dir, max_free_pct=0.80)

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._logs: deque[str] = deque(maxlen=250)

        self._state: dict[str, Any] = self._load_state()
        # Recover orphaned running state after server restart
        if self._state.get("status") == "running":
            self._state["status"] = "stopped"
            for st in self._state.get("stages", {}).values():
                if st.get("status") == "running":
                    st["status"] = "stopped"
            self._save_state()

    @classmethod
    def instance(cls, root_dir: Path | None = None, db: Any = None) -> AiTrainingOrchestrator:
        with cls._inst_lock:
            if cls._instance is None:
                rd = root_dir or Path(__file__).resolve().parents[3]
                cls._instance = cls(rd, db=db)
            elif db is not None and cls._instance.db is None:
                cls._instance.db = db
            return cls._instance

    def _default_state(self) -> dict[str, Any]:
        return {
            "status": "idle",
            "active_stage": None,
            "started_at": None,
            "updated_at": _utc_now(),
            "last_error": None,
            "config": {
                "raid_root": "/mnt/RAID/My_Christmas_Movies",
                "corpus_cache_dir": str(self.corpus_cache_dir),
                "max_cache_free_pct": 80,
                "max_raid_movies": 5,
                "synth_samples": 300,
                "epochs_seg": 12,
                "epochs_com": 25,
                "batch_size_seg": 16,
                "gpu_id": 1 if torch.cuda.device_count() > 1 else 0,
                "stages": list(ALL_STAGES),
            },
            "corpus_count": 0,
            "dataset_counts": {
                "bug_banner_synth": 0,
                "bug_banner_real": 0,
                "commercial_timelines": 0,
            },
            "stages": {
                s: {"status": "pending", "done": 0, "total": 0, "message": "", "updated_at": None}
                for s in ALL_STAGES
            },
            "models": {
                "bug_banner_seg": {
                    "name": "BugBannerSegNet (MobileNetV3-Small FPN)",
                    "params": count_parameters(BugBannerSegNet(pretrained=False)),
                    "checkpoint": str(self.models_dir / "bug_banner_seg_best.pt"),
                    "exists": (self.models_dir / "bug_banner_seg_best.pt").exists(),
                    "best_metric": None,
                    "history": [],
                },
                "comdetect_refiner": {
                    "name": "CommercialRefinerNet (Multi-Modal Dilated TCN)",
                    "params": count_parameters(CommercialRefinerNet()),
                    "checkpoint": str(self.models_dir / "comdetect_refiner_best.pt"),
                    "exists": (self.models_dir / "comdetect_refiner_best.pt").exists(),
                    "best_metric": None,
                    "history": [],
                },
            },
        }

    def _load_state(self) -> dict[str, Any]:
        base = self._default_state()
        if self.state_path.exists():
            try:
                saved = json.loads(self.state_path.read_text(encoding="utf-8"))
                if isinstance(saved, dict):
                    base.update({k: v for k, v in saved.items() if k in base})
            except Exception:
                pass
        self._refresh_disk_counts_unlocked(base)
        return base

    def _refresh_disk_counts_unlocked(self, st: dict[str, Any]) -> None:
        st["dataset_counts"] = {
            "bug_banner_synth": len(list((self.work_dir / "bug_banner" / "synth").glob("*.npz"))) if (self.work_dir / "bug_banner" / "synth").exists() else 0,
            "bug_banner_real": len(list((self.work_dir / "bug_banner" / "real").glob("*.npz"))) if (self.work_dir / "bug_banner" / "real").exists() else 0,
            "commercial_timelines": len(list((self.work_dir / "commercials").glob("*.npz"))) if (self.work_dir / "commercials").exists() else 0,
        }
        for key, fn in [("bug_banner_seg", "bug_banner_seg_best.pt"), ("comdetect_refiner", "comdetect_refiner_best.pt")]:
            p = self.models_dir / fn
            st["models"][key]["exists"] = p.exists()
            st["models"][key]["size_mb"] = round(p.stat().st_size / (1024 * 1024), 2) if p.exists() else 0.0

    def _save_state(self) -> None:
        self._state["updated_at"] = _utc_now()
        self._refresh_disk_counts_unlocked(self._state)
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._state, indent=2), encoding="utf-8")
        tmp.replace(self.state_path)

    def _log(self, msg: str) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        line = f"[{ts}] {msg}"
        with self._lock:
            self._logs.append(line)

    def _set_stage(self, stage: str, status: str, done: int = 0, total: int = 0, message: str = "") -> None:
        with self._lock:
            self._state["active_stage"] = stage if status == "running" else self._state.get("active_stage")
            self._state["stages"][stage] = {
                "status": status,
                "done": int(done),
                "total": int(total),
                "message": message,
                "updated_at": _utc_now(),
            }
            self._save_state()

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            self._refresh_disk_counts_unlocked(self._state)
            out = json.loads(json.dumps(self._state))
            out["logs"] = list(self._logs)[-80:]
            out["is_alive"] = bool(self._thread is not None and self._thread.is_alive())
        out["gpus"] = _query_gpus()
        out["corpus_cache"] = self.corpus_cache.get_stats()
        return out

    def clear_corpus_cache(self) -> dict[str, Any]:
        removed = self.corpus_cache.clear()
        self._log(f"[corpus_cache] Cleared {removed} staged movie file(s) from local SSD cache.")
        return {"ok": True, "removed": removed, "corpus_cache": self.corpus_cache.get_stats()}

    def start(self, config: dict[str, Any] | None = None) -> dict[str, Any]:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return {"ok": False, "error": "Training pipeline is already running"}
            cfg = dict(self._state["config"])
            if config:
                for k, v in config.items():
                    if k in cfg and v is not None:
                        cfg[k] = v
            self._state["config"] = cfg
            # Sync local corpus cache directory & 80% free-disk budget from config
            c_dir = Path(str(cfg.get("corpus_cache_dir") or self.corpus_cache_dir))
            c_pct = max(0.10, min(0.85, float(cfg.get("max_cache_free_pct", 80)) / 100.0))
            if c_dir != self.corpus_cache.cache_dir or abs(c_pct - self.corpus_cache.max_free_pct) > 1e-4:
                self.corpus_cache = LocalCorpusCache(c_dir, max_free_pct=c_pct)
            self._state["status"] = "running"
            self._state["started_at"] = _utc_now()
            self._state["last_error"] = None
            self._stop_event.clear()
            self._save_state()
            self._thread = threading.Thread(target=self._run_worker, args=(cfg,), daemon=True, name="vidclean-ai-train")
            self._thread.start()
        self._log(f"Started AI training pipeline (GPU {cfg['gpu_id']}, stages={cfg['stages']})")
        return {"ok": True, "status": "running", "config": cfg}

    def stop(self) -> dict[str, Any]:
        self._stop_event.set()
        self._log("Stop requested — finishing active step and saving checkpoints...")
        t = self._thread
        if t is not None and t.is_alive():
            t.join(timeout=8.0)
        with self._lock:
            if self._state["status"] == "running":
                self._state["status"] = "stopping" if (t is not None and t.is_alive()) else "stopped"
            self._save_state()
        return {"ok": True, "status": self._state["status"]}

    def restart(self, config: dict[str, Any] | None = None) -> dict[str, Any]:
        self.stop()
        with self._lock:
            for s in ALL_STAGES:
                self._state["stages"][s]["status"] = "pending"
            self._save_state()
        return self.start(config)

    def reprocess(self, stage: str = "all", config: dict[str, Any] | None = None) -> dict[str, Any]:
        self.stop()
        targets = list(ALL_STAGES) if stage == "all" else [stage]
        for s in targets:
            if s == "discover_corpus" and self.corpus_path.exists():
                self.corpus_path.unlink(missing_ok=True)
            elif s == "mine_bug_banner":
                shutil.rmtree(self.work_dir / "bug_banner", ignore_errors=True)
            elif s == "mine_commercials":
                shutil.rmtree(self.work_dir / "commercials", ignore_errors=True)
            elif s == "train_bug_banner":
                (self.models_dir / "bug_banner_seg_best.pt").unlink(missing_ok=True)
                with self._lock:
                    self._state["models"]["bug_banner_seg"]["history"] = []
                    self._state["models"]["bug_banner_seg"]["best_metric"] = None
            elif s == "train_commercials":
                (self.models_dir / "comdetect_refiner_best.pt").unlink(missing_ok=True)
                with self._lock:
                    self._state["models"]["comdetect_refiner"]["history"] = []
                    self._state["models"]["comdetect_refiner"]["best_metric"] = None
            with self._lock:
                if s in self._state["stages"]:
                    self._state["stages"][s] = {"status": "pending", "done": 0, "total": 0, "message": "Cleared for reprocess", "updated_at": _utc_now()}
        with self._lock:
            self._save_state()
        self._log(f"Reprocessing stage(s): {targets}")
        new_cfg = dict(config or {})
        new_cfg["stages"] = targets
        return self.start(new_cfg)

    def _run_worker(self, cfg: dict[str, Any]) -> None:
        stages = [s for s in (cfg.get("stages") or ALL_STAGES) if s in ALL_STAGES]
        try:
            for stage in stages:
                if self._stop_event.is_set():
                    break
                if stage == "discover_corpus":
                    self._stage_discover(cfg)
                elif stage == "mine_bug_banner":
                    self._stage_mine_bug_banner(cfg)
                elif stage == "mine_commercials":
                    self._stage_mine_commercials(cfg)
                elif stage == "train_bug_banner":
                    self._stage_train_bug_banner(cfg)
                elif stage == "train_commercials":
                    self._stage_train_commercials(cfg)

            with self._lock:
                self._state["active_stage"] = None
                self._state["status"] = "stopped" if self._stop_event.is_set() else "completed"
                self._save_state()
            self._log(f"Pipeline finished with status={self._state['status']}.")
        except Exception as e:
            self._log(f"ERROR in pipeline: {e}")
            with self._lock:
                st = self._state.get("active_stage")
                if st and st in self._state["stages"]:
                    self._state["stages"][st]["status"] = "error"
                    self._state["stages"][st]["message"] = str(e)
                self._state["status"] = "error"
                self._state["last_error"] = str(e)
                self._state["active_stage"] = None
                self._save_state()

    def _load_corpus(self) -> list[dict[str, Any]]:
        if self.corpus_path.exists():
            try:
                return json.loads(self.corpus_path.read_text(encoding="utf-8"))
            except Exception:
                return []
        return []

    def _stage_discover(self, cfg: dict[str, Any]) -> None:
        raid_root = str(cfg.get("raid_root") or "/mnt/RAID/My_Christmas_Movies")
        self._set_stage("discover_corpus", "running", 0, 1, f"Scanning {raid_root}...")
        self._log(f"[discover_corpus] Scanning {raid_root}")
        movies = discover_raid_corpus(raid_root)
        self.corpus_path.write_text(json.dumps(movies, indent=2), encoding="utf-8")
        with self._lock:
            self._state["corpus_count"] = len(movies)
        self._set_stage("discover_corpus", "done", len(movies), len(movies), f"Indexed {len(movies)} source movies")
        self._log(f"[discover_corpus] Indexed {len(movies)} original movies from {raid_root}")

    def _stage_mine_bug_banner(self, cfg: dict[str, Any]) -> None:
        self._set_stage("mine_bug_banner", "running", 0, 100, "Generating synthetic + mining real BUG/Banner samples...")
        synth_dir = self.work_dir / "bug_banner" / "synth"
        real_dir = self.work_dir / "bug_banner" / "real"
        clips_dir = self.root_dir / "research" / "testbench" / "clips"
        clean_vids = [str(p) for p in sorted(clips_dir.glob("*clean*.mp4"))] if clips_dir.exists() else []
        if not clean_vids and clips_dir.exists():
            clean_vids = [str(p) for p in sorted(clips_dir.glob("*.mp4"))[:16]]

        n_synth = generate_synthetic_bug_banner_samples(
            synth_dir,
            target_count=int(cfg.get("synth_samples", 300)),
            clean_video_paths=clean_vids,
            stop_cb=self._stop_event.is_set,
            log_cb=self._log,
            progress_cb=lambda d, t, m: self._set_stage("mine_bug_banner", "running", d, t, m),
        )
        n_real = 0
        if not self._stop_event.is_set():
            corpus = self._load_corpus()
            n_real = mine_real_bug_banner_samples(
                real_dir,
                db=self.db,
                raid_movies=corpus,
                gpu_id=int(cfg.get("gpu_id", 0)),
                max_raid_movies=int(cfg.get("max_raid_movies", 5)),
                stop_cb=self._stop_event.is_set,
                log_cb=self._log,
                progress_cb=lambda d, t, m: self._set_stage("mine_bug_banner", "running", d, t, m),
                corpus_cache=self.corpus_cache,
            )
        status = "stopped" if self._stop_event.is_set() else "done"
        self._set_stage("mine_bug_banner", status, n_synth + n_real, n_synth + n_real, f"Ready: {n_synth} synth + {n_real} real samples")

    def _stage_mine_commercials(self, cfg: dict[str, Any]) -> None:
        self._set_stage("mine_commercials", "running", 0, 1, "Extracting high-certainty commercial audio+visual timelines...")
        com_dir = self.work_dir / "commercials"
        truth_dir = self.root_dir / "tests" / "comdetect_truth"
        corpus = self._load_corpus()
        n_com = mine_high_certainty_commercials(
            com_dir,
            truth_dir=truth_dir,
            raid_movies=corpus,
            max_raid_movies=int(cfg.get("max_raid_movies", 5)),
            stop_cb=self._stop_event.is_set,
            log_cb=self._log,
            progress_cb=lambda d, t, m: self._set_stage("mine_commercials", "running", d, t, m),
            corpus_cache=self.corpus_cache,
        )
        status = "stopped" if self._stop_event.is_set() else "done"
        self._set_stage("mine_commercials", status, n_com, max(1, n_com), f"Ready: {n_com} high-certainty timelines")

    def _stage_train_bug_banner(self, cfg: dict[str, Any]) -> None:
        epochs = max(1, int(cfg.get("epochs_seg", 12)))
        batch_sz = max(2, int(cfg.get("batch_size_seg", 16)))
        gpu_id = int(cfg.get("gpu_id", 0))
        device = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")

        paths = sorted((self.work_dir / "bug_banner" / "synth").glob("*.npz")) + sorted((self.work_dir / "bug_banner" / "real").glob("*.npz"))
        if len(paths) < 8:
            self._set_stage("train_bug_banner", "error", 0, epochs, f"Need >= 8 samples, found {len(paths)}")
            return

        rng = np.random.default_rng(42)
        perm = rng.permutation(len(paths))
        n_val = max(2, int(0.15 * len(paths)))
        val_paths = [paths[i] for i in perm[:n_val]]
        trn_paths = [paths[i] for i in perm[n_val:]]

        trn_loader = DataLoader(_SegNpzDataset(trn_paths, augment=True), batch_size=batch_sz, shuffle=True, num_workers=0, pin_memory=True)
        val_loader = DataLoader(_SegNpzDataset(val_paths, augment=False), batch_size=batch_sz, shuffle=False, num_workers=0, pin_memory=True)

        model = BugBannerSegNet(in_channels=6, num_classes=3, pretrained=False).to(device)
        ckpt_path = self.models_dir / "bug_banner_seg_best.pt"
        if ckpt_path.exists():
            try:
                model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
                self._log(f"[train_bug_banner] Resumed weights from {ckpt_path.name}")
            except Exception:
                pass

        criterion = SegDiceCELoss().to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

        best_iou = float(self._state["models"]["bug_banner_seg"].get("best_metric") or 0.0)
        self._set_stage("train_bug_banner", "running", 0, epochs, f"Training on {device} ({len(trn_paths)} train / {len(val_paths)} val)")
        self._log(f"[train_bug_banner] Starting {epochs} epochs on {device} ({len(trn_paths)} train, {len(val_paths)} val)")

        for ep in range(1, epochs + 1):
            if self._stop_event.is_set():
                break
            t0 = time.time()
            model.train()
            tr_loss = 0.0
            n_b = 0
            for xb, yb in trn_loader:
                if self._stop_event.is_set():
                    break
                xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                loss = criterion(model(xb), yb)
                loss.backward()
                opt.step()
                tr_loss += float(loss.item())
                n_b += 1
            sched.step()
            tr_loss /= max(1, n_b)

            # Validation IoU for BUG (class 1) and Banner (class 2)
            model.eval()
            va_loss = 0.0
            nv = 0
            inter = np.zeros(3, dtype=np.float64)
            union = np.zeros(3, dtype=np.float64)
            with torch.no_grad():
                for xb, yb in val_loader:
                    xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
                    logits = model(xb)
                    va_loss += float(criterion(logits, yb).item())
                    nv += 1
                    pred = logits.argmax(dim=1)
                    for c in (1, 2):
                        p_c = pred == c
                        y_c = yb == c
                        inter[c] += float((p_c & y_c).sum().item())
                        union[c] += float((p_c | y_c).sum().item())
            va_loss /= max(1, nv)
            bug_iou = float(inter[1] / max(1.0, union[1]))
            ban_iou = float(inter[2] / max(1.0, union[2]))
            mean_iou = 0.5 * (bug_iou + ban_iou)
            dt = time.time() - t0

            if mean_iou >= best_iou:
                best_iou = mean_iou
                torch.save(model.state_dict(), ckpt_path)

            rec = {
                "epoch": ep,
                "train_loss": round(tr_loss, 4),
                "val_loss": round(va_loss, 4),
                "bug_iou": round(bug_iou, 4),
                "banner_iou": round(ban_iou, 4),
                "mean_iou": round(mean_iou, 4),
                "sec": round(dt, 2),
            }
            with self._lock:
                self._state["models"]["bug_banner_seg"]["history"].append(rec)
                self._state["models"]["bug_banner_seg"]["history"] = self._state["models"]["bug_banner_seg"]["history"][-100:]
                self._state["models"]["bug_banner_seg"]["best_metric"] = round(best_iou, 4)
            self._set_stage(
                "train_bug_banner",
                "running",
                ep,
                epochs,
                f"Epoch {ep}/{epochs} · loss={va_loss:.3f} · BUG IoU={bug_iou:.2f} · Banner IoU={ban_iou:.2f}",
            )
            self._log(f"[train_bug_banner] Ep {ep}/{epochs} ({dt:.1f}s) tr={tr_loss:.3f} va={va_loss:.3f} bug_iou={bug_iou:.3f} ban_iou={ban_iou:.3f}")

        status = "stopped" if self._stop_event.is_set() else "done"
        self._set_stage("train_bug_banner", status, epochs if status == "done" else ep, epochs, f"Best Mean IoU={best_iou:.3f}")

    def _stage_train_commercials(self, cfg: dict[str, Any]) -> None:
        epochs = max(1, int(cfg.get("epochs_com", 25)))
        gpu_id = int(cfg.get("gpu_id", 0))
        device = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")

        com_paths = sorted((self.work_dir / "commercials").glob("*.npz"))
        if not com_paths:
            self._set_stage("train_commercials", "done", 0, epochs, "No commercial timelines extracted yet (skipped)")
            self._log("[train_commercials] No timelines in data/ai_training/commercials; skipping.")
            return

        timelines = []
        for p in com_paths:
            d = np.load(p)
            timelines.append((d["feats"], d["ad_y"], d["bnd_y"], d["valid_mask"]))
        ds = _CommercialWindowDataset(timelines, win_len=128)
        if len(ds) < 4:
            self._set_stage("train_commercials", "done", 0, epochs, f"Too few windows ({len(ds)})")
            return

        n_val = max(1, int(0.15 * len(ds)))
        trn_ds, val_ds = torch.utils.data.random_split(ds, [len(ds) - n_val, n_val], generator=torch.Generator().manual_seed(42))
        trn_loader = DataLoader(trn_ds, batch_size=32, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=32, shuffle=False)

        model = CommercialRefinerNet(in_features=24, hidden=128).to(device)
        ckpt_path = self.models_dir / "comdetect_refiner_best.pt"
        if ckpt_path.exists():
            try:
                model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
            except Exception:
                pass

        opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        bce_ad = torch.nn.BCEWithLogitsLoss(reduction="none", pos_weight=torch.tensor([2.5], device=device))
        bce_bnd = torch.nn.BCEWithLogitsLoss(reduction="none", pos_weight=torch.tensor([8.0], device=device))

        best_f1 = float(self._state["models"]["comdetect_refiner"].get("best_metric") or 0.0)
        self._set_stage("train_commercials", "running", 0, epochs, f"Training on {device} ({len(trn_ds)} train / {len(val_ds)} val windows)")

        ep = 0
        for ep in range(1, epochs + 1):
            if self._stop_event.is_set():
                break
            model.train()
            tr_loss = 0.0
            nb = 0
            for xf, ya, yb, vm in trn_loader:
                if self._stop_event.is_set():
                    break
                xf, ya, yb, vm = xf.to(device), ya.to(device), yb.to(device), vm.to(device)
                opt.zero_grad(set_to_none=True)
                la, lb = model(xf)
                loss = ((bce_ad(la, ya) + 0.5 * bce_bnd(lb, yb)) * vm).sum() / (vm.sum() + 1e-5)
                loss.backward()
                opt.step()
                tr_loss += float(loss.item())
                nb += 1
            sched.step()
            tr_loss /= max(1, nb)

            model.eval()
            tp = fp = fn = 0.0
            va_loss = 0.0
            nv = 0
            with torch.no_grad():
                for xf, ya, yb, vm in val_loader:
                    xf, ya, yb, vm = xf.to(device), ya.to(device), yb.to(device), vm.to(device)
                    la, lb = model(xf)
                    loss = ((bce_ad(la, ya) + 0.5 * bce_bnd(lb, yb)) * vm).sum() / (vm.sum() + 1e-5)
                    va_loss += float(loss.item())
                    nv += 1
                    pred = (torch.sigmoid(la) >= 0.5) & (vm > 0.5)
                    gt = (ya >= 0.5) & (vm > 0.5)
                    tp += float((pred & gt).sum().item())
                    fp += float((pred & ~gt).sum().item())
                    fn += float((~pred & gt).sum().item())
            va_loss /= max(1, nv)
            ad_f1 = (2.0 * tp) / max(1.0, 2.0 * tp + fp + fn)
            if ad_f1 >= best_f1:
                best_f1 = ad_f1
                torch.save(model.state_dict(), ckpt_path)

            rec = {"epoch": ep, "train_loss": round(tr_loss, 4), "val_loss": round(va_loss, 4), "ad_f1": round(ad_f1, 4)}
            with self._lock:
                self._state["models"]["comdetect_refiner"]["history"].append(rec)
                self._state["models"]["comdetect_refiner"]["history"] = self._state["models"]["comdetect_refiner"]["history"][-100:]
                self._state["models"]["comdetect_refiner"]["best_metric"] = round(best_f1, 4)
            self._set_stage("train_commercials", "running", ep, epochs, f"Epoch {ep}/{epochs} · loss={va_loss:.3f} · Ad F1={ad_f1:.3f}")

        status = "stopped" if self._stop_event.is_set() else "done"
        self._set_stage("train_commercials", status, epochs if status == "done" else ep, epochs, f"Best Ad F1={best_f1:.3f}")
