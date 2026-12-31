"""
Core API Contracts for VidClean Commercial Detection & Resolution Plugins.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from typing import Any, Callable


@dataclass
class PluginDescriptor:
    """Self-describing metadata for a detector or resolver plugin."""
    id: str
    version: str
    kind: str  # "detector" | "resolver"
    name: str
    description: str
    default_enabled: bool = True
    default_weight: float = 1.0
    params_schema: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DetectorReport:
    """
    Standardized evidence report emitted by a detector plugin.
    Detectors never decide cuts — they only report what they observed,
    how confident they are, and how precise their edges are.
    """
    detector: str
    version: str
    kind: str               # "interval" | "edge" | "track"
    start_sec: float
    end_sec: float
    says: str               # "ad" | "show" | "unknown"
    confidence: float
    edge_error_sec: float = 4.0
    evidence: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "detector": self.detector,
            "version": self.version,
            "kind": self.kind,
            "start_sec": round(float(self.start_sec), 3),
            "end_sec": round(float(self.end_sec), 3),
            "says": self.says,
            "confidence": round(max(0.0, min(1.0, float(self.confidence))), 4),
            "edge_error_sec": round(max(0.0, float(self.edge_error_sec)), 3),
            "evidence": dict(self.evidence or {}),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "DetectorReport":
        return cls(
            detector=str(d.get("detector", "")),
            version=str(d.get("version", "1.0.0")),
            kind=str(d.get("kind", "interval")),
            start_sec=float(d.get("start_sec", 0.0)),
            end_sec=float(d.get("end_sec", d.get("start_sec", 0.0))),
            says=str(d.get("says", "ad")),
            confidence=float(d.get("confidence", 0.5)),
            edge_error_sec=float(d.get("edge_error_sec", 4.0)),
            evidence=dict(d.get("evidence") or {}),
        )


@dataclass
class DetectorContext:
    """Shared execution context passed to detector and resolver plugins."""
    video_path: str
    duration_sec: float
    analysis: dict[str, Any] = field(default_factory=dict)
    group_id: str | None = None
    db: Any = None
    gpu_id: int = 0
    conservative_mode: bool = False
    dump_features_path: str | None = None
    progress_cb: Callable[..., Any] | None = None
    stream_progress_cb: Callable[..., Any] | None = None
    cancel_check: Callable[[], None] | None = None
    # Shared scratchpad so plugins running in the same pass reuse expensive GPU/template work
    # (e.g., `logo_templates`, `comdetect_raw`, `detector_weights`) without redoing it!
    shared: dict[str, Any] = field(default_factory=dict)
    params: dict[str, Any] = field(default_factory=dict)


class BaseDetectorPlugin(ABC):
    """Contract implemented by every commercial detector plugin."""

    @classmethod
    @abstractmethod
    def describe(cls) -> PluginDescriptor:
        ...

    @abstractmethod
    def run(self, ctx: DetectorContext) -> list[DetectorReport]:
        ...


class BaseResolverPlugin(ABC):
    """Contract implemented by every commercial break resolver plugin."""

    @classmethod
    @abstractmethod
    def describe(cls) -> PluginDescriptor:
        ...

    @abstractmethod
    def resolve(
        self,
        reports: list[DetectorReport],
        ctx: DetectorContext,
    ) -> dict[str, Any]:
        """
        Combine all detector reports into canonical VidClean break output:
          {
            "program_boundaries": {...},
            "commercials": [...],
            "show_segments": [...],
            "difficult_judgments": [...],
            "resolver_meta": {...},
          }
        """
        ...
