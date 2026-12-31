"""
Flexible Pluggable Diagnostic Tap Engine (Req #13, #14, #16).

DirectShow-style SampleGrabber / Diagnostic Renderer plugins that attach flexibly to ANY
single pipeline tap `Tap A` OR any arbitrary tap pair `(Tap A, Tap B)` from BOTH:
  - Test Bench raw VRAM multi-tap sessions (`Tap 0: Source` .. `Tap N: Final`)
  - Mastering live multi-tap preview bank (`Tap 0: Source` .. `Tap N: Final`)

Built-in versioned Diagnostic Tap plugins:
  1. `diag_diff_heatmap@1.0.0`   — Configurable 1x..16x amplified pixel diff |Tap B - Tap A|
  2. `diag_bad_edge_comb@1.0.0`  — Sobel + 5-row alternating scanline comb-edge detector
  3. `diag_color_occupancy@1.0.0`— RGB/Y Waveform Parade + Rec.709 UV Vectorscope + Legal-Range Occupancy
  4. `diag_block_grid@1.0.0`     — 8x8 MPEG/H.264 macroblock boundary discontinuity heatmap
  5. `diag_seam_artifact@1.0.0`  — Boundary discontinuity & halo/seam artifact energy map
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from typing import Any

import cv2
import numpy as np


@dataclass
class DiagnosticTapDescriptor:
    id: str
    version: str
    name: str
    description: str
    requires_pair: bool = True
    params_schema: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["family"] = "diagnostic_tap"
        d["category"] = "diagnostic_tap"
        d["abi_version"] = 2
        d["filter_kind"] = "diagnostic"
        d["pins"] = [
            {"name": "tap_a", "direction": "input", "media_type": "video/rgb_vram", "optional": False},
            {"name": "tap_b", "direction": "input", "media_type": "video/rgb_vram", "optional": not self.requires_pair},
            {"name": "vis_out", "direction": "output", "media_type": "video/rgb_vram", "optional": False},
        ]
        return d


class BaseDiagnosticTapPlugin(ABC):
    @classmethod
    @abstractmethod
    def describe(cls) -> DiagnosticTapDescriptor:
        ...

    @abstractmethod
    def render(
        self,
        bgr_a: np.ndarray,
        bgr_b: np.ndarray | None,
        params: dict[str, Any],
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Return `(vis_bgr, scalar_metrics_dict)` for `(Tap A, Tap B)`."""
        ...


class DiffHeatmapDiagnostic(BaseDiagnosticTapPlugin):
    @classmethod
    def describe(cls) -> DiagnosticTapDescriptor:
        return DiagnosticTapDescriptor(
            id="diag_diff_heatmap",
            version="1.0.0",
            name="Amplified Pixel-Diff Heatmap (|Tap B - Tap A|)",
            description="Highlights every pixel modified between Tap A and Tap B with configurable gain (1x-16x) and channel isolation.",
            requires_pair=True,
            params_schema=[
                {"key": "gain", "type": "float", "default": 6.0, "min": 1.0, "max": 16.0},
                {"key": "channel", "type": "string", "default": "all"},
            ],
        )

    def render(self, bgr_a: np.ndarray, bgr_b: np.ndarray | None, params: dict[str, Any]) -> tuple[np.ndarray, dict[str, Any]]:
        gain = float(params.get("gain", 6.0))
        channel = str(params.get("channel", "all")).lower()
        b = bgr_b if bgr_b is not None else bgr_a
        if b.shape != bgr_a.shape:
            b = cv2.resize(b, (bgr_a.shape[1], bgr_a.shape[0]), interpolation=cv2.INTER_LINEAR)

        diff = np.abs(b.astype(np.float32) - bgr_a.astype(np.float32))
        if channel == "luma":
            ya = cv2.cvtColor(bgr_a, cv2.COLOR_BGR2GRAY).astype(np.float32)
            yb = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY).astype(np.float32)
            mag = np.abs(yb - ya)
        elif channel == "chroma":
            ua = cv2.cvtColor(bgr_a, cv2.COLOR_BGR2YUV)[:, :, 1:].astype(np.float32)
            ub = cv2.cvtColor(b, cv2.COLOR_BGR2YUV)[:, :, 1:].astype(np.float32)
            mag = np.mean(np.abs(ub - ua), axis=2)
        else:
            mag = np.max(diff, axis=2)

        modified_px = int(np.sum(mag > 1.5))
        mean_abs = float(np.mean(mag))
        max_abs = float(np.max(mag)) if mag.size else 0.0

        scaled = np.clip(mag * gain, 0.0, 255.0).astype(np.uint8)
        heat = cv2.applyColorMap(scaled, cv2.COLORMAP_INFERNO)
        # Keep pure-zero regions crisp black so untouched areas stay visually unmistakable
        heat[scaled < 4] = (6, 9, 18)

        cv2.putText(
            heat,
            f"DIFF HEATMAP ({gain:.0f}x {channel}) | mod={modified_px:,} px | mean={mean_abs:.2f} | max={max_abs:.1f}",
            (12, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (240, 248, 255),
            1,
            cv2.LINE_AA,
        )
        return heat, {
            "modified_pixels": modified_px,
            "modified_pct": round(100.0 * modified_px / max(1, mag.size), 3),
            "mean_abs_diff": round(mean_abs, 4),
            "max_abs_diff": round(max_abs, 2),
        }


def _comb_edge_overlay(bgr: np.ndarray) -> tuple[np.ndarray, float]:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    h, w = gray.shape
    vis = np.stack([np.clip(gray * 0.30, 0, 255).astype(np.uint8)] * 3, axis=2)
    if h < 8 or w < 8:
        return vis, 0.0
    gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    strong = (gx + gy) > 42.0

    # 5-row alternating scanline parity signature (+ - + -)
    d0 = gray[0:-4] - gray[1:-3]
    d1 = gray[2:-2] - gray[1:-3]
    d2 = gray[2:-2] - gray[3:-1]
    d3 = gray[4:] - gray[3:-1]
    alt = ((d0 * d1 > 0) & (d1 * d2 > 0) & (d2 * d3 > 0))
    amp = np.minimum(np.minimum(np.abs(d0), np.abs(d1)), np.minimum(np.abs(d2), np.abs(d3)))
    raw_bad = np.zeros_like(strong)
    raw_bad[2:-2] = alt & (amp > 9.0) & strong[2:-2]
    # Horizontal continuity (>= 2 of 5 neighbors)
    kern = np.ones((1, 5), dtype=np.uint8)
    bad = cv2.filter2D(raw_bad.astype(np.uint8), -1, kern) >= 2
    bad &= strong

    vis[strong] = (210, 200, 40)  # Cyan clean edges
    vis[bad] = (60, 40, 255)      # Bright red/magenta interlaced bad edges
    strong_n = int(np.sum(strong))
    bad_pct = (100.0 * int(np.sum(bad)) / strong_n) if strong_n > 0 else 0.0
    return vis, round(bad_pct, 3)


class BadEdgeCombDiagnostic(BaseDiagnosticTapPlugin):
    @classmethod
    def describe(cls) -> DiagnosticTapDescriptor:
        return DiagnosticTapDescriptor(
            id="diag_bad_edge_comb",
            version="1.0.0",
            name="Interlace Bad-Edge & Sawtooth Comb Overlay",
            description="Highlights clean structural edges (cyan) vs. interlaced sawtooth comb teeth (red) on Tap A vs Tap B.",
            requires_pair=False,
            params_schema=[{"key": "split", "type": "int", "default": 1, "min": 0, "max": 1}],
        )

    def render(self, bgr_a: np.ndarray, bgr_b: np.ndarray | None, params: dict[str, Any]) -> tuple[np.ndarray, dict[str, Any]]:
        vis_a, pct_a = _comb_edge_overlay(bgr_a)
        if bgr_b is None or int(params.get("split", 1)) == 0:
            cv2.putText(vis_a, f"BAD INTERLACE EDGES: {pct_a:.2f}%", (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 1, cv2.LINE_AA)
            return vis_a, {"bad_edge_pct_a": pct_a, "bad_edge_pct_b": pct_a}
        b = bgr_b if bgr_b.shape == bgr_a.shape else cv2.resize(bgr_b, (bgr_a.shape[1], bgr_a.shape[0]))
        vis_b, pct_b = _comb_edge_overlay(b)
        mid = vis_a.shape[1] // 2
        out = np.concatenate([vis_a[:, :mid], vis_b[:, mid:]], axis=1)
        cv2.line(out, (mid, 0), (mid, out.shape[0]), (56, 189, 248), 2)
        cv2.putText(out, f"TAP A BAD EDGES: {pct_a:.2f}%", (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(out, f"TAP B BAD EDGES: {pct_b:.2f}%", (mid + 12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (110, 255, 190), 1, cv2.LINE_AA)
        return out, {"bad_edge_pct_a": pct_a, "bad_edge_pct_b": pct_b, "delta_bad_edge_pct": round(pct_b - pct_a, 3)}


class ColorOccupancyScopeDiagnostic(BaseDiagnosticTapPlugin):
    @classmethod
    def describe(cls) -> DiagnosticTapDescriptor:
        return DiagnosticTapDescriptor(
            id="diag_color_occupancy",
            version="1.0.0",
            name="Color Space Occupancy (Waveform Parade + UV Vectorscope)",
            description="Broadcast Y/RGB Waveform Parade, Rec.709 UV Chroma Vectorscope, and Legal [16..235] gamut occupancy telemetry for Tap A vs Tap B.",
            requires_pair=False,
            params_schema=[],
        )

    @staticmethod
    def _render_scope_panel(bgr: np.ndarray, title: str, width: int, height: int) -> tuple[np.ndarray, dict[str, Any]]:
        canvas = np.full((height, width, 3), (10, 14, 24), dtype=np.uint8)
        small = cv2.resize(bgr, (320, 180), interpolation=cv2.INTER_AREA)
        yuv = cv2.cvtColor(small, cv2.COLOR_BGR2YUV)
        y = yuv[:, :, 0]
        u = yuv[:, :, 1]
        v = yuv[:, :, 2]

        # Left 55%: RGB Parade (B, G, R side-by-side column density plots)
        parade_w = int(width * 0.56)
        ch_w = max(20, (parade_w - 24) // 3)
        top_y, bot_y = 32, height - 18
        span_y = max(32, bot_y - top_y)
        colors = [(255, 110, 80), (90, 235, 110), (80, 110, 255)]
        for ci in range(3):
            x0 = 10 + ci * (ch_w + 4)
            plane = small[:, :, ci]
            xs = np.linspace(0, plane.shape[1] - 1, ch_w).astype(np.int32)
            samp = plane[:, xs]  # (180, ch_w)
            ys = bot_y - (samp.astype(np.float32) * (span_y / 255.0)).astype(np.int32)
            ys = np.clip(ys, top_y, bot_y - 1)
            for col in range(ch_w):
                canvas[ys[:, col], x0 + col] = colors[ci]
        # Legal broadcast range reference lines (16 & 235)
        for lvl, col in ((16, (90, 90, 110)), (235, (90, 90, 110))):
            ly = int(bot_y - lvl * (span_y / 255.0))
            cv2.line(canvas, (10, ly), (parade_w - 6, ly), col, 1)

        # Right 44%: UV Chroma Vectorscope
        vs_cx = parade_w + (width - parade_w) // 2
        vs_cy = (top_y + bot_y) // 2
        vs_r = max(40, min((width - parade_w) // 2 - 14, span_y // 2 - 8))
        cv2.circle(canvas, (vs_cx, vs_cy), vs_r, (55, 65, 85), 1)
        cv2.circle(canvas, (vs_cx, vs_cy), int(vs_r * 0.5), (38, 46, 62), 1)
        cv2.line(canvas, (vs_cx - vs_r, vs_cy), (vs_cx + vs_r, vs_cy), (45, 55, 72), 1)
        cv2.line(canvas, (vs_cx, vs_cy - vs_r), (vs_cx, vs_cy + vs_r), (45, 55, 72), 1)

        uf = (u.astype(np.float32).ravel() - 128.0) / 128.0
        vf = (v.astype(np.float32).ravel() - 128.0) / 128.0
        px = np.clip((vs_cx + uf * vs_r).astype(np.int32), 0, width - 1)
        py = np.clip((vs_cy - vf * vs_r).astype(np.int32), 0, height - 1)
        canvas[py, px] = (56, 220, 248)

        # Compute quantitative color space occupancy metrics
        below_16 = float(np.mean(y < 16)) * 100.0
        above_235 = float(np.mean(y > 235)) * 100.0
        luma_p05, luma_p95 = float(np.percentile(y, 5)), float(np.percentile(y, 95))
        uv_bins = np.zeros((32, 32), dtype=np.uint8)
        uv_bins[np.clip(u // 8, 0, 31), np.clip(v // 8, 0, 31)] = 1
        chroma_occ_pct = float(np.mean(uv_bins)) * 100.0

        cv2.putText(
            canvas,
            f"{title} | Y[{luma_p05:.0f}..{luma_p95:.0f}] clip<{below_16:.1f}% >{above_235:.1f}% | UV occ {chroma_occ_pct:.1f}%",
            (10, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (226, 232, 240),
            1,
            cv2.LINE_AA,
        )
        return canvas, {
            "luma_p05": round(luma_p05, 1),
            "luma_p95": round(luma_p95, 1),
            "below_legal_16_pct": round(below_16, 2),
            "above_legal_235_pct": round(above_235, 2),
            "uv_gamut_occupancy_pct": round(chroma_occ_pct, 2),
        }

    def render(self, bgr_a: np.ndarray, bgr_b: np.ndarray | None, params: dict[str, Any]) -> tuple[np.ndarray, dict[str, Any]]:
        h, w = bgr_a.shape[:2]
        if bgr_b is None:
            return self._render_scope_panel(bgr_a, "TAP A", w, h)
        half_h = max(180, h // 2)
        pa, ma = self._render_scope_panel(bgr_a, "TAP A", w, half_h)
        pb, mb = self._render_scope_panel(bgr_b, "TAP B", w, h - half_h)
        out = np.concatenate([pa, pb], axis=0)
        cv2.line(out, (0, half_h), (w, half_h), (56, 189, 248), 1)
        return out, {"tap_a": ma, "tap_b": mb}


class BlockGrid8x8Diagnostic(BaseDiagnosticTapPlugin):
    @classmethod
    def describe(cls) -> DiagnosticTapDescriptor:
        return DiagnosticTapDescriptor(
            id="diag_block_grid",
            version="1.0.0",
            name="8x8 Macroblock Compression Seam Map",
            description="Visualizes 8x8 MPEG/H.264 macroblock boundary discontinuities and computes blockiness ratio for Tap A vs Tap B.",
            requires_pair=False,
            params_schema=[],
        )

    @staticmethod
    def _block_map(bgr: np.ndarray) -> tuple[np.ndarray, float]:
        y = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gx = np.abs(np.diff(y, axis=1, append=y[:, -1:]))
        gy = np.abs(np.diff(y, axis=0, append=y[-1:, :]))
        h, w = y.shape
        seam = np.zeros_like(y)
        seam[:, 7::8] = np.maximum(seam[:, 7::8], gx[:, 7::8])
        seam[7::8, :] = np.maximum(seam[7::8, :], gy[7::8, :])
        b_mean = float(np.mean(gx[:, 7::8]) + np.mean(gy[7::8, :])) * 0.5
        i_mean = float(np.mean(gx[:, 3::8]) + np.mean(gy[3::8, :])) * 0.5 + 1e-4
        ratio = b_mean / i_mean
        vis = cv2.applyColorMap(np.clip(seam * 6.0, 0, 255).astype(np.uint8), cv2.COLORMAP_TURBO)
        vis[seam < 2.0] = (8, 12, 22)
        return vis, round(ratio, 4)

    def render(self, bgr_a: np.ndarray, bgr_b: np.ndarray | None, params: dict[str, Any]) -> tuple[np.ndarray, dict[str, Any]]:
        va, ra = self._block_map(bgr_a)
        if bgr_b is None:
            cv2.putText(va, f"8x8 BLOCK RATIO: {ra:.4f}", (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
            return va, {"block_ratio_a": ra}
        b = bgr_b if bgr_b.shape == bgr_a.shape else cv2.resize(bgr_b, (bgr_a.shape[1], bgr_a.shape[0]))
        vb, rb = self._block_map(b)
        mid = va.shape[1] // 2
        out = np.concatenate([va[:, :mid], vb[:, mid:]], axis=1)
        cv2.line(out, (mid, 0), (mid, out.shape[0]), (56, 189, 248), 2)
        cv2.putText(out, f"TAP A 8x8 RATIO: {ra:.4f}", (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(out, f"TAP B 8x8 RATIO: {rb:.4f}", (mid + 12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (110, 255, 190), 1, cv2.LINE_AA)
        return out, {"block_ratio_a": ra, "block_ratio_b": rb, "delta_block_ratio": round(rb - ra, 4)}


class SeamArtifactDiagnostic(BaseDiagnosticTapPlugin):
    @classmethod
    def describe(cls) -> DiagnosticTapDescriptor:
        return DiagnosticTapDescriptor(
            id="diag_seam_artifact",
            version="1.0.0",
            name="ROI Boundary Seam & Halo Artifact Inspector",
            description="Detects sharp artificial gradient seams along the perimeter of regions modified between Tap A and Tap B.",
            requires_pair=True,
            params_schema=[],
        )

    def render(self, bgr_a: np.ndarray, bgr_b: np.ndarray | None, params: dict[str, Any]) -> tuple[np.ndarray, dict[str, Any]]:
        b = bgr_b if bgr_b is not None else bgr_a
        if b.shape != bgr_a.shape:
            b = cv2.resize(b, (bgr_a.shape[1], bgr_a.shape[0]))
        ya = cv2.cvtColor(bgr_a, cv2.COLOR_BGR2GRAY).astype(np.float32)
        yb = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY).astype(np.float32)
        mod = (np.abs(yb - ya) > 2.0).astype(np.uint8)
        ring = cv2.dilate(mod, np.ones((5, 5), np.uint8)) - cv2.erode(mod, np.ones((5, 5), np.uint8))
        # Gradient energy on the modified perimeter ring (after vs before)
        gb = np.abs(cv2.Laplacian(yb, cv2.CV_32F, ksize=3))
        ga = np.abs(cv2.Laplacian(ya, cv2.CV_32F, ksize=3))
        ring_m = ring > 0
        seam_score = float(np.mean(np.maximum(0.0, gb[ring_m] - ga[ring_m]))) if np.any(ring_m) else 0.0

        vis = (b.astype(np.float32) * 0.45).astype(np.uint8)
        vis[mod > 0] = np.clip(vis[mod > 0].astype(np.int32) + np.array([0, 45, 0]), 0, 255).astype(np.uint8)
        hot_seam = ring_m & ((gb - ga) > 8.0)
        vis[hot_seam] = (40, 40, 255)
        cv2.putText(
            vis,
            f"SEAM ARTIFACT SCORE: {seam_score:.2f} | ring_px={int(np.sum(ring_m)):,} | hot_seam_px={int(np.sum(hot_seam)):,}",
            (12, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        return vis, {
            "seam_score": round(seam_score, 3),
            "ring_pixels": int(np.sum(ring_m)),
            "hot_seam_pixels": int(np.sum(hot_seam)),
        }


class DiagnosticTapRegistry:
    def __init__(self) -> None:
        self._plugins: dict[str, BaseDiagnosticTapPlugin] = {}
        for cls in (
            DiffHeatmapDiagnostic,
            BadEdgeCombDiagnostic,
            ColorOccupancyScopeDiagnostic,
            BlockGrid8x8Diagnostic,
            SeamArtifactDiagnostic,
        ):
            inst = cls()
            self._plugins[cls.describe().id] = inst

    def list_plugins(self) -> list[dict[str, Any]]:
        return [p.describe().to_dict() for p in self._plugins.values()]

    def get(self, diag_id: str) -> BaseDiagnosticTapPlugin | None:
        return self._plugins.get(str(diag_id))

    def render_jpeg(
        self,
        diag_id: str,
        bgr_a: np.ndarray,
        bgr_b: np.ndarray | None = None,
        params: dict[str, Any] | None = None,
        quality: int = 88,
    ) -> tuple[bytes, dict[str, Any]]:
        plug = self.get(diag_id)
        if plug is None:
            raise KeyError(f"Unknown diagnostic tap plugin: {diag_id}")
        vis, metrics = plug.render(bgr_a, bgr_b, params or {})
        ok, enc = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
        if not ok:
            raise RuntimeError("Failed to JPEG-encode diagnostic visualization")
        return bytes(enc), metrics


_DIAG_REG: DiagnosticTapRegistry | None = None


def get_diagnostic_tap_registry() -> DiagnosticTapRegistry:
    global _DIAG_REG
    if _DIAG_REG is None:
        _DIAG_REG = DiagnosticTapRegistry()
    return _DIAG_REG
