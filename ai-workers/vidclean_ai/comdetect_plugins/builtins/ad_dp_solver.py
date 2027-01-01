"""
Decomposed Bidirectional Time-Symmetric DP Commercial Detector: `ad_dp_solver@2.0.0`

Decomposes the legacy monolithic C++ commercial detector (`core-cpp/src/comdetect.cpp`
PASS C/D/E/F + `bidirectional_timeline_kernel`) into a standalone, modular detector plugin
that operates on the shared single-pass GPU `StreamFeatures` bus and runs **in parallel**
with `comskip_blocks@1.0.0`, `ad_fingerprint@2.0.0`, and any other registered break detectors.

Algorithm (faithful vectorized decomposition of the legacy DP solver):
  1. Adaptive video luma floor (`p02`, `p50`) & 1-second multi-signal grid
     (`g_bug[4]`, `g_blk`, `g_cut`, `g_sil`, `g_deep_sil`, `g_rms`, `g_crest`, `g_flux`, `g_lbox`).
  2. Multi-corner BUG persistence & drop-gate dominant-corner selector.
  3. Bidirectional time-symmetric 1s timeline scorer (`R_int`, forward `S_start`,
     time-reversed `S_end`).
  4. Global Dynamic Programming optimal break segmentation with 10s/15s broadcast
     duration priors and minimum show act spacing.
  5. Precision deep-silence + adaptive-darkness boundary snapping (including delayed-BUG
     return lookback and top-left TV-rating resumption check).
  6. Commercial-free act-break phantom guard.

Never writes final cuts directly — emits standardized `DetectorReport(kind="interval")`
proposals for multi-detector adjudication by `ad_resolver@3.0.0`.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from vidclean_ai.comdetect_plugins.api import (
    BaseDetectorPlugin,
    DetectorContext,
    DetectorReport,
    PluginDescriptor,
)
from vidclean_ai.comdetect_plugins.feature_bus import StreamFeatures, ensure_stream_features

CORNER_NAMES = ("top_left", "top_right", "bottom_left", "bottom_right")


def _adaptive_darkness(luma: np.ndarray, floor_p02: float, luma_range: float) -> np.ndarray:
    """Adaptive darkness score in [0, 1] relative to the recording's own 2nd-percentile floor."""
    norm = (luma - floor_p02) / max(25.0, luma_range)
    # Dark frames sit near floor_p02 (norm <= 0.14); smoothly ramp to 0 by norm = 0.28
    d = np.clip((0.28 - norm) / 0.20, 0.0, 1.0)
    return d.astype(np.float32)


def _rolling_mean_excl(arr: np.ndarray, radius: int, direction: str) -> np.ndarray:
    """
    Fast prefix-sum window mean:
      direction == 'pre'  -> mean(arr[max(0, t-radius) : max(0, t-1)])
      direction == 'post' -> mean(arr[min(T, t+1)      : min(T, t+radius)])
    Matches `mean_w(arr, t-12, t-1)` and `mean_w(arr, t+1, t+12)` in `bidirectional_timeline_kernel`.
    """
    T = len(arr)
    pref = np.empty(T + 1, dtype=np.float64)
    pref[0] = 0.0
    np.cumsum(arr, dtype=np.float64, out=pref[1:])
    idx = np.arange(T)
    if direction == "pre":
        a = np.maximum(0, idx - radius)
        b = np.maximum(0, idx - 1)
    elif direction == "post":
        a = np.minimum(T, idx + 1)
        b = np.minimum(T, idx + radius)
    elif direction == "pre_lbox":
        a = np.maximum(0, idx - radius)
        b = idx
    else:  # post_lbox
        a = idx
        b = np.minimum(T, idx + radius)
    cnt = np.maximum(1, b - a)
    out = np.where(b > a, (pref[b] - pref[a]) / cnt, 0.0)
    return out.astype(np.float32)


def _rolling_max(arr: np.ndarray, left: int, right: int) -> np.ndarray:
    """Sliding window max over [t - left, t + right] inclusive."""
    T = len(arr)
    out = arr.copy()
    for shift in range(-left, right + 1):
        if shift == 0:
            continue
        if shift < 0:
            k = -shift
            if k < T:
                out[k:] = np.maximum(out[k:], arr[:-k])
        else:
            k = shift
            if k < T:
                out[:-k] = np.maximum(out[:-k], arr[k:])
    return out


def _snap_boundary_from_features(
    v_pts: np.ndarray,
    v_dark: np.ndarray,
    a_deep_sil: np.ndarray,
    a_hz: float,
    est_sec: float,
    min_sec: float,
    max_sec: float,
    is_start: bool,
) -> tuple[float, bool, float]:
    """
    Offline/VRAM feature-based boundary snap onto deep-silence + adaptive-darkness clusters.
    Mirrors `snap_boundary_from_features` in `core-cpp/src/comdetect.cpp`.
    """
    n_a = len(a_deep_sil)
    if n_a == 0 or max_sec <= min_sec:
        return est_sec, False, 0.0

    b_min = max(0, int(math.floor(min_sec * a_hz)))
    b_max = min(n_a - 1, int(math.ceil(max_sec * a_hz)))

    best_t = est_sec
    best_score = -1e9
    best_bs = False
    best_fade = 0.0

    b = b_min
    while b <= b_max:
        if not a_deep_sil[b]:
            b += 1
            continue
        b_end = b
        while b_end <= b_max and (
            a_deep_sil[b_end] or (b_end + 1 <= b_max and a_deep_sil[b_end + 1])
        ):
            b_end += 1
        run_len = b_end - b
        if run_len >= 2:
            t0 = (b + 0.5) / a_hz
            t1 = (min(b_end - 1, b_max) + 0.5) / a_hz
            mid_t = 0.5 * (t0 + t1)

            # Adaptive darkness near mid_t (+-2.2s)
            i0 = int(np.searchsorted(v_pts, mid_t - 2.2, side="left"))
            i1 = int(np.searchsorted(v_pts, mid_t + 2.2, side="right"))
            dark = float(np.max(v_dark[i0:i1])) if i1 > i0 else 0.0

            fade_est = min(1.0, 0.35 + 0.65 * dark) if dark >= 0.45 else (0.25 if run_len >= 4 else 0.0)
            is_bs = (dark >= 0.30) or (run_len >= 4)
            dist_pen = (0.4 * abs(mid_t - est_sec)) if is_start else (0.04 * abs(mid_t - est_sec))
            sc = 4.0 * dark + 0.35 * min(run_len, 15) + (0.0 if is_start else 0.05 * (mid_t - min_sec)) - dist_pen
            if is_bs and sc > best_score:
                best_score = sc
                best_t = mid_t
                best_bs = True
                best_fade = fade_est
        b = b_end + 1

    if best_bs:
        return best_t, True, best_fade
    return est_sec, False, 0.0


class AdDpSolverDetector(BaseDetectorPlugin):
    """
    Standalone decomposed Bidirectional Time-Symmetric DP Commercial Detector (`ad_dp_solver@2.0.0`).
    Runs concurrently alongside `comskip_blocks@1.0.0` on the shared single-pass GPU `StreamFeatures`.
    """

    @classmethod
    def describe(cls) -> PluginDescriptor:
        return PluginDescriptor(
            id="ad_dp_solver",
            version="2.0.0",
            kind="detector",
            name="Decomposed Bidirectional Signal DP Commercial Detector",
            description=(
                "Decomposed successor to the legacy monolithic CUDA DP commercial detector: "
                "global time-symmetric bidirectional DP segmentation over shared GPU StreamFeatures "
                "(designed to run in parallel with ComSkip and be adjudicated)."
            ),
            default_enabled=True,
            default_weight=1.10,
            params_schema=[
                {"name": "break_entry_threshold_bug", "type": "float", "default": 42.0, "min": 15.0, "max": 90.0},
                {"name": "break_entry_threshold_nobug", "type": "float", "default": 28.0, "min": 10.0, "max": 70.0},
                {"name": "min_show_gap_sec", "type": "float", "default": 180.0, "min": 30.0, "max": 360.0},
            ],
        )

    def run(self, ctx: DetectorContext) -> list[DetectorReport]:
        desc = self.describe()
        sf = ensure_stream_features(ctx)
        if sf is None or len(sf.v_pts) < 10 or sf.duration_sec < 60.0:
            return []

        T = max(1, int(math.ceil(sf.duration_sec)))
        avail = sf.available_metrics

        # 1. Adaptive luma distribution
        if "luma_mean" in avail or len(sf.luma_mean) > 0:
            floor_p02 = float(np.percentile(sf.luma_mean, 2))
            med_p50 = float(np.median(sf.luma_mean))
            luma_range = max(25.0, med_p50 - floor_p02)
            v_dark = _adaptive_darkness(sf.luma_mean, floor_p02, luma_range)
        else:
            v_dark = np.zeros(len(sf.v_pts), dtype=np.float32)

        # 2. Populate 1-second video grid via nearest-preceding keyframe sample
        grid_t = np.arange(T, dtype=np.float64) + 0.5
        vi = np.clip(np.searchsorted(sf.v_pts, grid_t, side="right") - 1, 0, len(sf.v_pts) - 1)

        corner_bug = sf.corner_bug_corr[:, vi].astype(np.float32)  # (4, T)
        g_blk = v_dark[vi].astype(np.float32)
        g_cut = np.minimum(1.0, sf.scene_diff[vi] * 3.0 + sf.hist_diff[vi] * 1.5).astype(np.float32)
        g_lbox = sf.letterbox_score[vi].astype(np.float32)

        # 3. Populate 1-second audio grid from 10 Hz bins
        g_rms = np.full(T, -30.0, dtype=np.float32)
        g_crest = np.full(T, 15.0, dtype=np.float32)
        g_flux = np.zeros(T, dtype=np.float32)
        g_sil = np.zeros(T, dtype=np.float32)
        g_deep_sil = np.zeros(T, dtype=np.float32)

        a_hz = max(1.0, float(sf.audio_hz or 10.0))
        bins_per_sec = max(1, int(round(a_hz)))
        n_a = len(sf.a_rms_db)
        if n_a >= bins_per_sec:
            t_full = min(T, n_a // bins_per_sec)
            if t_full > 0:
                end_a = t_full * bins_per_sec
                g_rms[:t_full] = sf.a_rms_db[:end_a].reshape(t_full, bins_per_sec).mean(axis=1)
                g_crest[:t_full] = sf.a_crest_db[:end_a].reshape(t_full, bins_per_sec).mean(axis=1)
                g_flux[:t_full] = sf.a_flux[:end_a].reshape(t_full, bins_per_sec).max(axis=1)
                sil_c = sf.a_is_silence[:end_a].reshape(t_full, bins_per_sec).sum(axis=1)
                deep_c = sf.a_is_deep_silence[:end_a].reshape(t_full, bins_per_sec).sum(axis=1)
                g_sil[:t_full] = np.where(sil_c >= 1, np.minimum(1.0, sil_c * 0.5), 0.0).astype(np.float32)
                g_deep_sil[:t_full] = np.where(deep_c >= 2, np.minimum(1.0, deep_c * 0.4), 0.0).astype(np.float32)

        med_rms = float(np.median(g_rms))
        med_crest = float(np.median(g_crest))
        med_cut = float(np.median(g_cut))

        # 4. Select true primary persistent network BUG across all 4 corners
        best_corner = -1
        best_rank = -1.0
        best_med_bug = 0.0
        best_persist = 0.0

        for c in range(4):
            cb = corner_bug[c]
            mc = float(np.median(cb))
            if mc < 0.25:
                continue
            persist = float(np.mean(cb >= 0.45 * mc))
            min_p = 0.55 if c == 0 else 0.45
            if persist < min_p:
                continue

            drop_events = 0
            aligned_drops = 0
            t = 12
            while t + 12 < T:
                pre_avg = float(np.mean(cb[t - 6 : t]))
                post_avg = float(np.mean(cb[t + 1 : t + 7]))
                if pre_avg >= 0.60 * mc and post_avg <= 0.28 * mc:
                    drop_events += 1
                    w0 = max(0, t - 6)
                    w1 = min(T, t + 7)
                    has_gate = bool(
                        np.any(
                            (g_blk[w0:w1] >= 0.45)
                            | (g_deep_sil[w0:w1] >= 0.35)
                            | ((g_blk[w0:w1] >= 0.25) & (g_sil[w0:w1] >= 0.40))
                        )
                    )
                    if has_gate:
                        aligned_drops += 1
                    t += 20
                t += 1

            align_frac = (aligned_drops / float(drop_events)) if drop_events > 0 else 0.0
            corner_prior = 0.85 if c == 0 else 1.0
            rank = corner_prior * persist * (1.0 + 0.85 * align_frac)
            if rank > best_rank:
                best_rank = rank
                best_corner = c
                best_med_bug = mc
                best_persist = persist

        dom_corner = best_corner if best_corner >= 0 else sf.initial_dom_corner
        if best_corner >= 0:
            g_bug = corner_bug[best_corner]
            med_bug = best_med_bug
            bug_persist = best_persist
        elif dom_corner >= 0:
            g_bug = corner_bug[dom_corner]
            med_bug = float(np.median(g_bug))
            bug_persist = float(np.mean(g_bug >= 0.45 * med_bug)) if med_bug > 0 else 0.0
        else:
            g_bug = np.zeros(T, dtype=np.float32)
            med_bug = 0.0
            bug_persist = 0.0

        min_bug_persist = 0.55 if dom_corner == 0 else 0.45
        has_strong_bug = (best_corner >= 0) and (med_bug >= 0.25) and (bug_persist >= min_bug_persist)

        # 5-second smoothed normalized BUG track
        if has_strong_bug:
            kernel5 = np.ones(5, dtype=np.float32) / 5.0
            s_bug = (np.convolve(g_bug, kernel5, mode="same") / max(0.15, med_bug)).astype(np.float32)
        else:
            s_bug = np.zeros(T, dtype=np.float32)

        # 5. Vectorized Bidirectional Time-Symmetric 1s Timeline Scorer (exact mirror of CUDA Kernel 6)
        r_int = np.zeros(T, dtype=np.float32)
        if has_strong_bug:
            r_int += np.where(
                s_bug < 0.45,
                1.15 * (1.0 - s_bug / 0.45),
                np.where(s_bug > 0.65, -1.35 * np.minimum(1.0, (s_bug - 0.65) / 0.35), 0.0),
            ).astype(np.float32)

        loud_delta = np.clip((g_rms - med_rms) / 6.0, -1.0, 1.5)
        comp_delta = np.clip((med_crest - g_crest) / 4.0, -1.0, 1.5)
        cut_delta = np.clip((g_cut - med_cut) / max(0.08, med_cut), -0.5, 1.5)
        w_aux = 0.22 if has_strong_bug else 0.75
        r_int += (w_aux * (0.45 * loud_delta + 0.35 * comp_delta + 0.35 * cut_delta)).astype(np.float32)
        if not has_strong_bug:
            r_int -= 0.18

        sil_near = _rolling_max(g_sil, 2, 2)
        dark_near = _rolling_max(g_blk, 2, 2)
        deep_gate = _rolling_max(g_deep_sil, 2, 2)
        flux_near = _rolling_max(g_flux, 1, 1)
        lbox_jump = np.abs(_rolling_mean_excl(g_lbox, 6, "pre_lbox") - _rolling_mean_excl(g_lbox, 6, "post_lbox"))

        bug_pre = _rolling_mean_excl(s_bug, 12, "pre")
        bug_post = _rolling_mean_excl(s_bug, 12, "post")
        rms_pre = _rolling_mean_excl(g_rms, 12, "pre")
        rms_post = _rolling_mean_excl(g_rms, 12, "post")
        cr_pre = _rolling_mean_excl(g_crest, 12, "pre")
        cr_post = _rolling_mean_excl(g_crest, 12, "post")
        cut_pre = _rolling_mean_excl(g_cut, 12, "pre")
        cut_post = _rolling_mean_excl(g_cut, 12, "post")

        # Forward START score
        bug_drop = np.maximum(0.0, bug_pre - bug_post) if has_strong_bug else np.zeros(T, dtype=np.float32)
        rms_jump = np.maximum(0.0, (rms_post - rms_pre) / 5.0)
        cr_drop = np.maximum(0.0, (cr_pre - cr_post) / 4.0)
        cut_jump = np.maximum(0.0, cut_post - cut_pre)
        other_ev = np.clip(sil_near + deep_gate + bug_drop + 0.5 * rms_jump + 0.5 * cut_jump + 0.4 * flux_near, 0.0, 1.0)
        s_start = (
            14.5 * bug_drop + 3.5 * sil_near + 3.5 * (dark_near * other_ev)
            + 3.5 * deep_gate + 2.6 * rms_jump + 1.8 * cr_drop
            + 2.2 * cut_jump + 2.0 * flux_near + 3.0 * lbox_jump
        ).astype(np.float64)

        # Time-reversed END score
        bug_drop_rev = np.maximum(0.0, bug_post - bug_pre) if has_strong_bug else np.zeros(T, dtype=np.float32)
        rms_jump_rev = np.maximum(0.0, (rms_pre - rms_post) / 5.0)
        cr_drop_rev = np.maximum(0.0, (cr_post - cr_pre) / 4.0)
        cut_jump_rev = np.maximum(0.0, cut_pre - cut_post)
        other_ev_rev = np.clip(sil_near + deep_gate + bug_drop_rev + 0.5 * rms_jump_rev + 0.5 * cut_jump_rev + 0.4 * flux_near, 0.0, 1.0)
        s_end = (
            14.5 * bug_drop_rev + 3.5 * sil_near + 3.5 * (dark_near * other_ev_rev)
            + 3.5 * deep_gate + 2.6 * rms_jump_rev + 1.8 * cr_drop_rev
            + 2.2 * cut_jump_rev + 2.0 * flux_near + 3.0 * lbox_jump
        ).astype(np.float64)

        # 6. Vectorized Global Dynamic Programming Optimal Break Segmentation
        pref_r = np.empty(T + 1, dtype=np.float64)
        pref_r[0] = 0.0
        np.cumsum(r_int, dtype=np.float64, out=pref_r[1:])

        min_ad_dur = 25 if T >= 600 else 8
        max_ad_dur = 450 if T >= 600 else min(450, T // 2)
        min_show_gap = int(round(float(ctx.params.get("min_show_gap_sec", 180.0)))) if T >= 600 else 12
        step_s = 2 if T >= 600 else 1
        N = (T + step_s - 1) // step_s
        gap_steps = max(1, min_show_gap // step_s)

        thr_bug = float(ctx.params.get("break_entry_threshold_bug", 42.0))
        thr_nobug = float(ctx.params.get("break_entry_threshold_nobug", 28.0))
        entry_thr = thr_bug if has_strong_bug else thr_nobug

        # Precompute duration_prior table for d in 0..max_ad_dur
        d_vals = np.arange(max_ad_dur + 1, dtype=np.float64)
        dur_prior = np.full(max_ad_dur + 1, -1e6, dtype=np.float64)
        valid_d = (d_vals >= 12) & (d_vals <= 480)
        sc_d = np.zeros_like(d_vals)
        sc_d = np.where((d_vals >= 45) & (d_vals <= 360), 8.0, sc_d)
        sc_d = np.where((d_vals >= 25) & (d_vals < 45), 2.0, sc_d)
        sc_d = np.where(d_vals > 360, -0.08 * (d_vals - 360.0), sc_d)
        rem10 = np.mod(d_vals, 10.0)
        dist10 = np.minimum(rem10, 10.0 - rem10)
        rem15 = np.mod(d_vals, 15.0)
        dist15 = np.minimum(rem15, 15.0 - rem15)
        dist_grid = np.minimum(dist10, dist15)
        sc_d += np.where(dist_grid <= 3.0, 5.0 * (1.0 - dist_grid / 3.0), 0.0)
        dur_prior[valid_d] = sc_d[valid_d]

        dp = np.zeros(N + 1, dtype=np.float64)
        prev_state = np.full(N + 1, -1, dtype=np.int32)

        s_sec_all = np.arange(N + 1, dtype=np.int32) * step_s
        s_sec_clamped = np.minimum(T - 1, s_sec_all)
        pref_r_at_j = pref_r[s_sec_clamped]
        s_start_at_j = s_start[s_sec_clamped]

        for i in range(1, N + 1):
            best_val = dp[i - 1]
            best_j = -1
            e_sec = min(T - 1, i * step_s)
            j_min = max(0, (e_sec - max_ad_dur + step_s - 1) // step_s)
            j_max = (e_sec - min_ad_dur) // step_s
            if j_max >= j_min:
                js = np.arange(j_min, j_max + 1, dtype=np.int32)
                ds = e_sec - js * step_s
                interior = pref_r[e_sec] - pref_r_at_j[js]
                pos_mask = interior > 0.0
                if np.any(pos_mask):
                    js_p = js[pos_mask]
                    ds_p = ds[pos_mask]
                    seg_sc = interior[pos_mask] + s_start_at_j[js_p] + s_end[e_sec] + dur_prior[ds_p] - entry_thr
                    seg_ok = seg_sc > 0.0
                    if np.any(seg_ok):
                        js_ok = js_p[seg_ok]
                        prev_ok = np.maximum(0, js_ok - gap_steps)
                        cands = dp[prev_ok] + seg_sc[seg_ok]
                        k_best = int(np.argmax(cands))
                        if cands[k_best] > best_val:
                            best_val = float(cands[k_best])
                            best_j = int(js_ok[k_best])
            dp[i] = best_val
            prev_state[i] = best_j

        raw_breaks: list[tuple[int, int]] = []
        cur = N
        while cur > 0:
            if prev_state[cur] >= 0:
                j = int(prev_state[cur])
                raw_breaks.append((j * step_s, min(T - 1, cur * step_s)))
                cur = max(0, j - gap_steps)
            else:
                cur -= 1
        raw_breaks.reverse()

        # 7. Detect transient Top-Left TV-Rating badges (PASS E)
        rating_onsets: list[float] = []
        if T >= 600 and not (has_strong_bug and dom_corner == 0) and len(sf.top_left_edge_density) == len(sf.v_pts):
            med_tl = float(np.median(sf.top_left_edge_density))
            idx_v = 0
            nv = len(sf.v_pts)
            while idx_v < nv:
                if sf.top_left_edge_density[idx_v] > med_tl + 0.035 and sf.top_left_static[idx_v] >= 0.45:
                    j_v = idx_v
                    while j_v < nv and sf.top_left_edge_density[j_v] > med_tl + 0.020:
                        j_v += 1
                    dur_box = float(sf.v_pts[j_v - 1] - sf.v_pts[idx_v])
                    if 3.5 <= dur_box <= 28.0:
                        rating_onsets.append(float(sf.v_pts[idx_v]))
                    idx_v = j_v
                else:
                    idx_v += 1

        # 8. Precision Boundary Snapping (PASS D) + Phantom Filter (PASS F)
        reports: list[DetectorReport] = []
        ad_idx = 0
        for s_est, e_est in raw_breaks:
            b_drop_chk = float(max(0.0, np.mean(s_bug[max(0, s_est - 12) : max(1, s_est)]) - np.mean(s_bug[min(T - 1, s_est + 1) : min(T, s_est + 13)]))) if has_strong_bug else 1.0
            b_ret_chk = float(max(0.0, np.mean(s_bug[min(T - 1, e_est + 1) : min(T, e_est + 13)]) - np.mean(s_bug[max(0, e_est - 12) : max(1, e_est)]))) if has_strong_bug else 1.0
            if T >= 600 and has_strong_bug:
                if s_est < 180 and b_drop_chk < 0.15:
                    continue
                if e_est > T - 150 and b_ret_chk < 0.15:
                    continue

            s_exact, snap_s, fade_s = _snap_boundary_from_features(
                sf.v_pts, v_dark, sf.a_is_deep_silence, a_hz,
                float(s_est), max(0.0, float(s_est) - 6.0), min(sf.duration_sec, float(s_est) + 6.0),
                is_start=True,
            )
            e_min = max(s_exact + 45.0, float(e_est) - 62.0) if has_strong_bug else max(s_exact + 10.0, float(e_est) - 6.0)
            e_max = min(sf.duration_sec, float(e_est) + 6.0)
            if e_min < e_max:
                e_exact, snap_e, fade_e = _snap_boundary_from_features(
                    sf.v_pts, v_dark, sf.a_is_deep_silence, a_hz,
                    float(e_est), e_min, e_max, is_start=False,
                )
            else:
                e_exact, snap_e, fade_e = float(e_est), False, 0.0

            # PASS E: If a TV-rating badge appeared inside the tail of this break, snap END earlier to it
            for t_rat in rating_onsets:
                if s_exact + 45.0 <= t_rat <= e_exact - 12.0:
                    r_end, r_bs, r_fade = _snap_boundary_from_features(
                        sf.v_pts, v_dark, sf.a_is_deep_silence, a_hz,
                        max(s_exact + 45.0, t_rat - 3.0),
                        max(s_exact + 45.0, t_rat - 12.0),
                        min(sf.duration_sec, t_rat + 2.0),
                        is_start=False,
                    )
                    if r_bs and r_end > s_exact + 45.0:
                        e_exact, snap_e, fade_e = r_end, True, max(fade_e, r_fade)
                    break

            dur = e_exact - s_exact
            if dur <= 5.0:
                continue

            interior = float(pref_r[min(T, e_est)] - pref_r[min(T, s_est)])
            loud_db = float(np.mean(g_rms[max(0, s_est) : min(T, e_est + 1)]) - med_rms)
            cut_rate = float(np.mean(g_cut[max(0, s_est) : min(T, e_est + 1)]) * 60.0)
            deep_inspected_e = fade_e < 0.20

            # PASS F: Commercial-Free Act-Break Phantom Guard
            rating_at_start = any((s_exact - 2.0) <= tr <= (s_exact + 22.0) for tr in rating_onsets)
            no_end_fade = fade_e < 0.12
            delayed_bug_phantom = (
                has_strong_bug and no_end_fade and deep_inspected_e
                and ((rating_at_start and dur < 85.0) or (dur < 65.0 and (loud_db < -1.5 or not snap_e)))
            )
            no_bug_scene_fade = (
                (not has_strong_bug)
                and (
                    (not (snap_s and snap_e))
                    or (loud_db < -1.0 and (fade_s < 0.15 or fade_e < 0.15 or cut_rate < 20.0))
                )
            )
            if delayed_bug_phantom or no_bug_scene_fade:
                continue

            ad_idx += 1
            total_sc = round(interior + float(s_start[min(T - 1, s_est)]) + float(s_end[min(T - 1, e_est)]), 1)
            avg_r = interior / max(1.0, dur)
            conf = round(min(0.97, max(0.45, 0.55 + 0.35 * avg_r + (0.08 if (snap_s and snap_e) else 0.0))), 3)
            edge_err = 0.75 if (snap_s and snap_e) else (2.2 if (snap_s or snap_e) else 4.5)

            reports.append(
                DetectorReport(
                    detector=desc.id,
                    version=desc.version,
                    kind="interval",
                    start_sec=round(s_exact, 3),
                    end_sec=round(e_exact, 3),
                    says="ad",
                    confidence=conf,
                    edge_error_sec=edge_err,
                    evidence={
                        "detector_family": "dp_signal_solver",
                        "break_id": f"dp_{ad_idx}",
                        "total_score": total_sc,
                        "start_score": round(float(s_start[min(T - 1, s_est)]), 2),
                        "end_score": round(float(s_end[min(T - 1, e_est)]), 2),
                        "bug_drop_delta": round(b_drop_chk, 3) if has_strong_bug else 0.0,
                        "bug_return_delta": round(b_ret_chk, 3) if has_strong_bug else 0.0,
                        "loudness_delta_db": round(loud_db, 2),
                        "cut_rate_per_min": round(cut_rate, 1),
                        "snapped_start_black_silence": snap_s,
                        "snapped_end_black_silence": snap_e,
                        "start_fade_score": round(fade_s, 3),
                        "end_fade_score": round(fade_e, 3),
                        "dominant_bug_corner": dom_corner,
                        "dominant_bug_name": CORNER_NAMES[dom_corner] if 0 <= dom_corner < 4 else "none",
                        "has_strong_bug": has_strong_bug,
                    },
                )
            )

        ctx.shared["ad_dp_solver_ran"] = True
        return reports


PLUGIN_CLASS = AdDpSolverDetector
