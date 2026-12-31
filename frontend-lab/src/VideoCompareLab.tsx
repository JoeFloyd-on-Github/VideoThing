import { useEffect, useRef, useState } from 'react';
import { Activity, Layers, Pause, Play, SkipBack, SkipForward, Columns2 } from 'lucide-react';

export interface ColorToneStats {
  brightness: { before: number; after: number; delta: number };
  contrast: { before: number; after: number; delta: number; range_before: number; range_after: number };
  saturation: { before: number; after: number; delta: number };
  color_balance: {
    r_before: number; r_after: number; r_delta: number;
    g_before: number; g_after: number; g_delta: number;
    b_before: number; b_after: number; b_delta: number;
  };
  histograms: {
    luma_before: number[]; luma_after: number[];
    r_before: number[]; r_after: number[];
    g_before: number[]; g_after: number[];
    b_before: number[]; b_after: number[];
  };
}

export interface PerFramePoint {
  frame: number;
  t_sec: number;
  ssim: number;
  psnr_db: number;
  sharpness_retention_pct: number;
  comb_before: number;
  comb_after: number;
  block_before: number;
  block_after: number;
}

export interface StageHeatmap {
  id: string;
  label: string;
  url: string;
  b64?: string;
  mean_abs_diff: number;
}

interface Props {
  sessionId: string;
  mode: string;
  loopFps: number;
  loopFrames: number;
  alignedOffset: number;
  videoUrls: { orig: string; proc: string; diff: string; edges?: string };
  stageHeatmaps?: StageHeatmap[];
  taps?: Array<{ index: number; label: string }>;
  tapBaseUrl?: string;
  diagnosticBaseUrl?: string;
  colorTone?: ColorToneStats;
  perFrame?: PerFramePoint[];
}

function buildPolyline(vals: number[], w: number, h: number, maxVal: number): string {
  if (!vals.length) return '';
  const step = w / Math.max(1, vals.length - 1);
  return vals
    .map((v, i) => {
      const x = (i * step).toFixed(1);
      const y = (h - (Math.min(v, maxVal) / Math.max(1e-6, maxVal)) * (h - 6) - 3).toFixed(1);
      return `${x},${y}`;
    })
    .join(' ');
}

function BipolarBar({ label, before, after, delta, scaleMax, unit = '' }: {
  label: string; before: number; after: number; delta: number; scaleMax: number; unit?: string;
}) {
  const pct = Math.min(50, (Math.abs(delta) / Math.max(0.01, scaleMax)) * 50);
  const pos = delta >= 0;
  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 3 }}>
      <div className="mono" style={{ display: 'flex', justifyContent: 'space-between', fontSize: 11 }}>
        <span style={{ color: '#cbd5e1', fontWeight: 600 }}>{label}</span>
        <span>
          <span style={{ color: '#94a3b8' }}>{before.toFixed(1)} → {after.toFixed(1)}{unit}</span>{' '}
          <strong style={{ color: Math.abs(delta) < 0.5 ? '#94a3b8' : pos ? '#38bdf8' : '#f59e0b' }}>
            ({delta >= 0 ? '+' : ''}{delta.toFixed(2)})
          </strong>
        </span>
      </div>
      <div style={{ position: 'relative', height: 8, borderRadius: 4, background: '#0b1220', overflow: 'hidden', border: '1px solid rgba(148,163,184,0.16)' }}>
        <div style={{ position: 'absolute', left: '50%', top: 0, bottom: 0, width: 1, background: 'rgba(148,163,184,0.45)' }} />
        <div
          style={{
            position: 'absolute',
            top: 0,
            bottom: 0,
            left: pos ? '50%' : `${50 - pct}%`,
            width: `${pct}%`,
            background: pos ? '#38bdf8' : '#f59e0b',
          }}
        />
      </div>
    </div>
  );
}

export default function VideoCompareLab({
  sessionId,
  mode,
  loopFps,
  loopFrames,
  alignedOffset,
  videoUrls,
  stageHeatmaps,
  taps,
  tapBaseUrl,
  diagnosticBaseUrl,
  colorTone,
  perFrame,
}: Props) {
  const [viewMode, setViewMode] = useState<'side_by_side' | 'edges' | 'slider' | 'diff'>('side_by_side');
  const [sliderPct, setSliderPct] = useState<number>(50);
  const [playing, setPlaying] = useState<boolean>(true);
  const [curTime, setCurTime] = useState<number>(0);
  const [rawFrameIdx, setRawFrameIdx] = useState<number>(0);
  const [histChannel, setHistChannel] = useState<'luma' | 'rgb'>('luma');
  const [heatmapStageId, setHeatmapStageId] = useState<string>('final');
  const [tapA, setTapA] = useState<number>(0);
  const [tapB, setTapB] = useState<number>(-1);
  const [diagId, setDiagId] = useState<string>('diag_diff_heatmap');
  const [diagGain, setDiagGain] = useState<number>(6);

  const isRawFrameMode = Boolean(videoUrls?.orig && videoUrls.orig.includes('/frame/'));
  const hasTapBus = Boolean(isRawFrameMode && tapBaseUrl && diagnosticBaseUrl && taps && taps.length > 0);
  const effectiveTapB = tapB < 0 && taps && taps.length > 0 ? taps[taps.length - 1].index : tapB;
  const tapALabel = (taps || []).find((t) => t.index === tapA)?.label || `Tap ${tapA}`;
  const tapBLabel = (taps || []).find((t) => t.index === effectiveTapB)?.label || mode;

  const urlForTap = (idx: number, fIdx: number, w = 1280) =>
    hasTapBus ? `${tapBaseUrl}/${idx}/${fIdx}.jpg?w=${w}` : `${idx === 0 ? videoUrls.orig : videoUrls.proc}/${fIdx}.jpg?w=${w}`;
  const urlForDiag = (fIdx: number, w = 960) =>
    hasTapBus
      ? `${diagnosticBaseUrl}/${encodeURIComponent(diagId)}/${fIdx}.jpg?tap_a=${tapA}&tap_b=${effectiveTapB}&gain=${diagGain}&w=${w}`
      : `${activeHeatmap.url}/${fIdx}.jpg?w=${w}`;

  const activeHeatmap =
    stageHeatmaps && stageHeatmaps.length > 0
      ? stageHeatmaps.find((h) => h.id === heatmapStageId) || stageHeatmaps[0]
      : { id: 'final', label: 'End of Chain (Final vs Orig)', url: videoUrls.diff, mean_abs_diff: 0 };

  const origRef = useRef<HTMLVideoElement | null>(null);
  const procRef = useRef<HTMLVideoElement | null>(null);
  const diffRef = useRef<HTMLVideoElement | null>(null);
  const edgesRef = useRef<HTMLVideoElement | null>(null);

  // Reset on new session
  useEffect(() => {
    setHeatmapStageId('final');
    setTapA(0);
    setTapB(-1);
    setPlaying(true);
    setCurTime(0);
    setRawFrameIdx(0);
    if (!isRawFrameMode) {
      const videos = [origRef.current, procRef.current, diffRef.current, edgesRef.current];
      videos.forEach((v) => {
        if (v) {
          v.currentTime = 0;
          v.play().catch(() => {});
        }
      });
    }
  }, [sessionId, isRawFrameMode]);

  // Smooth non-overlapping preloaded playback loop for Raw VRAM Frame Mode (zero MP4 encoding!)
  useEffect(() => {
    if (!isRawFrameMode || !playing || loopFrames <= 1) return;
    let cancelled = false;
    let timer: number | null = null;
    const targetMs = Math.max(45, Math.round(1000 / Math.min(20, Math.max(1, loopFps))));

    const tick = (cur: number) => {
      if (cancelled) return;
      const nextIdx = (cur + 1) % loopFrames;
      const tStart = performance.now();
      // Preload visible frames in parallel before advancing so UI never flickers or piles up requests
      const urls: string[] = [];
      if (viewMode === 'side_by_side' || viewMode === 'slider') {
        urls.push(urlForTap(tapA, nextIdx, 1280), urlForTap(effectiveTapB, nextIdx, 1280));
      }
      if (viewMode === 'side_by_side' || viewMode === 'diff') {
        urls.push(urlForDiag(nextIdx, 960));
      }
      if (viewMode === 'edges' && videoUrls.edges) {
        urls.push(`${videoUrls.edges}/${nextIdx}.jpg?w=1280`);
      }
      Promise.all(
        urls.map(
          (u) =>
            new Promise<void>((resolve) => {
              const img = new Image();
              img.onload = () => resolve();
              img.onerror = () => resolve();
              img.src = u;
            })
        )
      ).then(() => {
        if (cancelled) return;
        setRawFrameIdx(nextIdx);
        setCurTime(nextIdx / Math.max(1, loopFps));
        const spent = performance.now() - tStart;
        const wait = Math.max(10, targetMs - spent);
        timer = window.setTimeout(() => tick(nextIdx), wait);
      });
    };

    timer = window.setTimeout(() => tick(rawFrameIdx), targetMs);
    return () => {
      cancelled = true;
      if (timer !== null) window.clearTimeout(timer);
    };
  }, [isRawFrameMode, playing, loopFrames, loopFps, viewMode, sessionId, activeHeatmap.url, tapA, effectiveTapB, diagId, diagGain]);

  // Re-sync diffRef immediately when switching heatmap phase (MP4 mode only)
  useEffect(() => {
    if (isRawFrameMode) return;
    const dv = diffRef.current;
    const ov = origRef.current;
    if (!dv || !ov) return;
    const onLoaded = () => {
      dv.currentTime = ov.currentTime;
      if (playing) dv.play().catch(() => {});
    };
    dv.addEventListener('loadeddata', onLoaded, { once: true });
    dv.load();
    return () => dv.removeEventListener('loadeddata', onLoaded);
  }, [activeHeatmap.url, isRawFrameMode]);

  useEffect(() => {
    if (isRawFrameMode) return;
    let raf = 0;
    const syncLoop = () => {
      const master = origRef.current;
      if (master) {
        const t = master.currentTime;
        setCurTime(t);
        for (const slave of [procRef.current, diffRef.current, edgesRef.current]) {
          if (slave && Math.abs(slave.currentTime - t) > 0.03) {
            slave.currentTime = t;
          }
          if (slave && playing && slave.paused && !master.paused) {
            slave.play().catch(() => {});
          }
        }
      }
      raf = requestAnimationFrame(syncLoop);
    };
    raf = requestAnimationFrame(syncLoop);
    return () => cancelAnimationFrame(raf);
  }, [playing, viewMode, sessionId, isRawFrameMode]);

  const togglePlay = () => {
    const next = !playing;
    setPlaying(next);
    if (!isRawFrameMode) {
      for (const v of [origRef.current, procRef.current, diffRef.current, edgesRef.current]) {
        if (!v) continue;
        if (next) v.play().catch(() => {});
        else v.pause();
      }
    }
  };

  const stepFrame = (deltaFrames: number) => {
    setPlaying(false);
    if (isRawFrameMode) {
      const next = (rawFrameIdx + deltaFrames + Math.max(1, loopFrames)) % Math.max(1, loopFrames);
      setRawFrameIdx(next);
      setCurTime(next / Math.max(1, loopFps));
      return;
    }
    const dt = deltaFrames / Math.max(1, loopFps);
    const master = origRef.current;
    if (!master) return;
    const dur = master.duration || loopFrames / Math.max(1, loopFps);
    const nextT = (master.currentTime + dt + dur) % dur;
    for (const v of [origRef.current, procRef.current, diffRef.current, edgesRef.current]) {
      if (!v) continue;
      v.pause();
      v.currentTime = nextT;
    }
    setCurTime(nextT);
  };

  const curFrameIdx = isRawFrameMode
    ? rawFrameIdx
    : Math.min(loopFrames - 1, Math.max(0, Math.round(curTime * loopFps)));

  // Histogram SVG max scale
  const histMax = colorTone
    ? Math.max(
        0.02,
        ...(histChannel === 'luma'
          ? [...colorTone.histograms.luma_before, ...colorTone.histograms.luma_after]
          : [
              ...colorTone.histograms.r_before,
              ...colorTone.histograms.r_after,
              ...colorTone.histograms.g_before,
              ...colorTone.histograms.g_after,
              ...colorTone.histograms.b_before,
              ...colorTone.histograms.b_after,
            ])
      )
    : 0.1;

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
      {/* Looped Native-FPS Synchronized A/B + Heatmap Video Player */}
      <div className="card" style={{ padding: 14 }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 10, gap: 10, flexWrap: 'wrap' }}>
          <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
            <button className={`btn ${viewMode === 'side_by_side' ? 'btn-primary' : ''}`} onClick={() => setViewMode('side_by_side')}>
              <Columns2 size={13} /> Live A/B + Heatmap
            </button>
            {videoUrls.edges && (
              <button className={`btn ${viewMode === 'edges' ? 'btn-primary' : ''}`} onClick={() => setViewMode('edges')}>
                <Activity size={13} /> Live Interlace Bad-Edge View
              </button>
            )}
            <button className={`btn ${viewMode === 'slider' ? 'btn-primary' : ''}`} onClick={() => setViewMode('slider')}>
              <Layers size={13} /> Full A/B Slider
            </button>
            <button className={`btn ${viewMode === 'diff' ? 'btn-primary' : ''}`} onClick={() => setViewMode('diff')}>
              <Activity size={13} /> Full 6× Heatmap
            </button>
          </div>

          <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
            <button className="btn" onClick={() => stepFrame(-1)} title="Step -1 frame">
              <SkipBack size={13} /> -1f
            </button>
            <button className="btn btn-primary" onClick={togglePlay}>
              {playing ? <Pause size={13} /> : <Play size={13} />}
              {playing ? 'Pause' : 'Play Loop'}
            </button>
            <button className="btn" onClick={() => stepFrame(1)} title="Step +1 frame">
              +1f <SkipForward size={13} />
            </button>
            <span className="mono" style={{ fontSize: 11.5, color: '#7dd3fc', marginLeft: 6 }}>
              Frame {curFrameIdx + 1}/{loopFrames} @ {loopFps.toFixed(2)} fps · aligned (shift {alignedOffset >= 0 ? '+' : ''}{alignedOffset}f)
            </span>
          </div>
        </div>

        {/* Raw VRAM Frame Scrubber (instant jump to any uncompressed frame in VRAM!) */}
        {isRawFrameMode && loopFrames > 1 && (
          <div style={{ display: 'flex', alignItems: 'center', gap: 10, marginBottom: 8 }}>
            <span className="mono" style={{ fontSize: 11, color: '#38bdf8', whiteSpace: 'nowrap' }}>
              VRAM Frame Scrub
            </span>
            <input
              type="range"
              min={0}
              max={Math.max(0, loopFrames - 1)}
              value={rawFrameIdx}
              onChange={(e) => {
                const idx = Number(e.target.value);
                setPlaying(false);
                setRawFrameIdx(idx);
                setCurTime(idx / Math.max(1, loopFps));
              }}
              style={{ flex: 1 }}
            />
            <span className="mono" style={{ fontSize: 11, color: '#94a3b8', whiteSpace: 'nowrap' }}>
              {(rawFrameIdx / Math.max(1, loopFps)).toFixed(2)}s / {(loopFrames / Math.max(1, loopFps)).toFixed(1)}s
            </span>
          </div>
        )}

        {/* Arbitrary Pipeline Tap Selector (Tap A, Tap B) & Flexible Diagnostic Tap (Req #13, #14) */}
        {hasTapBus && (
          <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: 8, marginBottom: 8, padding: '6px 10px', borderRadius: 8, background: 'rgba(15,23,42,0.72)', border: '1px solid rgba(56,189,248,0.25)' }}>
            <span className="mono" style={{ fontSize: 11, color: '#38bdf8', fontWeight: 700 }}>VRAM TAP BUS:</span>
            <label className="mono" style={{ fontSize: 11, color: '#cbd5e1', display: 'flex', alignItems: 'center', gap: 4 }}>
              Tap A:
              <select
                value={tapA}
                onChange={(e) => setTapA(Number(e.target.value))}
                style={{ fontSize: 11, padding: '3px 6px', borderRadius: 5, background: '#020617', color: '#f8fafc', border: '1px solid #334155' }}
              >
                {(taps || []).map((t) => (
                  <option key={`ta_${t.index}`} value={t.index}>{t.label}</option>
                ))}
              </select>
            </label>
            <label className="mono" style={{ fontSize: 11, color: '#34d399', display: 'flex', alignItems: 'center', gap: 4 }}>
              Tap B:
              <select
                value={effectiveTapB}
                onChange={(e) => setTapB(Number(e.target.value))}
                style={{ fontSize: 11, padding: '3px 6px', borderRadius: 5, background: '#020617', color: '#34d399', border: '1px solid #334155' }}
              >
                {(taps || []).map((t) => (
                  <option key={`tb_${t.index}`} value={t.index}>{t.label}</option>
                ))}
              </select>
            </label>
            <label className="mono" style={{ fontSize: 11, color: '#fbbf24', display: 'flex', alignItems: 'center', gap: 4 }}>
              Diagnostic:
              <select
                value={diagId}
                onChange={(e) => setDiagId(e.target.value)}
                style={{ fontSize: 11, padding: '3px 6px', borderRadius: 5, background: '#020617', color: '#fbbf24', border: '1px solid #334155' }}
              >
                <option value="diag_diff_heatmap">Amplified Diff Heatmap</option>
                <option value="diag_bad_edge_comb">Bad-Edge Interlace Comb</option>
                <option value="diag_color_occupancy">Color Occupancy (Parade + Vectorscope)</option>
                <option value="diag_block_grid">8×8 Macroblock Grid</option>
                <option value="diag_seam_artifact">Boundary Seam &amp; Halo Map</option>
              </select>
            </label>
            {diagId === 'diag_diff_heatmap' && (
              <label className="mono" style={{ fontSize: 11, color: '#94a3b8', display: 'flex', alignItems: 'center', gap: 4 }}>
                Gain:
                <select
                  value={diagGain}
                  onChange={(e) => setDiagGain(Number(e.target.value))}
                  style={{ fontSize: 11, padding: '3px 6px', borderRadius: 5, background: '#020617', color: '#e2e8f0', border: '1px solid #334155' }}
                >
                  {[2, 4, 6, 10, 16].map((g) => (
                    <option key={g} value={g}>{g}×</option>
                  ))}
                </select>
              </label>
            )}
          </div>
        )}

        {/* Slider control */}
        {(viewMode === 'side_by_side' || viewMode === 'slider') && (
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 8, gap: 12 }}>
            <span className="mono" style={{ fontSize: 11.5, color: '#94a3b8' }}>
              Left: <strong style={{ color: '#e2e8f0' }}>{tapALabel}</strong> · Right: <strong style={{ color: '#38bdf8' }}>{tapBLabel}</strong> ({sliderPct}%)
            </span>
            <input
              type="range"
              min={0}
              max={100}
              value={sliderPct}
              onChange={(e) => setSliderPct(Number(e.target.value))}
              style={{ width: 260 }}
            />
          </div>
        )}

        {/* Synchronized Video Containers */}
        <div
          style={{
            display: 'grid',
            gridTemplateColumns: viewMode === 'side_by_side' ? '1.35fr 1fr' : '1fr',
            gap: 12,
            alignItems: 'start',
          }}
        >
          {/* A/B Looped Video with Live Split Slider */}
          <div
            style={{
              display: viewMode === 'diff' || viewMode === 'edges' ? 'none' : 'block',
              position: 'relative',
              width: '100%',
              aspectRatio: '16 / 9',
              overflow: 'hidden',
              borderRadius: 8,
              background: '#020617',
              border: '1px solid rgba(148,163,184,0.22)',
            }}
          >
            {isRawFrameMode ? (
              <>
                <img
                  src={urlForTap(effectiveTapB, curFrameIdx, 1280)}
                  alt={tapBLabel}
                  style={{ position: 'absolute', inset: 0, width: '100%', height: '100%', objectFit: 'contain' }}
                />
                <div style={{ position: 'absolute', inset: 0, clipPath: `inset(0 ${100 - sliderPct}% 0 0)` }}>
                  <img
                    src={urlForTap(tapA, curFrameIdx, 1280)}
                    alt={tapALabel}
                    style={{ width: '100%', height: '100%', objectFit: 'contain' }}
                  />
                </div>
              </>
            ) : (
              <>
                <video
                  ref={procRef}
                  src={videoUrls.proc}
                  muted
                  loop
                  playsInline
                  style={{ position: 'absolute', inset: 0, width: '100%', height: '100%', objectFit: 'contain' }}
                />
                <div style={{ position: 'absolute', inset: 0, clipPath: `inset(0 ${100 - sliderPct}% 0 0)` }}>
                  <video
                    ref={origRef}
                    src={videoUrls.orig}
                    muted
                    loop
                    playsInline
                    style={{ width: '100%', height: '100%', objectFit: 'contain' }}
                  />
                </div>
              </>
            )}
            <div
              style={{
                position: 'absolute',
                top: 0,
                bottom: 0,
                left: `${sliderPct}%`,
                width: 2,
                background: '#38bdf8',
                boxShadow: '0 0 8px #38bdf8',
                pointerEvents: 'none',
              }}
            />
            <div className="mono" style={{ position: 'absolute', top: 8, left: 10, fontSize: 10.5, padding: '2px 7px', borderRadius: 4, background: 'rgba(2,6,23,0.78)', color: '#e2e8f0' }}>
              ORIGINAL
            </div>
            <div className="mono" style={{ position: 'absolute', top: 8, right: 10, fontSize: 10.5, padding: '2px 7px', borderRadius: 4, background: 'rgba(2,6,23,0.78)', color: '#38bdf8' }}>
              PROCESSED
            </div>
          </div>

          {/* Live 6x Pixel Difference Heatmap Video (supports per-phase & end-of-chain selection!) */}
          <div
            style={{
              display: viewMode === 'slider' || viewMode === 'edges' ? 'none' : 'flex',
              flexDirection: 'column',
              gap: 6,
            }}
          >
            {stageHeatmaps && stageHeatmaps.length > 1 && (
              <div style={{ display: 'flex', flexWrap: 'wrap', gap: 5, alignItems: 'center' }}>
                <span style={{ fontSize: 11, color: '#94a3b8', fontWeight: 600 }}>Heatmap Phase:</span>
                {stageHeatmaps.map((sh) => {
                  const active = sh.id === activeHeatmap.id;
                  return (
                    <button
                      key={sh.id}
                      type="button"
                      className="btn"
                      onClick={() => setHeatmapStageId(sh.id)}
                      style={{
                        padding: '3px 8px',
                        fontSize: 11,
                        background: active ? 'rgba(245,158,11,0.22)' : 'rgba(15,23,42,0.75)',
                        borderColor: active ? '#f59e0b' : 'rgba(148,163,184,0.2)',
                        color: active ? '#fde68a' : '#cbd5e1',
                      }}
                    >
                      {sh.label} <span className="mono" style={{ opacity: 0.8 }}>(Δ {sh.mean_abs_diff})</span>
                    </button>
                  );
                })}
              </div>
            )}
            <div
              style={{
                position: 'relative',
                width: '100%',
                aspectRatio: '16 / 9',
                overflow: 'hidden',
                borderRadius: 8,
                background: '#020617',
                border: '1px solid rgba(245,158,11,0.35)',
              }}
            >
              {isRawFrameMode ? (
                <img
                  src={urlForDiag(curFrameIdx, 960)}
                  alt="Flexible Diagnostic Tap"
                  style={{ width: '100%', height: '100%', objectFit: 'contain' }}
                />
              ) : (
                <video
                  ref={diffRef}
                  src={activeHeatmap.url}
                  muted
                  loop
                  playsInline
                  style={{ width: '100%', height: '100%', objectFit: 'contain' }}
                />
              )}
              <div className="mono" style={{ position: 'absolute', top: 8, left: 10, fontSize: 10.5, padding: '2px 7px', borderRadius: 4, background: 'rgba(2,6,23,0.82)', color: '#fbbf24' }}>
                LIVE 6× HEATMAP · {activeHeatmap.label.toUpperCase()}
              </div>
            </div>
          </div>

          {/* Live Interlace Bad-Edge Detector Video (Cyan = Good Edges, Red/Magenta = Bad Combed Edges) */}
          {videoUrls.edges && (
            <div
              style={{
                display: viewMode === 'edges' ? 'block' : 'none',
                position: 'relative',
                width: '100%',
                aspectRatio: '16 / 9',
                overflow: 'hidden',
                borderRadius: 8,
                background: '#020617',
                border: '1px solid rgba(244,63,94,0.45)',
              }}
            >
              {isRawFrameMode ? (
                <img
                  src={`${videoUrls.edges}/${curFrameIdx}.jpg?w=1280`}
                  alt="Interlace Bad-Edge View"
                  style={{ width: '100%', height: '100%', objectFit: 'contain' }}
                />
              ) : (
                <video
                  ref={edgesRef}
                  src={videoUrls.edges}
                  muted
                  loop
                  playsInline
                  style={{ width: '100%', height: '100%', objectFit: 'contain' }}
                />
              )}
              <div className="mono" style={{ position: 'absolute', top: 8, left: 10, fontSize: 10.5, padding: '2px 8px', borderRadius: 4, background: 'rgba(2,6,23,0.84)', color: '#e2e8f0' }}>
                LEFT: ORIGINAL EDGES · RIGHT: PROCESSED EDGES · <span style={{ color: '#38bdf8' }}>CYAN = Clean</span> · <span style={{ color: '#fb7185' }}>RED = Bad Interlaced Comb Edges</span>
              </div>
            </div>
          )}
        </div>
      </div>

      {/* Graphical Color / Tone / Histogram + Per-Frame Perceptual Quality Charts */}
      <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 14 }}>
        {/* Left: Color, Brightness, Contrast & Histogram Graph */}
        {colorTone && (
          <div className="card" style={{ padding: 14, display: 'flex', flexDirection: 'column', gap: 12 }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
              <div style={{ fontWeight: 700, fontSize: 13 }}>
                Tone, Contrast &amp; Color Balance Telemetry
              </div>
              <div style={{ display: 'flex', gap: 6 }}>
                <button
                  className={`btn ${histChannel === 'luma' ? 'btn-primary' : ''}`}
                  style={{ padding: '3px 8px', fontSize: 11 }}
                  onClick={() => setHistChannel('luma')}
                >
                  Luma (Y)
                </button>
                <button
                  className={`btn ${histChannel === 'rgb' ? 'btn-primary' : ''}`}
                  style={{ padding: '3px 8px', fontSize: 11 }}
                  onClick={() => setHistChannel('rgb')}
                >
                  RGB Channels
                </button>
              </div>
            </div>

            {/* 64-Bin Overlaid Histogram SVG (Dashed = Original, Solid = Processed) */}
            <div style={{ background: '#070b14', borderRadius: 8, padding: 8, border: '1px solid rgba(148,163,184,0.14)' }}>
              <svg viewBox="0 0 380 110" style={{ width: '100%', height: 110, display: 'block' }}>
                {histChannel === 'luma' ? (
                  <>
                    <polyline
                      fill="none"
                      stroke="#94a3b8"
                      strokeWidth="1.5"
                      strokeDasharray="4,3"
                      points={buildPolyline(colorTone.histograms.luma_before, 380, 110, histMax)}
                    />
                    <polyline
                      fill="none"
                      stroke="#38bdf8"
                      strokeWidth="2"
                      points={buildPolyline(colorTone.histograms.luma_after, 380, 110, histMax)}
                    />
                  </>
                ) : (
                  <>
                    <polyline fill="none" stroke="rgba(248,113,113,0.45)" strokeWidth="1.2" strokeDasharray="3,3" points={buildPolyline(colorTone.histograms.r_before, 380, 110, histMax)} />
                    <polyline fill="none" stroke="#f87171" strokeWidth="1.8" points={buildPolyline(colorTone.histograms.r_after, 380, 110, histMax)} />
                    <polyline fill="none" stroke="rgba(52,211,153,0.45)" strokeWidth="1.2" strokeDasharray="3,3" points={buildPolyline(colorTone.histograms.g_before, 380, 110, histMax)} />
                    <polyline fill="none" stroke="#34d399" strokeWidth="1.8" points={buildPolyline(colorTone.histograms.g_after, 380, 110, histMax)} />
                    <polyline fill="none" stroke="rgba(96,165,250,0.45)" strokeWidth="1.2" strokeDasharray="3,3" points={buildPolyline(colorTone.histograms.b_before, 380, 110, histMax)} />
                    <polyline fill="none" stroke="#60a5fa" strokeWidth="1.8" points={buildPolyline(colorTone.histograms.b_after, 380, 110, histMax)} />
                  </>
                )}
              </svg>
              <div className="mono" style={{ display: 'flex', justifyContent: 'space-between', fontSize: 10, color: '#64748b', marginTop: 2 }}>
                <span>0 (Black)</span>
                <span>Dashed: Original · Solid: Processed</span>
                <span>255 (Peak White)</span>
              </div>
            </div>

            {/* Graphical Bipolar Delta Bars */}
            <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
              <BipolarBar label="Brightness (Mean Y)" before={colorTone.brightness.before} after={colorTone.brightness.after} delta={colorTone.brightness.delta} scaleMax={20} />
              <BipolarBar label="Contrast (Luma Std)" before={colorTone.contrast.before} after={colorTone.contrast.after} delta={colorTone.contrast.delta} scaleMax={15} />
              <BipolarBar label="Saturation (HSV S)" before={colorTone.saturation.before} after={colorTone.saturation.after} delta={colorTone.saturation.delta} scaleMax={20} />
              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: 8, marginTop: 2 }}>
                <BipolarBar label="Red Δ" before={colorTone.color_balance.r_before} after={colorTone.color_balance.r_after} delta={colorTone.color_balance.r_delta} scaleMax={15} />
                <BipolarBar label="Green Δ" before={colorTone.color_balance.g_before} after={colorTone.color_balance.g_after} delta={colorTone.color_balance.g_delta} scaleMax={15} />
                <BipolarBar label="Blue Δ" before={colorTone.color_balance.b_before} after={colorTone.color_balance.b_after} delta={colorTone.color_balance.b_delta} scaleMax={15} />
              </div>
            </div>
          </div>
        )}

        {/* Right: Per-Frame Perceptual Quality Timeline (SSIM + Sharpness Retention across the loop) */}
        {perFrame && perFrame.length > 1 && (
          <div className="card" style={{ padding: 14, display: 'flex', flexDirection: 'column', gap: 12 }}>
            <div style={{ fontWeight: 700, fontSize: 13 }}>
              Per-Frame Perceptual Preservation Across Loop ({perFrame.length} sampled points)
            </div>
            <div style={{ background: '#070b14', borderRadius: 8, padding: 10, border: '1px solid rgba(148,163,184,0.14)' }}>
              <svg viewBox="0 0 380 140" style={{ width: '100%', height: 140, display: 'block' }}>
                {/* 94% Sharpness Retention anti-softening threshold line */}
                <line x1="0" y1={140 - 0.94 * 130 - 5} x2="380" y2={140 - 0.94 * 130 - 5} stroke="rgba(245,158,11,0.45)" strokeDasharray="4,4" />
                {/* SSIM curve (0..1 -> 0..100%) */}
                <polyline
                  fill="none"
                  stroke="#38bdf8"
                  strokeWidth="2"
                  points={buildPolyline(perFrame.map((p) => p.ssim * 100.0), 380, 140, 105)}
                />
                {/* Sharpness Retention % curve */}
                <polyline
                  fill="none"
                  stroke="#34d399"
                  strokeWidth="2"
                  points={buildPolyline(perFrame.map((p) => Math.min(105, p.sharpness_retention_pct)), 380, 140, 105)}
                />
                {/* Live playhead cursor synced to looping video */}
                <line
                  x1={(curFrameIdx / Math.max(1, loopFrames - 1)) * 380}
                  y1="0"
                  x2={(curFrameIdx / Math.max(1, loopFrames - 1)) * 380}
                  y2="140"
                  stroke="#f8fafc"
                  strokeWidth="1.5"
                />
              </svg>
              <div className="mono" style={{ display: 'flex', justifyContent: 'space-between', fontSize: 10.5, color: '#94a3b8', marginTop: 4 }}>
                <span style={{ color: '#38bdf8' }}>■ SSIM (×100%)</span>
                <span style={{ color: '#34d399' }}>■ Sharpness Retention %</span>
                <span style={{ color: '#f59e0b' }}>--- 94% Anti-Softening Gate</span>
              </div>
            </div>
            <div style={{ fontSize: 12, color: '#94a3b8', lineHeight: 1.5 }}>
              Both <strong>Original</strong>, <strong>Processed</strong>, and the <strong>6× Difference Heatmap</strong> videos are encoded from exact 0-frame-aligned pairs at native{' '}
              <span className="mono" style={{ color: '#e2e8f0' }}>{loopFps.toFixed(2)} fps</span>. The white vertical playhead tracks the currently displayed frame in real time.
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
