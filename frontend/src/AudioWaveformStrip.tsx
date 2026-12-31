import { useEffect, useRef, useState } from 'react';
import { AudioWaveform } from 'lucide-react';

interface WaveformPayload {
  center_sec: number;
  start_sec: number;
  end_sec: number;
  window_sec: number;
  bins: number;
  peaks: number[];
  rms_db: number[];
  silence: number[];
  cutpoints: Array<{ t: number; detector: string; confidence: number; reason: string }>;
  fingerprint_hits: Array<{ start_sec: number; end_sec: number; brand?: string }>;
}

interface AudioWaveformStripProps {
  groupId: string;
  ts: number;
  accentColor: string;
  onSeek: (newTs: number) => void;
  windowSec?: number;
}

function fmtMMSS(sec: number): string {
  const s = Math.max(0, sec);
  const m = Math.floor(s / 60);
  const rem = s - m * 60;
  return `${String(m).padStart(2, '0')}:${rem.toFixed(1).padStart(4, '0')}`;
}

export default function AudioWaveformStrip({
  groupId,
  ts,
  accentColor,
  onSeek,
  windowSec = 60,
}: AudioWaveformStripProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [data, setData] = useState<WaveformPayload | null>(null);
  const [hoverSec, setHoverSec] = useState<number | null>(null);

  useEffect(() => {
    if (!groupId) return;
    let alive = true;
    const ctrl = new AbortController();
    fetch(
      `/api/groups/${encodeURIComponent(groupId)}/audio-waveform?center_sec=${ts.toFixed(2)}&window_sec=${windowSec}&bins=480`,
      { signal: ctrl.signal }
    )
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => {
        if (alive && d && d.bins > 0) setData(d);
      })
      .catch(() => {});
    return () => {
      alive = false;
      ctrl.abort();
    };
  }, [groupId, Math.round(ts * 2) / 2, windowSec]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !data || data.bins <= 0) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const W = canvas.width;
    const H = canvas.height;
    const midY = H / 2;
    ctx.clearRect(0, 0, W, H);

    // Background
    ctx.fillStyle = '#070d19';
    ctx.fillRect(0, 0, W, H);

    const span = Math.max(0.1, data.end_sec - data.start_sec);
    const xForTime = (t: number) => ((t - data.start_sec) / span) * W;

    // Verified fingerprint spans (green translucent highlight)
    for (const fp of data.fingerprint_hits || []) {
      const x0 = Math.max(0, xForTime(fp.start_sec));
      const x1 = Math.min(W, xForTime(fp.end_sec));
      if (x1 > x0) {
        ctx.fillStyle = 'rgba(16, 185, 129, 0.22)';
        ctx.fillRect(x0, 0, x1 - x0, H);
        ctx.fillStyle = '#10b981';
        ctx.fillRect(x0, 0, x1 - x0, 3);
      }
    }

    // Center baseline
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.18)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, midY);
    ctx.lineTo(W, midY);
    ctx.stroke();

    // Waveform amplitude bars + cyan silence valley shading
    const barW = W / data.bins;
    for (let i = 0; i < data.bins; i++) {
      const x = i * barW;
      const isSil = data.silence[i] === 1;
      if (isSil) {
        ctx.fillStyle = 'rgba(56, 189, 248, 0.20)';
        ctx.fillRect(x, 0, Math.max(1.2, barW), H);
      }
      const amp = Math.max(0.02, data.peaks[i] || 0);
      const barH = amp * (H * 0.84);
      ctx.fillStyle = isSil ? '#38bdf8' : '#64748b';
      ctx.fillRect(x, midY - barH / 2, Math.max(1.0, barW - 0.3), barH);
    }

    // ComSkip cutpoint ticks (amber vertical markers)
    for (const cp of data.cutpoints || []) {
      const cx = xForTime(cp.t);
      if (cx >= 0 && cx <= W) {
        ctx.strokeStyle = 'rgba(251, 191, 36, 0.65)';
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(cx, 0);
        ctx.lineTo(cx, H);
        ctx.stroke();
      }
    }

    // 10-second offset ticks
    ctx.fillStyle = '#94a3b8';
    ctx.font = '10px monospace';
    for (const off of [-25, -20, -15, -10, -5, 5, 10, 15, 20, 25]) {
      const tx = xForTime(ts + off);
      if (tx > 14 && tx < W - 24) {
        ctx.strokeStyle = 'rgba(148,163,184,0.18)';
        ctx.beginPath();
        ctx.moveTo(tx, H - 10);
        ctx.lineTo(tx, H);
        ctx.stroke();
        ctx.fillText(off > 0 ? `+${off}s` : `${off}s`, tx - 11, H - 2);
      }
    }

    // Active CUT cursor
    const cutX = xForTime(ts);
    ctx.strokeStyle = accentColor;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(cutX, 0);
    ctx.lineTo(cutX, H);
    ctx.stroke();

    // Hover cursor
    if (hoverSec !== null) {
      const hx = xForTime(hoverSec);
      ctx.strokeStyle = 'rgba(248, 250, 252, 0.65)';
      ctx.lineWidth = 1;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(hx, 0);
      ctx.lineTo(hx, H);
      ctx.stroke();
      ctx.setLineDash([]);
    }
  }, [data, ts, accentColor, hoverSec]);

  const timeFromMouse = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (!data) return ts;
    const rect = e.currentTarget.getBoundingClientRect();
    const frac = Math.max(0, Math.min(1, (e.clientX - rect.left) / Math.max(1, rect.width)));
    return Number((data.start_sec + frac * (data.end_sec - data.start_sec)).toFixed(2));
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', fontSize: 10.5, color: '#94a3b8' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
          <AudioWaveform size={13} color="#38bdf8" />
          <span className="mono">
            Audio Waveform ({windowSec}s window: {data ? `${fmtMMSS(data.start_sec)} – ${fmtMMSS(data.end_sec)}` : 'loading...'})
          </span>
          <span style={{ color: '#38bdf8' }}>■ silence</span>
          <span style={{ color: '#fbbf24' }}>│ cutpoints</span>
          <span style={{ color: '#10b981' }}>■ verified ad FP</span>
        </div>
        <div className="mono" style={{ color: '#e2e8f0' }}>
          {hoverSec !== null ? `Click to jump -> ${fmtMMSS(hoverSec)} (${(hoverSec - ts >= 0 ? '+' : '')}${(hoverSec - ts).toFixed(1)}s)` : 'Click waveform to snap cut'}
        </div>
      </div>
      <canvas
        ref={canvasRef}
        width={960}
        height={64}
        onMouseMove={(e) => setHoverSec(timeFromMouse(e))}
        onMouseLeave={() => setHoverSec(null)}
        onClick={(e) => onSeek(timeFromMouse(e))}
        style={{
          width: '100%',
          height: 64,
          borderRadius: 6,
          border: '1px solid rgba(148,163,184,0.24)',
          cursor: 'crosshair',
          display: 'block',
        }}
      />
    </div>
  );
}
