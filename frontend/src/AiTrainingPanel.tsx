import { useEffect, useState } from 'react';
import { Play, Square, RotateCcw, RefreshCw, Cpu, Layers, CheckCircle2, AlertTriangle, Clock, HardDrive, Trash2 } from 'lucide-react';

interface StageState {
  status: string;
  done: number;
  total: number;
  message: string;
  updated_at?: string | null;
}

interface GpuInfo {
  index: number;
  name: string;
  util_pct: number;
  mem_used_mb: number;
  mem_total_mb: number;
  temp_c: number;
}

interface ModelState {
  name: string;
  params: number;
  checkpoint: string;
  exists: boolean;
  size_mb?: number;
  best_metric: number | null;
  history: Array<Record<string, number>>;
}

interface TrainingStatus {
  status: string;
  active_stage: string | null;
  started_at: string | null;
  updated_at: string | null;
  last_error: string | null;
  is_alive: boolean;
  corpus_count: number;
  config: {
    raid_root: string;
    max_raid_movies: number;
    synth_samples: number;
    epochs_seg: number;
    epochs_com: number;
    batch_size_seg: number;
    gpu_id: number;
    stages: string[];
  };
  dataset_counts: {
    bug_banner_synth: number;
    bug_banner_real: number;
    commercial_timelines: number;
  };
  stages: Record<string, StageState>;
  models: {
    bug_banner_seg: ModelState;
    comdetect_refiner: ModelState;
  };
  corpus_cache?: {
    cache_dir: string;
    max_free_pct: number;
    cached_files: number;
    cache_used_gb: number;
    budget_gb: number;
    disk_free_gb: number;
    raid_copies: number;
    cache_hits: number;
    evictions: number;
  };
  gpus: GpuInfo[];
  logs: string[];
}

const STAGE_META: Array<{ id: string; title: string; desc: string }> = [
  { id: 'discover_corpus', title: '1. Discover RAID Corpus', desc: 'Index original movies under /mnt/RAID/My_Christmas_Movies (excluding *_vidclean*)' },
  { id: 'mine_bug_banner', title: '2. Mine BUG & Banner Dataset', desc: 'Generate exact-GT synthetic pairs + harvest DB blueprints + GPU-mine RAID movies' },
  { id: 'mine_commercials', title: '3. Mine High-Certainty Commercials', desc: 'Extract 24-ch raw visual + audio + heuristic timelines from gold truth & high-confidence matches' },
  { id: 'train_bug_banner', title: '4. Train BUG/Banner SegNet', desc: 'MobileNetV3-Small FPN (6-ch temporal RGB+Diff -> bg / corner_bug / promo_banner)' },
  { id: 'train_commercials', title: '5. Train Commercial Refiner', desc: 'Multi-Modal 1D Dilated TCN (rules out heuristic FPs & snaps exact start/stop cuts)' },
];

function MiniChart({ history, metricKey, label, color }: { history: Array<Record<string, number>>; metricKey: string; label: string; color: string }) {
  if (!history || history.length === 0) {
    return (
      <div className="mono" style={{ fontSize: 11, color: '#64748b', padding: '14px 0', textAlign: 'center' }}>
        No epochs recorded yet
      </div>
    );
  }
  const vals = history.map((h) => Number(h[metricKey] ?? 0));
  const maxV = Math.max(1.0, ...vals);
  const w = 320;
  const h = 72;
  const pts = vals
    .map((v, i) => {
      const x = vals.length === 1 ? w / 2 : (i / (vals.length - 1)) * (w - 16) + 8;
      const y = h - 8 - (Math.max(0, v) / maxV) * (h - 18);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(' ');
  const latest = vals[vals.length - 1];
  return (
    <div>
      <div className="mono" style={{ fontSize: 11, color: '#cbd5e1', display: 'flex', justifyContent: 'space-between', marginBottom: 4 }}>
        <span>{label}</span>
        <strong style={{ color }}>{latest.toFixed(3)}</strong>
      </div>
      <svg width="100%" viewBox={`0 0 ${w} ${h}`} style={{ background: '#020617', borderRadius: 6, border: '1px solid rgba(148,163,184,0.18)' }}>
        <polyline fill="none" stroke={color} strokeWidth="2.2" points={pts} />
      </svg>
    </div>
  );
}

export default function AiTrainingPanel() {
  const [st, setSt] = useState<TrainingStatus | null>(null);
  const [busy, setBusy] = useState(false);
  const [raidRoot, setRaidRoot] = useState('/mnt/RAID/My_Christmas_Movies');
  const [maxRaidMovies, setMaxRaidMovies] = useState(5);
  const [synthSamples, setSynthSamples] = useState(300);
  const [epochsSeg, setEpochsSeg] = useState(12);
  const [epochsCom, setEpochsCom] = useState(25);
  const [gpuId, setGpuId] = useState(1);
  const [cfgSynced, setCfgSynced] = useState(false);

  const poll = async () => {
    try {
      const r = await fetch('/api/training/status');
      if (!r.ok) return;
      const d: TrainingStatus = await r.json();
      setSt(d);
      if (!cfgSynced && d.config) {
        setRaidRoot(d.config.raid_root || '/mnt/RAID/My_Christmas_Movies');
        setMaxRaidMovies(d.config.max_raid_movies ?? 5);
        setSynthSamples(d.config.synth_samples ?? 300);
        setEpochsSeg(d.config.epochs_seg ?? 12);
        setEpochsCom(d.config.epochs_com ?? 25);
        setGpuId(d.config.gpu_id ?? 0);
        setCfgSynced(true);
      }
    } catch {
      // ignore poll hiccup
    }
  };

  useEffect(() => {
    poll();
    const id = setInterval(poll, 2000);
    return () => clearInterval(id);
  }, [cfgSynced]);

  const buildConfig = () => ({
    raid_root: raidRoot,
    max_raid_movies: Number(maxRaidMovies) || 0,
    synth_samples: Number(synthSamples) || 200,
    epochs_seg: Number(epochsSeg) || 10,
    epochs_com: Number(epochsCom) || 20,
    gpu_id: Number(gpuId) || 0,
  });

  const postAction = async (endpoint: string, body?: any) => {
    setBusy(true);
    try {
      await fetch(endpoint, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body || {}),
      });
      await poll();
    } finally {
      setBusy(false);
    }
  };

  const isRunning = st?.status === 'running' || Boolean(st?.is_alive);

  const badgeColor = (s: string) => {
    if (s === 'done' || s === 'completed') return '#22c55e';
    if (s === 'running') return '#38bdf8';
    if (s === 'error') return '#ef4444';
    if (s === 'stopped' || s === 'stopping') return '#f59e0b';
    return '#64748b';
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
      {/* Header & Controls */}
      <div className="card" style={{ padding: 16, display: 'flex', flexDirection: 'column', gap: 12 }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 10 }}>
          <div>
            <div style={{ fontSize: 16, fontWeight: 800, display: 'flex', alignItems: 'center', gap: 8 }}>
              <Layers size={18} color="#38bdf8" />
              Automated AI Training Pipeline (Dual Tesla P40)
              <span
                className="mono"
                style={{
                  fontSize: 11,
                  padding: '2px 8px',
                  borderRadius: 5,
                  background: `${badgeColor(st?.status || 'idle')}22`,
                  color: badgeColor(st?.status || 'idle'),
                  border: `1px solid ${badgeColor(st?.status || 'idle')}55`,
                }}
              >
                {(st?.status || 'idle').toUpperCase()}
              </span>
            </div>
            <div style={{ fontSize: 12, color: '#94a3b8', marginTop: 3 }}>
              Heuristics find high-recall candidates → compact PyTorch models learn exact BUG/Banner masks and multi-modal audio+visual commercial boundaries.
            </div>
          </div>

          <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
            <button
              className="btn btn-primary"
              disabled={busy || isRunning}
              onClick={() => postAction('/api/training/start', buildConfig())}
              style={{ display: 'flex', alignItems: 'center', gap: 6 }}
            >
              <Play size={14} /> Start Pipeline
            </button>
            <button
              className="btn btn-ghost"
              disabled={busy || !isRunning}
              onClick={() => postAction('/api/training/stop')}
              style={{ display: 'flex', alignItems: 'center', gap: 6, color: '#fca5a5', borderColor: 'rgba(239,68,68,0.4)' }}
            >
              <Square size={14} /> Stop
            </button>
            <button
              className="btn btn-ghost"
              disabled={busy}
              onClick={() => postAction('/api/training/restart', buildConfig())}
              style={{ display: 'flex', alignItems: 'center', gap: 6 }}
            >
              <RotateCcw size={14} /> Restart
            </button>
            <button
              className="btn btn-ghost"
              disabled={busy}
              onClick={() => postAction('/api/training/reprocess', { stage: 'all', config: buildConfig() })}
              style={{ display: 'flex', alignItems: 'center', gap: 6, color: '#fde68a', borderColor: 'rgba(245,158,11,0.4)' }}
            >
              <RefreshCw size={14} /> Reprocess All
            </button>
          </div>
        </div>

        {/* Config Grid */}
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(175px, 1fr))', gap: 10 }}>
          <label style={{ display: 'flex', flexDirection: 'column', gap: 4, fontSize: 11.5, color: '#94a3b8' }}>
            RAID Corpus Path
            <input
              value={raidRoot}
              onChange={(e) => setRaidRoot(e.target.value)}
              disabled={isRunning}
              className="mono"
              style={{ padding: '6px 8px', borderRadius: 6, background: '#020617', color: '#e2e8f0', border: '1px solid rgba(148,163,184,0.25)', fontSize: 11.5 }}
            />
          </label>
          <label style={{ display: 'flex', flexDirection: 'column', gap: 4, fontSize: 11.5, color: '#94a3b8' }}>
            RAID Movies / Run
            <input
              type="number"
              min={0}
              max={1000}
              value={maxRaidMovies}
              onChange={(e) => setMaxRaidMovies(Number(e.target.value))}
              disabled={isRunning}
              className="mono"
              style={{ padding: '6px 8px', borderRadius: 6, background: '#020617', color: '#e2e8f0', border: '1px solid rgba(148,163,184,0.25)', fontSize: 12 }}
            />
          </label>
          <label style={{ display: 'flex', flexDirection: 'column', gap: 4, fontSize: 11.5, color: '#94a3b8' }}>
            Synthetic BUG/Banner Samples
            <input
              type="number"
              min={50}
              max={50000}
              step={50}
              value={synthSamples}
              onChange={(e) => setSynthSamples(Number(e.target.value))}
              disabled={isRunning}
              className="mono"
              style={{ padding: '6px 8px', borderRadius: 6, background: '#020617', color: '#e2e8f0', border: '1px solid rgba(148,163,184,0.25)', fontSize: 12 }}
            />
          </label>
          <label style={{ display: 'flex', flexDirection: 'column', gap: 4, fontSize: 11.5, color: '#94a3b8' }}>
            SegNet Epochs / ComNet Epochs
            <div style={{ display: 'flex', gap: 6 }}>
              <input
                type="number"
                min={1}
                max={200}
                value={epochsSeg}
                onChange={(e) => setEpochsSeg(Number(e.target.value))}
                disabled={isRunning}
                className="mono"
                style={{ width: '50%', padding: '6px 8px', borderRadius: 6, background: '#020617', color: '#e2e8f0', border: '1px solid rgba(148,163,184,0.25)', fontSize: 12 }}
              />
              <input
                type="number"
                min={1}
                max={200}
                value={epochsCom}
                onChange={(e) => setEpochsCom(Number(e.target.value))}
                disabled={isRunning}
                className="mono"
                style={{ width: '50%', padding: '6px 8px', borderRadius: 6, background: '#020617', color: '#e2e8f0', border: '1px solid rgba(148,163,184,0.25)', fontSize: 12 }}
              />
            </div>
          </label>
          <label style={{ display: 'flex', flexDirection: 'column', gap: 4, fontSize: 11.5, color: '#94a3b8' }}>
            Training GPU
            <select
              value={gpuId}
              onChange={(e) => setGpuId(Number(e.target.value))}
              disabled={isRunning}
              className="mono"
              style={{ padding: '6px 8px', borderRadius: 6, background: '#020617', color: '#e2e8f0', border: '1px solid rgba(148,163,184,0.25)', fontSize: 12 }}
            >
              <option value={0}>GPU 0 (Tesla P40)</option>
              <option value={1}>GPU 1 (Tesla P40 — keeps GPU 0 free)</option>
            </select>
          </label>
        </div>

        {/* GPU Telemetry & Corpus Summary */}
        <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap', alignItems: 'center' }}>
          {(st?.gpus || []).map((g) => (
            <div
              key={g.index}
              className="mono"
              style={{
                fontSize: 11,
                padding: '5px 10px',
                borderRadius: 6,
                background: 'rgba(15,23,42,0.8)',
                border: '1px solid rgba(56,189,248,0.25)',
                color: '#cbd5e1',
                display: 'flex',
                alignItems: 'center',
                gap: 6,
              }}
            >
              <Cpu size={13} color="#38bdf8" />
              GPU {g.index} ({g.name}): <strong>{g.util_pct}%</strong> · {Math.round(g.mem_used_mb / 1024 * 10) / 10}/{Math.round(g.mem_total_mb / 1024)} GB · {g.temp_c}°C
            </div>
          ))}
          <div className="mono" style={{ fontSize: 11, color: '#94a3b8', marginLeft: 'auto' }}>
            RAID Corpus: <strong style={{ color: '#e2e8f0' }}>{st?.corpus_count ?? 0}</strong> movies · Synth: <strong>{st?.dataset_counts?.bug_banner_synth ?? 0}</strong> · Real: <strong>{st?.dataset_counts?.bug_banner_real ?? 0}</strong> · Com Timelines: <strong>{st?.dataset_counts?.commercial_timelines ?? 0}</strong>
          </div>
        </div>

        {/* Local SSD Corpus Cache Bar (80% free-disk budget, minimizes RAID reads) */}
        {st?.corpus_cache && (
          <div
            style={{
              padding: '8px 12px',
              borderRadius: 7,
              background: 'rgba(2,6,23,0.75)',
              border: '1px solid rgba(56,189,248,0.22)',
              display: 'flex',
              justifyContent: 'space-between',
              alignItems: 'center',
              gap: 10,
              flexWrap: 'wrap',
            }}
          >
            <div className="mono" style={{ fontSize: 11, color: '#cbd5e1', display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
              <HardDrive size={14} color="#38bdf8" />
              <span>
                Local Corpus Cache ({st.corpus_cache.max_free_pct}% free-disk cap):{' '}
                <strong style={{ color: '#38bdf8' }}>{st.corpus_cache.cache_used_gb} / {st.corpus_cache.budget_gb} GB</strong>
              </span>
              <span style={{ color: '#94a3b8' }}>
                · {st.corpus_cache.cached_files} staged · {st.corpus_cache.disk_free_gb} GB free · hits={st.corpus_cache.cache_hits} copies={st.corpus_cache.raid_copies} evicted={st.corpus_cache.evictions}
              </span>
            </div>
            <button
              className="btn btn-ghost"
              disabled={busy || isRunning || st.corpus_cache.cached_files === 0}
              onClick={() => postAction('/api/training/clear-cache')}
              style={{ fontSize: 11, padding: '3px 8px', display: 'flex', alignItems: 'center', gap: 4 }}
            >
              <Trash2 size={12} /> Clear Cache
            </button>
          </div>
        )}

        {st?.last_error && (
          <div style={{ padding: '8px 12px', borderRadius: 6, background: 'rgba(239,68,68,0.14)', border: '1px solid rgba(239,68,68,0.4)', color: '#fca5a5', fontSize: 12, display: 'flex', alignItems: 'center', gap: 8 }}>
            <AlertTriangle size={14} /> {st.last_error}
          </div>
        )}
      </div>

      {/* 5-Stage Pipeline Chain */}
      <div className="card" style={{ padding: 14, display: 'flex', flexDirection: 'column', gap: 10 }}>
        <div style={{ fontWeight: 700, fontSize: 13.5 }}>Automated Processing Chain</div>
        <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
          {STAGE_META.map((m) => {
            const s = st?.stages?.[m.id] || { status: 'pending', done: 0, total: 0, message: '' };
            const pct = s.total > 0 ? Math.min(100, Math.round((100 * s.done) / s.total)) : s.status === 'done' ? 100 : 0;
            const col = badgeColor(s.status);
            return (
              <div
                key={m.id}
                style={{
                  padding: '10px 12px',
                  borderRadius: 8,
                  background: 'rgba(15,23,42,0.65)',
                  border: `1px solid ${s.status === 'running' ? 'rgba(56,189,248,0.55)' : 'rgba(148,163,184,0.16)'}`,
                  display: 'flex',
                  flexDirection: 'column',
                  gap: 6,
                }}
              >
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
                  <div>
                    <span style={{ fontWeight: 700, fontSize: 13, color: '#f8fafc' }}>{m.title}</span>
                    <span style={{ fontSize: 11.5, color: '#94a3b8', marginLeft: 10 }}>{m.desc}</span>
                  </div>
                  <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                    <span className="mono" style={{ fontSize: 11, color: col, display: 'flex', alignItems: 'center', gap: 4 }}>
                      {s.status === 'done' ? <CheckCircle2 size={13} /> : <Clock size={13} />}
                      {s.status.toUpperCase()} {s.total > 0 ? `(${s.done}/${s.total})` : ''}
                    </span>
                    <button
                      className="btn btn-ghost"
                      disabled={busy || isRunning}
                      onClick={() => postAction('/api/training/reprocess', { stage: m.id, config: buildConfig() })}
                      style={{ fontSize: 11, padding: '3px 8px' }}
                    >
                      Reprocess
                    </button>
                  </div>
                </div>
                <div style={{ height: 6, borderRadius: 4, background: '#020617', overflow: 'hidden' }}>
                  <div style={{ width: `${pct}%`, height: '100%', background: col, transition: 'width 0.3s ease' }} />
                </div>
                {s.message && (
                  <div className="mono" style={{ fontSize: 11, color: '#cbd5e1' }}>
                    {s.message}
                  </div>
                )}
              </div>
            );
          })}
        </div>
      </div>

      {/* Model Cards */}
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(360px, 1fr))', gap: 12 }}>
        <div className="card" style={{ padding: 14, display: 'flex', flexDirection: 'column', gap: 10 }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
            <div style={{ fontWeight: 700, fontSize: 13.5, color: '#38bdf8' }}>
              {st?.models?.bug_banner_seg?.name || 'BugBannerSegNet'}
            </div>
            <span className="mono" style={{ fontSize: 11, color: st?.models?.bug_banner_seg?.exists ? '#22c55e' : '#64748b' }}>
              {st?.models?.bug_banner_seg?.exists ? `CHECKPOINT READY (${st.models.bug_banner_seg.size_mb} MB)` : 'UNTRAINED'}
            </span>
          </div>
          <div className="mono" style={{ fontSize: 11, color: '#94a3b8' }}>
            Params: {((st?.models?.bug_banner_seg?.params || 0) / 1e6).toFixed(2)}M · Input: 6-ch 384×224 [RGB + |Δt|] · Best Mean IoU:{' '}
            <strong style={{ color: '#22c55e' }}>{st?.models?.bug_banner_seg?.best_metric ?? '—'}</strong>
          </div>
          <MiniChart history={st?.models?.bug_banner_seg?.history || []} metricKey="mean_iou" label="Validation Mean IoU (BUG + Banner)" color="#22c55e" />
          <MiniChart history={st?.models?.bug_banner_seg?.history || []} metricKey="val_loss" label="Validation Dice+CE Loss" color="#38bdf8" />
        </div>

        <div className="card" style={{ padding: 14, display: 'flex', flexDirection: 'column', gap: 10 }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
            <div style={{ fontWeight: 700, fontSize: 13.5, color: '#f59e0b' }}>
              {st?.models?.comdetect_refiner?.name || 'CommercialRefinerNet'}
            </div>
            <span className="mono" style={{ fontSize: 11, color: st?.models?.comdetect_refiner?.exists ? '#22c55e' : '#64748b' }}>
              {st?.models?.comdetect_refiner?.exists ? `CHECKPOINT READY (${st.models.comdetect_refiner.size_mb} MB)` : 'UNTRAINED'}
            </span>
          </div>
          <div className="mono" style={{ fontSize: 11, color: '#94a3b8' }}>
            Params: {((st?.models?.comdetect_refiner?.params || 0) / 1e6).toFixed(2)}M · Input: 24-ch Audio+Visual+Prior @ 2 Hz · Best Ad F1:{' '}
            <strong style={{ color: '#22c55e' }}>{st?.models?.comdetect_refiner?.best_metric ?? '—'}</strong>
          </div>
          <MiniChart history={st?.models?.comdetect_refiner?.history || []} metricKey="ad_f1" label="Validation Commercial F1" color="#f59e0b" />
          <MiniChart history={st?.models?.comdetect_refiner?.history || []} metricKey="val_loss" label="Validation BCE Loss" color="#a855f7" />
        </div>
      </div>

      {/* Live Logs */}
      <div className="card" style={{ padding: 12 }}>
        <div style={{ fontWeight: 700, fontSize: 12.5, marginBottom: 6, color: '#94a3b8' }}>Live Training Log</div>
        <pre
          className="mono"
          style={{
            margin: 0,
            padding: 10,
            borderRadius: 6,
            background: '#020617',
            color: '#cbd5e1',
            fontSize: 11,
            maxHeight: 200,
            overflowY: 'auto',
            whiteSpace: 'pre-wrap',
          }}
        >
          {(st?.logs || []).length > 0 ? (st?.logs || []).join('\n') : 'Pipeline idle. Click "Start Pipeline" to discover the RAID corpus, mine high-certainty data, and train on Tesla P40.'}
        </pre>
      </div>
    </div>
  );
}
