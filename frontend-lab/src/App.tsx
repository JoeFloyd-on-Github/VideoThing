import { useEffect, useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  Cpu,
  Database,
  ExternalLink,
  FileSearch,
  FlaskConical,
  FolderOpen,
  Loader2,
  Play,
  RefreshCw,
  Sliders,
  Sparkles,
  Terminal,
} from 'lucide-react';
import VideoCompareLab, { type ColorToneStats, type PerFramePoint } from './VideoCompareLab';

type LabTab = 'workbench' | 'miner' | 'regression' | 'inspector';

interface GpuStat {
  index: number;
  name: string;
  util_pct: number;
  mem_used_mb: number;
  mem_total_mb: number;
  temp_c: number;
}

interface ChallengeClip {
  clip_id: string;
  category: string;
  source_name: string;
  source_timestamp_sec: number;
  clip_path: string;
  duration_sec: number;
  reason: string;
  baseline: {
    comb: number;
    block: number;
    sharpness: number;
    bug_edge: number;
  };
}

interface TruthFixture {
  slug: string;
  source_name: string;
  duration_sec: number;
  expected_break_count: number;
  verified_by: string;
  notes: string;
  features_file: string | null;
  features_kb: number;
  breaks: Array<{ break: number; start_sec: number; end_sec: number; duration_sec: number }>;
}

interface GroupSummary {
  group_id: string;
  title: string;
  status: string;
  current_stage: string;
  progress_pct: number;
}

interface RestorationBaseline {
  baseline_id: string;
  source_name: string;
  video_path: string;
  sample_sec: number;
  mode: string;
  test_fps: number;
  note: string;
  metrics: {
    comb_after: number;
    block_after: number;
    sharpness_retention_pct: number;
    ssim: number;
    psnr_db: number;
  };
}

interface PluginParamSchema {
  name: string;
  label?: string;
  type: 'number' | 'boolean' | 'select' | 'string';
  default: unknown;
  min?: number;
  max?: number;
  step?: number;
  options?: string[];
  description?: string;
}

interface PluginInfo {
  id: string;
  version: string;
  key: string;
  display_name: string;
  category: string;
  stage_order: number;
  description: string;
  lookback_frames: number;
  lookahead_frames: number;
  self_calibrating: boolean;
  params_schema: PluginParamSchema[];
  compatibility: {
    exclusive_category?: boolean;
    conflicts_with?: string[];
    must_precede_categories?: string[];
    must_follow_categories?: string[];
    formats?: string[];
  };
}

interface PluginChainStep {
  id: string;
  version: string;
  params: Record<string, unknown>;
}

interface ChainValidation {
  valid: boolean;
  errors: string[];
  warnings: string[];
  resolved_chain?: PluginChainStep[];
  suggested_order?: PluginChainStep[];
}

interface PluginTelemetry {
  id: string;
  version: string;
  total_pixels_modified: number;
  frames_processed: number;
  mean_primary_metric: number;
  notes: string;
}

interface EvalResult {
  session_id?: string;
  video_path: string;
  sample_sec: number;
  clip_window: [number, number];
  loop_fps?: number;
  loop_frames?: number;
  aligned_frame_offset?: number;
  video_urls?: { orig: string; proc: string; diff: string; edges?: string };
  mode: string;
  test_fps: number;
  elapsed_sec: number;
  plugin_chain?: PluginChainStep[];
  plugin_telemetry?: PluginTelemetry[];
  total_pixels_modified?: number;
  params: {
    enable_decomb: boolean;
    enable_deblock: boolean;
    bitrate_kbps: number;
    gpu_id: number;
    passthrough: boolean;
  };
  metrics: {
    comb_before: number;
    comb_after: number;
    comb_reduction_pct: number;
    bad_edge_before_pct?: number;
    bad_edge_after_pct?: number;
    bad_edge_reduction_pct?: number;
    block_before: number;
    block_after: number;
    block_reduction_pct: number;
    sharpness_before: number;
    sharpness_after: number;
    sharpness_retention_pct: number;
    anti_softening_passed: boolean;
    ssim: number;
    psnr_db: number;
    mean_abs_pixel_diff: number;
    before_b64: string;
    after_b64: string;
    diff_heatmap_b64: string;
  };
  color_tone?: ColorToneStats;
  per_frame?: PerFramePoint[];
  vs_baseline?: {
    baseline_id: string;
    baseline_mode: string;
    sharpness_retention_delta: number;
    comb_delta: number;
    block_delta: number;
    ssim_delta: number;
    psnr_delta: number;
  } | null;
}

function fmtSec(sec: number): string {
  const s = Math.max(0, sec || 0);
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const rem = s % 60;
  return h > 0
    ? `${h}:${String(m).padStart(2, '0')}:${rem.toFixed(1).padStart(4, '0')}`
    : `${String(m).padStart(2, '0')}:${rem.toFixed(2).padStart(5, '0')}`;
}

export default function App() {
  const [tab, setTab] = useState<LabTab>('workbench');
  const [groups, setGroups] = useState<GroupSummary[]>([]);
  const [clips, setClips] = useState<ChallengeClip[]>([]);
  const [truths, setTruths] = useState<TruthFixture[]>([]);
  const [baselines, setBaselines] = useState<RestorationBaseline[]>([]);
  const [baselineNote, setBaselineNote] = useState<string>('');
  const [acceptingBaseline, setAcceptingBaseline] = useState<boolean>(false);
  const [gpus, setGpus] = useState<GpuStat[]>([]);
  const [statusMsg, setStatusMsg] = useState<string | null>(null);

  // Workbench state (sensible engineering defaults)
  const [targetType, setTargetType] = useState<'group' | 'clip' | 'path'>('group');
  const [selectedGroupId, setSelectedGroupId] = useState<string>('');
  const [selectedClipPath, setSelectedClipPath] = useState<string>('');
  const [manualPath, setManualPath] = useState<string>('');
  const [sampleSec, setSampleSec] = useState<number>(120);
  const [clipDurSec, setClipDurSec] = useState<number>(3.5);
  const [enableDecomb] = useState<boolean>(true);
  const [enableDeblock] = useState<boolean>(false);
  const [passthrough, setPassthrough] = useState<boolean>(false);
  const [bitrateKbps, setBitrateKbps] = useState<number>(14000);
  const [gpuId, setGpuId] = useState<number>(0);
  const [evalLoading, setEvalLoading] = useState<boolean>(false);
  const [evalRes, setEvalRes] = useState<EvalResult | null>(null);

  // Versioned GPU Processor Plugin Chain state
  const [plugins, setPlugins] = useState<PluginInfo[]>([]);
  const [pluginChain, setPluginChain] = useState<PluginChainStep[]>([
    { id: 'deinterlace', version: '3.0.0', params: {} },
  ]);
  const [addPluginKey, setAddPluginKey] = useState<string>('');
  const [chainValidation, setChainValidation] = useState<ChainValidation>({
    valid: true,
    errors: [],
    warnings: [],
  });

  // Challenge-Clip Miner state
  const [browseDir, setBrowseDir] = useState<string>('/home/jfloyd/Desktop');
  const [fsDirs, setFsDirs] = useState<Array<{ name: string; path: string }>>([]);
  const [fsFiles, setFsFiles] = useState<Array<{ name: string; path: string; size_mb?: number }>>([]);
  const [minePaths, setMinePaths] = useState<string[]>([]);
  const [mineClipsPerCat, setMineClipsPerCat] = useState<number>(2);
  const [mineClipDur, setMineClipDur] = useState<number>(5.0);
  const [mineStepSec, setMineStepSec] = useState<number>(30.0);
  const [mining, setMining] = useState<boolean>(false);

  // Regression runner state
  const [regRunning, setRegRunning] = useState<boolean>(false);
  const [regOutput, setRegOutput] = useState<{
    passed: boolean;
    elapsed_sec: number;
    stdout: string;
    stderr: string;
  } | null>(null);

  // Inspector state
  const [inspectedGroup, setInspectedGroup] = useState<any>(null);

  const refreshAll = async () => {
    try {
      const [rg, rl, rp] = await Promise.all([
        fetch('/api/groups'),
        fetch('/api/lab/testbench'),
        fetch('/api/lab/plugins'),
      ]);
      if (rg.ok) {
        const list: GroupSummary[] = await rg.json();
        setGroups(list);
        setSelectedGroupId((prev) => prev || (list[0]?.group_id ?? ''));
      }
      if (rl.ok) {
        const tb = await rl.json();
        setClips(tb.clips || []);
        setTruths(tb.truth_fixtures || []);
        setBaselines(tb.restoration_baselines || []);
        setGpus(tb.gpus || []);
      }
      if (rp.ok) {
        const pd = await rp.json();
        const plist: PluginInfo[] = pd.plugins || [];
        setPlugins(plist);
        setAddPluginKey((prev) => prev || (plist[0]?.key ?? ''));
      }
    } catch {
      /* ignore transient poll error */
    }
  };

  useEffect(() => {
    fetch('/api/lab/plugins/validate-chain', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ plugin_chain: pluginChain }),
    })
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => {
        if (d) setChainValidation(d);
      })
      .catch(() => {});
  }, [pluginChain, plugins]);

  const browseFs = async (dir: string) => {
    try {
      const r = await fetch(`/api/fs/browse?path=${encodeURIComponent(dir)}`);
      if (!r.ok) return;
      const d = await r.json();
      setBrowseDir(d.current_path || dir);
      setFsDirs(d.directories || []);
      setFsFiles(d.files || []);
    } catch {
      /* ignore */
    }
  };

  useEffect(() => {
    refreshAll();
    browseFs('/home/jfloyd/Desktop');
    const t = setInterval(refreshAll, 5000);
    return () => clearInterval(t);
  }, []);

  useEffect(() => {
    if (!selectedGroupId) return;
    fetch(`/api/groups/${encodeURIComponent(selectedGroupId)}`)
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => setInspectedGroup(d))
      .catch(() => {});
  }, [selectedGroupId, tab]);

  const runEvaluation = async () => {
    setEvalLoading(true);
    setStatusMsg(null);
    try {
      const body: Record<string, unknown> = {
        sample_sec: sampleSec,
        clip_duration_sec: clipDurSec,
        enable_decomb: enableDecomb,
        enable_deblock: enableDeblock,
        plugin_chain: passthrough ? [] : pluginChain,
        passthrough,
        bitrate_kbps: bitrateKbps,
        gpu_id: gpuId,
      };
      if (targetType === 'group') body.group_id = selectedGroupId;
      else if (targetType === 'clip') {
        body.video_path = selectedClipPath;
        body.sample_sec = 0.5;
      } else {
        body.video_path = manualPath;
      }

      const r = await fetch('/api/lab/evaluate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      });
      if (!r.ok) {
        const txt = await r.text();
        setStatusMsg(`Evaluation failed (HTTP ${r.status}): ${txt.slice(0, 260)}`);
        return;
      }
      const res: EvalResult = await r.json();
      setEvalRes(res);
    } catch (e: unknown) {
      setStatusMsg(`Evaluation failed: ${e instanceof Error ? e.message : String(e)}`);
    } finally {
      setEvalLoading(false);
    }
  };

  const runMiner = async () => {
    if (minePaths.length === 0) {
      setStatusMsg('Select at least one video file to mine challenge clips.');
      return;
    }
    setMining(true);
    setStatusMsg(`Mining challenge clips from ${minePaths.length} file(s)...`);
    try {
      const r = await fetch('/api/lab/mine-clips', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          video_paths: minePaths,
          clips_per_category: mineClipsPerCat,
          clip_duration_sec: mineClipDur,
          sample_step_sec: mineStepSec,
        }),
      });
      if (!r.ok) {
        setStatusMsg(`Mining failed (HTTP ${r.status}): ${await r.text()}`);
        return;
      }
      const d = await r.json();
      setStatusMsg(`Mined ${d.added_count} challenge clips (total corpus: ${d.total_clips}).`);
      await refreshAll();
    } finally {
      setMining(false);
    }
  };

  const acceptCurrentAsBaseline = async () => {
    if (!evalRes) return;
    setAcceptingBaseline(true);
    setStatusMsg(null);
    try {
      const r = await fetch('/api/lab/accept-baseline', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ eval_result: evalRes, note: baselineNote }),
      });
      if (!r.ok) {
        setStatusMsg(`Failed to accept baseline (HTTP ${r.status}): ${await r.text()}`);
        return;
      }
      const d = await r.json();
      setStatusMsg(`Accepted "${d.baseline.baseline_id}" as the new restoration regression baseline (${d.total_baselines} total).`);
      setBaselineNote('');
      await refreshAll();
    } finally {
      setAcceptingBaseline(false);
    }
  };

  const runRegressionSuite = async () => {
    setRegRunning(true);
    setStatusMsg(null);
    try {
      const r = await fetch('/api/lab/run-regression', { method: 'POST' });
      const d = await r.json();
      setRegOutput(d);
    } catch (e: unknown) {
      setStatusMsg(`Regression run failed: ${e instanceof Error ? e.message : String(e)}`);
    } finally {
      setRegRunning(false);
    }
  };

  const saveGroupAsFixture = async (gid: string) => {
    const r = await fetch(`/api/groups/${encodeURIComponent(gid)}/save-regression-fixture`, { method: 'POST' });
    if (r.ok) {
      const d = await r.json();
      setStatusMsg(`Saved regression fixture "${d.slug}" (${d.break_count} breaks) to tests/comdetect_truth/.`);
      await refreshAll();
    } else {
      setStatusMsg(`Failed to save fixture: ${await r.text()}`);
    }
  };

  return (
    <div style={{ minHeight: '100vh', display: 'flex', flexDirection: 'column' }}>
      {/* Top Engineering Bar */}
      <header
        style={{
          display: 'flex',
          justifyContent: 'space-between',
          alignItems: 'center',
          padding: '12px 20px',
          borderBottom: '1px solid rgba(148,163,184,0.16)',
          background: 'rgba(9,13,22,0.95)',
          gap: 16,
          flexWrap: 'wrap',
        }}
      >
        <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
          <FlaskConical size={20} color="#38bdf8" />
          <div>
            <div style={{ fontWeight: 800, fontSize: 15, letterSpacing: 0.2 }}>
              VidClean Engineering Lab
            </div>
            <div style={{ fontSize: 11, color: '#94a3b8' }}>
              CUDA Restoration Workbench · Challenge-Clip Test Bench · Perceptual Regression Harness
            </div>
          </div>
        </div>

        {/* Live Dual-GPU Telemetry Pills */}
        <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
          {gpus.map((g) => (
            <div
              key={g.index}
              className="mono"
              style={{
                fontSize: 11,
                padding: '5px 10px',
                borderRadius: 6,
                background: 'rgba(15,23,42,0.9)',
                border: '1px solid rgba(56,189,248,0.28)',
                color: '#cbd5e1',
              }}
            >
              <strong style={{ color: '#38bdf8' }}>GPU {g.index}</strong> {g.util_pct}% ·{' '}
              {(g.mem_used_mb / 1024).toFixed(1)}/{(g.mem_total_mb / 1024).toFixed(0)} GB · {g.temp_c}°C
            </div>
          ))}
          <button className="btn" onClick={refreshAll}>
            <RefreshCw size={13} /> Refresh
          </button>
          <a href="/" className="btn" style={{ textDecoration: 'none' }}>
            <ExternalLink size={13} /> Production UI
          </a>
        </div>
      </header>

      {/* Navigation Tabs */}
      <nav
        style={{
          display: 'flex',
          gap: 8,
          padding: '10px 20px',
          borderBottom: '1px solid rgba(148,163,184,0.12)',
          background: 'rgba(11,17,30,0.8)',
          flexWrap: 'wrap',
        }}
      >
        {(
          [
            ['workbench', '1. CUDA Kernel Workbench', Sliders],
            ['miner', `2. Challenge-Clip Miner (${clips.length})`, Sparkles],
            ['regression', `3. Regression Suite (${truths.length})`, Terminal],
            ['inspector', '4. Stream & Signal Inspector', FileSearch],
          ] as const
        ).map(([id, label, Icon]) => (
          <button
            key={id}
            onClick={() => setTab(id)}
            style={{
              display: 'flex',
              alignItems: 'center',
              gap: 7,
              padding: '8px 14px',
              borderRadius: 8,
              cursor: 'pointer',
              fontSize: 13,
              fontWeight: 600,
              background: tab === id ? 'rgba(56,189,248,0.18)' : 'rgba(15,23,42,0.65)',
              border: tab === id ? '1px solid #38bdf8' : '1px solid rgba(148,163,184,0.15)',
              color: tab === id ? '#f8fafc' : '#94a3b8',
            }}
          >
            <Icon size={14} />
            {label}
          </button>
        ))}
      </nav>

      {statusMsg && (
        <div
          style={{
            margin: '12px 20px 0',
            padding: '10px 14px',
            borderRadius: 8,
            background: 'rgba(56,189,248,0.12)',
            border: '1px solid rgba(56,189,248,0.35)',
            color: '#bae6fd',
            fontSize: 12.5,
          }}
        >
          {statusMsg}
        </div>
      )}

      <main style={{ flex: 1, padding: 20, maxWidth: 1480, width: '100%', margin: '0 auto' }}>
        {/* === TAB 1: CUDA KERNEL PARAMETER WORKBENCH === */}
        {tab === 'workbench' && (
          <div style={{ display: 'grid', gridTemplateColumns: '360px 1fr', gap: 18, alignItems: 'start' }}>
            {/* Parameter Control Panel (all details exposed, sensible defaults) */}
            <div className="card" style={{ padding: 16, display: 'flex', flexDirection: 'column', gap: 12 }}>
              <div style={{ fontWeight: 700, fontSize: 14, display: 'flex', alignItems: 'center', gap: 7 }}>
                <Cpu size={15} color="#38bdf8" /> CUDA Pipeline Parameters
              </div>

              <div style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
                <label style={{ fontSize: 11.5, color: '#94a3b8' }}>Input Source Mode</label>
                <select value={targetType} onChange={(e) => setTargetType(e.target.value as any)}>
                  <option value="group">Loaded Group ({groups.length})</option>
                  <option value="clip">Mined Challenge Clip ({clips.length})</option>
                  <option value="path">Direct Video Path on Disk</option>
                </select>
              </div>

              {targetType === 'group' && (
                <div style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
                  <label style={{ fontSize: 11.5, color: '#94a3b8' }}>Group</label>
                  <select value={selectedGroupId} onChange={(e) => setSelectedGroupId(e.target.value)}>
                    {groups.map((g) => (
                      <option key={g.group_id} value={g.group_id}>
                        {g.title} ({g.status})
                      </option>
                    ))}
                  </select>
                </div>
              )}

              {targetType === 'clip' && (
                <div style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
                  <label style={{ fontSize: 11.5, color: '#94a3b8' }}>Challenge Clip</label>
                  <select value={selectedClipPath} onChange={(e) => setSelectedClipPath(e.target.value)}>
                    <option value="">-- Select mined clip --</option>
                    {clips.map((c) => (
                      <option key={c.clip_id} value={c.clip_path}>
                        [{c.category}] {c.clip_id}
                      </option>
                    ))}
                  </select>
                </div>
              )}

              {targetType === 'path' && (
                <div style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
                  <label style={{ fontSize: 11.5, color: '#94a3b8' }}>Absolute Video Path</label>
                  <input
                    type="text"
                    value={manualPath}
                    onChange={(e) => setManualPath(e.target.value)}
                    placeholder="/home/jfloyd/Desktop/movie.mp4"
                  />
                </div>
              )}

              <div style={{ display: 'grid', gridTemplateColumns: 'minmax(0, 1fr) minmax(0, 1fr)', gap: 10 }}>
                <div style={{ display: 'flex', flexDirection: 'column', gap: 4, minWidth: 0 }}>
                  <label style={{ fontSize: 11.5, color: '#94a3b8' }}>Sample @ sec</label>
                  <input
                    type="number"
                    value={sampleSec}
                    onChange={(e) => setSampleSec(Number(e.target.value))}
                    style={{ width: '100%', minWidth: 0, boxSizing: 'border-box' }}
                  />
                </div>
                <div style={{ display: 'flex', flexDirection: 'column', gap: 4, minWidth: 0 }}>
                  <label style={{ fontSize: 11.5, color: '#94a3b8' }}>Clip Window (s)</label>
                  <input
                    type="number"
                    step="0.5"
                    value={clipDurSec}
                    onChange={(e) => setClipDurSec(Number(e.target.value))}
                    style={{ width: '100%', minWidth: 0, boxSizing: 'border-box' }}
                  />
                </div>
              </div>

              <div style={{ display: 'grid', gridTemplateColumns: 'minmax(0, 1fr) minmax(0, 1fr)', gap: 10 }}>
                <div style={{ display: 'flex', flexDirection: 'column', gap: 4, minWidth: 0 }}>
                  <label style={{ fontSize: 11.5, color: '#94a3b8' }}>NVENC Bitrate (kbps)</label>
                  <input
                    type="number"
                    step="500"
                    value={bitrateKbps}
                    onChange={(e) => setBitrateKbps(Number(e.target.value))}
                    style={{ width: '100%', minWidth: 0, boxSizing: 'border-box' }}
                  />
                </div>
                <div style={{ display: 'flex', flexDirection: 'column', gap: 4, minWidth: 0 }}>
                  <label style={{ fontSize: 11.5, color: '#94a3b8' }}>Compute GPU</label>
                  <select
                    value={gpuId}
                    onChange={(e) => setGpuId(Number(e.target.value))}
                    style={{ width: '100%', minWidth: 0, boxSizing: 'border-box' }}
                  >
                    <option value={0}>GPU 0 (Tesla P40)</option>
                    <option value={1}>GPU 1 (Tesla P40)</option>
                  </select>
                </div>
              </div>

              {/* Versioned GPU Processor Plugin Chain */}
              <div
                style={{
                  padding: 10,
                  borderRadius: 8,
                  background: 'rgba(2,6,23,0.55)',
                  border: '1px solid rgba(148,163,184,0.16)',
                  display: 'flex',
                  flexDirection: 'column',
                  gap: 8,
                  fontSize: 12,
                }}
              >
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                  <span style={{ fontWeight: 700, color: '#e2e8f0' }}>
                    Versioned GPU Processor Chain ({pluginChain.length})
                  </span>
                  <span
                    className="mono"
                    style={{
                      fontSize: 10.5,
                      padding: '2px 6px',
                      borderRadius: 99,
                      background: chainValidation.valid ? 'rgba(16,185,129,0.18)' : 'rgba(239,68,68,0.2)',
                      color: chainValidation.valid ? '#6ee7b7' : '#fca5a5',
                    }}
                  >
                    {chainValidation.valid ? 'Compatible' : 'Incompatible'}
                  </span>
                </div>

                {/* Add processor selector */}
                <div style={{ display: 'flex', gap: 6, alignItems: 'center', minWidth: 0 }}>
                  <select
                    value={addPluginKey}
                    onChange={(e) => setAddPluginKey(e.target.value)}
                    style={{ flex: 1, minWidth: 0, width: 0, fontSize: 11.5, textOverflow: 'ellipsis' }}
                  >
                    {plugins.map((p) => (
                      <option key={p.key} value={p.key}>
                        {p.id}@{p.version} ({p.category})
                      </option>
                    ))}
                  </select>
                  <button
                    className="btn"
                    style={{ padding: '5px 10px', fontSize: 11.5, flexShrink: 0 }}
                    onClick={() => {
                      const info = plugins.find((p) => p.key === addPluginKey);
                      if (!info) return;
                      const defaults: Record<string, unknown> = {};
                      for (const sc of info.params_schema || []) {
                        defaults[sc.name] = sc.default;
                      }
                      setPluginChain((prev) => [...prev, { id: info.id, version: info.version, params: defaults }]);
                    }}
                  >
                    + Add
                  </button>
                </div>

                {/* Ordered plugin steps */}
                {pluginChain.length === 0 ? (
                  <div style={{ fontSize: 11.5, color: '#64748b', fontStyle: 'italic' }}>
                    No processors active (passthrough).
                  </div>
                ) : (
                  <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
                    {pluginChain.map((step, idx) => {
                      const info = plugins.find((p) => p.id === step.id && p.version === step.version);
                      const versions = plugins.filter((p) => p.id === step.id);
                      return (
                        <div
                          key={`${step.id}-${idx}`}
                          style={{
                            padding: 9,
                            borderRadius: 7,
                            background: 'rgba(15,23,42,0.88)',
                            border: '1px solid rgba(56,189,248,0.22)',
                            display: 'flex',
                            flexDirection: 'column',
                            gap: 6,
                            minWidth: 0,
                          }}
                        >
                          {/* Row 1: Step index + clean full-width title */}
                          <div style={{ display: 'flex', alignItems: 'center', gap: 6, minWidth: 0 }}>
                            <span
                              className="mono"
                              style={{
                                fontSize: 10.5,
                                fontWeight: 700,
                                color: '#38bdf8',
                                background: 'rgba(56,189,248,0.14)',
                                padding: '1px 5px',
                                borderRadius: 4,
                                flexShrink: 0,
                              }}
                            >
                              #{idx + 1}
                            </span>
                            <strong
                              style={{
                                fontSize: 12,
                                color: '#f8fafc',
                                overflow: 'hidden',
                                textOverflow: 'ellipsis',
                                whiteSpace: 'nowrap',
                                flex: 1,
                                minWidth: 0,
                              }}
                              title={info?.display_name || step.id}
                            >
                              {info?.display_name || step.id}
                            </strong>
                          </div>

                          {/* Row 2: Version selector + reorder/remove controls */}
                          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 6 }}>
                            <select
                              value={step.version}
                              onChange={(e) => {
                                const ver = e.target.value;
                                setPluginChain((prev) =>
                                  prev.map((s, i) => (i === idx ? { ...s, version: ver } : s)),
                                );
                              }}
                              style={{ fontSize: 11, padding: '2px 6px', minWidth: 82 }}
                            >
                              {versions.map((v) => (
                                <option key={v.version} value={v.version}>
                                  v{v.version}
                                </option>
                              ))}
                            </select>
                            <div style={{ display: 'flex', alignItems: 'center', gap: 4 }}>
                              <button
                                className="btn"
                                title="Move up"
                                style={{ padding: '2px 6px', fontSize: 11 }}
                                disabled={idx === 0}
                                onClick={() =>
                                  setPluginChain((prev) => {
                                    const next = [...prev];
                                    [next[idx - 1], next[idx]] = [next[idx], next[idx - 1]];
                                    return next;
                                  })
                                }
                              >
                                ↑
                              </button>
                              <button
                                className="btn"
                                title="Move down"
                                style={{ padding: '2px 6px', fontSize: 11 }}
                                disabled={idx === pluginChain.length - 1}
                                onClick={() =>
                                  setPluginChain((prev) => {
                                    const next = [...prev];
                                    [next[idx + 1], next[idx]] = [next[idx], next[idx + 1]];
                                    return next;
                                  })
                                }
                              >
                                ↓
                              </button>
                              <button
                                className="btn"
                                title="Remove processor"
                                style={{ padding: '2px 7px', fontSize: 11, color: '#fca5a5' }}
                                onClick={() => setPluginChain((prev) => prev.filter((_, i) => i !== idx))}
                              >
                                ×
                              </button>
                            </div>
                          </div>

                          <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap', fontSize: 10.5, color: '#94a3b8' }}>
                            {info?.self_calibrating && (
                              <span
                                style={{
                                  padding: '1px 6px',
                                  borderRadius: 4,
                                  background: 'rgba(16,185,129,0.14)',
                                  color: '#6ee7b7',
                                }}
                              >
                                Self-Calibrating (Auto)
                              </span>
                            )}
                            <span>{info?.category || 'general'}</span>
                            {((info?.lookback_frames || 0) > 0 || (info?.lookahead_frames || 0) > 0) && (
                              <span>
                                window: -{info?.lookback_frames || 0}f / +{info?.lookahead_frames || 0}f
                              </span>
                            )}
                          </div>

                          {/* Dynamic GUI controls ONLY if this plugin declares optional user inputs */}
                          {info && info.params_schema && info.params_schema.length > 0 && (
                            <div
                              style={{
                                marginTop: 4,
                                paddingTop: 6,
                                borderTop: '1px solid rgba(148,163,184,0.14)',
                                display: 'flex',
                                flexDirection: 'column',
                                gap: 6,
                              }}
                            >
                              {info.params_schema.map((sc) => {
                                const val = step.params?.[sc.name] ?? sc.default;
                                const updateParam = (newVal: unknown) =>
                                  setPluginChain((prev) =>
                                    prev.map((s, i) =>
                                      i === idx ? { ...s, params: { ...s.params, [sc.name]: newVal } } : s,
                                    ),
                                  );
                                return (
                                  <div key={sc.name} style={{ display: 'flex', flexDirection: 'column', gap: 2 }}>
                                    <label style={{ fontSize: 11, color: '#cbd5e1', display: 'flex', justifyContent: 'space-between' }}>
                                      <span>{sc.label || sc.name}</span>
                                      <span className="mono">{String(val)}</span>
                                    </label>
                                    {sc.type === 'number' && (
                                      <input
                                        type="range"
                                        min={sc.min ?? 0}
                                        max={sc.max ?? 100}
                                        step={sc.step ?? 1}
                                        value={Number(val)}
                                        onChange={(e) => updateParam(Number(e.target.value))}
                                      />
                                    )}
                                    {sc.type === 'boolean' && (
                                      <input
                                        type="checkbox"
                                        checked={Boolean(val)}
                                        onChange={(e) => updateParam(e.target.checked)}
                                      />
                                    )}
                                    {sc.type === 'select' && (
                                      <select value={String(val)} onChange={(e) => updateParam(e.target.value)}>
                                        {(sc.options || []).map((opt) => (
                                          <option key={opt} value={opt}>
                                            {opt}
                                          </option>
                                        ))}
                                      </select>
                                    )}
                                  </div>
                                );
                              })}
                            </div>
                          )}
                        </div>
                      );
                    })}
                  </div>
                )}

                {/* Compatibility Errors / Ordering Warnings */}
                {chainValidation.errors.length > 0 && (
                  <div
                    style={{
                      padding: 8,
                      borderRadius: 6,
                      background: 'rgba(239,68,68,0.15)',
                      border: '1px solid rgba(239,68,68,0.35)',
                      color: '#fca5a5',
                      fontSize: 11.5,
                    }}
                  >
                    {chainValidation.errors.map((err, i) => (
                      <div key={i}>• {err}</div>
                    ))}
                    {chainValidation.suggested_order && chainValidation.suggested_order.length > 0 && (
                      <button
                        className="btn"
                        style={{ marginTop: 6, fontSize: 11, padding: '3px 8px' }}
                        onClick={() => setPluginChain(chainValidation.suggested_order!)}
                      >
                        Auto-Order Chain
                      </button>
                    )}
                  </div>
                )}
                {chainValidation.warnings.length > 0 && (
                  <div
                    style={{
                      padding: 6,
                      borderRadius: 6,
                      background: 'rgba(245,158,11,0.12)',
                      color: '#fcd34d',
                      fontSize: 11,
                    }}
                  >
                    {chainValidation.warnings.map((w, i) => (
                      <div key={i}>• {w}</div>
                    ))}
                  </div>
                )}

                <label style={{ display: 'flex', alignItems: 'center', gap: 8, cursor: 'pointer', color: '#94a3b8' }}>
                  <input type="checkbox" checked={passthrough} onChange={(e) => setPassthrough(e.target.checked)} />
                  Passthrough Baseline (zero filtering)
                </label>
              </div>

              <button
                className="btn btn-primary"
                onClick={runEvaluation}
                disabled={evalLoading || (!passthrough && !chainValidation.valid)}
                style={{ justifyContent: 'center', padding: '10px 14px' }}
              >
                {evalLoading ? <Loader2 size={15} className="spin" /> : <Play size={15} />}
                {evalLoading ? 'Running GPU Evaluation...' : 'Evaluate Plugin Chain on GPU'}
              </button>
            </div>

            {/* Results: VidClean-PQ Scorecard + Same-Frame A/B Slider + 6x Pixel Diff Heatmap */}
            <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
              {evalRes ? (
                <>
                  {/* Accept as Regression Baseline Bar + vs. Accepted Baseline Delta */}
                  <div
                    className="card"
                    style={{
                      padding: '10px 14px',
                      display: 'flex',
                      justifyContent: 'space-between',
                      alignItems: 'center',
                      gap: 10,
                      flexWrap: 'wrap',
                    }}
                  >
                    <div style={{ fontSize: 12 }}>
                      {evalRes.vs_baseline ? (
                        <span className="mono" style={{ color: '#cbd5e1' }}>
                          vs. Accepted Baseline (<strong style={{ color: '#7dd3fc' }}>{evalRes.vs_baseline.baseline_mode}</strong>):{' '}
                          Sharp{' '}
                          <strong style={{ color: evalRes.vs_baseline.sharpness_retention_delta >= 0 ? '#34d399' : '#f87171' }}>
                            {evalRes.vs_baseline.sharpness_retention_delta >= 0 ? '+' : ''}
                            {evalRes.vs_baseline.sharpness_retention_delta}%
                          </strong>{' '}
                          · Comb{' '}
                          <strong style={{ color: evalRes.vs_baseline.comb_delta <= 0 ? '#34d399' : '#f87171' }}>
                            {evalRes.vs_baseline.comb_delta >= 0 ? '+' : ''}
                            {evalRes.vs_baseline.comb_delta}
                          </strong>{' '}
                          · SSIM{' '}
                          <strong style={{ color: evalRes.vs_baseline.ssim_delta >= 0 ? '#34d399' : '#f87171' }}>
                            {evalRes.vs_baseline.ssim_delta >= 0 ? '+' : ''}
                            {evalRes.vs_baseline.ssim_delta}
                          </strong>
                        </span>
                      ) : (
                        <span style={{ color: '#94a3b8' }}>
                          No accepted restoration baseline for this clip yet — promote this result when satisfied.
                        </span>
                      )}
                    </div>
                    <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                      <input
                        type="text"
                        value={baselineNote}
                        onChange={(e) => setBaselineNote(e.target.value)}
                        placeholder="Optional baseline note (e.g. v2 decomb)"
                        style={{ width: 220 }}
                      />
                      <button
                        className="btn btn-emerald"
                        onClick={acceptCurrentAsBaseline}
                        disabled={acceptingBaseline}
                      >
                        <CheckCircle2 size={14} />
                        {acceptingBaseline ? 'Saving...' : 'Accept as Regression Baseline'}
                      </button>
                    </div>
                  </div>

                  {/* Per-Plugin Self-Calibration & GPU Telemetry Strip */}
                  {evalRes.plugin_telemetry && evalRes.plugin_telemetry.length > 0 && (
                    <div
                      className="card"
                      style={{
                        padding: '8px 14px',
                        display: 'flex',
                        gap: 10,
                        flexWrap: 'wrap',
                        alignItems: 'center',
                        fontSize: 11.5,
                      }}
                    >
                      <span style={{ color: '#94a3b8', fontWeight: 600 }}>Plugin GPU Telemetry:</span>
                      {evalRes.plugin_telemetry.map((pt, i) => (
                        <span
                          key={`${pt.id}-${pt.version}-${i}`}
                          className="mono"
                          style={{
                            padding: '2px 8px',
                            borderRadius: 6,
                            background: 'rgba(56,189,248,0.12)',
                            border: '1px solid rgba(56,189,248,0.28)',
                            color: '#bae6fd',
                          }}
                        >
                          {pt.id}@{pt.version}: {pt.total_pixels_modified.toLocaleString()} px modified
                          {pt.notes ? ` (${pt.notes})` : ''}
                        </span>
                      ))}
                    </div>
                  )}

                  {/* Scorecard */}
                  <div style={{ display: 'grid', gridTemplateColumns: 'repeat(5, 1fr)', gap: 10 }}>
                    <div
                      className="card"
                      style={{
                        padding: 12,
                        borderColor: evalRes.metrics.anti_softening_passed
                          ? 'rgba(16,185,129,0.5)'
                          : 'rgba(239,68,68,0.6)',
                      }}
                    >
                      <div style={{ fontSize: 11, color: '#94a3b8' }}>Sharpness Retention (≥94%)</div>
                      <div
                        className="mono"
                        style={{
                          fontSize: 18,
                          fontWeight: 800,
                          marginTop: 4,
                          color: evalRes.metrics.anti_softening_passed ? '#34d399' : '#f87171',
                        }}
                      >
                        {evalRes.metrics.sharpness_retention_pct.toFixed(1)}%
                      </div>
                      <div style={{ fontSize: 10.5, color: evalRes.metrics.anti_softening_passed ? '#6ee7b7' : '#fca5a5' }}>
                        {evalRes.metrics.anti_softening_passed ? 'PASS (Detail Preserved)' : 'FAIL (Softening Detected!)'}
                      </div>
                    </div>

                    <div className="card" style={{ padding: 12 }}>
                      <div style={{ fontSize: 11, color: '#94a3b8' }}>Bad Interlace Edges (%)</div>
                      <div className="mono" style={{ fontSize: 15, fontWeight: 700, marginTop: 4 }}>
                        {(evalRes.metrics.bad_edge_before_pct ?? 0).toFixed(2)}% → {(evalRes.metrics.bad_edge_after_pct ?? 0).toFixed(2)}%
                      </div>
                      <div className="mono" style={{ fontSize: 11, color: '#fb7185' }}>
                        Comb {evalRes.metrics.comb_before.toFixed(3)} → {evalRes.metrics.comb_after.toFixed(3)}
                      </div>
                    </div>

                    <div className="card" style={{ padding: 12 }}>
                      <div style={{ fontSize: 11, color: '#94a3b8' }}>8×8 Block Ratio</div>
                      <div className="mono" style={{ fontSize: 15, fontWeight: 700, marginTop: 4 }}>
                        {evalRes.metrics.block_before.toFixed(4)} → {evalRes.metrics.block_after.toFixed(4)}
                      </div>
                      <div className="mono" style={{ fontSize: 11, color: '#38bdf8' }}>
                        {evalRes.metrics.block_reduction_pct >= 0
                          ? `-${evalRes.metrics.block_reduction_pct}%`
                          : `+${Math.abs(evalRes.metrics.block_reduction_pct)}%`}
                      </div>
                    </div>

                    <div className="card" style={{ padding: 12 }}>
                      <div style={{ fontSize: 11, color: '#94a3b8' }}>Perceptual Fidelity</div>
                      <div className="mono" style={{ fontSize: 15, fontWeight: 700, marginTop: 4 }}>
                        SSIM {evalRes.metrics.ssim.toFixed(4)}
                      </div>
                      <div className="mono" style={{ fontSize: 11, color: '#cbd5e1' }}>
                        PSNR {evalRes.metrics.psnr_db.toFixed(1)} dB · Δ {evalRes.metrics.mean_abs_pixel_diff}
                      </div>
                    </div>

                    <div className="card" style={{ padding: 12 }}>
                      <div style={{ fontSize: 11, color: '#94a3b8' }}>GPU Throughput</div>
                      <div className="mono" style={{ fontSize: 18, fontWeight: 800, color: '#38bdf8', marginTop: 4 }}>
                        {evalRes.test_fps > 0 ? `${evalRes.test_fps} fps` : 'Passthrough'}
                      </div>
                      <div className="mono" style={{ fontSize: 10.5, color: '#94a3b8' }}>
                        {evalRes.elapsed_sec}s total · @{fmtSec(evalRes.sample_sec)}
                      </div>
                    </div>
                  </div>

                  {/* Synchronized Native-FPS Looped A/B Video + Live Heatmap + Color/Tone/Perceptual Graphs */}
                  {evalRes.video_urls && evalRes.session_id ? (
                    <VideoCompareLab
                      sessionId={evalRes.session_id}
                      mode={evalRes.mode}
                      loopFps={evalRes.loop_fps || 29.97}
                      loopFrames={evalRes.loop_frames || 60}
                      alignedOffset={evalRes.aligned_frame_offset || 0}
                      videoUrls={evalRes.video_urls}
                      colorTone={evalRes.color_tone}
                      perFrame={evalRes.per_frame}
                    />
                  ) : null}
                </>
              ) : (
                <div className="card" style={{ padding: 48, textAlign: 'center', color: '#94a3b8' }}>
                  Select a source group, mined challenge clip, or video path on the left and click{' '}
                  <strong style={{ color: '#e2e8f0' }}>Evaluate CUDA Pipeline on GPU</strong> to inspect VidClean-PQ perceptual metrics, sharpness retention, and the 6× pixel-difference heatmap.
                </div>
              )}
            </div>
          </div>
        )}

        {/* === TAB 2: CHALLENGE-CLIP MINER & TEST BENCH CORPUS === */}
        {tab === 'miner' && (
          <div style={{ display: 'grid', gridTemplateColumns: '440px 1fr', gap: 18, alignItems: 'start' }}>
            <div className="card" style={{ padding: 16, display: 'flex', flexDirection: 'column', gap: 12 }}>
              <div style={{ fontWeight: 700, fontSize: 14, display: 'flex', alignItems: 'center', gap: 7 }}>
                <FolderOpen size={15} color="#38bdf8" /> Multi-File Challenge-Clip Miner
              </div>
              <div style={{ display: 'flex', gap: 6 }}>
                <input
                  type="text"
                  value={browseDir}
                  onChange={(e) => setBrowseDir(e.target.value)}
                  style={{ flex: 1 }}
                />
                <button className="btn" onClick={() => browseFs(browseDir)}>Go</button>
              </div>

              <div
                style={{
                  maxHeight: 240,
                  overflowY: 'auto',
                  background: '#080d18',
                  border: '1px solid rgba(148,163,184,0.16)',
                  borderRadius: 8,
                  padding: 8,
                  display: 'flex',
                  flexDirection: 'column',
                  gap: 4,
                  fontSize: 12,
                }}
              >
                {fsDirs.map((d) => (
                  <div
                    key={d.path}
                    onClick={() => browseFs(d.path)}
                    style={{ padding: '4px 8px', borderRadius: 5, cursor: 'pointer', color: '#7dd3fc' }}
                  >
                    📁 {d.name}
                  </div>
                ))}
                {fsFiles.map((f) => {
                  const checked = minePaths.includes(f.path);
                  return (
                    <label
                      key={f.path}
                      style={{
                        display: 'flex',
                        alignItems: 'center',
                        gap: 8,
                        padding: '4px 8px',
                        borderRadius: 5,
                        cursor: 'pointer',
                        background: checked ? 'rgba(56,189,248,0.14)' : 'transparent',
                      }}
                    >
                      <input
                        type="checkbox"
                        checked={checked}
                        onChange={(e) =>
                          setMinePaths((prev) =>
                            e.target.checked ? [...prev, f.path] : prev.filter((x) => x !== f.path)
                          )
                        }
                      />
                      <span style={{ flex: 1, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                        {f.name}
                      </span>
                    </label>
                  );
                })}
              </div>

              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: 8 }}>
                <div>
                  <label style={{ fontSize: 11, color: '#94a3b8' }}>Clips / Category</label>
                  <input
                    type="number"
                    min={1}
                    max={6}
                    value={mineClipsPerCat}
                    onChange={(e) => setMineClipsPerCat(Number(e.target.value))}
                    style={{ width: '100%', marginTop: 3 }}
                  />
                </div>
                <div>
                  <label style={{ fontSize: 11, color: '#94a3b8' }}>Clip Len (s)</label>
                  <input
                    type="number"
                    step="1"
                    value={mineClipDur}
                    onChange={(e) => setMineClipDur(Number(e.target.value))}
                    style={{ width: '100%', marginTop: 3 }}
                  />
                </div>
                <div>
                  <label style={{ fontSize: 11, color: '#94a3b8' }}>Scan Step (s)</label>
                  <input
                    type="number"
                    step="5"
                    value={mineStepSec}
                    onChange={(e) => setMineStepSec(Number(e.target.value))}
                    style={{ width: '100%', marginTop: 3 }}
                  />
                </div>
              </div>

              <button className="btn btn-primary" onClick={runMiner} disabled={mining || minePaths.length === 0} style={{ justifyContent: 'center' }}>
                {mining ? <Loader2 size={14} className="spin" /> : <Sparkles size={14} />}
                {mining ? 'Mining Challenge Clips...' : `Mine Challenge Clips (${minePaths.length} selected)`}
              </button>
            </div>

            {/* Mined Corpus Table */}
            <div className="card" style={{ padding: 16 }}>
              <div style={{ fontWeight: 700, fontSize: 14, marginBottom: 10 }}>
                Mined Challenge-Clip Test Bench (`research/testbench/manifest.json`)
              </div>
              {clips.length === 0 ? (
                <div style={{ color: '#94a3b8', fontSize: 13 }}>
                  No challenge clips mined yet. Select one or more video files on the left to automatically extract peak combing, 8×8 blocking, progressive detail traps, and BUG overlay clips.
                </div>
              ) : (
                <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: 12 }}>
                  <thead>
                    <tr style={{ borderBottom: '1px solid rgba(148,163,184,0.2)', textAlign: 'left', color: '#94a3b8' }}>
                      <th style={{ padding: 8 }}>Category</th>
                      <th style={{ padding: 8 }}>Clip / Source</th>
                      <th style={{ padding: 8 }}>Baseline Metrics</th>
                      <th style={{ padding: 8 }}>Action</th>
                    </tr>
                  </thead>
                  <tbody>
                    {clips.map((c) => (
                      <tr key={c.clip_id} style={{ borderBottom: '1px solid rgba(148,163,184,0.08)' }}>
                        <td style={{ padding: 8 }}>
                          <span className="mono" style={{ padding: '2px 7px', borderRadius: 4, background: 'rgba(56,189,248,0.15)', color: '#7dd3fc', fontSize: 11 }}>
                            {c.category}
                          </span>
                        </td>
                        <td style={{ padding: 8 }}>
                          <div style={{ fontWeight: 600 }}>{c.clip_id}</div>
                          <div style={{ fontSize: 11, color: '#94a3b8' }}>{c.reason}</div>
                        </td>
                        <td className="mono" style={{ padding: 8, fontSize: 11, color: '#cbd5e1' }}>
                          comb={c.baseline.comb} · blk={c.baseline.block} · sharp={c.baseline.sharpness}
                        </td>
                        <td style={{ padding: 8 }}>
                          <button
                            className="btn"
                            onClick={() => {
                              setTargetType('clip');
                              setSelectedClipPath(c.clip_path);
                              setSampleSec(0.5);
                              setTab('workbench');
                            }}
                          >
                            Evaluate →
                          </button>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              )}
            </div>
          </div>
        )}

        {/* === TAB 3: AUTOMATED REGRESSION SUITE & TRUTH FIXTURES === */}
        {tab === 'regression' && (
          <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
            <div className="card" style={{ padding: 16, display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
              <div>
                <div style={{ fontWeight: 700, fontSize: 15 }}>
                  Portable Feature-Replay Regression Suite (`tests/comdetect_truth/`)
                </div>
                <div style={{ fontSize: 12.5, color: '#94a3b8', marginTop: 3 }}>
                  Replays all schema-versioned `.features.json.gz` datasets via `--eval-features` + verifies missing-metric backward compatibility.
                </div>
              </div>
              <button className="btn btn-emerald" onClick={runRegressionSuite} disabled={regRunning}>
                {regRunning ? <Loader2 size={14} className="spin" /> : <Play size={14} />}
                {regRunning ? 'Running pytest...' : 'Run Automated Regression Suite'}
              </button>
            </div>

            {regOutput && (
              <div
                className="card"
                style={{
                  padding: 14,
                  borderColor: regOutput.passed ? 'rgba(16,185,129,0.5)' : 'rgba(239,68,68,0.55)',
                }}
              >
                <div style={{ display: 'flex', alignItems: 'center', gap: 8, fontWeight: 700, marginBottom: 8 }}>
                  {regOutput.passed ? <CheckCircle2 size={16} color="#34d399" /> : <AlertTriangle size={16} color="#f87171" />}
                  <span>
                    {regOutput.passed ? 'ALL REGRESSION TESTS PASSED' : 'REGRESSION FAILURE DETECTED'} ({regOutput.elapsed_sec}s)
                  </span>
                </div>
                <pre
                  className="mono"
                  style={{
                    margin: 0,
                    padding: 12,
                    borderRadius: 6,
                    background: '#050810',
                    fontSize: 11.5,
                    overflowX: 'auto',
                    color: '#cbd5e1',
                  }}
                >
                  {regOutput.stdout}
                  {regOutput.stderr}
                </pre>
              </div>
            )}

            <div className="card" style={{ padding: 16 }}>
              <div style={{ fontWeight: 700, fontSize: 13.5, marginBottom: 8 }}>
                Accepted Restoration Baselines ({baselines.length}) — `tests/test_restoration_regression.py`
              </div>
              {baselines.length === 0 ? (
                <div style={{ color: '#94a3b8', fontSize: 12.5 }}>
                  No accepted restoration baselines yet. Evaluate a clip in Tab 1 (CUDA Kernel Workbench) and click{' '}
                  <strong>Accept as Regression Baseline</strong> to lock in its perceptual &amp; artifact metrics.
                </div>
              ) : (
                <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: 12 }}>
                  <thead>
                    <tr style={{ borderBottom: '1px solid rgba(148,163,184,0.2)', textAlign: 'left', color: '#94a3b8' }}>
                      <th style={{ padding: 8 }}>Baseline ID</th>
                      <th style={{ padding: 8 }}>Mode</th>
                      <th style={{ padding: 8 }}>Sharpness Ret.</th>
                      <th style={{ padding: 8 }}>Comb / Block</th>
                      <th style={{ padding: 8 }}>SSIM / PSNR</th>
                      <th style={{ padding: 8 }}>Note</th>
                    </tr>
                  </thead>
                  <tbody>
                    {baselines.map((b) => (
                      <tr key={b.baseline_id} style={{ borderBottom: '1px solid rgba(148,163,184,0.08)' }}>
                        <td className="mono" style={{ padding: 8, fontWeight: 700, color: '#34d399' }}>{b.baseline_id}</td>
                        <td className="mono" style={{ padding: 8 }}>{b.mode}</td>
                        <td className="mono" style={{ padding: 8 }}>{b.metrics.sharpness_retention_pct.toFixed(1)}%</td>
                        <td className="mono" style={{ padding: 8 }}>
                          {b.metrics.comb_after.toFixed(4)} / {b.metrics.block_after.toFixed(4)}
                        </td>
                        <td className="mono" style={{ padding: 8 }}>
                          {b.metrics.ssim.toFixed(4)} / {b.metrics.psnr_db.toFixed(1)} dB
                        </td>
                        <td style={{ padding: 8, color: '#94a3b8' }}>{b.note || '—'}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              )}
            </div>

            <div className="card" style={{ padding: 16 }}>
              <div style={{ fontWeight: 700, fontSize: 13.5, marginBottom: 8 }}>
                Commercial Detection Truth Fixtures ({truths.length}) — `tests/test_comdetect_regression.py`
              </div>
              <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: 12.5 }}>
                <thead>
                  <tr style={{ borderBottom: '1px solid rgba(148,163,184,0.2)', textAlign: 'left', color: '#94a3b8' }}>
                    <th style={{ padding: 8 }}>Fixture Slug</th>
                    <th style={{ padding: 8 }}>Source</th>
                    <th style={{ padding: 8 }}>Breaks</th>
                    <th style={{ padding: 8 }}>Feature Dump</th>
                    <th style={{ padding: 8 }}>Notes</th>
                  </tr>
                </thead>
                <tbody>
                  {truths.map((t) => (
                    <tr key={t.slug} style={{ borderBottom: '1px solid rgba(148,163,184,0.08)' }}>
                      <td className="mono" style={{ padding: 8, fontWeight: 700, color: '#7dd3fc' }}>{t.slug}</td>
                      <td style={{ padding: 8 }}>{t.source_name}</td>
                      <td className="mono" style={{ padding: 8 }}>{t.expected_break_count}</td>
                      <td className="mono" style={{ padding: 8, color: '#34d399' }}>
                        {t.features_file ? `${t.features_kb} KB` : 'none'}
                      </td>
                      <td style={{ padding: 8, color: '#94a3b8', fontSize: 12 }}>{t.notes || t.verified_by}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}

        {/* === TAB 4: STREAM & SIGNAL INSPECTOR === */}
        {tab === 'inspector' && (
          <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
            <div className="card" style={{ padding: 14, display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 12 }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
                <Database size={16} color="#38bdf8" />
                <select value={selectedGroupId} onChange={(e) => setSelectedGroupId(e.target.value)}>
                  {groups.map((g) => (
                    <option key={g.group_id} value={g.group_id}>
                      {g.title} ({g.status})
                    </option>
                  ))}
                </select>
              </div>
              {selectedGroupId && (
                <button className="btn btn-emerald" onClick={() => saveGroupAsFixture(selectedGroupId)}>
                  Save Verified Cuts as Regression Fixture
                </button>
              )}
            </div>

            {inspectedGroup && (
              <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 16 }}>
                <div className="card" style={{ padding: 14 }}>
                  <div style={{ fontWeight: 700, fontSize: 13.5, marginBottom: 8 }}>Stream, Deinterlace &amp; Quality Telemetry</div>
                  <pre className="mono" style={{ margin: 0, fontSize: 11.5, color: '#cbd5e1', overflowX: 'auto', maxHeight: 460 }}>
                    {JSON.stringify(
                      {
                        status: inspectedGroup.status,
                        batch_mode: inspectedGroup.batch_mode,
                        processing_choice: inspectedGroup.processing_choice,
                        stream: inspectedGroup.versions?.[0]?.stream,
                        deinterlace: inspectedGroup.versions?.[0]?.deinterlace,
                        quality: inspectedGroup.versions?.[0]?.quality,
                      },
                      null,
                      2
                    )}
                  </pre>
                </div>
                <div className="card" style={{ padding: 14 }}>
                  <div style={{ fontWeight: 700, fontSize: 13.5, marginBottom: 8 }}>
                    Detected / Verified Commercial Breaks ({(inspectedGroup.versions?.[0]?.commercials || []).length})
                  </div>
                  <pre className="mono" style={{ margin: 0, fontSize: 11.5, color: '#cbd5e1', overflowX: 'auto', maxHeight: 460 }}>
                    {JSON.stringify(inspectedGroup.versions?.[0]?.commercials || [], null, 2)}
                  </pre>
                </div>
              </div>
            )}
          </div>
        )}
      </main>
    </div>
  );
}
