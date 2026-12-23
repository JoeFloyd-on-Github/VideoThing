import { useEffect, useRef, useState } from 'react';
import {
  Activity,
  AudioWaveform,
  CheckCircle2,
  Cpu,
  Film,
  Layers,
  Loader2,
  Play,
  Plus,
  Scissors,
  Sliders,
  Square,
  Trash2,
  Zap,
} from 'lucide-react';
import AddGroupModal from './AddGroupModal';

type TabId = 'commercials' | 'processing' | 'output' | 'lipsync';

interface GroupSummary {
  group_id: string;
  title: string;
  status: string;
  current_stage: string;
  progress_pct: number;
  last_error?: string | null;
}

interface LiveTelemetry {
  stage: string;
  stage_label: string;
  message: string;
  stage_progress_pct: number;
  overall_progress_pct: number;
  frames_processed: number;
  total_frames: number;
  fps: number;
  elapsed_sec: number;
  eta_sec: number | null;
  current_pts_sec?: number | null;
  stream_duration_sec?: number | null;
}

interface CommercialBreak {
  id: string;
  start_sec: number;
  end_sec: number;
  duration_sec?: number;
  confidence?: number;
  origin?: string;
}

interface ProcessingMethodResult {
  id: string;
  name: string;
  description: string;
  recommended: boolean;
  before_b64: string;
  after_b64: string;
  comb_before: number;
  comb_after: number;
  comb_reduction_pct: number;
  block_before: number;
  block_after: number;
  block_reduction_pct: number;
  test_fps: number;
}

interface ProcessingLabData {
  sample_sec: number;
  diagnosis: {
    headline: string;
    detail: string;
    recommended_method: string;
    metrics: Record<string, string | number | null>;
  };
  methods: ProcessingMethodResult[];
}

interface FullGroup {
  group_id: string;
  title: string;
  status: string;
  current_stage: string;
  progress_pct: number;
  last_error?: string | null;
  live_telemetry?: LiveTelemetry | null;
  versions?: Array<{
    version_id: string;
    path: string;
    duration_sec?: number;
    fps?: number;
    width?: number;
    height?: number;
    deinterlace_class?: string;
    stream?: { duration_sec?: number; fps?: number; width?: number; height?: number };
    commercials?: CommercialBreak[];
    analysis?: {
      stream?: { duration_sec?: number; fps?: number; width?: number; height?: number };
      commercials?: CommercialBreak[];
    };
  }>;
  splice_plan?: {
    commercials?: CommercialBreak[];
    base_version_id?: string;
  };
  difficult_judgments?: Array<{
    id: string;
    timestamp_sec: number;
    end_sec?: number;
    title: string;
    status: string;
    nudge_sec?: number;
    confidence?: number;
  }>;
  lossless_master?: {
    path?: string;
    assembly_report?: {
      mode?: string;
      fps?: number;
      frames_encoded?: number;
      elapsed_sec?: number;
      output_duration_sec?: number;
      output_tier?: string;
      output_gpu?: number;
      output_path?: string;
      preserved_original_path?: string;
      cutsheet_path?: string;
    };
  } | null;
  lipsync_proof?: {
    overall_passed?: boolean;
    mean_offset_ms?: number;
    max_abs_offset_ms?: number;
    pre_resync_mean_offset_ms?: number;
    auto_resync_applied_ms?: number;
    post_resync_mean_offset_ms?: number;
    checkpoint_count?: number;
    checkpoints?: Array<{
      label: string;
      timestamp_sec: number;
      offset_ms: number;
      confidence: number;
      passed: boolean;
    }>;
  } | null;
}

function fmtTime(sec: number): string {
  const s = Math.max(0, sec || 0);
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const rem = s % 60;
  if (h > 0) return `${h}:${String(m).padStart(2, '0')}:${rem.toFixed(1).padStart(4, '0')}`;
  return `${String(m).padStart(2, '0')}:${rem.toFixed(2).padStart(5, '0')}`;
}

function parseMMSS(val: string): number | null {
  const parts = val.trim().split(':').map(Number);
  if (parts.some((n) => Number.isNaN(n))) return null;
  if (parts.length === 1) return parts[0];
  if (parts.length === 2) return parts[0] * 60 + parts[1];
  if (parts.length === 3) return parts[0] * 3600 + parts[1] * 60 + parts[2];
  return null;
}

export default function App() {
  const [groups, setGroups] = useState<GroupSummary[]>([]);
  const [selectedId, setSelectedId] = useState<string>('');
  const [group, setGroup] = useState<FullGroup | null>(null);
  const [tab, setTab] = useState<TabId>('commercials');
  const [addOpen, setAddOpen] = useState(false);

  // Commercial editor state
  const [selectedBreakIdx, setSelectedBreakIdx] = useState<number>(0);
  const [editEdge, setEditEdge] = useState<'start' | 'end'>('start');
  const [draftStart, setDraftStart] = useState<number>(0);
  const [draftEnd, setDraftEnd] = useState<number>(0);
  const [jumpText, setJumpText] = useState<string>('');
  const [draggingEdge, setDraggingEdge] = useState<{ idx: number; edge: 'start' | 'end' } | null>(null);
  const timelineRef = useRef<HTMLDivElement | null>(null);

  // Processing Lab state
  const [labData, setLabData] = useState<ProcessingLabData | null>(null);
  const [labLoading, setLabLoading] = useState(false);
  const [labSampleSec, setLabSampleSec] = useState<string>('120');
  const [selectedMethod, setSelectedMethod] = useState<string>('cuda_ela_decomb_deblock');
  const [activeLabMethodId, setActiveLabMethodId] = useState<string>('cuda_ela_decomb_deblock');
  const [sliderPct, setSliderPct] = useState<number>(50);

  // Live stream preview tick
  const [liveTick, setLiveTick] = useState<number>(0);
  const [busyMsg, setBusyMsg] = useState<string | null>(null);

  const fetchGroups = async () => {
    try {
      const r = await fetch('/api/groups');
      if (!r.ok) return;
      const list: GroupSummary[] = await r.json();
      setGroups(list);
      if (!selectedId && list.length > 0) setSelectedId(list[0].group_id);
    } catch {
      /* ignore transient poll error */
    }
  };

  const fetchGroupDetail = async (gid: string) => {
    if (!gid) return;
    try {
      const r = await fetch(`/api/groups/${encodeURIComponent(gid)}`);
      if (!r.ok) return;
      const d: FullGroup = await r.json();
      setGroup(d);
    } catch {
      /* ignore */
    }
  };

  useEffect(() => {
    fetchGroups();
    const t = setInterval(fetchGroups, 2500);
    return () => clearInterval(t);
  }, []);

  useEffect(() => {
    if (!selectedId) return;
    setLabData(null);
    fetchGroupDetail(selectedId);
    const t = setInterval(() => {
      fetchGroupDetail(selectedId);
      setLiveTick((x) => x + 1);
    }, 2000);
    return () => clearInterval(t);
  }, [selectedId]);

  const v0 = group?.versions?.[0];
  const durationSec =
    v0?.stream?.duration_sec ||
    v0?.analysis?.stream?.duration_sec ||
    v0?.duration_sec ||
    group?.live_telemetry?.stream_duration_sec ||
    3600;

  // Derive commercial breaks directly from v0.commercials (or splice_plan fallback)
  const commercials: CommercialBreak[] =
    (v0?.commercials && v0.commercials.length > 0
      ? v0.commercials
      : group?.splice_plan?.commercials && group.splice_plan.commercials.length > 0
        ? group.splice_plan.commercials
        : v0?.analysis?.commercials) || [];

  useEffect(() => {
    if (commercials.length > 0) {
      const idx = Math.min(selectedBreakIdx, commercials.length - 1);
      if (idx !== selectedBreakIdx) setSelectedBreakIdx(idx);
      const b = commercials[idx];
      if (b && !draggingEdge) {
        setDraftStart(b.start_sec);
        setDraftEnd(b.end_sec);
      }
    }
  }, [selectedBreakIdx, commercials.length, group?.group_id]);

  // Interactive mouse dragging on commercial timeline
  useEffect(() => {
    if (!draggingEdge) return;
    const onMove = (e: MouseEvent) => {
      const el = timelineRef.current;
      if (!el) return;
      const rect = el.getBoundingClientRect();
      const frac = Math.max(0, Math.min(1, (e.clientX - rect.left) / Math.max(1, rect.width)));
      const sec = Number((frac * durationSec).toFixed(2));
      if (draggingEdge.edge === 'start') {
        setDraftStart(Math.min(sec, draftEnd - 1));
      } else {
        setDraftEnd(Math.max(sec, draftStart + 1));
      }
    };
    const onUp = () => setDraggingEdge(null);
    window.addEventListener('mousemove', onMove);
    window.addEventListener('mouseup', onUp);
    return () => {
      window.removeEventListener('mousemove', onMove);
      window.removeEventListener('mouseup', onUp);
    };
  }, [draggingEdge, durationSec, draftStart, draftEnd]);

  const isProcessing = Boolean(
    group &&
      (['QUEUED', 'SCANNING', 'ANALYZING', 'ASSEMBLING', 'VERIFYING_SYNC', 'RESTORING'].includes(group.status) ||
        group.live_telemetry)
  );
  const isScanning = Boolean(
    group &&
      (['QUEUED', 'SCANNING', 'ANALYZING'].includes(group.status) ||
        group.live_telemetry?.stage === 'stage1_scan' ||
        group.live_telemetry?.stage === 'stage2_commercials')
  );

  const activeBreak = commercials[selectedBreakIdx] || null;
  const activePreviewTs = editEdge === 'start' ? draftStart : draftEnd;

  const saveCurrentBreak = async () => {
    if (!group || !activeBreak) return;
    setBusyMsg('Saving cut...');
    try {
      // Save start & end via judgment nudge endpoint or commercial update
      const djStart = group.difficult_judgments?.find((j) => j.id === `dj_${activeBreak.id}_start`);
      const djEnd = group.difficult_judgments?.find((j) => j.id === `dj_${activeBreak.id}_end`);
      if (djStart) {
        await fetch(`/api/groups/${group.group_id}/judgments/${djStart.id}`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ action: 'approved', nudge_sec: Number((draftStart - djStart.timestamp_sec).toFixed(2)) }),
        });
      }
      if (djEnd) {
        await fetch(`/api/groups/${group.group_id}/judgments/${djEnd.id}`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ action: 'approved', nudge_sec: Number((draftEnd - djEnd.timestamp_sec).toFixed(2)) }),
        });
      }
      await fetchGroupDetail(group.group_id);
    } finally {
      setBusyMsg(null);
    }
  };

  const addNewBreak = async () => {
    if (!group) return;
    const s = Math.max(10, Math.min(durationSec - 120, activePreviewTs || 300));
    await fetch(`/api/groups/${group.group_id}/commercials`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ start_sec: s, end_sec: s + 120 }),
    });
    await fetchGroupDetail(group.group_id);
  };

  const removeActiveBreak = async () => {
    if (!group || !activeBreak) return;
    await fetch(`/api/groups/${group.group_id}/commercials/${activeBreak.id}`, { method: 'DELETE' });
    setSelectedBreakIdx(0);
    await fetchGroupDetail(group.group_id);
  };

  const releaseForAutoRemaster = async () => {
    if (!group) return;
    setBusyMsg('Releasing for GPU VRAM Remaster & Auto Lip-Sync...');
    try {
      await fetch(`/api/groups/${group.group_id}/select-method`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ method: selectedMethod }),
      });
      await fetch(`/api/groups/${group.group_id}/build-master`, { method: 'POST' });
      setTab('output');
      await fetchGroupDetail(group.group_id);
    } finally {
      setBusyMsg(null);
    }
  };

  const runProcessingLab = async () => {
    if (!group) return;
    setLabLoading(true);
    try {
      const sec = Number(labSampleSec) || 120;
      const r = await fetch(`/api/groups/${group.group_id}/compare-methods?sample_sec=${encodeURIComponent(sec)}`, {
        method: 'POST',
      });
      if (r.ok) {
        const d: ProcessingLabData = await r.json();
        setLabData(d);
        setSelectedMethod(d.diagnosis.recommended_method);
        setActiveLabMethodId(d.diagnosis.recommended_method);
      }
    } finally {
      setLabLoading(false);
    }
  };

  const chooseMethod = async (methodId: string) => {
    setSelectedMethod(methodId);
    setActiveLabMethodId(methodId);
    if (!group) return;
    await fetch(`/api/groups/${group.group_id}/select-method`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ method: methodId }),
    });
  };

  const stopJob = async (gid: string) => {
    await fetch(`/api/groups/${gid}/cancel`, { method: 'POST' });
    await fetchGroupDetail(gid);
  };

  const deleteJob = async (gid: string) => {
    await fetch(`/api/groups/${gid}`, { method: 'DELETE' });
    if (selectedId === gid) {
      setSelectedId('');
      setGroup(null);
    }
    await fetchGroups();
  };

  const activeLabMethod = labData?.methods.find((m) => m.id === activeLabMethodId) || labData?.methods[0] || null;
  const telem = group?.live_telemetry;
  const streamPct =
    telem?.current_pts_sec && telem?.stream_duration_sec
      ? Math.min(100, (100 * telem.current_pts_sec) / Math.max(1, telem.stream_duration_sec))
      : telem?.stage_progress_pct || 0;

  return (
    <div style={{ display: 'flex', minHeight: '100vh', background: '#070b14', color: '#e2e8f0' }}>
      {/* Left Sidebar — Single-File & Batch Job Queue */}
      <aside
        style={{
          width: 270,
          borderRight: '1px solid rgba(148,163,184,0.14)',
          background: '#0b1120',
          display: 'flex',
          flexDirection: 'column',
          padding: 14,
          gap: 12,
        }}
      >
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
            <Zap size={18} color="#38bdf8" />
            <span style={{ fontWeight: 800, fontSize: 15, letterSpacing: 0.4 }}>VidClean v2</span>
          </div>
          <span className="mono" style={{ fontSize: 10, color: '#38bdf8', background: 'rgba(56,189,248,0.12)', padding: '2px 6px', borderRadius: 4 }}>
            GPU VRAM
          </span>
        </div>

        <button
          className="btn btn-primary"
          onClick={() => setAddOpen(true)}
          style={{ width: '100%', display: 'flex', alignItems: 'center', justifyContent: 'center', gap: 8 }}
        >
          <Plus size={15} /> Add File(s) / Batch
        </button>

        <div style={{ fontSize: 11, textTransform: 'uppercase', color: '#64748b', letterSpacing: 0.8, marginTop: 4 }}>
          Video Queue ({groups.length})
        </div>

        <div style={{ flex: 1, overflowY: 'auto', display: 'flex', flexDirection: 'column', gap: 6 }}>
          {groups.map((g) => {
            const active = g.group_id === selectedId;
            return (
              <div
                key={g.group_id}
                onClick={() => setSelectedId(g.group_id)}
                style={{
                  padding: '10px 10px',
                  borderRadius: 8,
                  cursor: 'pointer',
                  background: active ? 'rgba(56, 189, 248, 0.14)' : 'rgba(15, 23, 42, 0.5)',
                  border: active ? '1px solid rgba(56,189,248,0.45)' : '1px solid rgba(148,163,184,0.1)',
                }}
              >
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 6 }}>
                  <span style={{ fontSize: 12.5, fontWeight: 600, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                    {g.title}
                  </span>
                  <button
                    className="btn btn-ghost"
                    title="Remove from queue (preserves source files)"
                    onClick={(e) => {
                      e.stopPropagation();
                      deleteJob(g.group_id);
                    }}
                    style={{ padding: 3 }}
                  >
                    <Trash2 size={12} color="#94a3b8" />
                  </button>
                </div>
                <div style={{ display: 'flex', justifyContent: 'space-between', marginTop: 4, fontSize: 11, color: '#94a3b8' }}>
                  <span>{g.status}</span>
                  <span className="mono">{Math.round(g.progress_pct || 0)}%</span>
                </div>
              </div>
            );
          })}
        </div>
      </aside>

      {/* Main Workspace */}
      <main style={{ flex: 1, display: 'flex', flexDirection: 'column', overflowY: 'auto' }}>
        {/* Always-Visible Live Processing & Stream Position Window */}
        {group && isProcessing && (
          <div
            style={{
              background: 'linear-gradient(90deg, rgba(14,165,233,0.14), rgba(15,23,42,0.95))',
              borderBottom: '1px solid rgba(56,189,248,0.35)',
              padding: '12px 20px',
              display: 'flex',
              alignItems: 'center',
              gap: 18,
            }}
          >
            {/* Live Video Stream Position Preview Window */}
            <div
              style={{
                width: 176,
                height: 99,
                borderRadius: 6,
                overflow: 'hidden',
                background: '#020617',
                border: '1px solid rgba(56,189,248,0.4)',
                flexShrink: 0,
                position: 'relative',
              }}
            >
              <img
                src={`/api/groups/${group.group_id}/live-frame?t=${liveTick}`}
                alt="Live GPU Stream Position"
                style={{ width: '100%', height: '100%', objectFit: 'cover' }}
                onError={(e) => {
                  (e.currentTarget as HTMLImageElement).style.opacity = '0.2';
                }}
              />
              <span
                className="mono"
                style={{
                  position: 'absolute',
                  bottom: 4,
                  right: 4,
                  fontSize: 10,
                  background: 'rgba(2,6,23,0.85)',
                  padding: '1px 5px',
                  borderRadius: 4,
                  color: '#38bdf8',
                }}
              >
                {telem?.current_pts_sec != null ? fmtTime(telem.current_pts_sec) : 'LIVE GPU'}
              </span>
            </div>

            {/* Live FPS, Frames, ETA & Stream Position Bar */}
            <div style={{ flex: 1, display: 'flex', flexDirection: 'column', gap: 6 }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: 8, fontWeight: 700, fontSize: 14 }}>
                  <Loader2 size={15} className="spin" color="#38bdf8" />
                  <span>{telem?.stage_label || group.current_stage}</span>
                </div>
                <div style={{ display: 'flex', alignItems: 'center', gap: 14 }}>
                  <span className="mono" style={{ color: '#34d399', fontWeight: 700, fontSize: 14 }}>
                    {telem?.fps ? `${telem.fps.toFixed(1)} fps` : 'Initializing...'}
                  </span>
                  {telem?.eta_sec != null && (
                    <span className="mono" style={{ fontSize: 12, color: '#94a3b8' }}>
                      ETA {fmtTime(telem.eta_sec)}
                    </span>
                  )}
                  <button
                    className="btn"
                    onClick={() => stopJob(group.group_id)}
                    style={{ background: 'rgba(239,68,68,0.18)', border: '1px solid #ef4444', color: '#fca5a5', padding: '4px 10px', fontSize: 12 }}
                  >
                    <Square size={12} /> Stop
                  </button>
                </div>
              </div>

              <div style={{ fontSize: 12, color: '#cbd5e1' }}>
                {telem?.message || 'Processing in GPU VRAM...'}
                {telem?.total_frames ? ` · ${telem.frames_processed.toLocaleString()} / ${telem.total_frames.toLocaleString()} frames` : ''}
              </div>

              {/* Stream Position Bar */}
              <div style={{ height: 8, background: 'rgba(15,23,42,0.9)', borderRadius: 4, overflow: 'hidden', border: '1px solid rgba(56,189,248,0.25)' }}>
                <div
                  style={{
                    width: `${streamPct}%`,
                    height: '100%',
                    background: 'linear-gradient(90deg, #0ea5e9, #34d399)',
                    transition: 'width 0.4s ease',
                  }}
                />
              </div>
            </div>
          </div>
        )}

        {/* Top Header & 4-Stage Tabs */}
        {group ? (
          <div style={{ padding: '16px 24px', display: 'flex', flexDirection: 'column', gap: 16 }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 12 }}>
              <div>
                <h1 style={{ margin: 0, fontSize: 20, fontWeight: 800 }}>{group.title}</h1>
                <div className="mono" style={{ fontSize: 12, color: '#94a3b8', marginTop: 2 }}>
                  {v0?.path || ''} · {fmtTime(durationSec)} · {commercials.length} commercial breaks detected
                </div>
              </div>

              <div style={{ display: 'flex', gap: 8 }}>
                {(
                  [
                    ['commercials', '1. Commercials', Scissors],
                    ['processing', '2. Processing Lab (A/B)', Sliders],
                    ['output', '3. Remaster & Output', Cpu],
                    ['lipsync', '4. Lip-Sync Report', AudioWaveform],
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
                      fontWeight: 600,
                      fontSize: 13,
                      background: tab === id ? 'rgba(56,189,248,0.18)' : 'rgba(15,23,42,0.65)',
                      border: tab === id ? '1px solid #38bdf8' : '1px solid rgba(148,163,184,0.15)',
                      color: tab === id ? '#f8fafc' : '#94a3b8',
                    }}
                  >
                    <Icon size={14} />
                    {label}
                  </button>
                ))}
              </div>
            </div>

            {group.last_error && (
              <div style={{ padding: '10px 14px', borderRadius: 8, background: 'rgba(239,68,68,0.16)', border: '1px solid rgba(239,68,68,0.45)', color: '#fca5a5', fontSize: 13 }}>
                <strong>Processing Error:</strong> {group.last_error}
              </div>
            )}

            {busyMsg && (
              <div style={{ padding: '8px 12px', borderRadius: 8, background: 'rgba(56,189,248,0.12)', color: '#7dd3fc', fontSize: 12.5 }}>
                {busyMsg}
              </div>
            )}

            {/* === TAB 1: COMMERCIALS & INTERACTIVE MOUSE TIMELINE === */}
            {tab === 'commercials' && (
              isScanning ? (
                <div className="card" style={{ padding: 28, textAlign: 'center', color: '#94a3b8', display: 'flex', flexDirection: 'column', alignItems: 'center', gap: 10 }}>
                  <Loader2 size={24} className="spin" color="#38bdf8" />
                  <div style={{ fontWeight: 700, fontSize: 15, color: '#e2e8f0' }}>
                    Scanning Video &amp; Detecting Commercials on GPU...
                  </div>
                  <div style={{ fontSize: 12.5, maxWidth: 520 }}>
                    The interactive commercial timeline and cut editor will unlock automatically as soon as the GPU scan finishes. Watch live progress &amp; stream position above.
                  </div>
                </div>
              ) : (
              <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
                {/* Interactive Mouse Timeline */}
                <div className="card" style={{ padding: 16 }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 10 }}>
                    <div style={{ fontWeight: 700, fontSize: 14 }}>
                      Interactive Commercial Timeline — Click any red break &amp; drag edges with mouse
                    </div>
                    <div style={{ display: 'flex', gap: 8 }}>
                      <button className="btn btn-ghost" onClick={addNewBreak} style={{ fontSize: 12 }}>
                        <Plus size={13} /> Add Break
                      </button>
                      <button
                        className="btn btn-primary"
                        onClick={releaseForAutoRemaster}
                        style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: 12.5 }}
                      >
                        <Play size={13} /> Approve Cuts &amp; Auto-Finish ({selectedMethod})
                      </button>
                    </div>
                  </div>

                  <div
                    ref={timelineRef}
                    style={{
                      position: 'relative',
                      height: 48,
                      borderRadius: 8,
                      background: 'rgba(16,185,129,0.2)',
                      border: '1px solid rgba(16,185,129,0.4)',
                      userSelect: 'none',
                      overflow: 'hidden',
                    }}
                  >
                    {commercials.map((c, idx) => {
                      const isSel = idx === selectedBreakIdx;
                      const s = isSel ? draftStart : c.start_sec;
                      const e = isSel ? draftEnd : c.end_sec;
                      const leftPct = (100 * s) / Math.max(1, durationSec);
                      const widthPct = Math.max(0.6, (100 * (e - s)) / Math.max(1, durationSec));
                      return (
                        <div
                          key={c.id || idx}
                          onClick={() => {
                            setSelectedBreakIdx(idx);
                            setDraftStart(c.start_sec);
                            setDraftEnd(c.end_sec);
                          }}
                          title={`Break #${idx + 1}: ${fmtTime(s)} → ${fmtTime(e)} (${(e - s).toFixed(1)}s)`}
                          style={{
                            position: 'absolute',
                            top: 0,
                            bottom: 0,
                            left: `${leftPct}%`,
                            width: `${widthPct}%`,
                            background: isSel ? 'rgba(239,68,68,0.85)' : 'rgba(239,68,68,0.52)',
                            border: isSel ? '2px solid #fde047' : '1px solid rgba(254,202,202,0.5)',
                            cursor: 'pointer',
                            display: 'flex',
                            alignItems: 'center',
                            justifyContent: 'center',
                            fontSize: 10,
                            fontWeight: 700,
                            color: '#fff',
                          }}
                        >
                          {idx + 1}
                          {isSel && (
                            <>
                              <div
                                onMouseDown={(ev) => {
                                  ev.stopPropagation();
                                  setEditEdge('start');
                                  setDraggingEdge({ idx, edge: 'start' });
                                }}
                                title="Drag START edge"
                                style={{
                                  position: 'absolute',
                                  left: -5,
                                  top: 0,
                                  bottom: 0,
                                  width: 10,
                                  cursor: 'ew-resize',
                                  background: '#fde047',
                                }}
                              />
                              <div
                                onMouseDown={(ev) => {
                                  ev.stopPropagation();
                                  setEditEdge('end');
                                  setDraggingEdge({ idx, edge: 'end' });
                                }}
                                title="Drag END edge"
                                style={{
                                  position: 'absolute',
                                  right: -5,
                                  top: 0,
                                  bottom: 0,
                                  width: 10,
                                  cursor: 'ew-resize',
                                  background: '#fde047',
                                }}
                              />
                            </>
                          )}
                        </div>
                      );
                    })}
                  </div>
                </div>

                {/* Selected Break Editor + Instant GPU VRAM Frame Preview */}
                {activeBreak && (
                  <div style={{ display: 'grid', gridTemplateColumns: '320px 1fr', gap: 16 }}>
                    {/* Break Selector List */}
                    <div className="card" style={{ padding: 12, maxHeight: 460, overflowY: 'auto' }}>
                      <div style={{ fontWeight: 700, fontSize: 13, marginBottom: 8 }}>Detected Commercial Breaks</div>
                      {commercials.map((c, idx) => (
                        <div
                          key={c.id || idx}
                          onClick={() => {
                            setSelectedBreakIdx(idx);
                            setDraftStart(c.start_sec);
                            setDraftEnd(c.end_sec);
                          }}
                          style={{
                            padding: '8px 10px',
                            borderRadius: 6,
                            marginBottom: 6,
                            cursor: 'pointer',
                            background: idx === selectedBreakIdx ? 'rgba(56,189,248,0.16)' : 'rgba(15,23,42,0.5)',
                            border: idx === selectedBreakIdx ? '1px solid #38bdf8' : '1px solid rgba(148,163,184,0.1)',
                          }}
                        >
                          <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 12.5, fontWeight: 600 }}>
                            <span>Break #{idx + 1}</span>
                            <span className="mono">{((c.end_sec - c.start_sec) || 0).toFixed(1)}s</span>
                          </div>
                          <div className="mono" style={{ fontSize: 11, color: '#94a3b8', marginTop: 2 }}>
                            {fmtTime(c.start_sec)} → {fmtTime(c.end_sec)}
                          </div>
                        </div>
                      ))}
                    </div>

                    {/* Instant VRAM Frame Inspector & Nudge Controls */}
                    <div className="card" style={{ padding: 16, display: 'flex', flexDirection: 'column', gap: 12 }}>
                      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                        <div style={{ display: 'flex', gap: 8 }}>
                          <button
                            className={`btn ${editEdge === 'start' ? 'btn-primary' : 'btn-ghost'}`}
                            onClick={() => setEditEdge('start')}
                          >
                            START: {fmtTime(draftStart)}
                          </button>
                          <button
                            className={`btn ${editEdge === 'end' ? 'btn-primary' : 'btn-ghost'}`}
                            onClick={() => setEditEdge('end')}
                          >
                            END: {fmtTime(draftEnd)}
                          </button>
                        </div>
                        <button
                          className="btn"
                          onClick={removeActiveBreak}
                          style={{ background: 'rgba(239,68,68,0.14)', border: '1px solid rgba(239,68,68,0.4)', color: '#fca5a5', fontSize: 12 }}
                        >
                          <Trash2 size={13} /> Remove Break
                        </button>
                      </div>

                      {/* Instant GPU VRAM Decoded Frame */}
                      <div style={{ borderRadius: 8, overflow: 'hidden', background: '#020617', border: '1px solid rgba(148,163,184,0.2)', aspectRatio: '16 / 9', maxHeight: 320 }}>
                        <img
                          src={`/api/groups/${group.group_id}/frame-at?ts=${activePreviewTs.toFixed(2)}`}
                          alt="Cut Preview Frame"
                          style={{ width: '100%', height: '100%', objectFit: 'contain' }}
                        />
                      </div>

                      {/* Fine Nudge & Direct Jump Controls */}
                      <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8, alignItems: 'center' }}>
                        {[-2.0, -0.5, -0.1, 0.1, 0.5, 2.0].map((delta) => (
                          <button
                            key={delta}
                            className="btn btn-ghost mono"
                            style={{ fontSize: 12, padding: '5px 10px' }}
                            onClick={() => {
                              if (editEdge === 'start') setDraftStart((v) => Math.max(0, Number((v + delta).toFixed(2))));
                              else setDraftEnd((v) => Math.min(durationSec, Number((v + delta).toFixed(2))));
                            }}
                          >
                            {delta > 0 ? `+${delta}s` : `${delta}s`}
                          </button>
                        ))}
                        <input
                          type="text"
                          placeholder="MM:SS"
                          value={jumpText}
                          onChange={(e) => setJumpText(e.target.value)}
                          style={{
                            width: 82,
                            padding: '5px 8px',
                            borderRadius: 6,
                            background: '#0f172a',
                            border: '1px solid rgba(148,163,184,0.25)',
                            color: '#f8fafc',
                            fontSize: 12,
                          }}
                        />
                        <button
                          className="btn btn-ghost"
                          style={{ fontSize: 12 }}
                          onClick={() => {
                            const parsed = parseMMSS(jumpText);
                            if (parsed != null) {
                              if (editEdge === 'start') setDraftStart(parsed);
                              else setDraftEnd(parsed);
                            }
                          }}
                        >
                          Jump
                        </button>
                        <button className="btn btn-primary" onClick={saveCurrentBreak} style={{ marginLeft: 'auto', fontSize: 12.5 }}>
                          Save Cut
                        </button>
                      </div>
                    </div>
                  </div>
                )}
              </div>
              )
            )}

            {/* === TAB 2: PLAIN-ENGLISH SOURCE DIAGNOSTICS & EXACT SAME-FRAME PROCESSING LAB === */}
            {tab === 'processing' && (
              <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
                <div className="card" style={{ padding: 16, display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 12 }}>
                  <div>
                    <div style={{ fontWeight: 700, fontSize: 15 }}>
                      {labData?.diagnosis.headline || 'Test GPU Processing Methods on a Representative Source Clip'}
                    </div>
                    <div style={{ fontSize: 12.5, color: '#94a3b8', marginTop: 4, maxWidth: 780 }}>
                      {labData?.diagnosis.detail ||
                        'Runs each appropriate GPU processing method on the exact same 3.5-second source clip in GPU VRAM and renders identical-frame Original vs. Processed A/B comparisons.'}
                    </div>
                  </div>
                  <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                    <label style={{ fontSize: 12, color: '#94a3b8' }}>Sample @ sec:</label>
                    <input
                      type="number"
                      value={labSampleSec}
                      onChange={(e) => setLabSampleSec(e.target.value)}
                      style={{ width: 80, padding: '6px 8px', borderRadius: 6, background: '#0f172a', border: '1px solid rgba(148,163,184,0.25)', color: '#f8fafc' }}
                    />
                    <button className="btn btn-primary" onClick={runProcessingLab} disabled={labLoading}>
                      {labLoading ? <Loader2 size={14} className="spin" /> : <Layers size={14} />}
                      {labLoading ? 'Testing in GPU VRAM...' : 'Run Same-Frame A/B Test'}
                    </button>
                  </div>
                </div>

                {labData && (
                  <>
                    {/* Method Selection Cards */}
                    <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: 12 }}>
                      {labData.methods.map((m) => {
                        const isPicked = selectedMethod === m.id;
                        const isViewing = activeLabMethodId === m.id;
                        return (
                          <div
                            key={m.id}
                            onClick={() => setActiveLabMethodId(m.id)}
                            className="card"
                            style={{
                              padding: 14,
                              cursor: 'pointer',
                              border: isPicked
                                ? '1.5px solid #34d399'
                                : isViewing
                                  ? '1.5px solid #38bdf8'
                                  : '1px solid rgba(148,163,184,0.15)',
                              background: isPicked ? 'rgba(16,185,129,0.1)' : undefined,
                            }}
                          >
                            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                              <span style={{ fontWeight: 700, fontSize: 13.5 }}>{m.name}</span>
                              {m.recommended && (
                                <span style={{ fontSize: 10, padding: '2px 6px', borderRadius: 4, background: 'rgba(56,189,248,0.2)', color: '#38bdf8' }}>
                                  Recommended
                                </span>
                              )}
                            </div>
                            <div style={{ fontSize: 12, color: '#94a3b8', marginTop: 6 }}>{m.description}</div>
                            <div className="mono" style={{ fontSize: 11.5, color: '#cbd5e1', marginTop: 10 }}>
                              Comb: {m.comb_before.toFixed(4)} → {m.comb_after.toFixed(4)} ({m.comb_reduction_pct >= 0 ? `-${m.comb_reduction_pct}%` : `+${Math.abs(m.comb_reduction_pct)}%`})
                              <br />
                              Block: {m.block_before.toFixed(4)} → {m.block_after.toFixed(4)}
                              {m.test_fps > 0 ? ` · ${m.test_fps} fps` : ''}
                            </div>
                            <button
                              className={`btn ${isPicked ? 'btn-primary' : 'btn-ghost'}`}
                              onClick={(e) => {
                                e.stopPropagation();
                                chooseMethod(m.id);
                              }}
                              style={{ width: '100%', marginTop: 10, fontSize: 12 }}
                            >
                              {isPicked ? 'Selected for Full Render' : 'Select This Method'}
                            </button>
                          </div>
                        );
                      })}
                    </div>

                    {/* Exact Same-Frame Original vs. Processed A/B Slider */}
                    {activeLabMethod && (
                      <div className="card" style={{ padding: 16 }}>
                        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 10 }}>
                          <span style={{ fontWeight: 700, fontSize: 13.5 }}>
                            Exact Same-Frame Comparison @ {fmtTime(labData.sample_sec)} — Left: Original · Right: {activeLabMethod.name}
                          </span>
                          <input
                            type="range"
                            min={0}
                            max={100}
                            value={sliderPct}
                            onChange={(e) => setSliderPct(Number(e.target.value))}
                            style={{ width: 220 }}
                          />
                        </div>
                        <div
                          style={{
                            position: 'relative',
                            width: '100%',
                            maxWidth: 960,
                            margin: '0 auto',
                            aspectRatio: '16 / 9',
                            overflow: 'hidden',
                            borderRadius: 8,
                            border: '1px solid rgba(148,163,184,0.25)',
                          }}
                        >
                          <img
                            src={activeLabMethod.after_b64}
                            alt="Processed"
                            style={{ position: 'absolute', inset: 0, width: '100%', height: '100%', objectFit: 'contain' }}
                          />
                          <div
                            style={{
                              position: 'absolute',
                              inset: 0,
                              clipPath: `inset(0 ${100 - sliderPct}% 0 0)`,
                            }}
                          >
                            <img
                              src={activeLabMethod.before_b64}
                              alt="Original"
                              style={{ width: '100%', height: '100%', objectFit: 'contain' }}
                            />
                          </div>
                          <div
                            style={{
                              position: 'absolute',
                              top: 0,
                              bottom: 0,
                              left: `${sliderPct}%`,
                              width: 2,
                              background: '#38bdf8',
                              boxShadow: '0 0 8px #38bdf8',
                            }}
                          />
                        </div>
                      </div>
                    )}
                  </>
                )}
              </div>
            )}

            {/* === TAB 3: REMASTER & CO-LOCATED OUTPUT === */}
            {tab === 'output' && (
              <div className="card" style={{ padding: 20, display: 'flex', flexDirection: 'column', gap: 14 }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                  <div style={{ fontWeight: 700, fontSize: 16 }}>Single-Pass GPU VRAM Remaster &amp; Output</div>
                  <button className="btn btn-primary" onClick={releaseForAutoRemaster} disabled={isProcessing}>
                    <Play size={14} /> Run GPU Remaster + Auto Lip-Sync
                  </button>
                </div>

                {group.lossless_master?.assembly_report ? (
                  <div style={{ display: 'grid', gridTemplateColumns: 'repeat(4, 1fr)', gap: 12 }}>
                    <div className="card" style={{ padding: 12 }}>
                      <div style={{ fontSize: 11, color: '#94a3b8' }}>GPU Engine</div>
                      <div className="mono" style={{ fontSize: 15, fontWeight: 700, color: '#38bdf8', marginTop: 4 }}>
                        GPU VRAM Remaster
                      </div>
                    </div>
                    <div className="card" style={{ padding: 12 }}>
                      <div style={{ fontSize: 11, color: '#94a3b8' }}>Throughput</div>
                      <div className="mono" style={{ fontSize: 15, fontWeight: 700, color: '#34d399', marginTop: 4 }}>
                        {(group.lossless_master.assembly_report.fps ?? 0).toFixed(1)} fps
                      </div>
                    </div>
                    <div className="card" style={{ padding: 12 }}>
                      <div style={{ fontSize: 11, color: '#94a3b8' }}>Clean Duration</div>
                      <div className="mono" style={{ fontSize: 15, fontWeight: 700, marginTop: 4 }}>
                        {fmtTime(group.lossless_master.assembly_report.output_duration_sec ?? 0)}
                      </div>
                    </div>
                    <div className="card" style={{ padding: 12 }}>
                      <div style={{ fontSize: 11, color: '#94a3b8' }}>Frames Encoded</div>
                      <div className="mono" style={{ fontSize: 15, fontWeight: 700, marginTop: 4 }}>
                        {(group.lossless_master.assembly_report.frames_encoded ?? 0).toLocaleString()}
                      </div>
                    </div>
                  </div>
                ) : (
                  <div style={{ color: '#94a3b8', fontSize: 13 }}>
                    No remastered output yet. Review your commercial cuts and processing method, then click <strong>Run GPU Remaster + Auto Lip-Sync</strong>.
                  </div>
                )}

                {group.lossless_master?.assembly_report?.output_path && (
                  <div className="mono" style={{ fontSize: 12, color: '#cbd5e1', background: 'rgba(15,23,42,0.7)', padding: 12, borderRadius: 8 }}>
                    <div><strong>Final Output:</strong> {group.lossless_master.assembly_report.output_path}</div>
                    {group.lossless_master.assembly_report.preserved_original_path && (
                      <div style={{ marginTop: 4 }}><strong>Preserved Original:</strong> {group.lossless_master.assembly_report.preserved_original_path}</div>
                    )}
                    {group.lossless_master.assembly_report.cutsheet_path && (
                      <div style={{ marginTop: 4 }}><strong>Portable Cutsheet:</strong> {group.lossless_master.assembly_report.cutsheet_path}</div>
                    )}
                  </div>
                )}
              </div>
            )}

            {/* === TAB 4: AUTOMATED FINAL LIP-SYNC PRE/POST REPORT (NO MANUAL GATE) === */}
            {tab === 'lipsync' && (
              <div className="card" style={{ padding: 20, display: 'flex', flexDirection: 'column', gap: 14 }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                  <CheckCircle2 size={18} color="#34d399" />
                  <span style={{ fontWeight: 700, fontSize: 16 }}>
                    Automated Final Lip-Sync Report (Pre vs. Post — No Manual Approval Required)
                  </span>
                </div>

                {group.lipsync_proof ? (
                  <>
                    <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: 12 }}>
                      <div className="card" style={{ padding: 14 }}>
                        <div style={{ fontSize: 11.5, color: '#94a3b8' }}>Pre-Resync Mean Offset</div>
                        <div className="mono" style={{ fontSize: 20, fontWeight: 700, marginTop: 4 }}>
                          {(group.lipsync_proof.pre_resync_mean_offset_ms ?? group.lipsync_proof.mean_offset_ms ?? 0).toFixed(1)} ms
                        </div>
                      </div>
                      <div className="card" style={{ padding: 14 }}>
                        <div style={{ fontSize: 11.5, color: '#94a3b8' }}>Automatic Lossless Shift Applied</div>
                        <div className="mono" style={{ fontSize: 20, fontWeight: 700, color: '#38bdf8', marginTop: 4 }}>
                          {(group.lipsync_proof.auto_resync_applied_ms ?? 0).toFixed(1)} ms
                        </div>
                      </div>
                      <div className="card" style={{ padding: 14 }}>
                        <div style={{ fontSize: 11.5, color: '#94a3b8' }}>Post-Resync Mean Offset</div>
                        <div className="mono" style={{ fontSize: 20, fontWeight: 700, color: '#34d399', marginTop: 4 }}>
                          {(group.lipsync_proof.post_resync_mean_offset_ms ?? group.lipsync_proof.mean_offset_ms ?? 0).toFixed(1)} ms
                        </div>
                      </div>
                    </div>

                    {group.lipsync_proof.checkpoints && group.lipsync_proof.checkpoints.length > 0 && (
                      <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: 12.5 }}>
                        <thead>
                          <tr style={{ borderBottom: '1px solid rgba(148,163,184,0.2)', color: '#94a3b8', textAlign: 'left' }}>
                            <th style={{ padding: 8 }}>Checkpoint</th>
                            <th style={{ padding: 8 }}>Timestamp</th>
                            <th style={{ padding: 8 }}>Measured Offset</th>
                            <th style={{ padding: 8 }}>Confidence</th>
                          </tr>
                        </thead>
                        <tbody>
                          {group.lipsync_proof.checkpoints.map((cp, i) => (
                            <tr key={i} style={{ borderBottom: '1px solid rgba(148,163,184,0.08)' }}>
                              <td style={{ padding: 8 }}>{cp.label}</td>
                              <td className="mono" style={{ padding: 8 }}>{fmtTime(cp.timestamp_sec)}</td>
                              <td className="mono" style={{ padding: 8 }}>{cp.offset_ms.toFixed(1)} ms</td>
                              <td className="mono" style={{ padding: 8 }}>{Math.round((cp.confidence || 0) * 100)}%</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    )}
                  </>
                ) : (
                  <div style={{ color: '#94a3b8', fontSize: 13 }}>
                    Lip-Sync verification runs automatically in GPU VRAM as the final step after remastering.
                  </div>
                )}
              </div>
            )}
          </div>
        ) : (
          <div style={{ flex: 1, display: 'flex', flexDirection: 'column', alignItems: 'center', justifyContent: 'center', gap: 12, color: '#94a3b8' }}>
            <Film size={40} color="#38bdf8" />
            <div style={{ fontSize: 16, fontWeight: 600 }}>Select a video from the queue or click &ldquo;Add File(s) / Batch&rdquo;</div>
            <Activity size={16} />
          </div>
        )}
      </main>

      <AddGroupModal
        open={addOpen}
        onClose={() => setAddOpen(false)}
        onCreated={(gid) => {
          fetchGroups();
          if (gid) setSelectedId(gid);
        }}
      />
    </div>
  );
}
