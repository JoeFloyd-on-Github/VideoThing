import { useEffect, useRef, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  AudioWaveform,
  CheckCircle2,
  Cpu,
  Database,
  Download,
  FileText,
  Film,
  Layers,
  Loader2,
  Play,
  Plus,
  RefreshCw,
  Scissors,
  ShieldCheck,
  Sliders,
  Square,
  Trash2,
  Upload,
  Zap,
} from 'lucide-react';
import AddGroupModal from './AddGroupModal';
import AudioWaveformStrip from './AudioWaveformStrip';
import CommercialArchivePanel from './CommercialArchivePanel';
import DbInspectorPanel from './DbInspectorPanel';
import AiTrainingPanel from './AiTrainingPanel';
import PluginChainBuilder, {
  type ChainValidation,
  type PluginChainStep,
  type PluginInfo,
} from './PluginChainBuilder';

type TabId = 'commercials' | 'processing' | 'output' | 'lipsync' | 'diagnostics' | 'ad_archive' | 'inspector' | 'ai_training';

interface GroupSummary {
  group_id: string;
  title: string;
  status: string;
  current_stage: string;
  progress_pct: number;
  last_error?: string | null;
  batch_id?: string;
  batch_label?: string;
  batch_mode?: string;
  batch_size?: number;
  batch_index?: number;
  source_available?: boolean;
  remote_stream?: boolean;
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
  output_pts_sec?: number | null;
  output_duration_sec?: number | null;
}

interface CompetingProposal {
  detector: string;
  version: string;
  start_sec: number;
  end_sec: number;
  duration_sec: number;
  confidence: number;
  edge_error_sec: number;
  snapped_start?: boolean;
  snapped_end?: boolean;
}

interface BreakAdjudication {
  method: string;
  verdict?: string;
  participating_detectors?: string[];
  detectors_voted_ad?: string[];
  detectors_voted_no_ad?: string[];
  proposals?: CompetingProposal[];
  ambiguity_reasons?: string[];
  resolution_rationale?: string;
  rubric_margin?: number;
  human_action_required?: boolean;
  chosen_detector?: string;
}

interface CommercialBreak {
  id: string;
  start_sec: number;
  end_sec: number;
  duration_sec?: number;
  confidence?: number;
  origin?: string;
  needs_review?: boolean;
  detectors_agreed?: string[];
  fp_match_ids?: string[];
  disagreements?: string[];
  adjudication?: BreakAdjudication;
  reasoning?: string;
}

interface RecheckSavedCutReport {
  id: string;
  start_sec: number;
  end_sec: number;
  duration_sec: number;
  status: 'confirmed' | 'warning' | 'unconfirmed';
  explanation: string;
  start_delta_sec?: number;
  end_delta_sec?: number;
  matched_detected?: {
    start_sec: number;
    end_sec: number;
    duration_sec: number;
    confidence?: number;
    reasoning?: string;
  } | null;
}

interface RecheckMissedBreak {
  id: string;
  start_sec: number;
  end_sec: number;
  duration_sec: number;
  confidence?: number;
  reasoning?: string;
}

interface CommercialRecheckReport {
  group_id: string;
  replaced_cuts: boolean;
  summary: {
    status: string;
    headline: string;
    saved_count: number;
    detected_count: number;
    confirmed_count: number;
    warning_count: number;
    unconfirmed_count: number;
    missed_count: number;
    source_duration_sec: number;
    dominant_bug_corner: string;
    elapsed_sec?: number;
  };
  saved_cut_reports: RecheckSavedCutReport[];
  missed_breaks: RecheckMissedBreak[];
  adjudication_audit?: any[];
  pending_candidates?: any[];
  resolver_meta?: any;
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
  batch_mode?: string;
  processing_lab_done?: boolean;
  source_available?: boolean;
  master_available?: boolean;
  processing_choice?: { method?: string; plugin_chain?: PluginChainStep[] } | null;
  last_error?: string | null;
  live_telemetry?: LiveTelemetry | null;
  versions?: Array<{
    version_id: string;
    path: string;
    cuts_reviewed_at?: string;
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
    stream_ready?: boolean;
    stream_url?: string;
    download_filename?: string;
    assembly_report?: {
      mode?: string;
      fps?: number;
      frames_encoded?: number;
      elapsed_sec?: number;
      output_duration_sec?: number;
      output_tier?: string;
      output_codec?: string;
      output_container?: string;
      output_quality?: string;
      video_bitrate_kbps?: number;
      audio_bitrate_kbps?: number;
      output_gpu?: number;
      output_path?: string;
      preserved_original_path?: string;
      cutsheet_path?: string;
      stream_ready?: boolean;
      stream_url?: string;
      download_filename?: string;
      remote_stream?: boolean;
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

interface StripFrame {
  offset: number;
  ts: number;
  tier?: 'wide' | 'fine';
  weight: number;
  img_b64: string;
}

const CUT_NUDGE_OFFSETS = [-30, -15, -10, -5, -2, -1, -0.5, -0.1, 0.1, 0.5, 1, 2, 5, 10, 15, 30];

function CutFilmstripRow({
  groupId,
  label,
  accentColor,
  ts,
  durationSec,
  sourceAvailable = true,
  onChangeTs,
}: {
  groupId: string;
  label: 'START' | 'END';
  accentColor: string;
  ts: number;
  durationSec: number;
  sourceAvailable?: boolean;
  onChangeTs: (nextTs: number) => void;
}) {
  const [frames, setFrames] = useState<StripFrame[]>([]);
  const [loading, setLoading] = useState(false);
  const [jumpVal, setJumpVal] = useState('');

  useEffect(() => {
    if (!sourceAvailable) {
      setFrames([]);
      setLoading(false);
      return;
    }
    const abortCtrl = new AbortController();
    const timer = setTimeout(async () => {
      setLoading(true);
      try {
        const r = await fetch(
          `/api/groups/${encodeURIComponent(groupId)}/frame-strip?ts=${ts.toFixed(2)}`,
          { signal: abortCtrl.signal }
        );
        if (!r.ok || abortCtrl.signal.aborted) return;
        const d = await r.json();
        if (!abortCtrl.signal.aborted) setFrames(d.frames || []);
      } catch {
        /* ignore abort or transient error */
      } finally {
        if (!abortCtrl.signal.aborted) setLoading(false);
      }
    }, 55);
    return () => {
      clearTimeout(timer);
      abortCtrl.abort();
    };
  }, [groupId, ts]);

  const jumpToThumb = (fr: StripFrame) => {
    if (fr.offset === 0) return;
    if (fr.img_b64) {
      setFrames((prev) =>
        prev.map((x) => (x.offset === 0 ? { ...x, ts: fr.ts, img_b64: fr.img_b64 } : x))
      );
    }
    onChangeTs(fr.ts);
  };

  const wideNeg = frames.filter((f) => f.offset < -2.0);
  const widePos = frames.filter((f) => f.offset > 2.0);
  const fineFrames = frames.filter((f) => Math.abs(f.offset) <= 2.0);

  return (
    <div
      style={{
        padding: 12,
        borderRadius: 10,
        background: 'rgba(15, 23, 42, 0.72)',
        border: `1px solid ${accentColor}55`,
        display: 'flex',
        flexDirection: 'column',
        gap: 9,
      }}
    >
      {/* Controls Row — full -30..-0.1 and +0.1..+30 nudges + MM:SS jump */}
      <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: 4 }}>
        <span
          className="mono"
          style={{
            fontWeight: 800,
            fontSize: 12,
            padding: '4px 9px',
            borderRadius: 6,
            background: `${accentColor}22`,
            border: `1px solid ${accentColor}`,
            color: accentColor,
            marginRight: 4,
          }}
        >
          {label}: {fmtTime(ts)}
        </span>

        {CUT_NUDGE_OFFSETS.map((delta) => (
          <button
            key={delta}
            className="btn btn-ghost mono"
            style={{
              fontSize: 10.5,
              padding: '3px 6px',
              borderColor: Math.abs(delta) >= 5 ? 'rgba(148,163,184,0.22)' : 'rgba(56,189,248,0.34)',
              color: delta < 0 ? '#cbd5e1' : '#e2e8f0',
            }}
            onClick={() => onChangeTs(Math.max(0, Math.min(durationSec, Number((ts + delta).toFixed(2)))))}
          >
            {delta > 0 ? `+${delta}` : `${delta}`}
          </button>
        ))}

        <input
          type="text"
          placeholder="MM:SS"
          value={jumpVal}
          onChange={(e) => setJumpVal(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === 'Enter') {
              const p = parseMMSS(jumpVal);
              if (p != null) onChangeTs(Math.max(0, Math.min(durationSec, p)));
            }
          }}
          style={{
            width: 68,
            padding: '3px 6px',
            borderRadius: 6,
            background: '#090d16',
            border: '1px solid rgba(148,163,184,0.28)',
            color: '#f8fafc',
            fontSize: 11,
            marginLeft: 4,
          }}
        />
        <button
          className="btn btn-ghost"
          style={{ fontSize: 11, padding: '3px 8px' }}
          onClick={() => {
            const p = parseMMSS(jumpVal);
            if (p != null) onChangeTs(Math.max(0, Math.min(durationSec, p)));
          }}
        >
          Jump
        </button>

        {loading && (
          <span style={{ marginLeft: 'auto', fontSize: 11, color: '#38bdf8', display: 'flex', alignItems: 'center', gap: 4 }}>
            <Loader2 size={12} className="spin" /> GPU
          </span>
        )}
      </div>

      {!sourceAvailable ? (
        <div style={{ width: '100%', textAlign: 'center', padding: 20, color: '#fbbf24', fontSize: 12, background: 'rgba(245,158,11,0.08)', borderRadius: 6 }}>
          Source video is no longer in server memory (freed when a new batch started or file moved). Re-open or re-stream the file to inspect frames.
        </div>
      ) : frames.length === 0 ? (
        <div style={{ width: '100%', textAlign: 'center', padding: 26, color: '#64748b', fontSize: 12 }}>
          Loading multi-scale GPU VRAM filmstrip...
        </div>
      ) : (
        <>
          {/* Row 1: Wide Context Offsets (-30, -15, -10, -5 | +5, +10, +15, +30) */}
          {(wideNeg.length > 0 || widePos.length > 0) && (
            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(4, 1fr) 10px repeat(4, 1fr)', gap: 5, alignItems: 'center' }}>
              {wideNeg.map((fr) => (
                <div
                  key={fr.offset}
                  onClick={() => jumpToThumb(fr)}
                  title={`${fr.offset}s (${fmtTime(fr.ts)}) — click to jump here`}
                  style={{
                    cursor: 'pointer',
                    borderRadius: 5,
                    overflow: 'hidden',
                    background: '#020617',
                    border: '1px solid rgba(148,163,184,0.24)',
                  }}
                >
                  <div style={{ width: '100%', aspectRatio: '16 / 9', background: '#020617', overflow: 'hidden' }}>
                    {fr.img_b64 ? <img src={fr.img_b64} alt={`${fr.offset}s`} style={{ width: '100%', height: '100%', objectFit: 'cover', display: 'block' }} /> : null}
                  </div>
                  <div className="mono" style={{ fontSize: 9.5, textAlign: 'center', padding: '2px 0', background: 'rgba(2,6,23,0.9)', color: '#94a3b8' }}>
                    {fr.offset}s
                  </div>
                </div>
              ))}
              <div style={{ textAlign: 'center', color: '#475569', fontSize: 11 }}>│</div>
              {widePos.map((fr) => (
                <div
                  key={fr.offset}
                  onClick={() => jumpToThumb(fr)}
                  title={`+${fr.offset}s (${fmtTime(fr.ts)}) — click to jump here`}
                  style={{
                    cursor: 'pointer',
                    borderRadius: 5,
                    overflow: 'hidden',
                    background: '#020617',
                    border: '1px solid rgba(148,163,184,0.24)',
                  }}
                >
                  <div style={{ width: '100%', aspectRatio: '16 / 9', background: '#020617', overflow: 'hidden' }}>
                    {fr.img_b64 ? <img src={fr.img_b64} alt={`+${fr.offset}s`} style={{ width: '100%', height: '100%', objectFit: 'cover', display: 'block' }} /> : null}
                  </div>
                  <div className="mono" style={{ fontSize: 9.5, textAlign: 'center', padding: '2px 0', background: 'rgba(2,6,23,0.9)', color: '#94a3b8' }}>
                    +{fr.offset}s
                  </div>
                </div>
              ))}
            </div>
          )}

          {/* Row 2: Precision Fine Strip (-2, -1, -0.5, -0.1, [FULL CUT], +0.1, +0.5, +1, +2) */}
          <div style={{ display: 'flex', alignItems: 'center', gap: 5, width: '100%', minHeight: 132 }}>
            {fineFrames.map((fr) => {
              const isCenter = fr.offset === 0;
              const offsetLabel = isCenter ? 'CUT' : fr.offset > 0 ? `+${fr.offset}s` : `${fr.offset}s`;
              return (
                <div
                  key={fr.offset}
                  onClick={() => jumpToThumb(fr)}
                  title={`${offsetLabel} (${fmtTime(fr.ts)}) — click to jump here`}
                  style={{
                    flex: `${fr.weight} 1 0%`,
                    minWidth: 0,
                    cursor: isCenter ? 'default' : 'pointer',
                    borderRadius: 6,
                    overflow: 'hidden',
                    background: '#020617',
                    border: isCenter ? `2px solid ${accentColor}` : '1px solid rgba(148,163,184,0.28)',
                    boxShadow: isCenter ? `0 0 12px ${accentColor}44` : 'none',
                    display: 'flex',
                    flexDirection: 'column',
                  }}
                >
                  <div style={{ width: '100%', aspectRatio: '16 / 9', background: '#020617', overflow: 'hidden' }}>
                    {fr.img_b64 ? (
                      <img
                        src={fr.img_b64}
                        alt={offsetLabel}
                        style={{ width: '100%', height: '100%', objectFit: 'cover', display: 'block' }}
                      />
                    ) : null}
                  </div>
                  <div
                    className="mono"
                    style={{
                      fontSize: isCenter ? 10.5 : 9,
                      fontWeight: isCenter ? 800 : 500,
                      textAlign: 'center',
                      padding: '2px 2px',
                      background: isCenter ? `${accentColor}28` : 'rgba(2,6,23,0.9)',
                      color: isCenter ? accentColor : '#94a3b8',
                      whiteSpace: 'nowrap',
                      overflow: 'hidden',
                      textOverflow: 'ellipsis',
                    }}
                  >
                    {offsetLabel}
                  </div>
                </div>
              );
            })}
          </div>

          {/* Row 3: Synchronized 60s GPU-VRAM Audio Waveform (-30s .. +30s) */}
          {sourceAvailable && (
            <AudioWaveformStrip
              groupId={groupId}
              ts={ts}
              accentColor={accentColor}
              windowSec={60}
              onSeek={(nextTs) => onChangeTs(Math.max(0, Math.min(durationSec, nextTs)))}
            />
          )}
        </>
      )}
    </div>
  );
}

function TimelineScrubPreview({
  groupId,
  ts,
  hasActiveBreak,
  sourceAvailable = true,
  onScrubTs,
  onAddBreakHere,
  onMoveStartHere,
  onMoveEndHere,
  onClose,
}: {
  groupId: string;
  ts: number;
  hasActiveBreak: boolean;
  sourceAvailable?: boolean;
  onScrubTs: (t: number) => void;
  onAddBreakHere: (t: number) => void;
  onMoveStartHere: (t: number) => void;
  onMoveEndHere: (t: number) => void;
  onClose: () => void;
}) {
  const [frames, setFrames] = useState<StripFrame[]>([]);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    if (!sourceAvailable) {
      setFrames([]);
      setLoading(false);
      return;
    }
    const abortCtrl = new AbortController();
    const timer = setTimeout(async () => {
      setLoading(true);
      try {
        const r = await fetch(
          `/api/groups/${encodeURIComponent(groupId)}/frame-strip?ts=${ts.toFixed(2)}&mode=scrub`,
          { signal: abortCtrl.signal }
        );
        if (!r.ok || abortCtrl.signal.aborted) return;
        const d = await r.json();
        if (!abortCtrl.signal.aborted) setFrames(d.frames || []);
      } catch {
        /* ignore */
      } finally {
        if (!abortCtrl.signal.aborted) setLoading(false);
      }
    }, 40);
    return () => {
      clearTimeout(timer);
      abortCtrl.abort();
    };
  }, [groupId, ts]);

  return (
    <div
      style={{
        marginTop: 10,
        padding: 10,
        borderRadius: 8,
        background: 'rgba(14, 165, 233, 0.08)',
        border: '1px solid rgba(56, 189, 248, 0.4)',
        display: 'flex',
        flexDirection: 'column',
        gap: 8,
      }}
    >
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 6 }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
          <span className="mono" style={{ fontSize: 12, fontWeight: 700, color: '#38bdf8' }}>
            Timeline Preview @ {fmtTime(ts)}
          </span>
          {loading && <Loader2 size={12} className="spin" color="#38bdf8" />}
        </div>
        <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
          <button className="btn btn-ghost" style={{ fontSize: 11, padding: '3px 8px', borderColor: 'rgba(16,185,129,0.5)', color: '#6ee7b7' }} onClick={() => onAddBreakHere(ts)}>
            <Plus size={11} /> Add Break Here
          </button>
          {hasActiveBreak && (
            <>
              <button className="btn btn-ghost" style={{ fontSize: 11, padding: '3px 8px', color: '#f87171' }} onClick={() => onMoveStartHere(ts)}>
                Set START Here
              </button>
              <button className="btn btn-ghost" style={{ fontSize: 11, padding: '3px 8px', color: '#34d399' }} onClick={() => onMoveEndHere(ts)}>
                Set END Here
              </button>
            </>
          )}
          <button className="btn btn-ghost" style={{ fontSize: 11, padding: '3px 8px' }} onClick={onClose}>
            Close
          </button>
        </div>
      </div>

      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(7, 1fr)', gap: 5 }}>
        {frames.map((fr) => {
          const isCenter = fr.offset === 0;
          const lbl = isCenter ? fmtTime(fr.ts) : fr.offset > 0 ? `+${fr.offset}s` : `${fr.offset}s`;
          return (
            <div
              key={fr.offset}
              onClick={() => onScrubTs(fr.ts)}
              style={{
                cursor: 'pointer',
                borderRadius: 5,
                overflow: 'hidden',
                background: '#020617',
                border: isCenter ? '2px solid #38bdf8' : '1px solid rgba(148,163,184,0.22)',
              }}
            >
              <div style={{ width: '100%', aspectRatio: '16 / 9', background: '#020617', overflow: 'hidden' }}>
                {fr.img_b64 ? <img src={fr.img_b64} alt={lbl} style={{ width: '100%', height: '100%', objectFit: 'cover', display: 'block' }} /> : null}
              </div>
              <div className="mono" style={{ fontSize: 9.5, textAlign: 'center', padding: '2px 0', color: isCenter ? '#38bdf8' : '#94a3b8', fontWeight: isCenter ? 700 : 400 }}>
                {lbl}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}

export default function App() {
  const [groups, setGroups] = useState<GroupSummary[]>([]);
  const [selectedId, setSelectedId] = useState<string>('');
  const [group, setGroup] = useState<FullGroup | null>(null);
  const [tab, setTab] = useState<TabId>('commercials');
  const [addOpen, setAddOpen] = useState(false);

  // Commercial editor state
  const [selectedBreakIdx, setSelectedBreakIdx] = useState<number>(0);
  const [draftStart, setDraftStart] = useState<number>(0);
  const [draftEnd, setDraftEnd] = useState<number>(0);
  const [draggingEdge, setDraggingEdge] = useState<{ idx: number; edge: 'start' | 'end' } | null>(null);
  const timelineRef = useRef<HTMLDivElement | null>(null);
  const [scrubTs, setScrubTs] = useState<number | null>(null);
  const [timelineMenu, setTimelineMenu] = useState<{
    x: number;
    y: number;
    ts: number;
    hitBreakIdx: number | null;
  } | null>(null);
  const [recheckLoading, setRecheckLoading] = useState(false);
  const [recheckReport, setRecheckReport] = useState<CommercialRecheckReport | null>(null);
  const [comdetectPlugins, setComdetectPlugins] = useState<Array<{ id: string; version: string; kind: string; name: string; role?: string }>>([]);
  const [selectedBreakDetectors, setSelectedBreakDetectors] = useState<string[]>(['comskip_blocks', 'ad_dp_solver', 'ad_fingerprint']);
  const [selectedResolverVer, setSelectedResolverVer] = useState<string>('3.0.0');
  const [reResolveLoading, setReResolveLoading] = useState(false);
  const [pendingCandidates, setPendingCandidates] = useState<any[]>([]);
  const [adFpStats, setAdFpStats] = useState<{
    total_spots: number;
    total_hashes: number;
    total_matches: number;
  } | null>(null);
  const [adFpIndexing, setAdFpIndexing] = useState(false);
  const adFpImportInputRef = useRef<HTMLInputElement | null>(null);
  const [diagData, setDiagData] = useState<any>(null);
  const [diagLoading, setDiagLoading] = useState(false);
  const [diagOpts, setDiagOpts] = useState({ run_syntax: true, run_dropouts: true, run_bugs: true });

  // Processing Lab state
  const [labData, setLabData] = useState<ProcessingLabData | null>(null);
  const [labLoading, setLabLoading] = useState(false);
  const [labSampleSec, setLabSampleSec] = useState<string>('120');
  const [selectedMethod, setSelectedMethod] = useState<string>('cuda_ela_decomb_deblock');
  const [activeLabMethodId, setActiveLabMethodId] = useState<string>('cuda_ela_decomb_deblock');
  const [sliderPct, setSliderPct] = useState<number>(50);
  const [skipAbOverride, setSkipAbOverride] = useState<boolean>(false);

  // Versioned GPU Processor Plugin Chain state (shared with Engineering Lab)
  const [plugins, setPlugins] = useState<PluginInfo[]>([]);
  const [pluginChain, setPluginChain] = useState<PluginChainStep[]>([
    { id: 'deinterlace', version: '7.0.0', params: {} },
  ]);
  const [chainValidation, setChainValidation] = useState<ChainValidation>({
    valid: true,
    errors: [],
    warnings: [],
  });
  const [chainEvalLoading, setChainEvalLoading] = useState(false);
  const [chainEvalRes, setChainEvalRes] = useState<any>(null);
  const [labTapA, setLabTapA] = useState<number>(0);
  const [labTapB, setLabTapB] = useState<number>(-1);
  const [labViewMode, setLabViewMode] = useState<'slider' | 'side_by_side' | 'diagnostic'>('slider');
  const [labDiagId, setLabDiagId] = useState<string>('diag_diff_heatmap');
  const [labDiagGain, setLabDiagGain] = useState<number>(6);
  const [labFrameIdx, setLabFrameIdx] = useState<number>(0);
  const hydratedChainForGroupRef = useRef<string>('');
  const autoStreamedRef = useRef<Set<string>>(new Set());
  const remoteOutputDirHandlesRef = useRef<Map<string, any>>(new Map());

  // Live stream preview tick & DirectShow-style multi-tap A/B + diagnostic monitor (Req #14, #16)
  const [liveTick, setLiveTick] = useState<number>(0);
  const [masterPreviewMode, setMasterPreviewMode] = useState<'processed' | 'split' | 'original' | 'diagnostic'>('processed');
  const [masterSplitPct, setMasterSplitPct] = useState<number>(50);
  const [masterTapA, setMasterTapA] = useState<number>(0);
  const [masterTapB, setMasterTapB] = useState<number>(-1);
  const [masterDiagId, setMasterDiagId] = useState<string>('diag_diff_heatmap');
  const [liveTaps, setLiveTaps] = useState<Array<{ index: number; label: string }>>([]);
  const [outputCodec, setOutputCodec] = useState<string>('h264_nvenc');
  const [outputContainer, setOutputContainer] = useState<string>('mp4');
  const [outputQuality, setOutputQuality] = useState<string>('auto');
  const [videoBitrateKbps, setVideoBitrateKbps] = useState<string>('');
  const [targetSizeMbInput, setTargetSizeMbInput] = useState<string>('');
  const [audioBitrateKbps, setAudioBitrateKbps] = useState<number>(0);
  const [liveDiagPlugins, setLiveDiagPlugins] = useState<Array<{ id: string; name?: string; display_name?: string; requires_pair?: boolean; requires_two_taps?: boolean }>>([]);
  const [fullscreenLive, setFullscreenLive] = useState<boolean>(false);
  const [busyMsg, setBusyMsg] = useState<string | null>(null);

  // Fetch available Diagnostic Tap plugins once on mount for Processing Lab (Tab 3) and Mastering Monitor (Tab 4)
  useEffect(() => {
    fetch('/api/diagnostics/taps')
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => {
        if (Array.isArray(d?.plugins) && d.plugins.length > 0) {
          setLiveDiagPlugins(d.plugins);
        }
      })
      .catch(() => {});
  }, []);

  useEffect(() => {
    if (!fullscreenLive) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setFullscreenLive(false);
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [fullscreenLive]);

  const saveMasterStreamToDisk = async (gid: string, streamUrl: string, dlName: string, allowPicker: boolean) => {
    const dirHandle = remoteOutputDirHandlesRef.current.get(gid);
    try {
      if (dirHandle) {
        setBusyMsg(`Streaming ${dlName} directly into "${dirHandle.name}/" from GPU VRAM...`);
        const fileHandle = await dirHandle.getFileHandle(dlName, { create: true });
        const writable = await fileHandle.createWritable();
        const resp = await fetch(streamUrl);
        if (!resp.ok || !resp.body) throw new Error(`Stream failed (HTTP ${resp.status})`);
        await resp.body.pipeTo(writable);
        setBusyMsg(`Saved ${dlName} directly to "${dirHandle.name}/"!`);
        setTimeout(() => setBusyMsg((prev) => (prev?.startsWith('Saved ') ? null : prev)), 5000);
        return;
      }
      if (allowPicker && typeof (window as any).showSaveFilePicker === 'function') {
        const fileHandle = await (window as any).showSaveFilePicker({
          suggestedName: dlName,
          types: [{ description: 'MP4 Video', accept: { 'video/mp4': ['.mp4'] } }],
        });
        setBusyMsg(`Streaming ${fileHandle.name} directly from GPU VRAM...`);
        const writable = await fileHandle.createWritable();
        const resp = await fetch(streamUrl);
        if (!resp.ok || !resp.body) throw new Error(`Stream failed (HTTP ${resp.status})`);
        await resp.body.pipeTo(writable);
        setBusyMsg(`Saved ${fileHandle.name}!`);
        setTimeout(() => setBusyMsg((prev) => (prev?.startsWith('Saved ') ? null : prev)), 5000);
        return;
      }
    } catch (err: unknown) {
      if (err instanceof DOMException && err.name === 'AbortError') return;
      // Fall through to standard browser download if File System Access permission failed
    }
    const a = document.createElement('a');
    a.href = streamUrl;
    a.download = dlName;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setBusyMsg(`Streaming ${dlName} directly from GPU VRAM while lip-sync analysis runs...`);
  };

  // Online streaming mode: automatically start streaming the rendered master from GPU VRAM
  // to the remote client AS SOON AS rendering finishes (concurrently while lip-sync runs!)
  useEffect(() => {
    const gid = group?.group_id;
    const lm = group?.lossless_master;
    const ar = lm?.assembly_report;
    const isStreamReady = Boolean(lm?.stream_ready || ar?.stream_ready);
    const streamUrl = lm?.stream_url || ar?.stream_url;
    const dlName = lm?.download_filename || ar?.download_filename || `${gid || 'master'}_vidclean.mp4`;
    if (!gid || !isStreamReady || !streamUrl) return;
    const key = `${gid}:${lm?.path || streamUrl}`;
    if (autoStreamedRef.current.has(key)) return;
    autoStreamedRef.current.add(key);
    void saveMasterStreamToDisk(gid, streamUrl, dlName, false);
  }, [group?.group_id, group?.lossless_master?.stream_ready, group?.lossless_master?.stream_url, group?.lossless_master?.path]);

  const fetchGroups = async () => {
    try {
      const r = await fetch('/api/groups');
      if (!r.ok) return;
      const list: GroupSummary[] = await r.json();
      setGroups(list);
      setSelectedId((prev) => {
        if (prev && list.some((g) => g.group_id === prev)) return prev;
        return list.length > 0 ? list[0].group_id : '';
      });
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
      if (d.processing_choice?.method) {
        setSelectedMethod(d.processing_choice.method);
      }
      if (
        hydratedChainForGroupRef.current !== gid &&
        Array.isArray(d.processing_choice?.plugin_chain)
      ) {
        hydratedChainForGroupRef.current = gid;
        setPluginChain(d.processing_choice.plugin_chain);
      }
    } catch {
      /* ignore */
    }
  };

  const fetchAdFpStats = async () => {
    try {
      const r = await fetch('/api/commercial-fingerprints?limit=1');
      if (!r.ok) return;
      const d = await r.json();
      if (d?.stats) setAdFpStats(d.stats);
    } catch {
      /* ignore */
    }
  };

  useEffect(() => {
    fetchGroups();
    fetchAdFpStats();
    fetch('/api/lab/plugins')
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => {
        if (d?.plugins) setPlugins(d.plugins);
      })
      .catch(() => {});
    fetch('/api/comdetect/plugins')
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => {
        if (d && Array.isArray(d.plugins)) setComdetectPlugins(d.plugins);
      })
      .catch(() => {});
    const t = setInterval(fetchGroups, 2500);
    return () => clearInterval(t);
  }, []);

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

  useEffect(() => {
    if (!selectedId) return;
    setLabData(null);
    setSkipAbOverride(false);
    setRecheckReport(null);
    setDiagData(null);
    setScrubTs(null);
    setTimelineMenu(null);
    fetchGroupDetail(selectedId);
    fetch(`/api/groups/${encodeURIComponent(selectedId)}/diagnostics`)
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => {
        if (d) setDiagData(d);
      })
      .catch(() => {});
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

  // Discover live DirectShow-style VRAM pipeline taps while mastering is active (Req #14, #16)
  useEffect(() => {
    if (!isProcessing || !group?.group_id) return;
    let active = true;
    fetch(`/api/groups/${encodeURIComponent(group.group_id)}/live-taps`)
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => {
        if (!active || !d) return;
        if (Array.isArray(d.taps) && d.taps.length > 0) {
          setLiveTaps(d.taps);
        }
        if (Array.isArray(d.diagnostic_taps) && d.diagnostic_taps.length > 0) {
          setLiveDiagPlugins(d.diagnostic_taps);
        }
      })
      .catch(() => {});
    return () => {
      active = false;
    };
  }, [isProcessing, group?.group_id, liveTick]);
  const isScanning = Boolean(
    group &&
      (['QUEUED', 'SCANNING', 'ANALYZING'].includes(group.status) ||
        group.live_telemetry?.stage === 'stage1_scan' ||
        group.live_telemetry?.stage === 'stage2_commercials')
  );

  const activeBreak = commercials[selectedBreakIdx] || null;
  const activePreviewTs = draftStart;
  const totalRemovedSec = commercials.reduce((acc, c, idx) => {
    const s = idx === selectedBreakIdx ? draftStart : c.start_sec;
    const e = idx === selectedBreakIdx ? draftEnd : c.end_sec;
    return acc + Math.max(0, e - s);
  }, 0);
  const expectedRuntimeSec = Math.max(0, durationSec - totalRemovedSec);

  const isLosslessOutput = outputCodec === 'h264_nvenc_lossless' || outputQuality === 'lossless';
  const isHevcOutput = outputCodec.includes('hevc') || outputCodec.includes('265');
  const srcBitrateKbps = (() => {
    const rawAny = group?.versions?.[0]?.analysis?.stream as { bit_rate?: number; file_size_bytes?: number } | undefined;
    if (rawAny?.bit_rate && rawAny.bit_rate > 0) return Math.round(rawAny.bit_rate / 1000);
    if (rawAny?.file_size_bytes && durationSec > 0) {
      return Math.round((rawAny.file_size_bytes * 8) / (durationSec * 1000));
    }
    return 0;
  })();
  const presetVideoKbps = (() => {
    if (outputQuality === 'high') return isHevcOutput ? 8000 : 12000;
    if (outputQuality === 'balanced') return isHevcOutput ? 4200 : 6000;
    if (outputQuality === 'compact') return isHevcOutput ? 2200 : 3000;
    // auto: match gpu_remaster.cpp clamp logic
    const base = srcBitrateKbps > 0 ? srcBitrateKbps : 5500;
    const scaled = isHevcOutput ? Math.round(base * 0.68) : base;
    return isHevcOutput
      ? Math.max(1500, Math.min(9000, scaled))
      : Math.max(2000, Math.min(12000, scaled));
  })();
  const parsedCustomVideoKbps = Number(videoBitrateKbps);
  const effectiveVideoKbps =
    !isLosslessOutput && Number.isFinite(parsedCustomVideoKbps) && parsedCustomVideoKbps > 0
      ? Math.round(parsedCustomVideoKbps)
      : presetVideoKbps;
  const effectiveAudioKbps = audioBitrateKbps > 0 ? audioBitrateKbps : 192;
  const estimatedOutputMB =
    expectedRuntimeSec > 0 && !isLosslessOutput
      ? (((effectiveVideoKbps + effectiveAudioKbps) * 1000) / 8) * expectedRuntimeSec / (1024 * 1024)
      : 0;
  const formatSizeMb = (mb: number) =>
    mb >= 1024 ? `${(mb / 1024).toFixed(2)} GB (${Math.round(mb).toLocaleString()} MB)` : `${Math.round(mb).toLocaleString()} MB`;
  const applyTargetSizeMb = (rawVal: string) => {
    setTargetSizeMbInput(rawVal);
    const mb = Number(rawVal);
    if (!Number.isFinite(mb) || mb <= 0 || expectedRuntimeSec <= 0 || isLosslessOutput) {
      if (rawVal.trim() === '') setVideoBitrateKbps('');
      return;
    }
    const totalKbps = (mb * 1024 * 1024 * 8) / (expectedRuntimeSec * 1000);
    const vKbps = Math.max(250, Math.min(100000, Math.round((totalKbps - effectiveAudioKbps) / 50) * 50));
    setVideoBitrateKbps(String(vKbps));
  };

  const saveCurrentBreak = async () => {
    if (!group || !activeBreak) return;
    if (draftEnd <= draftStart + 0.5) {
      setBusyMsg('End time must be at least 0.5 seconds after Start time.');
      return;
    }
    setBusyMsg(`Saving Break #${selectedBreakIdx + 1}...`);
    try {
      const r = await fetch(`/api/groups/${encodeURIComponent(group.group_id)}/commercials/${encodeURIComponent(activeBreak.id)}`, {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          start_sec: Number(draftStart.toFixed(3)),
          end_sec: Number(draftEnd.toFixed(3)),
          note: 'Updated in interactive cut editor',
        }),
      });
      if (!r.ok) {
        const txt = await r.text().catch(() => '');
        setBusyMsg(`Failed to save cut (HTTP ${r.status}): ${txt.slice(0, 200)}`);
        return;
      }
      await fetchGroupDetail(group.group_id);
      setBusyMsg(`Saved Break #${selectedBreakIdx + 1}: ${fmtTime(draftStart)} → ${fmtTime(draftEnd)}`);
      setTimeout(() => setBusyMsg((prev) => (prev?.startsWith('Saved Break #') ? null : prev)), 3000);
    } catch (e: unknown) {
      setBusyMsg(`Failed to save cut: ${e instanceof Error ? e.message : String(e)}`);
    }
  };

  const toggleCutsReviewed = async () => {
    if (!group) return;
    const reviewed = !v0?.cuts_reviewed_at;
    if (
      reviewed &&
      activeBreak &&
      (Math.abs(draftStart - activeBreak.start_sec) > 0.05 || Math.abs(draftEnd - activeBreak.end_sec) > 0.05)
    ) {
      await saveCurrentBreak();
    }
    try {
      const r = await fetch(`/api/groups/${encodeURIComponent(group.group_id)}/review-cuts`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ reviewed }),
      });
      if (!r.ok) {
        setBusyMsg(`Could not save the reviewed mark (HTTP ${r.status}).`);
        return;
      }
      await fetchGroupDetail(group.group_id);
    } catch (e: unknown) {
      setBusyMsg(`Could not save the reviewed mark: ${e instanceof Error ? e.message : String(e)}`);
    }
  };

  const addNewBreak = async () => {
    if (!group) return;
    const s = Math.max(10, Math.min(durationSec - 120, scrubTs ?? activePreviewTs ?? 300));
    await addBreakAt(s);
  };

  const addBreakAt = async (startTs: number) => {
    if (!group) return;
    const s = Math.max(0, Math.min(Math.max(0, durationSec - 15), Number(startTs.toFixed(2))));
    const e = Math.min(durationSec, Number((s + 180).toFixed(2)));
    await fetch(`/api/groups/${encodeURIComponent(group.group_id)}/commercials`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ start_sec: s, end_sec: Math.max(s + 5, e) }),
    });
    await fetchGroupDetail(group.group_id);
    setBusyMsg(`Added commercial break at ${fmtTime(s)} → ${fmtTime(Math.max(s + 5, e))}`);
    setTimeout(() => setBusyMsg((prev) => (prev?.startsWith('Added commercial break') ? null : prev)), 3000);
  };

  const removeBreakById = async (breakId: string) => {
    if (!group) return;
    await fetch(`/api/groups/${encodeURIComponent(group.group_id)}/commercials/${encodeURIComponent(breakId)}`, {
      method: 'DELETE',
    });
    setSelectedBreakIdx(0);
    await fetchGroupDetail(group.group_id);
  };

  const removeActiveBreak = async () => {
    if (!group || !activeBreak) return;
    await removeBreakById(activeBreak.id);
  };

  const timelineTsFromEvent = (clientX: number): number => {
    const el = timelineRef.current;
    if (!el) return 0;
    const rect = el.getBoundingClientRect();
    const frac = Math.max(0, Math.min(1, (clientX - rect.left) / Math.max(1, rect.width)));
    return Number((frac * durationSec).toFixed(2));
  };

  useEffect(() => {
    if (!timelineMenu) return;
    const close = () => setTimelineMenu(null);
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setTimelineMenu(null);
    };
    window.addEventListener('click', close);
    window.addEventListener('keydown', onKey);
    return () => {
      window.removeEventListener('click', close);
      window.removeEventListener('keydown', onKey);
    };
  }, [timelineMenu]);

  const runDiagnostics = async () => {
    if (!group || diagLoading || !sourceAvailable) return;
    setDiagLoading(true);
    setBusyMsg('Running GPU VRAM Diagnostics (Syntax, Dropouts, Multi-BUG & Fingerprint)...');
    try {
      const r = await fetch(`/api/groups/${encodeURIComponent(group.group_id)}/run-diagnostics`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(diagOpts),
      });
      if (!r.ok) {
        const txt = await r.text().catch(() => '');
        setBusyMsg(`Diagnostics failed (HTTP ${r.status}): ${txt.slice(0, 200)}`);
        return;
      }
      const d = await r.json();
      setDiagData(d);
      setBusyMsg(`Diagnostics complete in ${d.elapsed_sec}s (saved to DB & JSON sidecars).`);
      setTimeout(() => setBusyMsg((prev) => (prev?.startsWith('Diagnostics complete') ? null : prev)), 5000);
    } catch (e: unknown) {
      setBusyMsg(`Diagnostics failed: ${e instanceof Error ? e.message : String(e)}`);
    } finally {
      setDiagLoading(false);
    }
  };

  const reviewBug = async (bugId: string, reviewStatus: 'approved' | 'rejected') => {
    if (!group) return;
    const r = await fetch(`/api/groups/${encodeURIComponent(group.group_id)}/bugs/${encodeURIComponent(bugId)}`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ review_status: reviewStatus, reviewed_by: 'human' }),
    });
    if (r.ok) {
      const dr = await fetch(`/api/groups/${encodeURIComponent(group.group_id)}/diagnostics`);
      if (dr.ok) setDiagData(await dr.json());
    }
  };

  const indexVerifiedCommercials = async () => {
    if (!group || adFpIndexing) return;
    setAdFpIndexing(true);
    setBusyMsg('Segmenting verified commercial breaks into 10/15/30/60s spots & indexing audio fingerprints...');
    try {
      const r = await fetch(
        `/api/groups/${encodeURIComponent(group.group_id)}/index-commercial-fingerprints`,
        { method: 'POST' },
      );
      if (!r.ok) {
        const txt = await r.text();
        setBusyMsg(`Ad audio indexing failed (HTTP ${r.status}): ${txt.slice(0, 200)}`);
        return;
      }
      const d = await r.json();
      if (d?.db_stats) setAdFpStats(d.db_stats);
      else await fetchAdFpStats();
      setBusyMsg(
        `Indexed ${d.new_spots_added ?? 0} new ad spots (${d.deduplicated_spots ?? 0} already known) from ${d.breaks_indexed ?? 0} verified breaks · DB total: ${d.db_stats?.total_spots ?? '?'} spots.`,
      );
    } catch (e) {
      setBusyMsg(`Ad audio indexing failed: ${e instanceof Error ? e.message : String(e)}`);
    } finally {
      setAdFpIndexing(false);
    }
  };

  const exportAdFpPack = () => {
    window.location.href = '/api/commercial-fingerprints/export?compress=true';
    setBusyMsg(`Exporting portable commercial fingerprint pack (${adFpStats?.total_spots ?? 0} spots)...`);
  };

  const importAdFpPack = async (file: File) => {
    if (adFpIndexing) return;
    setAdFpIndexing(true);
    setBusyMsg(`Importing portable commercial fingerprint pack (${file.name})...`);
    try {
      const buf = await file.arrayBuffer();
      const r = await fetch(
        `/api/commercial-fingerprints/import?source_tag=${encodeURIComponent(file.name.slice(0, 48))}`,
        {
          method: 'POST',
          headers: { 'Content-Type': 'application/octet-stream' },
          body: buf,
        },
      );
      if (!r.ok) {
        const txt = await r.text();
        setBusyMsg(`Import failed (HTTP ${r.status}): ${txt.slice(0, 200)}`);
        return;
      }
      const d = await r.json();
      if (d?.db_stats) setAdFpStats(d.db_stats);
      else await fetchAdFpStats();
      setBusyMsg(
        `Imported ${d.imported_new ?? 0} new ad spots (${d.deduplicated ?? 0} already known, ${d.skipped ?? 0} skipped) · DB total: ${d.db_stats?.total_spots ?? '?'} spots.`,
      );
    } catch (e) {
      setBusyMsg(`Import failed: ${e instanceof Error ? e.message : String(e)}`);
    } finally {
      setAdFpIndexing(false);
      if (adFpImportInputRef.current) adFpImportInputRef.current.value = '';
    }
  };

  const buildParallelDetectorSpecs = () => {
    const sigSpecs = [
      { id: 'bug_scanner', version: 'latest' },
      { id: 'ad_black_fade', version: '2.0.0' },
      { id: 'ad_audio_silence_ch', version: '2.0.0' },
      { id: 'ad_logo', version: '2.0.0' },
      { id: 'ad_aspect_cc', version: '1.0.0' },
      { id: 'ad_scene_cadence', version: '1.0.0' },
    ];
    const breakSpecs = selectedBreakDetectors.map((id) => ({ id, version: 'latest' }));
    return [...sigSpecs, ...breakSpecs];
  };

  const runCommercialRecheck = async (replaceCuts = false) => {
    if (!group || recheckLoading) return;
    setRecheckLoading(true);
    setBusyMsg(
      replaceCuts
        ? `Running parallel detectors (${selectedBreakDetectors.join(' || ')}) & replacing cuts...`
        : `Running parallel detectors (${selectedBreakDetectors.join(' || ')}) & validating saved cuts...`
    );
    try {
      const r = await fetch(`/api/groups/${encodeURIComponent(group.group_id)}/recheck-commercials`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          replace_cuts: replaceCuts,
          detector_specs: buildParallelDetectorSpecs(),
          resolver_id: 'ad_resolver',
          resolver_version: selectedResolverVer,
          parallel: true,
        }),
      });
      if (!r.ok) {
        const txt = await r.text().catch(() => '');
        setBusyMsg(`Commercial recheck failed (HTTP ${r.status}): ${txt.slice(0, 200)}`);
        return;
      }
      const data: CommercialRecheckReport = await r.json();
      setRecheckReport(data);
      if (Array.isArray(data.pending_candidates)) setPendingCandidates(data.pending_candidates);
      await fetchGroupDetail(group.group_id);
      setBusyMsg(data.summary.headline);
      setTimeout(() => setBusyMsg((prev) => (prev === data.summary.headline ? null : prev)), 5000);
    } catch (e: unknown) {
      setBusyMsg(`Commercial recheck failed: ${e instanceof Error ? e.message : String(e)}`);
    } finally {
      setRecheckLoading(false);
    }
  };

  const reAdjudicateInstant = async (applyCuts = true) => {
    if (!group || reResolveLoading) return;
    setReResolveLoading(true);
    setBusyMsg(`Re-adjudicating persisted reports with ad_resolver@${selectedResolverVer} (no video rescan)...`);
    try {
      const r = await fetch(`/api/groups/${encodeURIComponent(group.group_id)}/re-resolve`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          detectors: selectedBreakDetectors,
          resolver_id: 'ad_resolver',
          resolver_version: selectedResolverVer,
          apply_cuts: applyCuts,
        }),
      });
      if (!r.ok) {
        const txt = await r.text().catch(() => '');
        setBusyMsg(`Instant re-adjudication failed (HTTP ${r.status}): ${txt.slice(0, 200)}`);
        return;
      }
      const d = await r.json();
      if (Array.isArray(d.pending_candidates)) setPendingCandidates(d.pending_candidates);
      await fetchGroupDetail(group.group_id);
      const cnt = (d.commercials || []).length;
      const rej = d.resolver_meta?.rejected_false_positives ?? 0;
      setBusyMsg(`Adjudicated ${cnt} breaks via ad_resolver@${selectedResolverVer} (${rej} false positives rejected, 0s video decode).`);
    } catch (e: unknown) {
      setBusyMsg(`Re-adjudication failed: ${e instanceof Error ? e.message : String(e)}`);
    } finally {
      setReResolveLoading(false);
    }
  };

  const adjudicateBreak = async (
    action: 'accept_proposal' | 'accept_candidate' | 'reject' | 'manual',
    payload: { break_id?: string; detector?: string; start_sec?: number; end_sec?: number }
  ) => {
    if (!group) return;
    setBusyMsg(`Applying human adjudication (${action})...`);
    try {
      const r = await fetch(`/api/groups/${encodeURIComponent(group.group_id)}/adjudicate-break`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ action, ...payload }),
      });
      if (!r.ok) {
        const txt = await r.text().catch(() => '');
        setBusyMsg(`Adjudication failed (HTTP ${r.status}): ${txt.slice(0, 200)}`);
        return;
      }
      if (action === 'accept_candidate' && payload.start_sec != null) {
        setPendingCandidates((prev) => prev.filter((c) => Math.abs(c.start_sec - payload.start_sec!) > 1.0));
      }
      await fetchGroupDetail(group.group_id);
      setBusyMsg('Human adjudication saved — detector weights updated & verified fingerprints indexing.');
      setTimeout(() => setBusyMsg((prev) => (prev?.startsWith('Human adjudication') ? null : prev)), 4000);
    } catch (e: unknown) {
      setBusyMsg(`Adjudication failed: ${e instanceof Error ? e.message : String(e)}`);
    }
  };

  const addDetectedBreak = async (startSec: number, endSec: number) => {
    if (!group) return;
    await fetch(`/api/groups/${encodeURIComponent(group.group_id)}/commercials`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        start_sec: Number(startSec.toFixed(3)),
        end_sec: Number(endSec.toFixed(3)),
        note: 'Added from GPU commercial recheck',
      }),
    });
    await fetchGroupDetail(group.group_id);
    setRecheckReport((prev) =>
      prev
        ? {
            ...prev,
            missed_breaks: prev.missed_breaks.filter(
              (m) => Math.abs(m.start_sec - startSec) > 0.5 || Math.abs(m.end_sec - endSec) > 0.5
            ),
          }
        : null
    );
  };

  const snapCutToDetected = async (cutId: string, startSec: number, endSec: number) => {
    if (!group) return;
    await fetch(`/api/groups/${encodeURIComponent(group.group_id)}/commercials/${encodeURIComponent(cutId)}`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        start_sec: Number(startSec.toFixed(3)),
        end_sec: Number(endSec.toFixed(3)),
        note: 'Snapped to GPU recheck boundaries',
      }),
    });
    await fetchGroupDetail(group.group_id);
    setRecheckReport((prev) =>
      prev
        ? {
            ...prev,
            saved_cut_reports: prev.saved_cut_reports.map((rep) =>
              rep.id === cutId
                ? {
                    ...rep,
                    start_sec: startSec,
                    end_sec: endSec,
                    status: 'confirmed',
                    explanation: 'Snapped to GPU-detected commercial boundaries.',
                  }
                : rep
            ),
          }
        : null
    );
  };

  const isSingleFile = !group?.batch_mode || group.batch_mode === 'single';
  const sourceAvailable = group?.source_available !== false;
  const masterAvailable = group?.master_available !== false;
  const abCompleted = Boolean(labData || chainEvalRes || group?.processing_lab_done);
  const abRequiredAndMissing = isSingleFile && !abCompleted && !skipAbOverride;

  const continueToProcessingLab = async () => {
    if (!group) return;
    if (activeBreak) {
      await saveCurrentBreak();
    }
    setTab('processing');
    if (!labData && !labLoading) {
      await runProcessingLab();
    }
  };

  const reprocessGroup = async (gid: string, fresh = false) => {
    setBusyMsg(fresh ? 'Starting fresh reprocess...' : 'Resuming / retrying job...');
    try {
      const r = await fetch(`/api/groups/${encodeURIComponent(gid)}/resume`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ assembly_mode: 'edl_direct_render', fresh }),
      });
      if (!r.ok) {
        const txt = await r.text();
        setBusyMsg(`Failed to reprocess: ${txt}`);
        return;
      }
      await fetchGroupDetail(gid);
      await fetchGroups();
      setBusyMsg(null);
    } catch (e: unknown) {
      setBusyMsg(`Failed to reprocess: ${e instanceof Error ? e.message : String(e)}`);
    }
  };

  const releaseForAutoRemaster = async () => {
    if (!group) return;
    if (!sourceAvailable) {
      setBusyMsg('Source video is no longer available in server memory or on disk. Re-open or re-stream the file first.');
      return;
    }
    if (abRequiredAndMissing) {
      setBusyMsg('A/B Processing Lab test is required for single-file mastering. Redirecting to Tab 2...');
      setTab('processing');
      return;
    }
    setBusyMsg('Starting GPU VRAM Remaster & Auto Lip-Sync...');
    try {
      await fetch(`/api/groups/${group.group_id}/select-method`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ plugin_chain: pluginChain }),
      });
      const parsedVideoKbps = Number(videoBitrateKbps);
      const r = await fetch(`/api/groups/${group.group_id}/build-master`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          assembly_mode: 'edl_direct_render',
          output_codec: outputCodec,
          output_container: outputContainer,
          output_quality: outputCodec === 'h264_nvenc_lossless' ? 'lossless' : outputQuality,
          video_bitrate_kbps:
            outputCodec === 'h264_nvenc_lossless' || !Number.isFinite(parsedVideoKbps) || parsedVideoKbps <= 0
              ? 0
              : Math.round(parsedVideoKbps),
          audio_bitrate_kbps: audioBitrateKbps,
        }),
      });
      if (!r.ok) {
        const txt = await r.text();
        setBusyMsg(`Failed to start mastering: ${txt}`);
        return;
      }
      setTab('output');
      await fetchGroupDetail(group.group_id);
      setBusyMsg(null);
    } catch (e: unknown) {
      setBusyMsg(`Failed to start mastering: ${e instanceof Error ? e.message : String(e)}`);
    }
  };

  const runPluginChainEval = async (overrideSampleSec?: number) => {
    if (!group || !chainValidation.valid) return;
    const sampleSecNum =
      typeof overrideSampleSec === 'number' && Number.isFinite(overrideSampleSec)
        ? Math.max(0, Math.round(overrideSampleSec * 10) / 10)
        : Number(labSampleSec) || 120;
    if (typeof overrideSampleSec === 'number' && Number.isFinite(overrideSampleSec)) {
      setLabSampleSec(String(sampleSecNum));
    }
    setChainEvalLoading(true);
    setBusyMsg(null);
    try {
      const r = await fetch('/api/lab/evaluate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          group_id: group.group_id,
          sample_sec: sampleSecNum,
          clip_duration_sec: 3.0,
          plugin_chain: pluginChain,
          passthrough: pluginChain.length === 0,
          bitrate_kbps: 14000,
          gpu_id: 0,
        }),
      });
      if (!r.ok) {
        const txt = await r.text();
        setBusyMsg(`Plugin chain evaluation failed: ${txt}`);
      } else {
        const res = await r.json();
        setChainEvalRes(res);
        setLabTapA(0);
        setLabTapB(-1);
        setLabFrameIdx(0);
        // Also persist the tested chain as the group's processing choice
        await fetch(`/api/groups/${group.group_id}/select-method`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ plugin_chain: pluginChain }),
        });
        await fetchGroupDetail(group.group_id);
      }
    } catch (e: unknown) {
      setBusyMsg(`Plugin chain evaluation failed: ${e instanceof Error ? e.message : String(e)}`);
    } finally {
      setChainEvalLoading(false);
    }
  };

  const jumpToBugOrBannerInLab = (targetSec: number) => {
    const clamped = Math.max(0, Math.min(durationSec > 5 ? durationSec - 3.5 : targetSec, Math.round(targetSec * 10) / 10));
    setLabSampleSec(String(clamped));
    setTab('processing');
    if (sourceAvailable && chainValidation.valid) {
      void runPluginChainEval(clamped);
    }
  };

  const runProcessingLab = async () => {
    if (!group) return;
    setLabLoading(true);
    setBusyMsg(null);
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
      } else {
        const errText = await r.text().catch(() => '');
        setBusyMsg(`A/B Processing Lab failed (HTTP ${r.status}): ${errText.slice(0, 240)}`);
      }
    } catch (e: unknown) {
      setBusyMsg(`A/B Processing Lab failed: ${e instanceof Error ? e.message : String(e)}`);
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

  const stopBatch = async (batchId: string) => {
    await fetch(`/api/batches/${encodeURIComponent(batchId)}/cancel`, { method: 'POST' });
    await fetchGroups();
    if (selectedId) await fetchGroupDetail(selectedId);
  };

  const deleteBatch = async (batchId: string, memberIds: string[]) => {
    await fetch(`/api/batches/${encodeURIComponent(batchId)}`, { method: 'DELETE' });
    if (memberIds.includes(selectedId)) {
      setSelectedId('');
      setGroup(null);
    }
    await fetchGroups();
  };

  // Everything is a batch; single files are simply a batch of 1
  const batches = (() => {
    const map = new Map<string, { batchId: string; label: string; mode: string; items: GroupSummary[] }>();
    for (const g of groups) {
      const bid = g.batch_id || g.group_id;
      let entry = map.get(bid);
      if (!entry) {
        entry = {
          batchId: bid,
          label: g.batch_label || g.title,
          mode: g.batch_mode || 'single',
          items: [],
        };
        map.set(bid, entry);
      }
      entry.items.push(g);
    }
    const list = Array.from(map.values());
    for (const b of list) {
      b.items.sort((a, c) => (a.batch_index || 0) - (c.batch_index || 0));
    }
    return list;
  })();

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
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 6 }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
            <Zap size={18} color="#38bdf8" />
            <span style={{ fontWeight: 800, fontSize: 15, letterSpacing: 0.4 }}>VidClean v2</span>
          </div>
          <button
            type="button"
            className="mono"
            title="Release all GPU VRAM buffers (ingested videos, rendered streams, Lab eval sessions)"
            onClick={async () => {
              setBusyMsg('Releasing GPU VRAM...');
              try {
                const r = await fetch('/api/system/release-vram', { method: 'POST' });
                if (r.ok) {
                  setBusyMsg('All GPU VRAM released.');
                  setTimeout(() => setBusyMsg(''), 2500);
                } else {
                  setBusyMsg('Failed to release VRAM.');
                }
              } catch {
                setBusyMsg('Failed to release VRAM.');
              }
            }}
            style={{
              fontSize: 10,
              color: '#38bdf8',
              background: 'rgba(56,189,248,0.12)',
              border: '1px solid rgba(56,189,248,0.3)',
              padding: '3px 7px',
              borderRadius: 4,
              cursor: 'pointer',
            }}
          >
            Release VRAM
          </button>
        </div>

        <button
          className="btn btn-primary"
          onClick={() => setAddOpen(true)}
          style={{ width: '100%', display: 'flex', alignItems: 'center', justifyContent: 'center', gap: 8 }}
        >
          <Plus size={15} /> Add File(s) / Batch
        </button>

        <div style={{ fontSize: 11, textTransform: 'uppercase', color: '#64748b', letterSpacing: 0.8, marginTop: 4 }}>
          Batches ({batches.length}) · {groups.length} file{groups.length === 1 ? '' : 's'}
        </div>

        <div style={{ flex: 1, overflowY: 'auto', display: 'flex', flexDirection: 'column', gap: 8 }}>
          {batches.map((b) => {
            const isMulti = b.items.length > 1;
            const activeStatuses = new Set(['QUEUED', 'SCANNING', 'AI_JUDGING', 'ALIGNED', 'ASSEMBLING', 'REMAPPING', 'RENDERING', 'LIPSYNC_CHECK']);
            const batchRunning = b.items.some((it) => activeStatuses.has(it.status));
            const doneCount = b.items.filter((it) => it.status === 'COMPLETED' || it.status === 'READY_FOR_SIGNOFF').length;
            const memberIds = b.items.map((it) => it.group_id);

            if (!isMulti) {
              const g = b.items[0];
              const active = g.group_id === selectedId;
              return (
                <div
                  key={b.batchId}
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
                    <div style={{ display: 'flex', alignItems: 'center', gap: 2, flexShrink: 0 }}>
                      {batchRunning && (
                        <button
                          className="btn btn-ghost"
                          title="Stop processing"
                          onClick={(e) => {
                            e.stopPropagation();
                            stopBatch(b.batchId);
                          }}
                          style={{ padding: 3 }}
                        >
                          <Square size={11} color="#f87171" />
                        </button>
                      )}
                      <button
                        className="btn btn-ghost"
                        title="Remove from queue (preserves source files)"
                        onClick={(e) => {
                          e.stopPropagation();
                          deleteBatch(b.batchId, memberIds);
                        }}
                        style={{ padding: 3 }}
                      >
                        <Trash2 size={12} color="#94a3b8" />
                      </button>
                    </div>
                  </div>
                  <div style={{ display: 'flex', justifyContent: 'space-between', marginTop: 4, fontSize: 11, color: '#94a3b8' }}>
                    <span>
                      {g.status}
                      {g.source_available === false && (
                        <span style={{ marginLeft: 5, fontSize: 9.5, color: '#fbbf24', padding: '0 4px', borderRadius: 3, background: 'rgba(245,158,11,0.16)' }}>
                          FREED
                        </span>
                      )}
                    </span>
                    <span className="mono">{Math.round(g.progress_pct || 0)}%</span>
                  </div>
                </div>
              );
            }

            // Multi-file Batch Card (cancel or remove entire batch in 1 click)
            const containsSelected = memberIds.includes(selectedId);
            return (
              <div
                key={b.batchId}
                style={{
                  borderRadius: 9,
                  background: containsSelected ? 'rgba(56, 189, 248, 0.08)' : 'rgba(15, 23, 42, 0.62)',
                  border: containsSelected ? '1px solid rgba(56,189,248,0.42)' : '1px solid rgba(168,85,247,0.28)',
                  overflow: 'hidden',
                }}
              >
                <div
                  style={{
                    padding: '8px 10px',
                    background: 'rgba(15, 23, 42, 0.85)',
                    borderBottom: '1px solid rgba(148,163,184,0.12)',
                    display: 'flex',
                    justifyContent: 'space-between',
                    alignItems: 'center',
                    gap: 6,
                  }}
                >
                  <div style={{ minWidth: 0 }}>
                    <div style={{ display: 'flex', alignItems: 'center', gap: 5 }}>
                      <Layers size={12} color={b.mode === 'auto_conservative' ? '#34d399' : '#c084fc'} />
                      <span style={{ fontSize: 12, fontWeight: 700, color: '#f8fafc', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                        {b.label}
                      </span>
                    </div>
                    <div className="mono" style={{ fontSize: 10, color: '#94a3b8', marginTop: 2 }}>
                      {b.mode === 'auto_conservative' ? 'AUTO' : 'REVIEW'} · {doneCount}/{b.items.length} done
                    </div>
                  </div>
                  <div style={{ display: 'flex', alignItems: 'center', gap: 3, flexShrink: 0 }}>
                    {batchRunning && (
                      <button
                        className="btn btn-ghost"
                        title="Stop entire batch"
                        onClick={() => stopBatch(b.batchId)}
                        style={{ padding: '3px 5px', fontSize: 10, color: '#fca5a5', borderColor: 'rgba(239,68,68,0.4)' }}
                      >
                        <Square size={10} /> Stop
                      </button>
                    )}
                    <button
                      className="btn btn-ghost"
                      title="Remove entire batch (preserves source video files)"
                      onClick={() => deleteBatch(b.batchId, memberIds)}
                      style={{ padding: 4 }}
                    >
                      <Trash2 size={12} color="#f87171" />
                    </button>
                  </div>
                </div>
                <div style={{ display: 'flex', flexDirection: 'column', gap: 2, padding: 5 }}>
                  {b.items.map((g) => {
                    const active = g.group_id === selectedId;
                    return (
                      <div
                        key={g.group_id}
                        onClick={() => setSelectedId(g.group_id)}
                        style={{
                          padding: '6px 8px',
                          borderRadius: 6,
                          cursor: 'pointer',
                          background: active ? 'rgba(56, 189, 248, 0.18)' : 'transparent',
                          border: active ? '1px solid rgba(56,189,248,0.45)' : '1px solid transparent',
                        }}
                      >
                        <div style={{ fontSize: 11.5, fontWeight: active ? 700 : 500, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                          {g.title}
                        </div>
                        <div style={{ display: 'flex', justifyContent: 'space-between', marginTop: 2, fontSize: 10, color: '#94a3b8' }}>
                          <span>{g.status}</span>
                          <span className="mono">{Math.round(g.progress_pct || 0)}%</span>
                        </div>
                      </div>
                    );
                  })}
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
                    ['diagnostics', '2. Diagnostics & BUGs', Activity],
                    ['processing', '3. Processing Lab (A/B)', Sliders],
                    ['output', '4. Remaster & Output', Cpu],
                    ['lipsync', '5. Lip-Sync Report', AudioWaveform],
                    ['ad_archive', '6. Ad Archive', FileText],
                    ['inspector', '7. DB Inspector', Database],
                    ['ai_training', '8. AI Training', Layers],
                  ] as const
                ).map(([id, label, Icon]) => {
                  const lockedByScan = isScanning && id !== 'commercials' && id !== 'ad_archive' && id !== 'inspector' && id !== 'ai_training';
                  return (
                    <button
                      key={id}
                      disabled={lockedByScan}
                      title={lockedByScan ? 'Available after GPU scan & commercial detection completes' : undefined}
                      onClick={() => {
                        if (lockedByScan) return;
                        setTab(id);
                        if (id === 'diagnostics' && group?.group_id) {
                          fetch(`/api/groups/${encodeURIComponent(group.group_id)}/diagnostics`)
                            .then((r) => (r.ok ? r.json() : null))
                            .then((d) => {
                              if (d) setDiagData(d);
                            })
                            .catch(() => {});
                        }
                      }}
                      style={{
                        display: 'flex',
                        alignItems: 'center',
                        gap: 7,
                        padding: '8px 14px',
                        borderRadius: 8,
                        cursor: lockedByScan ? 'not-allowed' : 'pointer',
                        opacity: lockedByScan ? 0.45 : 1,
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
                  );
                })}
              </div>
            </div>

            {!sourceAvailable && (
              <div style={{ padding: '9px 14px', borderRadius: 8, background: 'rgba(245,158,11,0.12)', border: '1px solid rgba(245,158,11,0.45)', color: '#fde68a', fontSize: 12.5, display: 'flex', alignItems: 'center', gap: 8 }}>
                <AlertTriangle size={15} color="#fbbf24" style={{ flexShrink: 0 }} />
                <span>
                  Source video is no longer available in server memory or on disk (memory-backed streams are automatically freed when a new batch starts). Actions requiring the source file are disabled until re-opened or re-streamed.
                </span>
              </div>
            )}

            {group.last_error && (
              <div style={{ padding: '10px 14px', borderRadius: 8, background: 'rgba(239,68,68,0.16)', border: '1px solid rgba(239,68,68,0.45)', color: '#fca5a5', fontSize: 13, display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 12, flexWrap: 'wrap' }}>
                <div>
                  <strong>Processing Error:</strong> {group.last_error}
                </div>
                {sourceAvailable && !isProcessing && (
                  <div style={{ display: 'flex', gap: 8 }}>
                    <button
                      type="button"
                      className="btn btn-primary"
                      onClick={() => reprocessGroup(group.group_id, false)}
                      style={{ fontSize: 12, padding: '5px 10px', display: 'inline-flex', alignItems: 'center', gap: 5 }}
                    >
                      <RefreshCw size={12} /> Resume / Retry
                    </button>
                    <button
                      type="button"
                      className="btn btn-ghost"
                      onClick={() => reprocessGroup(group.group_id, true)}
                      style={{ fontSize: 12, padding: '5px 10px', borderColor: 'rgba(148,163,184,0.4)', color: '#e2e8f0' }}
                    >
                      Fresh Re-scan
                    </button>
                  </div>
                )}
              </div>
            )}

            {!group.last_error && !isProcessing && sourceAvailable && ['CANCELLED', 'NEEDS_REVIEW', 'READY_FOR_SIGNOFF', 'COMPLETE', 'AWAITING_CUT_REVIEW'].includes(group.status) && (
              <div style={{ display: 'flex', justifyContent: 'flex-end', gap: 8, marginTop: -4 }}>
                <button
                  type="button"
                  className="btn btn-ghost"
                  onClick={() => reprocessGroup(group.group_id, true)}
                  title="Re-run Stage 1 & commercial detection from scratch without reloading the file"
                  style={{ fontSize: 11.5, padding: '4px 10px', borderColor: 'rgba(56,189,248,0.35)', color: '#7dd3fc', display: 'inline-flex', alignItems: 'center', gap: 5 }}
                >
                  <RefreshCw size={11} /> Reprocess File
                </button>
              </div>
            )}

            {/* Fixed non-layout-shifting status toast (zero CLS) */}
            {busyMsg && (
              <div
                role="status"
                aria-live="polite"
                style={{
                  position: 'fixed',
                  bottom: 20,
                  right: 24,
                  zIndex: 2500,
                  maxWidth: 460,
                  padding: '10px 14px',
                  borderRadius: 10,
                  background: 'rgba(15, 23, 42, 0.94)',
                  border: '1px solid rgba(56, 189, 248, 0.55)',
                  boxShadow: '0 10px 28px rgba(0, 0, 0, 0.55)',
                  color: '#7dd3fc',
                  fontSize: 12.5,
                  fontWeight: 500,
                  pointerEvents: 'none',
                }}
              >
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
                {/* Runtime & Cut Summary Bar */}
                <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: 12 }}>
                  <div className="card" style={{ padding: '10px 14px' }}>
                    <div style={{ fontSize: 11, color: '#94a3b8' }}>Original Runtime</div>
                    <div className="mono" style={{ fontSize: 17, fontWeight: 700, marginTop: 2 }}>{fmtTime(durationSec)}</div>
                  </div>
                  <div className="card" style={{ padding: '10px 14px', borderColor: 'rgba(239,68,68,0.35)' }}>
                    <div style={{ fontSize: 11, color: '#fca5a5' }}>Commercial Time Removed ({commercials.length} breaks)</div>
                    <div className="mono" style={{ fontSize: 17, fontWeight: 700, color: '#f87171', marginTop: 2 }}>
                      −{fmtTime(totalRemovedSec)}
                    </div>
                  </div>
                  <div className="card" style={{ padding: '10px 14px', borderColor: 'rgba(16,185,129,0.4)' }}>
                    <div style={{ fontSize: 11, color: '#6ee7b7' }}>Expected Clean Output Runtime</div>
                    <div className="mono" style={{ fontSize: 17, fontWeight: 700, color: '#34d399', marginTop: 2 }}>
                      {fmtTime(expectedRuntimeSec)}
                    </div>
                  </div>
                </div>

                {/* Interactive Mouse Timeline */}
                <div className="card" style={{ padding: 16 }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 10 }}>
                    <div style={{ fontWeight: 700, fontSize: 14 }}>
                      Interactive Commercial Timeline — Left-click to preview · Right-click for menu (Add / Move / Remove) · Drag edges
                    </div>
                    <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
                      <button
                        className="btn btn-ghost"
                        onClick={indexVerifiedCommercials}
                        disabled={adFpIndexing || !sourceAvailable || commercials.length === 0}
                        title={
                          !sourceAvailable
                            ? 'Source video is no longer available'
                            : commercials.length === 0
                              ? 'Add or verify at least one commercial break first'
                              : `Segment verified commercial breaks into individual spots (10/15/30/60s) and store start/end audio fingerprints (DB: ${adFpStats?.total_spots ?? 0} spots, ${adFpStats?.total_matches ?? 0} matches)`
                        }
                        style={{ display: 'flex', alignItems: 'center', gap: 5, fontSize: 12, borderColor: 'rgba(167,139,250,0.45)', color: '#c4b5fd' }}
                      >
                        {adFpIndexing ? <Loader2 size={13} className="spin" /> : <AudioWaveform size={13} />}
                        {adFpIndexing
                          ? 'Indexing Ads...'
                          : `Index Verified Cuts (DB: ${adFpStats?.total_spots ?? 0})`}
                      </button>
                      <button
                        className="btn btn-ghost"
                        onClick={exportAdFpPack}
                        disabled={adFpIndexing || !adFpStats || adFpStats.total_spots === 0}
                        title="Export portable, privacy-preserving .vidclean-ads.json.gz commercial fingerprint pack"
                        style={{ display: 'flex', alignItems: 'center', gap: 4, fontSize: 12, borderColor: 'rgba(167,139,250,0.35)', color: '#c4b5fd' }}
                      >
                        <Download size={13} /> Export DB
                      </button>
                      <button
                        className="btn btn-ghost"
                        onClick={() => adFpImportInputRef.current?.click()}
                        disabled={adFpIndexing}
                        title="Import and merge a portable .vidclean-ads.json.gz or .json commercial fingerprint pack"
                        style={{ display: 'flex', alignItems: 'center', gap: 4, fontSize: 12, borderColor: 'rgba(167,139,250,0.35)', color: '#c4b5fd' }}
                      >
                        <Upload size={13} /> Import DB
                      </button>
                      <input
                        ref={adFpImportInputRef}
                        type="file"
                        accept=".gz,.json"
                        style={{ display: 'none' }}
                        onChange={(e) => {
                          const f = e.target.files?.[0];
                          if (f) importAdFpPack(f);
                        }}
                      />
                      <button
                        className="btn btn-ghost"
                        onClick={() => runCommercialRecheck(false)}
                        disabled={recheckLoading || !sourceAvailable}
                        title={
                          !sourceAvailable
                            ? 'Source video is no longer available'
                            : 'Re-run GPU VRAM commercial detection and validate your saved cuts without overwriting them'
                        }
                        style={{ display: 'flex', alignItems: 'center', gap: 5, fontSize: 12, borderColor: 'rgba(56,189,248,0.45)', color: '#7dd3fc' }}
                      >
                        {recheckLoading ? <Loader2 size={13} className="spin" /> : <RefreshCw size={13} />}
                        {recheckLoading ? 'Checking GPU...' : 'Re-run Commercial Check'}
                      </button>
                      <button
                        className="btn btn-ghost"
                        onClick={toggleCutsReviewed}
                        title={
                          v0?.cuts_reviewed_at
                            ? `Reviewed ${new Date(v0.cuts_reviewed_at).toLocaleString()}. Click to clear the mark.`
                            : 'Record that you have checked every ad cut in this file'
                        }
                        style={{ display: 'flex', alignItems: 'center', gap: 5, fontSize: 12, borderColor: 'rgba(52,211,153,0.45)', color: '#6ee7b7' }}
                      >
                        <CheckCircle2 size={13} /> {v0?.cuts_reviewed_at ? 'Cuts Reviewed' : 'Mark Cuts Reviewed'}
                      </button>
                      <button className="btn btn-ghost" onClick={addNewBreak} style={{ fontSize: 12 }}>
                        <Plus size={13} /> Add Break
                      </button>
                      {isSingleFile ? (
                        <button
                          className="btn btn-primary"
                          onClick={continueToProcessingLab}
                          style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: 12.5 }}
                        >
                          <Sliders size={13} /> Continue to 2. Processing Lab (A/B) →
                        </button>
                      ) : (
                        <button
                          className="btn btn-primary"
                          onClick={releaseForAutoRemaster}
                          style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: 12.5 }}
                        >
                          <Play size={13} /> Approve Cuts &amp; Auto-Finish (
                          {pluginChain.length > 0
                            ? pluginChain.map((s) => `${s.id}@${s.version}`).join(' → ')
                            : 'passthrough'}
                          )
                        </button>
                      )}
                    </div>
                  </div>

                  {/* Parallel Commercial Detectors & 3-Tier Adjudication Control Bar */}
                  <div
                    style={{
                      display: 'flex',
                      alignItems: 'center',
                      justifyContent: 'space-between',
                      flexWrap: 'wrap',
                      gap: 10,
                      padding: '8px 12px',
                      borderRadius: 8,
                      background: 'rgba(15,23,42,0.72)',
                      border: '1px solid rgba(56,189,248,0.25)',
                      fontSize: 12,
                    }}
                  >
                    <div style={{ display: 'flex', alignItems: 'center', gap: 10, flexWrap: 'wrap' }}>
                      <span style={{ fontWeight: 700, color: '#7dd3fc', fontSize: 11.5 }}>Parallel Detectors:</span>
                      {(() => {
                        const builtIns = [
                          { id: 'comskip_blocks', label: 'ComSkip Blocks' },
                          { id: 'ad_dp_solver', label: 'DP Signal Solver' },
                          { id: 'ad_fingerprint', label: 'Ad Fingerprints' },
                          { id: 'ad_gpu_scan', label: 'Legacy GPU Scan' },
                        ];
                        const knownIds = new Set(builtIns.map((x) => x.id));
                        const extras = comdetectPlugins
                          .filter((p) => p.kind === 'detector' && p.role === 'break_detector' && !knownIds.has(p.id))
                          .map((p) => ({ id: p.id, label: p.name || p.id }));
                        return [...builtIns, ...extras].map((d) => {
                          const on = selectedBreakDetectors.includes(d.id);
                          return (
                            <label
                              key={d.id}
                              style={{
                                display: 'inline-flex',
                                alignItems: 'center',
                                gap: 5,
                                cursor: 'pointer',
                                padding: '2px 8px',
                                borderRadius: 5,
                                background: on ? 'rgba(56,189,248,0.16)' : 'rgba(15,23,42,0.5)',
                                border: `1px solid ${on ? 'rgba(56,189,248,0.5)' : 'rgba(148,163,184,0.2)'}`,
                                color: on ? '#e0f2fe' : '#94a3b8',
                                fontSize: 11.5,
                              }}
                            >
                              <input
                                type="checkbox"
                                checked={on}
                                onChange={(e) => {
                                  if (e.target.checked) {
                                    setSelectedBreakDetectors((prev) => Array.from(new Set([...prev, d.id])));
                                  } else if (selectedBreakDetectors.length > 1) {
                                    setSelectedBreakDetectors((prev) => prev.filter((x) => x !== d.id));
                                  }
                                }}
                                style={{ accentColor: '#38bdf8' }}
                              />
                              {d.label}
                            </label>
                          );
                        });
                      })()}
                    </div>
                    <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
                      <span style={{ color: '#94a3b8', fontSize: 11.5 }}>Adjudicator:</span>
                      <select
                        value={selectedResolverVer}
                        onChange={(e) => setSelectedResolverVer(e.target.value)}
                        style={{
                          background: '#090d16',
                          color: '#e2e8f0',
                          border: '1px solid rgba(148,163,184,0.3)',
                          borderRadius: 5,
                          padding: '3px 7px',
                          fontSize: 11.5,
                        }}
                      >
                        <option value="3.0.0">ad_resolver@3.0.0 (3-Tier Adjudicator)</option>
                        <option value="2.0.0">ad_resolver@2.0.0 (ComSkip-First)</option>
                        <option value="1.0.0">ad_resolver@1.0.0 (Legacy)</option>
                      </select>
                      <button
                        className="btn btn-ghost"
                        disabled={reResolveLoading}
                        onClick={() => reAdjudicateInstant(true)}
                        title="Re-combine persisted SQLite detector reports with selected detectors & adjudicator in milliseconds (no video rescan)"
                        style={{ fontSize: 11.5, padding: '3px 9px', borderColor: 'rgba(16,185,129,0.45)', color: '#6ee7b7' }}
                      >
                        {reResolveLoading ? <Loader2 size={12} className="spin" /> : <Layers size={12} />} Re-Adjudicate (Instant)
                      </button>
                    </div>
                  </div>

                  <div
                    ref={timelineRef}
                    onClick={(ev) => {
                      if (draggingEdge) return;
                      const t = timelineTsFromEvent(ev.clientX);
                      setScrubTs(t);
                    }}
                    onContextMenu={(ev) => {
                      ev.preventDefault();
                      const t = timelineTsFromEvent(ev.clientX);
                      const hitIdx = commercials.findIndex((c, idx) => {
                        const s = idx === selectedBreakIdx ? draftStart : c.start_sec;
                        const e = idx === selectedBreakIdx ? draftEnd : c.end_sec;
                        return t >= s && t <= e;
                      });
                      setTimelineMenu({
                        x: ev.clientX,
                        y: ev.clientY,
                        ts: t,
                        hitBreakIdx: hitIdx >= 0 ? hitIdx : null,
                      });
                    }}
                    title="Left-click to preview video · Right-click to Add / Move / Remove cuts"
                    style={{
                      position: 'relative',
                      height: 48,
                      borderRadius: 8,
                      background: 'rgba(16,185,129,0.2)',
                      border: '1px solid rgba(16,185,129,0.4)',
                      userSelect: 'none',
                      overflow: 'hidden',
                      cursor: 'crosshair',
                    }}
                  >
                    {scrubTs != null && (
                      <div
                        style={{
                          position: 'absolute',
                          top: 0,
                          bottom: 0,
                          left: `${(100 * scrubTs) / Math.max(1, durationSec)}%`,
                          width: 2,
                          background: '#38bdf8',
                          boxShadow: '0 0 8px #38bdf8',
                          zIndex: 5,
                          pointerEvents: 'none',
                        }}
                      />
                    )}
                    {commercials.map((c, idx) => {
                      const isSel = idx === selectedBreakIdx;
                      const s = isSel ? draftStart : c.start_sec;
                      const e = isSel ? draftEnd : c.end_sec;
                      const leftPct = (100 * s) / Math.max(1, durationSec);
                      const widthPct = Math.max(0.6, (100 * (e - s)) / Math.max(1, durationSec));
                      return (
                        <div
                          key={c.id || idx}
                          onClick={(ev) => {
                            ev.stopPropagation();
                            setSelectedBreakIdx(idx);
                            setDraftStart(c.start_sec);
                            setDraftEnd(c.end_sec);
                            setScrubTs(timelineTsFromEvent(ev.clientX));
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

                  {/* Left-Click Live Timeline Video Preview */}
                  {scrubTs != null && (
                    <TimelineScrubPreview
                      groupId={group.group_id}
                      ts={scrubTs}
                      hasActiveBreak={Boolean(activeBreak)}
                      sourceAvailable={sourceAvailable}
                      onScrubTs={(t) => setScrubTs(t)}
                      onAddBreakHere={(t) => addBreakAt(t)}
                      onMoveStartHere={(t) => setDraftStart(Math.min(draftEnd - 1, t))}
                      onMoveEndHere={(t) => setDraftEnd(Math.max(draftStart + 1, t))}
                      onClose={() => setScrubTs(null)}
                    />
                  )}

                  {/* Right-Click Timeline Context Menu */}
                  {timelineMenu && (
                    <div
                      onClick={(e) => e.stopPropagation()}
                      style={{
                        position: 'fixed',
                        left: Math.min(window.innerWidth - 260, timelineMenu.x),
                        top: Math.min(window.innerHeight - 260, timelineMenu.y),
                        zIndex: 2000,
                        minWidth: 235,
                        borderRadius: 8,
                        background: '#0f172a',
                        border: '1px solid rgba(56, 189, 248, 0.5)',
                        boxShadow: '0 12px 30px rgba(0, 0, 0, 0.65)',
                        padding: 6,
                        display: 'flex',
                        flexDirection: 'column',
                        gap: 3,
                      }}
                    >
                      <div className="mono" style={{ fontSize: 10.5, color: '#38bdf8', padding: '4px 8px', borderBottom: '1px solid rgba(148,163,184,0.16)', marginBottom: 2 }}>
                        Timeline @ {fmtTime(timelineMenu.ts)}
                        {timelineMenu.hitBreakIdx != null ? ` (Break #${timelineMenu.hitBreakIdx + 1})` : ''}
                      </div>
                      <button
                        className="btn btn-ghost"
                        style={{ justifyContent: 'flex-start', fontSize: 12, padding: '6px 8px', color: '#6ee7b7' }}
                        onClick={() => {
                          const t = timelineMenu.ts;
                          setTimelineMenu(null);
                          addBreakAt(t);
                        }}
                      >
                        <Plus size={13} /> Add Commercial Break Here
                      </button>
                      <button
                        className="btn btn-ghost"
                        style={{ justifyContent: 'flex-start', fontSize: 12, padding: '6px 8px', color: '#7dd3fc' }}
                        onClick={() => {
                          setScrubTs(timelineMenu.ts);
                          setTimelineMenu(null);
                        }}
                      >
                        <Film size={13} /> Preview Video Around Here
                      </button>
                      {activeBreak && (
                        <>
                          <button
                            className="btn btn-ghost"
                            style={{ justifyContent: 'flex-start', fontSize: 12, padding: '6px 8px' }}
                            onClick={() => {
                              setDraftStart(Math.max(0, Math.min(draftEnd - 1, timelineMenu.ts)));
                              setTimelineMenu(null);
                            }}
                          >
                            Move Break #{selectedBreakIdx + 1} START Here
                          </button>
                          <button
                            className="btn btn-ghost"
                            style={{ justifyContent: 'flex-start', fontSize: 12, padding: '6px 8px' }}
                            onClick={() => {
                              setDraftEnd(Math.min(durationSec, Math.max(draftStart + 1, timelineMenu.ts)));
                              setTimelineMenu(null);
                            }}
                          >
                            Move Break #{selectedBreakIdx + 1} END Here
                          </button>
                          <button
                            className="btn btn-ghost"
                            style={{ justifyContent: 'flex-start', fontSize: 12, padding: '6px 8px' }}
                            onClick={() => {
                              const half = Math.max(10, (draftEnd - draftStart) / 2);
                              const ns = Math.max(0, Math.min(durationSec - half * 2, timelineMenu.ts - half));
                              setDraftStart(Number(ns.toFixed(2)));
                              setDraftEnd(Number(Math.min(durationSec, ns + half * 2).toFixed(2)));
                              setTimelineMenu(null);
                            }}
                          >
                            Move Entire Break #{selectedBreakIdx + 1} Here
                          </button>
                        </>
                      )}
                      {timelineMenu.hitBreakIdx != null && commercials[timelineMenu.hitBreakIdx] && (
                        <>
                          <button
                            className="btn btn-ghost"
                            style={{ justifyContent: 'flex-start', fontSize: 12, padding: '6px 8px' }}
                            onClick={() => {
                              const bi = timelineMenu.hitBreakIdx!;
                              const c = commercials[bi];
                              setSelectedBreakIdx(bi);
                              setDraftStart(c.start_sec);
                              setDraftEnd(c.end_sec);
                              setTimelineMenu(null);
                            }}
                          >
                            Select Break #{timelineMenu.hitBreakIdx + 1}
                          </button>
                          <button
                            className="btn btn-ghost"
                            style={{ justifyContent: 'flex-start', fontSize: 12, padding: '6px 8px', color: '#f87171' }}
                            onClick={() => {
                              const target = commercials[timelineMenu.hitBreakIdx!];
                              setTimelineMenu(null);
                              removeBreakById(target.id);
                            }}
                          >
                            <Trash2 size={13} /> Remove Break #{timelineMenu.hitBreakIdx + 1}
                          </button>
                        </>
                      )}
                    </div>
                  )}
                </div>

                {/* Commercial Check & Validation Report Panel */}
                {recheckReport && (
                  <div
                    className="card"
                    style={{
                      padding: 14,
                      borderColor:
                        recheckReport.summary.status === 'ok'
                          ? 'rgba(16,185,129,0.5)'
                          : 'rgba(245,158,11,0.5)',
                      background:
                        recheckReport.summary.status === 'ok'
                          ? 'rgba(16,185,129,0.06)'
                          : 'rgba(245,158,11,0.06)',
                      display: 'flex',
                      flexDirection: 'column',
                      gap: 10,
                    }}
                  >
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 10, flexWrap: 'wrap' }}>
                      <div style={{ display: 'flex', alignItems: 'center', gap: 8, fontWeight: 700, fontSize: 13.5 }}>
                        {recheckReport.summary.status === 'ok' ? (
                          <ShieldCheck size={16} color="#34d399" />
                        ) : (
                          <AlertTriangle size={16} color="#fbbf24" />
                        )}
                        <span>{recheckReport.summary.headline}</span>
                      </div>
                      <div style={{ display: 'flex', gap: 8 }}>
                        {recheckReport.summary.detected_count > 0 && !recheckReport.replaced_cuts && (
                          <button
                            className="btn btn-ghost"
                            onClick={() => runCommercialRecheck(true)}
                            disabled={recheckLoading}
                            style={{ fontSize: 11.5, borderColor: 'rgba(56,189,248,0.45)', color: '#7dd3fc' }}
                          >
                            Replace All with Fresh Scan ({recheckReport.summary.detected_count})
                          </button>
                        )}
                        <button
                          className="btn btn-ghost"
                          onClick={() => setRecheckReport(null)}
                          style={{ fontSize: 11.5 }}
                        >
                          Dismiss
                        </button>
                      </div>
                    </div>

                    {recheckReport.saved_cut_reports.length > 0 && (
                      <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
                        <div style={{ fontSize: 11.5, fontWeight: 700, color: '#cbd5e1', textTransform: 'uppercase', letterSpacing: 0.4 }}>
                          Saved Cut Validation ({recheckReport.saved_cut_reports.length})
                        </div>
                        {recheckReport.saved_cut_reports.map((rep, idx) => {
                          const badgeColor =
                            rep.status === 'confirmed'
                              ? { bg: 'rgba(16,185,129,0.18)', border: 'rgba(16,185,129,0.45)', text: '#34d399', label: 'CONFIRMED' }
                              : rep.status === 'warning'
                                ? { bg: 'rgba(245,158,11,0.18)', border: 'rgba(245,158,11,0.45)', text: '#fbbf24', label: 'WARNING' }
                                : { bg: 'rgba(239,68,68,0.18)', border: 'rgba(239,68,68,0.45)', text: '#f87171', label: 'UNCONFIRMED' };
                          return (
                            <div
                              key={rep.id || idx}
                              style={{
                                display: 'flex',
                                justifyContent: 'space-between',
                                alignItems: 'center',
                                gap: 10,
                                padding: '7px 10px',
                                borderRadius: 6,
                                background: 'rgba(15,23,42,0.55)',
                                border: `1px solid ${badgeColor.border}`,
                                fontSize: 12,
                              }}
                            >
                              <div style={{ display: 'flex', flexDirection: 'column', gap: 2 }}>
                                <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                                  <span
                                    className="mono"
                                    style={{
                                      fontSize: 10,
                                      fontWeight: 700,
                                      padding: '1px 6px',
                                      borderRadius: 4,
                                      background: badgeColor.bg,
                                      color: badgeColor.text,
                                    }}
                                  >
                                    {badgeColor.label}
                                  </span>
                                  <span className="mono" style={{ fontWeight: 600 }}>
                                    Break #{idx + 1}: {fmtTime(rep.start_sec)} → {fmtTime(rep.end_sec)} ({rep.duration_sec.toFixed(1)}s)
                                  </span>
                                </div>
                                <div style={{ color: '#cbd5e1', fontSize: 11.5 }}>{rep.explanation}</div>
                              </div>
                              {rep.status === 'warning' && rep.matched_detected && (
                                <button
                                  className="btn btn-ghost"
                                  onClick={() =>
                                    snapCutToDetected(
                                      rep.id,
                                      rep.matched_detected!.start_sec,
                                      rep.matched_detected!.end_sec
                                    )
                                  }
                                  style={{ fontSize: 11, whiteSpace: 'nowrap', borderColor: 'rgba(56,189,248,0.45)', color: '#7dd3fc' }}
                                >
                                  Snap to {fmtTime(rep.matched_detected.start_sec)}→{fmtTime(rep.matched_detected.end_sec)}
                                </button>
                              )}
                            </div>
                          );
                        })}
                      </div>
                    )}

                    {recheckReport.missed_breaks.length > 0 && (
                      <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
                        <div style={{ fontSize: 11.5, fontWeight: 700, color: '#fbbf24', textTransform: 'uppercase', letterSpacing: 0.4 }}>
                          Detected Commercial Breaks Not in Saved Cuts ({recheckReport.missed_breaks.length})
                        </div>
                        {recheckReport.missed_breaks.map((mb, idx) => (
                          <div
                            key={mb.id || idx}
                            style={{
                              display: 'flex',
                              justifyContent: 'space-between',
                              alignItems: 'center',
                              gap: 10,
                              padding: '7px 10px',
                              borderRadius: 6,
                              background: 'rgba(15,23,42,0.55)',
                              border: '1px solid rgba(56,189,248,0.35)',
                              fontSize: 12,
                            }}
                          >
                            <div style={{ display: 'flex', flexDirection: 'column', gap: 2 }}>
                              <span className="mono" style={{ fontWeight: 600, color: '#e2e8f0' }}>
                                {fmtTime(mb.start_sec)} → {fmtTime(mb.end_sec)} ({mb.duration_sec.toFixed(1)}s)
                              </span>
                              {mb.reasoning && <span style={{ color: '#94a3b8', fontSize: 11 }}>{mb.reasoning}</span>}
                            </div>
                            <button
                              className="btn btn-ghost"
                              onClick={() => addDetectedBreak(mb.start_sec, mb.end_sec)}
                              style={{ fontSize: 11.5, whiteSpace: 'nowrap', borderColor: 'rgba(16,185,129,0.5)', color: '#6ee7b7' }}
                            >
                              <Plus size={12} /> Add Break
                            </button>
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                )}

                {/* Selected Break Editor + Instant GPU VRAM Frame Preview */}
                {activeBreak && (
                  <div style={{ display: 'grid', gridTemplateColumns: '320px 1fr', gap: 16 }}>
                    {/* Break Selector List with 3-Tier Adjudication Badges */}
                    <div className="card" style={{ padding: 12, maxHeight: 520, overflowY: 'auto' }}>
                      <div style={{ fontWeight: 700, fontSize: 13, marginBottom: 8 }}>Detected Commercial Breaks ({commercials.length})</div>
                      {commercials.map((c, idx) => {
                        const meth = c.adjudication?.method || (c.origin === 'fingerprint' ? 'fingerprint_authority' : '');
                        const badge =
                          meth === 'fingerprint_authority'
                            ? { label: 'FP PINNED', bg: 'rgba(16,185,129,0.2)', color: '#34d399' }
                            : meth === 'human_adjudicated'
                              ? { label: 'HUMAN', bg: 'rgba(20,184,166,0.2)', color: '#2dd4bf' }
                              : meth === 'human_review_required' || c.needs_review
                                ? { label: 'NEEDS HUMAN', bg: 'rgba(245,158,11,0.22)', color: '#fbbf24' }
                                : meth === 'auto_ambiguity_resolved'
                                  ? { label: 'AUTO-ADJ', bg: 'rgba(56,189,248,0.2)', color: '#7dd3fc' }
                                  : meth === 'consensus_auto'
                                    ? { label: 'CONSENSUS', bg: 'rgba(34,197,94,0.16)', color: '#86efac' }
                                    : null;
                        return (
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
                              border: idx === selectedBreakIdx
                                ? '1px solid #38bdf8'
                                : (c.needs_review ? '1px solid rgba(245,158,11,0.4)' : '1px solid rgba(148,163,184,0.1)'),
                            }}
                          >
                            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', fontSize: 12.5, fontWeight: 600, gap: 6 }}>
                              <span>Break #{idx + 1}</span>
                              {badge && (
                                <span className="mono" style={{ fontSize: 9.5, padding: '1px 5px', borderRadius: 4, background: badge.bg, color: badge.color }}>
                                  {badge.label}
                                </span>
                              )}
                              <span className="mono">{((c.end_sec - c.start_sec) || 0).toFixed(1)}s</span>
                            </div>
                            <div className="mono" style={{ fontSize: 11, color: '#94a3b8', marginTop: 2 }}>
                              {fmtTime(c.start_sec)} → {fmtTime(c.end_sec)}
                            </div>
                          </div>
                        );
                      })}
                      {pendingCandidates.length > 0 && (
                        <div style={{ marginTop: 10, paddingTop: 8, borderTop: '1px solid rgba(245,158,11,0.3)' }}>
                          <div style={{ fontSize: 11, fontWeight: 700, color: '#fbbf24', marginBottom: 6 }}>
                            Ambiguous Candidates Held for Human Review ({pendingCandidates.length})
                          </div>
                          {pendingCandidates.map((pc, pi) => (
                            <div key={pi} style={{ padding: 7, borderRadius: 6, background: 'rgba(245,158,11,0.08)', border: '1px solid rgba(245,158,11,0.3)', marginBottom: 6, fontSize: 11 }}>
                              <div className="mono" style={{ fontWeight: 600 }}>
                                {fmtTime(pc.start_sec)} → {fmtTime(pc.end_sec)} ({(pc.duration_sec || 0).toFixed(1)}s)
                              </div>
                              <div style={{ color: '#94a3b8', marginTop: 2 }}>{pc.rationale}</div>
                              <button
                                className="btn btn-ghost"
                                onClick={() => adjudicateBreak('accept_candidate', { detector: (pc.voted_ad || ['candidate'])[0], start_sec: pc.start_sec, end_sec: pc.end_sec })}
                                style={{ marginTop: 5, fontSize: 10.5, padding: '2px 7px', color: '#6ee7b7', borderColor: 'rgba(16,185,129,0.45)' }}
                              >
                                <Plus size={11} /> Accept Candidate Break
                              </button>
                            </div>
                          ))}
                        </div>
                      )}
                    </div>

                    {/* Stacked START & END Multi-Scale Filmstrips + Competing Detector Proposals */}
                    <div className="card" style={{ padding: 14, display: 'flex', flexDirection: 'column', gap: 12 }}>
                      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 8 }}>
                        <div style={{ fontWeight: 700, fontSize: 14 }}>
                          Break #{selectedBreakIdx + 1} · Duration: <span className="mono">{Math.max(0, draftEnd - draftStart).toFixed(2)}s</span>
                        </div>
                        <div style={{ display: 'flex', gap: 8 }}>
                          <button
                            className="btn"
                            onClick={removeActiveBreak}
                            style={{ background: 'rgba(239,68,68,0.14)', border: '1px solid rgba(239,68,68,0.4)', color: '#fca5a5', fontSize: 12 }}
                          >
                            <Trash2 size={13} /> Remove Break
                          </button>
                          <button className="btn btn-primary" onClick={saveCurrentBreak} style={{ fontSize: 12.5 }}>
                            Save Start &amp; End
                          </button>
                        </div>
                      </div>

                      {activeBreak.adjudication && (activeBreak.adjudication.proposals?.length || activeBreak.adjudication.resolution_rationale) && (
                        <div
                          style={{
                            padding: '8px 10px',
                            borderRadius: 7,
                            background: activeBreak.needs_review ? 'rgba(245,158,11,0.08)' : 'rgba(15,23,42,0.65)',
                            border: `1px solid ${activeBreak.needs_review ? 'rgba(245,158,11,0.45)' : 'rgba(56,189,248,0.28)'}`,
                            display: 'flex',
                            flexDirection: 'column',
                            gap: 6,
                            fontSize: 11.5,
                          }}
                        >
                          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
                            <span style={{ fontWeight: 700, color: activeBreak.needs_review ? '#fbbf24' : '#7dd3fc' }}>
                              Adjudication: {activeBreak.adjudication.method}
                            </span>
                            {activeBreak.adjudication.resolution_rationale && (
                              <span style={{ color: '#cbd5e1', fontSize: 11 }}>{activeBreak.adjudication.resolution_rationale}</span>
                            )}
                          </div>
                          {activeBreak.adjudication.proposals && activeBreak.adjudication.proposals.length > 0 && (
                            <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
                              {activeBreak.adjudication.proposals.map((pr, pi) => (
                                <div
                                  key={`${pr.detector}_${pi}`}
                                  style={{
                                    display: 'inline-flex',
                                    alignItems: 'center',
                                    gap: 6,
                                    padding: '4px 8px',
                                    borderRadius: 5,
                                    background: 'rgba(2,6,23,0.75)',
                                    border: '1px solid rgba(148,163,184,0.25)',
                                  }}
                                >
                                  <span className="mono" style={{ color: '#93c5fd', fontWeight: 600 }}>{pr.detector}</span>
                                  <span className="mono" style={{ color: '#e2e8f0' }}>
                                    {fmtTime(pr.start_sec)}→{fmtTime(pr.end_sec)}
                                  </span>
                                  <button
                                    type="button"
                                    className="btn btn-ghost"
                                    onClick={() => {
                                      setDraftStart(pr.start_sec);
                                      setDraftEnd(pr.end_sec);
                                      adjudicateBreak('accept_proposal', {
                                        break_id: activeBreak.id,
                                        detector: pr.detector,
                                        start_sec: pr.start_sec,
                                        end_sec: pr.end_sec,
                                      });
                                    }}
                                    style={{ fontSize: 10.5, padding: '1px 6px', borderColor: 'rgba(52,211,153,0.45)', color: '#6ee7b7' }}
                                  >
                                    Use
                                  </button>
                                </div>
                              ))}
                            </div>
                          )}
                        </div>
                      )}

                      <CutFilmstripRow
                        groupId={group.group_id}
                        label="START"
                        accentColor="#38bdf8"
                        ts={draftStart}
                        durationSec={durationSec}
                        sourceAvailable={sourceAvailable}
                        onChangeTs={(v) => setDraftStart(Math.min(v, draftEnd - 0.5))}
                      />

                      <CutFilmstripRow
                        groupId={group.group_id}
                        label="END"
                        accentColor="#34d399"
                        ts={draftEnd}
                        durationSec={durationSec}
                        sourceAvailable={sourceAvailable}
                        onChangeTs={(v) => setDraftEnd(Math.max(v, draftStart + 0.5))}
                      />
                    </div>
                  </div>
                )}
              </div>
              )
            )}

            {/* === TAB 3: VERSIONED GPU PROCESSOR PLUGIN CHAIN & MULTI-TAP SAME-FRAME A/B LAB === */}
            {tab === 'processing' && (
              <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
                {/* Detected BUG & Banner Quick-Jump Strip for rapid plugin performance inspection */}
                {(() => {
                  const allBugs: any[] = diagData?.reports?.bug_blueprint?.report?.bugs || [];
                  const activeBugs = allBugs.filter((b: any) => b.review_status !== 'rejected');
                  const cornerBugs = activeBugs.filter((b: any) => b.classification !== 'promo_banner');
                  const banners = activeBugs.filter((b: any) => b.classification === 'promo_banner');
                  return (
                    <div
                      className="card"
                      style={{
                        padding: '10px 14px',
                        display: 'flex',
                        flexDirection: 'column',
                        gap: 8,
                        borderColor: activeBugs.length > 0 ? 'rgba(56,189,248,0.32)' : 'rgba(148,163,184,0.18)',
                      }}
                    >
                      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 8 }}>
                        <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
                          <span style={{ fontWeight: 700, fontSize: 12.5, color: '#e2e8f0' }}>
                            Jump to Detected BUG / Banner Offsets
                          </span>
                          <span className="mono" style={{ fontSize: 11, color: '#94a3b8' }}>
                            {activeBugs.length > 0
                              ? `${cornerBugs.length} Corner BUG(s) · ${banners.length} Banner(s) — click any timestamp to test chain at that spot`
                              : 'No BUG/Banner blueprint scanned yet'}
                          </span>
                        </div>
                        <div style={{ display: 'flex', gap: 6 }}>
                          <button
                            type="button"
                            className="btn btn-ghost"
                            onClick={() => setTab('diagnostics')}
                            style={{ fontSize: 11, padding: '3px 8px' }}
                          >
                            View Full Blueprint (Tab 2)
                          </button>
                          {activeBugs.length === 0 && (
                            <button
                              type="button"
                              className="btn btn-primary"
                              disabled={diagLoading || !sourceAvailable}
                              onClick={runDiagnostics}
                              style={{ fontSize: 11, padding: '3px 9px' }}
                            >
                              {diagLoading ? <Loader2 size={12} className="spin" /> : <Activity size={12} />}
                              {diagLoading ? 'Scanning...' : 'Scan BUGs & Banners'}
                            </button>
                          )}
                        </div>
                      </div>

                      {activeBugs.length > 0 && (
                        <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
                          {activeBugs.map((b: any) => {
                            const isBanner = b.classification === 'promo_banner';
                            const ivs: any[] = Array.isArray(b.intervals) ? b.intervals : [];
                            const accent = isBanner ? '#f59e0b' : '#38bdf8';
                            const bg = isBanner ? 'rgba(245,158,11,0.12)' : 'rgba(56,189,248,0.12)';
                            const bd = isBanner ? 'rgba(245,158,11,0.42)' : 'rgba(56,189,248,0.38)';
                            return (
                              <div
                                key={b.bug_id}
                                style={{
                                  display: 'flex',
                                  alignItems: 'center',
                                  gap: 6,
                                  flexWrap: 'wrap',
                                  fontSize: 11,
                                }}
                              >
                                <span
                                  className="mono"
                                  style={{
                                    padding: '2px 7px',
                                    borderRadius: 5,
                                    fontWeight: 700,
                                    background: bg,
                                    border: `1px solid ${bd}`,
                                    color: accent,
                                    whiteSpace: 'nowrap',
                                  }}
                                >
                                  {isBanner ? 'BANNER' : 'BUG'} {b.bug_id} · {b.region} ({b.presence_pct}%)
                                </span>
                                {ivs.map((iv: any, idxIv: number) => {
                                  const s = Number(iv.start_sec ?? 0);
                                  const e = Number(iv.end_sec ?? s + 4);
                                  const jumpT = Number.isFinite(Number(iv.peak_sec))
                                    ? Number(iv.peak_sec)
                                    : Math.round(((s + e) * 0.5) * 10) / 10;
                                  const isCur = Math.abs((Number(labSampleSec) || 0) - jumpT) <= 2.5;
                                  return (
                                    <button
                                      key={`${b.bug_id}_${idxIv}`}
                                      type="button"
                                      className="btn btn-ghost mono"
                                      disabled={chainEvalLoading || !sourceAvailable || !chainValidation.valid}
                                      onClick={() => jumpToBugOrBannerInLab(jumpT)}
                                      title={`Jump Processing Lab to ${fmtTime(jumpT)} (${fmtTime(s)} → ${fmtTime(e)}) and test chain`}
                                      style={{
                                        fontSize: 10.5,
                                        padding: '2px 7px',
                                        borderColor: isCur ? accent : bd,
                                        background: isCur ? bg : 'rgba(15,23,42,0.75)',
                                        color: isCur ? '#f8fafc' : '#cbd5e1',
                                      }}
                                    >
                                      @ {fmtTime(jumpT)} ({fmtTime(s)}→{fmtTime(e)})
                                    </button>
                                  );
                                })}
                              </div>
                            );
                          })}
                        </div>
                      )}
                    </div>
                  );
                })()}

                {/* Versioned Multi-Processor Plugin Chain Builder (shared with Engineering Lab) */}
                <div className="card" style={{ padding: 16, display: 'grid', gridTemplateColumns: '380px 1fr', gap: 16, alignItems: 'start' }}>
                  <div style={{ display: 'flex', flexDirection: 'column', gap: 10, minWidth: 0 }}>
                    <PluginChainBuilder
                      plugins={plugins}
                      chain={pluginChain}
                      validation={chainValidation}
                      onChange={setPluginChain}
                    />
                    {(() => {
                      const bugs = diagData?.reports?.bug_blueprint?.report?.bugs || [];
                      const approvedBugs = bugs.filter((b: any) => b.review_status !== 'rejected').length;
                      return (
                        <div
                          style={{
                            padding: '7px 10px',
                            borderRadius: 6,
                            fontSize: 11.5,
                            background: approvedBugs > 0 ? 'rgba(16,185,129,0.1)' : 'rgba(15,23,42,0.55)',
                            border: approvedBugs > 0 ? '1px solid rgba(16,185,129,0.4)' : '1px solid rgba(148,163,184,0.18)',
                            color: approvedBugs > 0 ? '#6ee7b7' : '#94a3b8',
                          }}
                        >
                          {approvedBugs > 0
                            ? `BUG/Banner Removal Ready: ${approvedBugs} approved blueprint hint(s) attached — add "bug_removal" or "banner_removal" above.`
                            : 'BUG Removal Available (Auto-Discovery): Add "bug_removal" above, or run the Multi-BUG Blueprint scan in Tab 2 to supply guided hints.'}
                        </div>
                      );
                    })()}
                    <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                      <label style={{ fontSize: 12, color: '#94a3b8' }}>Sample @ sec:</label>
                      <input
                        type="number"
                        value={labSampleSec}
                        onChange={(e) => setLabSampleSec(e.target.value)}
                        style={{ width: 84, padding: '6px 8px', borderRadius: 6, background: '#0f172a', border: '1px solid rgba(148,163,184,0.25)', color: '#f8fafc' }}
                      />
                      <button
                        className="btn btn-primary"
                        onClick={() => runPluginChainEval()}
                        disabled={chainEvalLoading || !chainValidation.valid || !sourceAvailable}
                        title={!sourceAvailable ? 'Source video is no longer available' : undefined}
                        style={{ flex: 1, justifyContent: 'center' }}
                      >
                        {chainEvalLoading ? <Loader2 size={14} className="spin" /> : <Play size={14} />}
                        {chainEvalLoading ? 'Testing Chain in VRAM...' : 'Test Plugin Chain (A/B)'}
                      </button>
                    </div>
                    <button
                      className="btn"
                      disabled={!chainValidation.valid}
                      onClick={async () => {
                        await fetch(`/api/groups/${group.group_id}/select-method`, {
                          method: 'POST',
                          headers: { 'Content-Type': 'application/json' },
                          body: JSON.stringify({ plugin_chain: pluginChain }),
                        });
                        await fetchGroupDetail(group.group_id);
                        setTab('output');
                      }}
                      style={{
                        display: 'flex',
                        alignItems: 'center',
                        justifyContent: 'center',
                        gap: 6,
                        background: 'rgba(16,185,129,0.2)',
                        border: '1px solid #34d399',
                        color: '#6ee7b7',
                        fontWeight: 700,
                      }}
                    >
                      <Play size={13} /> Save Chain &amp; Proceed to 4. Remaster &amp; Output →
                    </button>
                  </div>

                  {/* Live Multi-Tap Plugin Chain Evaluation Preview (Req #13, #14) */}
                  <div style={{ display: 'flex', flexDirection: 'column', gap: 10, minWidth: 0 }}>
                    {chainEvalRes ? (() => {
                      const evalTaps: Array<{ index: number; label: string }> = Array.isArray(chainEvalRes.taps)
                        ? chainEvalRes.taps
                        : [];
                      const hasTapBus = Boolean(chainEvalRes.tap_base_url && evalTaps.length > 0);
                      const maxFrames = Math.max(1, Number(chainEvalRes.loop_frames || chainEvalRes.frames_stored || 1));
                      const clampedFrame = Math.max(0, Math.min(maxFrames - 1, labFrameIdx));
                      const effTapB =
                        labTapB < 0 && evalTaps.length > 0 ? evalTaps[evalTaps.length - 1].index : labTapB;
                      const labelOfEvalTap = (idx: number) =>
                        evalTaps.find((t) => t.index === idx)?.label || (idx === 0 ? 'Tap 0: Source' : `Tap ${idx}`);
                      const tapAUrl = hasTapBus
                        ? `${chainEvalRes.tap_base_url}/${labTapA}/${clampedFrame}.jpg?w=1280`
                        : chainEvalRes.metrics?.before_b64;
                      const tapBUrl = hasTapBus
                        ? `${chainEvalRes.tap_base_url}/${effTapB}/${clampedFrame}.jpg?w=1280`
                        : chainEvalRes.metrics?.after_b64;
                      const diagUrl =
                        hasTapBus && chainEvalRes.diagnostic_base_url
                          ? `${chainEvalRes.diagnostic_base_url}/${encodeURIComponent(labDiagId)}/${clampedFrame}.jpg?tap_a=${labTapA}&tap_b=${effTapB}&gain=${labDiagGain}&w=960`
                          : null;
                      const diagChoices =
                        liveDiagPlugins.length > 0
                          ? liveDiagPlugins
                          : [
                              { id: 'diag_diff_heatmap', name: 'Amplified Pixel-Diff Heatmap (|Tap B - Tap A|)', requires_pair: true },
                              { id: 'diag_bad_edge_comb', name: 'Interlace Bad-Edge & Sawtooth Comb Overlay', requires_pair: false },
                              { id: 'diag_color_occupancy', name: 'Color Space Occupancy (Waveform + UV Vectorscope)', requires_pair: false },
                              { id: 'diag_block_grid', name: '8x8 Macroblock Compression Seam Map', requires_pair: false },
                              { id: 'diag_seam_artifact', name: 'ROI Boundary Seam & Halo Artifact Inspector', requires_pair: true },
                            ];
                      const fpsLoop = Number(chainEvalRes.loop_fps || 12);
                      return (
                        <>
                          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 8 }}>
                            <span style={{ fontWeight: 700, fontSize: 13.5, color: '#f8fafc' }}>
                              Chain Preview @ <span className="mono" style={{ color: '#34d399' }}>{fmtTime(Number(chainEvalRes.sample_sec ?? labSampleSec ?? 0))}</span> ·{' '}
                              <span className="mono" style={{ color: '#38bdf8' }}>{chainEvalRes.mode}</span>
                            </span>
                            <span className="mono" style={{ fontSize: 11.5, color: '#cbd5e1' }}>
                              Sharp: <strong>{chainEvalRes.metrics?.sharpness_retention_pct}%</strong> · Bad Edges:{' '}
                              <strong>
                                {chainEvalRes.metrics?.bad_edge_before_pct}% → {chainEvalRes.metrics?.bad_edge_after_pct}%
                              </strong>{' '}
                              · SSIM: <strong>{chainEvalRes.metrics?.ssim}</strong> · {chainEvalRes.test_fps} fps
                            </span>
                          </div>

                          {chainEvalRes.plugin_telemetry && chainEvalRes.plugin_telemetry.length > 0 && (
                            <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
                              {chainEvalRes.plugin_telemetry.map((pt: any, i: number) => (
                                <span
                                  key={i}
                                  className="mono"
                                  style={{
                                    fontSize: 11,
                                    padding: '2px 8px',
                                    borderRadius: 6,
                                    background: 'rgba(56,189,248,0.12)',
                                    border: '1px solid rgba(56,189,248,0.28)',
                                    color: '#bae6fd',
                                  }}
                                >
                                  {pt.id}@{pt.version}: {Number(pt.total_pixels_modified || 0).toLocaleString()} px ({pt.notes})
                                </span>
                              ))}
                            </div>
                          )}

                          {/* DirectShow-Style Multi-Tap Point Selector + Diagnostic Tap Selector (zero re-run in VRAM!) */}
                          {hasTapBus && (
                            <div
                              style={{
                                display: 'flex',
                                flexDirection: 'column',
                                gap: 8,
                                padding: '8px 10px',
                                borderRadius: 8,
                                background: 'rgba(15,23,42,0.75)',
                                border: '1px solid rgba(56,189,248,0.28)',
                              }}
                            >
                              <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap', fontSize: 11.5 }}>
                                <label className="mono" style={{ display: 'inline-flex', alignItems: 'center', gap: 5, color: '#94a3b8' }}>
                                  Tap A (Left):
                                  <select
                                    value={labTapA}
                                    onChange={(e) => setLabTapA(Number(e.target.value))}
                                    style={{
                                      padding: '3px 7px',
                                      borderRadius: 5,
                                      background: '#020617',
                                      border: '1px solid rgba(56,189,248,0.4)',
                                      color: '#7dd3fc',
                                      fontSize: 11,
                                    }}
                                  >
                                    {evalTaps.map((t) => (
                                      <option key={`ta_${t.index}`} value={t.index}>
                                        {t.label}
                                      </option>
                                    ))}
                                  </select>
                                </label>
                                <label className="mono" style={{ display: 'inline-flex', alignItems: 'center', gap: 5, color: '#94a3b8' }}>
                                  Tap B (Right):
                                  <select
                                    value={effTapB}
                                    onChange={(e) => setLabTapB(Number(e.target.value))}
                                    style={{
                                      padding: '3px 7px',
                                      borderRadius: 5,
                                      background: '#020617',
                                      border: '1px solid rgba(52,211,153,0.45)',
                                      color: '#6ee7b7',
                                      fontSize: 11,
                                    }}
                                  >
                                    {evalTaps.map((t) => (
                                      <option key={`tb_${t.index}`} value={t.index}>
                                        {t.label}
                                      </option>
                                    ))}
                                  </select>
                                </label>
                                <div style={{ display: 'inline-flex', gap: 4, marginLeft: 'auto' }}>
                                  {(
                                    [
                                      ['slider', 'A/B Split'],
                                      ['side_by_side', 'A/B + Diagnostic'],
                                      ['diagnostic', 'Diagnostic Only'],
                                    ] as const
                                  ).map(([mId, mLbl]) => (
                                    <button
                                      key={mId}
                                      type="button"
                                      className="btn btn-ghost"
                                      onClick={() => setLabViewMode(mId)}
                                      style={{
                                        fontSize: 11,
                                        padding: '3px 8px',
                                        borderColor: labViewMode === mId ? '#38bdf8' : undefined,
                                        background: labViewMode === mId ? 'rgba(56,189,248,0.18)' : undefined,
                                        color: labViewMode === mId ? '#e0f2fe' : '#94a3b8',
                                      }}
                                    >
                                      {mLbl}
                                    </button>
                                  ))}
                                </div>
                              </div>

                              {(labViewMode === 'side_by_side' || labViewMode === 'diagnostic') && (
                                <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap', fontSize: 11.5 }}>
                                  <label className="mono" style={{ display: 'inline-flex', alignItems: 'center', gap: 5, color: '#fbbf24' }}>
                                    Diagnostic Tap:
                                    <select
                                      value={labDiagId}
                                      onChange={(e) => setLabDiagId(e.target.value)}
                                      style={{
                                        padding: '3px 7px',
                                        borderRadius: 5,
                                        background: '#020617',
                                        border: '1px solid rgba(251,191,36,0.45)',
                                        color: '#fde68a',
                                        fontSize: 11,
                                      }}
                                    >
                                      {diagChoices.map((dp) => (
                                        <option key={dp.id} value={dp.id}>
                                          {dp.name || dp.display_name || dp.id}
                                        </option>
                                      ))}
                                    </select>
                                  </label>
                                  {labDiagId === 'diag_diff_heatmap' && (
                                    <label className="mono" style={{ display: 'inline-flex', alignItems: 'center', gap: 5, color: '#94a3b8' }}>
                                      Gain:
                                      <select
                                        value={labDiagGain}
                                        onChange={(e) => setLabDiagGain(Number(e.target.value))}
                                        style={{
                                          padding: '2px 6px',
                                          borderRadius: 5,
                                          background: '#020617',
                                          border: '1px solid rgba(148,163,184,0.3)',
                                          color: '#e2e8f0',
                                          fontSize: 11,
                                        }}
                                      >
                                        {[2, 4, 6, 10, 16].map((g) => (
                                          <option key={g} value={g}>
                                            {g}x
                                          </option>
                                        ))}
                                      </select>
                                    </label>
                                  )}
                                </div>
                              )}

                              {maxFrames > 1 && (
                                <div style={{ display: 'flex', alignItems: 'center', gap: 8, fontSize: 11 }}>
                                  <button
                                    type="button"
                                    className="btn btn-ghost mono"
                                    onClick={() => setLabFrameIdx((f) => (f - 1 + maxFrames) % maxFrames)}
                                    style={{ fontSize: 10.5, padding: '2px 7px' }}
                                  >
                                    -1f
                                  </button>
                                  <button
                                    type="button"
                                    className="btn btn-ghost mono"
                                    onClick={() => setLabFrameIdx((f) => (f + 1) % maxFrames)}
                                    style={{ fontSize: 10.5, padding: '2px 7px' }}
                                  >
                                    +1f
                                  </button>
                                  <input
                                    type="range"
                                    min={0}
                                    max={maxFrames - 1}
                                    value={clampedFrame}
                                    onChange={(e) => setLabFrameIdx(Number(e.target.value))}
                                    style={{ flex: 1, accentColor: '#38bdf8' }}
                                  />
                                  <span className="mono" style={{ color: '#94a3b8', whiteSpace: 'nowrap' }}>
                                    Frame {clampedFrame + 1}/{maxFrames} (+{(clampedFrame / Math.max(1, fpsLoop)).toFixed(2)}s)
                                  </span>
                                </div>
                              )}
                            </div>
                          )}

                          {/* Rendered Frame View(s) */}
                          <div
                            style={{
                              display: 'grid',
                              gridTemplateColumns: labViewMode === 'side_by_side' && diagUrl ? '1fr 1fr' : '1fr',
                              gap: 10,
                              alignItems: 'start',
                            }}
                          >
                            {labViewMode !== 'diagnostic' && tapAUrl && tapBUrl && (
                              <div style={{ position: 'relative', width: '100%', borderRadius: 8, overflow: 'hidden', border: '1px solid rgba(148,163,184,0.25)' }}>
                                <img src={tapBUrl} alt={labelOfEvalTap(effTapB)} style={{ width: '100%', display: 'block' }} />
                                <div
                                  style={{
                                    position: 'absolute',
                                    inset: 0,
                                    clipPath: `inset(0 ${100 - sliderPct}% 0 0)`,
                                  }}
                                >
                                  <img src={tapAUrl} alt={labelOfEvalTap(labTapA)} style={{ width: '100%', display: 'block' }} />
                                </div>
                                <div style={{ position: 'absolute', top: 0, bottom: 0, left: `${sliderPct}%`, width: 2, background: '#38bdf8' }} />
                                <div
                                  className="mono"
                                  style={{
                                    position: 'absolute',
                                    top: 8,
                                    left: 8,
                                    fontSize: 10.5,
                                    padding: '2px 7px',
                                    borderRadius: 5,
                                    background: 'rgba(2,6,23,0.82)',
                                    border: '1px solid rgba(56,189,248,0.45)',
                                    color: '#7dd3fc',
                                  }}
                                >
                                  A: {labelOfEvalTap(labTapA)}
                                </div>
                                <div
                                  className="mono"
                                  style={{
                                    position: 'absolute',
                                    top: 8,
                                    right: 8,
                                    fontSize: 10.5,
                                    padding: '2px 7px',
                                    borderRadius: 5,
                                    background: 'rgba(2,6,23,0.82)',
                                    border: '1px solid rgba(52,211,153,0.45)',
                                    color: '#6ee7b7',
                                  }}
                                >
                                  B: {labelOfEvalTap(effTapB)}
                                </div>
                                <input
                                  type="range"
                                  min={0}
                                  max={100}
                                  value={sliderPct}
                                  onChange={(e) => setSliderPct(Number(e.target.value))}
                                  style={{ position: 'absolute', inset: 0, opacity: 0, cursor: 'ew-resize', width: '100%', height: '100%' }}
                                />
                              </div>
                            )}

                            {(labViewMode === 'side_by_side' || labViewMode === 'diagnostic') && diagUrl && (
                              <div style={{ position: 'relative', width: '100%', borderRadius: 8, overflow: 'hidden', border: '1px solid rgba(251,191,36,0.35)' }}>
                                <img src={diagUrl} alt="Diagnostic Tap" style={{ width: '100%', display: 'block' }} />
                                <div
                                  className="mono"
                                  style={{
                                    position: 'absolute',
                                    top: 8,
                                    left: 8,
                                    fontSize: 10.5,
                                    padding: '2px 7px',
                                    borderRadius: 5,
                                    background: 'rgba(2,6,23,0.84)',
                                    border: '1px solid rgba(251,191,36,0.45)',
                                    color: '#fde68a',
                                  }}
                                >
                                  {diagChoices.find((d) => d.id === labDiagId)?.name || diagChoices.find((d) => d.id === labDiagId)?.display_name || labDiagId}
                                </div>
                              </div>
                            )}
                          </div>
                        </>
                      );
                    })() : (
                      <div style={{ padding: 28, textAlign: 'center', color: '#94a3b8', fontSize: 13 }}>
                        Build your versioned GPU processor chain on the left (add multiple processors, reorder, or pick versions) and click{' '}
                        <strong style={{ color: '#e2e8f0' }}>Test Plugin Chain (A/B)</strong> — or click any detected BUG/Banner timestamp above — to inspect ANY two pipeline taps &amp; diagnostic overlays live in GPU VRAM.
                      </div>
                    )}
                  </div>
                </div>

                <div className="card" style={{ padding: 16, display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 12 }}>
                  <div>
                    <div style={{ fontWeight: 700, fontSize: 15 }}>
                      {labData?.diagnosis.headline || 'Compare Built-In Presets (Side-by-Side)'}
                    </div>
                    <div style={{ fontSize: 12.5, color: '#94a3b8', marginTop: 4, maxWidth: 780 }}>
                      {labData?.diagnosis.detail ||
                        'Optionally run all built-in presets on the same 3.5-second source clip in GPU VRAM.'}
                    </div>
                  </div>
                  <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                    <button className="btn btn-ghost" onClick={runProcessingLab} disabled={labLoading}>
                      {labLoading ? <Loader2 size={14} className="spin" /> : <Layers size={14} />}
                      {labLoading ? 'Testing Presets...' : 'Compare All Presets'}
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
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 12 }}>
                  <div>
                    <div style={{ fontWeight: 700, fontSize: 16 }}>Single-Pass GPU VRAM Remaster &amp; Output</div>
                    <div className="mono" style={{ fontSize: 12, color: '#94a3b8', marginTop: 3 }}>
                      Original {fmtTime(durationSec)} − {fmtTime(totalRemovedSec)} commercials → Expected Output <strong style={{ color: '#34d399' }}>{fmtTime(expectedRuntimeSec)}</strong> · Method: <strong style={{ color: '#38bdf8' }}>{selectedMethod}</strong>
                    </div>
                  </div>
                  <button
                    className="btn btn-primary"
                    onClick={releaseForAutoRemaster}
                    disabled={isProcessing || abRequiredAndMissing}
                    title={abRequiredAndMissing ? 'Run the A/B Processing Lab test first (required by default for single files)' : undefined}
                  >
                    <Play size={14} /> Run GPU Remaster + Auto Lip-Sync
                  </button>
                </div>

                {/* Output Encoding & Container Selector */}
                <div
                  style={{
                    display: 'grid',
                    gridTemplateColumns: 'repeat(auto-fit, minmax(210px, 1fr))',
                    gap: 10,
                    padding: '12px 14px',
                    borderRadius: 8,
                    background: 'rgba(15,23,42,0.65)',
                    border: '1px solid rgba(148,163,184,0.2)',
                  }}
                >
                  <label style={{ display: 'flex', flexDirection: 'column', gap: 4, fontSize: 12, color: '#cbd5e1' }}>
                    <span style={{ fontWeight: 600, color: '#94a3b8' }}>Video Encoder</span>
                    <select
                      value={outputCodec}
                      disabled={isProcessing}
                      onChange={(e) => {
                        const val = e.target.value;
                        setOutputCodec(val);
                        if (val === 'h264_nvenc_lossless') {
                          setOutputQuality('lossless');
                        } else if (outputQuality === 'lossless') {
                          setOutputQuality('auto');
                        }
                      }}
                      style={{
                        background: '#0f172a',
                        color: '#e2e8f0',
                        border: '1px solid rgba(148,163,184,0.35)',
                        borderRadius: 6,
                        padding: '6px 8px',
                        fontSize: 12.5,
                      }}
                    >
                      <option value="h264_nvenc">H.264 — NVENC GPU (Default)</option>
                      <option value="hevc_nvenc">H.265 / HEVC — NVENC GPU (hvc1)</option>
                      <option value="h264_nvenc_lossless">H.264 Lossless — NVENC GPU (qp=0)</option>
                      <option value="libx264">H.264 — x264 CPU (Software)</option>
                      <option value="libx265">H.265 / HEVC — x265 CPU (Archival)</option>
                    </select>
                  </label>

                  <label style={{ display: 'flex', flexDirection: 'column', gap: 4, fontSize: 12, color: '#cbd5e1' }}>
                    <span style={{ fontWeight: 600, color: '#94a3b8' }}>Container Format</span>
                    <select
                      value={outputContainer}
                      disabled={isProcessing}
                      onChange={(e) => setOutputContainer(e.target.value)}
                      style={{
                        background: '#0f172a',
                        color: '#e2e8f0',
                        border: '1px solid rgba(148,163,184,0.35)',
                        borderRadius: 6,
                        padding: '6px 8px',
                        fontSize: 12.5,
                      }}
                    >
                      <option value="mp4">MP4 (.mp4) — Web &amp; Streaming</option>
                      <option value="mkv">Matroska (.mkv) — AC3/EAC3 5.1 &amp; Archival</option>
                      <option value="mov">QuickTime (.mov) — Apple / NLE</option>
                    </select>
                  </label>

                  <label style={{ display: 'flex', flexDirection: 'column', gap: 4, fontSize: 12, color: '#cbd5e1' }}>
                    <span style={{ fontWeight: 600, color: '#94a3b8' }}>Quality / Bitrate</span>
                    <select
                      value={outputCodec === 'h264_nvenc_lossless' ? 'lossless' : outputQuality}
                      disabled={isProcessing || outputCodec === 'h264_nvenc_lossless'}
                      onChange={(e) => {
                        setOutputQuality(e.target.value);
                        setVideoBitrateKbps('');
                        setTargetSizeMbInput('');
                      }}
                      style={{
                        background: '#0f172a',
                        color: '#e2e8f0',
                        border: '1px solid rgba(148,163,184,0.35)',
                        borderRadius: 6,
                        padding: '6px 8px',
                        fontSize: 12.5,
                      }}
                    >
                      <option value="auto">Auto (Match Source Bitrate)</option>
                      <option value="high">High (12 Mbps H.264 / 8 Mbps HEVC)</option>
                      <option value="balanced">Balanced (6 Mbps H.264 / 4.2 Mbps HEVC)</option>
                      <option value="compact">Compact (3 Mbps H.264 / 2.2 Mbps HEVC)</option>
                      <option value="lossless">Lossless (qp=0 / CRF 0)</option>
                    </select>
                  </label>

                  <label style={{ display: 'flex', flexDirection: 'column', gap: 4, fontSize: 12, color: '#cbd5e1' }}>
                    <span style={{ fontWeight: 600, color: '#94a3b8' }}>Video Bitrate (kbps)</span>
                    <input
                      type="number"
                      min={250}
                      max={100000}
                      step={250}
                      value={outputCodec === 'h264_nvenc_lossless' ? '' : videoBitrateKbps}
                      disabled={isProcessing || outputCodec === 'h264_nvenc_lossless' || outputQuality === 'lossless'}
                      placeholder={
                        outputCodec === 'h264_nvenc_lossless' || outputQuality === 'lossless'
                          ? 'Lossless (qp=0)'
                          : outputQuality === 'high'
                            ? (outputCodec.includes('hevc') || outputCodec.includes('265') ? '8000 (preset)' : '12000 (preset)')
                            : outputQuality === 'balanced'
                              ? (outputCodec.includes('hevc') || outputCodec.includes('265') ? '4200 (preset)' : '6000 (preset)')
                              : outputQuality === 'compact'
                                ? (outputCodec.includes('hevc') || outputCodec.includes('265') ? '2200 (preset)' : '3000 (preset)')
                                : 'Auto (match source)'
                      }
                      onChange={(e) => {
                        setVideoBitrateKbps(e.target.value);
                        setTargetSizeMbInput('');
                      }}
                      style={{
                        background: '#0f172a',
                        color: '#e2e8f0',
                        border: '1px solid rgba(148,163,184,0.35)',
                        borderRadius: 6,
                        padding: '6px 8px',
                        fontSize: 12.5,
                      }}
                    />
                  </label>

                  <label style={{ display: 'flex', flexDirection: 'column', gap: 4, fontSize: 12, color: '#cbd5e1' }}>
                    <span style={{ fontWeight: 600, color: '#94a3b8' }}>Target File Size (MB)</span>
                    <input
                      type="number"
                      min={50}
                      max={200000}
                      step={50}
                      value={isLosslessOutput ? '' : targetSizeMbInput}
                      disabled={isProcessing || isLosslessOutput || expectedRuntimeSec <= 0}
                      placeholder={
                        isLosslessOutput
                          ? 'Variable (lossless)'
                          : estimatedOutputMB > 0
                            ? `~${Math.round(estimatedOutputMB)} MB`
                            : 'Auto'
                      }
                      onChange={(e) => applyTargetSizeMb(e.target.value)}
                      style={{
                        background: '#0f172a',
                        color: '#e2e8f0',
                        border: '1px solid rgba(148,163,184,0.35)',
                        borderRadius: 6,
                        padding: '6px 8px',
                        fontSize: 12.5,
                      }}
                    />
                  </label>

                  <label style={{ display: 'flex', flexDirection: 'column', gap: 4, fontSize: 12, color: '#cbd5e1' }}>
                    <span style={{ fontWeight: 600, color: '#94a3b8' }}>Audio Bitrate (kbps)</span>
                    <select
                      value={audioBitrateKbps}
                      disabled={isProcessing}
                      onChange={(e) => setAudioBitrateKbps(Number(e.target.value))}
                      style={{
                        background: '#0f172a',
                        color: '#e2e8f0',
                        border: '1px solid rgba(148,163,184,0.35)',
                        borderRadius: 6,
                        padding: '6px 8px',
                        fontSize: 12.5,
                      }}
                    >
                      <option value={0}>Copy Original (Lossless)</option>
                      <option value={128}>128 kbps (AAC / AC3)</option>
                      <option value={192}>192 kbps (AAC / AC3)</option>
                      <option value={256}>256 kbps (AAC / AC3)</option>
                      <option value={320}>320 kbps (AAC / AC3)</option>
                      <option value={384}>384 kbps (AAC / AC3 5.1)</option>
                    </select>
                  </label>

                  <div
                    className="mono"
                    style={{
                      gridColumn: '1 / -1',
                      fontSize: 11.5,
                      color: '#94a3b8',
                      paddingTop: 2,
                      display: 'flex',
                      flexWrap: 'wrap',
                      gap: 10,
                      alignItems: 'center',
                    }}
                  >
                    {isLosslessOutput ? (
                      <span>
                        Expected Output Size: <strong style={{ color: '#fbbf24' }}>Variable (Lossless qp=0 / CRF 0)</strong>
                      </span>
                    ) : expectedRuntimeSec > 0 ? (
                      <span>
                        Expected Output Size:{' '}
                        <strong style={{ color: '#34d399' }}>~{formatSizeMb(estimatedOutputMB)}</strong>
                        {' · '}Video <strong style={{ color: '#38bdf8' }}>{effectiveVideoKbps.toLocaleString()} kbps</strong>
                        {' + '}Audio <strong style={{ color: '#a78bfa' }}>{audioBitrateKbps > 0 ? `${audioBitrateKbps} kbps` : `~${effectiveAudioKbps} kbps (copy)`}</strong>
                        {' × '}{fmtTime(expectedRuntimeSec)}
                      </span>
                    ) : (
                      <span>Expected Output Size: —</span>
                    )}
                    {!isLosslessOutput && targetSizeMbInput && (
                      <span style={{ color: '#7dd3fc' }}>
                        (Size → Bitrate active)
                      </span>
                    )}
                  </div>
                </div>

                {abRequiredAndMissing && (
                  <div
                    style={{
                      padding: '12px 16px',
                      borderRadius: 8,
                      background: 'rgba(245,158,11,0.12)',
                      border: '1px solid rgba(245,158,11,0.45)',
                      display: 'flex',
                      justifyContent: 'space-between',
                      alignItems: 'center',
                      flexWrap: 'wrap',
                      gap: 12,
                    }}
                  >
                    <div style={{ fontSize: 13, color: '#fde68a' }}>
                      <strong>A/B Processing Test Required (Single-File Default):</strong> Run the Same-Frame A/B Test in Tab 2 to verify Original vs. Processed quality and pick a GPU method before mastering.
                    </div>
                    <div style={{ display: 'flex', alignItems: 'center', gap: 12 }}>
                      <button
                        className="btn btn-primary"
                        onClick={continueToProcessingLab}
                        style={{ fontSize: 12.5 }}
                      >
                        <Sliders size={13} /> Open 2. Processing Lab (A/B)
                      </button>
                      <label style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: 12, color: '#cbd5e1', cursor: 'pointer' }}>
                        <input
                          type="checkbox"
                          checked={skipAbOverride}
                          onChange={(e) => setSkipAbOverride(e.target.checked)}
                        />
                        Bypass A/B test
                      </label>
                    </div>
                  </div>
                )}

                {/* Live Output File Position Monitor while mastering is active */}
                {isProcessing && (
                  <div
                    style={{
                      padding: 16,
                      borderRadius: 10,
                      background: 'rgba(14,165,233,0.1)',
                      border: '1px solid rgba(56,189,248,0.4)',
                      display: 'flex',
                      flexDirection: 'column',
                      gap: 10,
                    }}
                  >
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                      <div style={{ display: 'flex', alignItems: 'center', gap: 8, fontWeight: 700, fontSize: 14 }}>
                        <Loader2 size={15} className="spin" color="#38bdf8" />
                        <span>Current Output File Position:</span>
                        <span className="mono" style={{ color: '#34d399', fontSize: 16 }}>
                          {fmtTime(telem?.output_pts_sec ?? 0)} / {fmtTime(telem?.output_duration_sec ?? expectedRuntimeSec)}
                        </span>
                      </div>
                      <div className="mono" style={{ fontSize: 13, color: '#38bdf8', fontWeight: 700 }}>
                        {telem?.fps ? `${telem.fps.toFixed(1)} fps` : 'Starting GPU...'}
                        {telem?.eta_sec != null ? ` · ETA ${fmtTime(telem.eta_sec)}` : ''}
                      </div>
                    </div>

                    <div style={{ height: 12, borderRadius: 6, background: '#090d16', overflow: 'hidden', border: '1px solid rgba(56,189,248,0.3)' }}>
                      <div
                        style={{
                          width: `${Math.min(100, telem?.stage_progress_pct ?? 0)}%`,
                          height: '100%',
                          background: 'linear-gradient(90deg, #0ea5e9, #34d399)',
                          transition: 'width 0.4s ease',
                        }}
                      />
                    </div>

                    <div className="mono" style={{ display: 'flex', justifyContent: 'space-between', fontSize: 11.5, color: '#94a3b8' }}>
                      <span>00:00.00</span>
                      <span>
                        {telem?.frames_processed ? `${telem.frames_processed.toLocaleString()} / ${(telem.total_frames || 0).toLocaleString()} frames (${(telem.stage_progress_pct || 0).toFixed(1)}%)` : 'Initializing NVDEC -> CUDA -> NVENC...'}
                      </span>
                      <span>{fmtTime(telem?.output_duration_sec ?? expectedRuntimeSec)}</span>
                    </div>

                    {/* DirectShow-Style Multi-Tap Live Preview Switcher: Processed · A/B Tap Split · Diagnostic · Original (Req #14, #16) */}
                    {(() => {
                      const effTapB = masterTapB < 0 ? (liveTaps.length > 0 ? liveTaps.length - 1 : -1) : masterTapB;
                      const labelOfTap = (idx: number) => {
                        const found = liveTaps.find((t) => t.index === idx);
                        if (found) return `Tap ${found.index}: ${found.label}`;
                        return idx === 0 ? 'Tap 0: Source' : 'Final Output';
                      };
                      const tapAUrl = `/api/groups/${group.group_id}/live-frame?tap=${masterTapA}&t=${liveTick}`;
                      const tapBUrl = `/api/groups/${group.group_id}/live-frame?tap=${effTapB}&t=${liveTick}`;
                      const diagUrl = `/api/groups/${group.group_id}/live-diagnostic/${encodeURIComponent(masterDiagId)}?tap_a=${masterTapA}&tap_b=${effTapB}&gain=6&t=${liveTick}`;
                      return (
                        <>
                          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', maxWidth: 960, width: '100%', margin: '4px auto 0', gap: 10, flexWrap: 'wrap' }}>
                            <div style={{ display: 'inline-flex', gap: 6, alignItems: 'center', flexWrap: 'wrap' }}>
                              <span style={{ fontSize: 11.5, color: '#94a3b8' }}>Live Preview:</span>
                              {(['processed', 'split', 'diagnostic', 'original'] as const).map((m) => (
                                <button
                                  key={m}
                                  type="button"
                                  onClick={() => setMasterPreviewMode(m)}
                                  className="btn"
                                  style={{
                                    fontSize: 11.5,
                                    padding: '3px 10px',
                                    background: masterPreviewMode === m ? 'rgba(56,189,248,0.22)' : 'rgba(15,23,42,0.65)',
                                    border: `1px solid ${masterPreviewMode === m ? '#38bdf8' : 'rgba(148,163,184,0.25)'}`,
                                    color: masterPreviewMode === m ? '#e0f2fe' : '#94a3b8',
                                  }}
                                >
                                  {m === 'processed' ? 'Tap View' : m === 'split' ? 'A/B Tap Split' : m === 'diagnostic' ? 'Diagnostic Tap' : 'Original'}
                                </button>
                              ))}
                            </div>

                            {liveTaps.length > 1 && (masterPreviewMode === 'split' || masterPreviewMode === 'diagnostic' || masterPreviewMode === 'processed') && (
                              <div style={{ display: 'inline-flex', alignItems: 'center', gap: 6, flexWrap: 'wrap', fontSize: 11.5, color: '#94a3b8' }}>
                                {(masterPreviewMode === 'split' || masterPreviewMode === 'diagnostic') && (
                                  <>
                                    <span>Tap A:</span>
                                    <select
                                      value={masterTapA}
                                      onChange={(e) => setMasterTapA(Number(e.target.value))}
                                      style={{ background: '#0f172a', color: '#e2e8f0', border: '1px solid rgba(148,163,184,0.3)', borderRadius: 5, padding: '2px 6px', fontSize: 11 }}
                                    >
                                      {liveTaps.map((t) => (
                                        <option key={t.index} value={t.index}>
                                          Tap {t.index}: {t.label}
                                        </option>
                                      ))}
                                    </select>
                                  </>
                                )}
                                <span>{masterPreviewMode === 'processed' ? 'Inspect Tap:' : 'Tap B:'}</span>
                                <select
                                  value={effTapB}
                                  onChange={(e) => setMasterTapB(Number(e.target.value))}
                                  style={{ background: '#0f172a', color: '#34d399', border: '1px solid rgba(52,211,153,0.4)', borderRadius: 5, padding: '2px 6px', fontSize: 11 }}
                                >
                                  {liveTaps.map((t) => (
                                    <option key={t.index} value={t.index}>
                                      Tap {t.index}: {t.label}
                                    </option>
                                  ))}
                                </select>
                              </div>
                            )}

                            {masterPreviewMode === 'diagnostic' && (
                              <div style={{ display: 'inline-flex', alignItems: 'center', gap: 6, fontSize: 11.5, color: '#94a3b8' }}>
                                <span>Diag:</span>
                                <select
                                  value={masterDiagId}
                                  onChange={(e) => setMasterDiagId(e.target.value)}
                                  style={{ background: '#0f172a', color: '#fbbf24', border: '1px solid rgba(251,191,36,0.45)', borderRadius: 5, padding: '2px 6px', fontSize: 11 }}
                                >
                                  {(liveDiagPlugins.length > 0
                                    ? liveDiagPlugins
                                    : [
                                        { id: 'diag_diff_heatmap', display_name: '6x Difference Heatmap', requires_two_taps: true },
                                        { id: 'diag_bad_edge_comb', display_name: 'Bad Edge & Interlace Comb', requires_two_taps: false },
                                        { id: 'diag_color_occupancy', display_name: 'Color Space Occupancy', requires_two_taps: false },
                                        { id: 'diag_block_grid', display_name: '8x8 MPEG Block Grid', requires_two_taps: false },
                                        { id: 'diag_seam_artifact', display_name: 'Boundary Seam Analyzer', requires_two_taps: true },
                                      ]
                                  ).map((dp) => (
                                    <option key={dp.id} value={dp.id}>
                                      {dp.name || dp.display_name || dp.id}
                                    </option>
                                  ))}
                                </select>
                              </div>
                            )}

                            {masterPreviewMode === 'split' && (
                              <div style={{ display: 'flex', alignItems: 'center', gap: 8, fontSize: 11.5, color: '#94a3b8' }}>
                                <span>A</span>
                                <input
                                  type="range"
                                  min={0}
                                  max={100}
                                  value={masterSplitPct}
                                  onChange={(e) => setMasterSplitPct(Number(e.target.value))}
                                  style={{ width: 140, accentColor: '#38bdf8', cursor: 'ew-resize' }}
                                />
                                <span style={{ color: '#34d399' }}>B ({masterSplitPct}%)</span>
                              </div>
                            )}
                          </div>

                          {/* Large Live GPU Stream Preview Window — Double-click for Fullscreen */}
                          <div
                            onDoubleClick={() => setFullscreenLive(true)}
                            title="Double-click to view fullscreen (ESC or double-click to return)"
                            style={{
                              position: 'relative',
                              width: '100%',
                              maxWidth: 960,
                              margin: '6px auto 0',
                              aspectRatio: '16 / 9',
                              borderRadius: 10,
                              overflow: 'hidden',
                              background: '#020617',
                              border: '1.5px solid rgba(56,189,248,0.45)',
                              cursor: masterPreviewMode === 'split' ? 'ew-resize' : 'zoom-in',
                            }}
                          >
                            {masterPreviewMode === 'split' ? (
                              <>
                                <img
                                  src={tapBUrl}
                                  alt="Live Mastering Tap B"
                                  style={{ position: 'absolute', inset: 0, width: '100%', height: '100%', objectFit: 'contain', display: 'block' }}
                                />
                                <img
                                  src={tapAUrl}
                                  alt="Live Mastering Tap A"
                                  style={{
                                    position: 'absolute',
                                    inset: 0,
                                    width: '100%',
                                    height: '100%',
                                    objectFit: 'contain',
                                    display: 'block',
                                    clipPath: `inset(0 ${100 - masterSplitPct}% 0 0)`,
                                  }}
                                />
                                <div
                                  style={{
                                    position: 'absolute',
                                    top: 0,
                                    bottom: 0,
                                    left: `${masterSplitPct}%`,
                                    width: 2,
                                    background: '#38bdf8',
                                    boxShadow: '0 0 8px rgba(56,189,248,0.85)',
                                    pointerEvents: 'none',
                                  }}
                                />
                                <div
                                  className="mono"
                                  style={{
                                    position: 'absolute',
                                    top: 10,
                                    left: 12,
                                    fontSize: 11,
                                    padding: '3px 8px',
                                    borderRadius: 5,
                                    background: 'rgba(2, 6, 23, 0.82)',
                                    color: '#cbd5e1',
                                  }}
                                >
                                  {labelOfTap(masterTapA)} | <span style={{ color: '#34d399' }}>{labelOfTap(effTapB)}</span>
                                </div>
                              </>
                            ) : masterPreviewMode === 'diagnostic' ? (
                              <>
                                <img
                                  src={diagUrl}
                                  alt={`Live Mastering Diagnostic ${masterDiagId}`}
                                  style={{ width: '100%', height: '100%', objectFit: 'contain', display: 'block' }}
                                />
                                <div
                                  className="mono"
                                  style={{
                                    position: 'absolute',
                                    top: 10,
                                    left: 12,
                                    fontSize: 11,
                                    padding: '3px 8px',
                                    borderRadius: 5,
                                    background: 'rgba(2, 6, 23, 0.85)',
                                    border: '1px solid rgba(251,191,36,0.5)',
                                    color: '#fbbf24',
                                  }}
                                >
                                  DIAGNOSTIC: {masterDiagId} ({labelOfTap(masterTapA)} vs {labelOfTap(effTapB)})
                                </div>
                              </>
                            ) : (
                              <>
                                <img
                                  src={
                                    masterPreviewMode === 'original'
                                      ? `/api/groups/${group.group_id}/live-frame?which=original&t=${liveTick}`
                                      : tapBUrl
                                  }
                                  alt={`Live Mastering ${masterPreviewMode} Preview`}
                                  style={{ width: '100%', height: '100%', objectFit: 'contain', display: 'block' }}
                                />
                                <div
                                  className="mono"
                                  style={{
                                    position: 'absolute',
                                    top: 10,
                                    left: 12,
                                    fontSize: 11,
                                    padding: '3px 8px',
                                    borderRadius: 5,
                                    background: 'rgba(2, 6, 23, 0.82)',
                                    border: `1px solid ${masterPreviewMode === 'processed' ? 'rgba(52,211,153,0.5)' : 'rgba(148,163,184,0.4)'}`,
                                    color: masterPreviewMode === 'processed' ? '#34d399' : '#cbd5e1',
                                  }}
                                >
                                  {masterPreviewMode === 'processed' ? labelOfTap(effTapB) : 'ORIGINAL SOURCE (Tap 0)'}
                                </div>
                              </>
                            )}
                            <div
                              className="mono"
                              style={{
                                position: 'absolute',
                                top: 10,
                                right: 12,
                                fontSize: 11,
                                padding: '4px 9px',
                                borderRadius: 6,
                                background: 'rgba(2, 6, 23, 0.82)',
                                border: '1px solid rgba(56,189,248,0.4)',
                                color: '#7dd3fc',
                              }}
                            >
                              Double-click for Fullscreen
                            </div>
                            <div
                              className="mono"
                              style={{
                                position: 'absolute',
                                bottom: 10,
                                left: 12,
                                right: 12,
                                display: 'flex',
                                justifyContent: 'space-between',
                                fontSize: 12,
                                padding: '6px 10px',
                                borderRadius: 6,
                                background: 'rgba(2, 6, 23, 0.84)',
                                color: '#e2e8f0',
                              }}
                            >
                              <span>
                                Output: <strong style={{ color: '#34d399' }}>{fmtTime(telem?.output_pts_sec ?? 0)}</strong> / {fmtTime(telem?.output_duration_sec ?? expectedRuntimeSec)}
                              </span>
                              <span style={{ color: '#38bdf8' }}>
                                {telem?.fps ? `${telem.fps.toFixed(1)} fps` : 'GPU VRAM'}
                                {telem?.eta_sec != null ? ` · ETA ${fmtTime(telem.eta_sec)}` : ''}
                              </span>
                            </div>
                          </div>
                        </>
                      );
                    })()}
                  </div>
                )}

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
                  <div className="mono" style={{ fontSize: 12, color: '#cbd5e1', background: 'rgba(15,23,42,0.7)', padding: 12, borderRadius: 8, display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 12, flexWrap: 'wrap' }}>
                    <div>
                      <div><strong>Final Output:</strong> {group.lossless_master.assembly_report.output_path}</div>
                      {(group.lossless_master.assembly_report.output_codec || group.lossless_master.assembly_report.output_container) && (
                        <div style={{ marginTop: 4 }}>
                          <strong>Format:</strong>{' '}
                          {group.lossless_master.assembly_report.output_codec || 'h264_nvenc'} ·{' '}
                          {(group.lossless_master.assembly_report.output_container || 'mp4').toUpperCase()} ·{' '}
                          {group.lossless_master.assembly_report.video_bitrate_kbps && group.lossless_master.assembly_report.video_bitrate_kbps > 0
                            ? `${group.lossless_master.assembly_report.video_bitrate_kbps} kbps video`
                            : (group.lossless_master.assembly_report.output_quality || 'auto')} ·{' '}
                          {group.lossless_master.assembly_report.audio_bitrate_kbps && group.lossless_master.assembly_report.audio_bitrate_kbps > 0
                            ? `${group.lossless_master.assembly_report.audio_bitrate_kbps} kbps audio`
                            : 'audio copy'}
                        </div>
                      )}
                      {group.lossless_master.assembly_report.preserved_original_path && (
                        <div style={{ marginTop: 4 }}><strong>Original Source (Untouched):</strong> {group.lossless_master.assembly_report.preserved_original_path}</div>
                      )}
                      {group.lossless_master.assembly_report.cutsheet_path && (
                        <div style={{ marginTop: 4 }}><strong>Portable Cutsheet:</strong> {group.lossless_master.assembly_report.cutsheet_path}</div>
                      )}
                    </div>
                    <button
                      type="button"
                      disabled={!masterAvailable}
                      title={!masterAvailable ? 'Rendered master is no longer in VRAM or on disk' : undefined}
                      onClick={() => {
                        const sUrl =
                          group.lossless_master?.stream_url ||
                          `/api/groups/${encodeURIComponent(group.group_id)}/stream-master`;
                        const dName =
                          group.lossless_master?.download_filename || `${group.title}_vidclean.mp4`;
                        void saveMasterStreamToDisk(group.group_id, sUrl, dName, true);
                      }}
                      className="btn btn-primary"
                      style={{ fontSize: 12.5, display: 'inline-flex', alignItems: 'center', gap: 6, whiteSpace: 'nowrap' }}
                    >
                      <Play size={13} />{' '}
                      {remoteOutputDirHandlesRef.current.has(group.group_id)
                        ? `Save to "${remoteOutputDirHandlesRef.current.get(group.group_id).name}/"`
                        : 'Stream / Save Master'}
                    </button>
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

            {/* === TAB 5: DIAGNOSTICS, DROPOUTS, MULTI-BUG BLUEPRINT & STREAM FINGERPRINT === */}
            {tab === 'diagnostics' && (
              <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
                {/* Scanner Controls & Stream Identity */}
                <div className="card" style={{ padding: 16, display: 'flex', flexDirection: 'column', gap: 12 }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 10 }}>
                    <div>
                      <div style={{ fontWeight: 700, fontSize: 15 }}>
                        GPU VRAM Diagnostics — Syntax, Decoded Dropouts, Multi-BUG Blueprint &amp; Stream Fingerprint
                      </div>
                      <div style={{ fontSize: 12, color: '#94a3b8', marginTop: 2 }}>
                        Saves all reports to SQLite and portable JSON files alongside local videos (downloadable in streaming mode).
                      </div>
                    </div>
                    <div style={{ display: 'flex', alignItems: 'center', gap: 12, flexWrap: 'wrap' }}>
                      <label style={{ display: 'flex', alignItems: 'center', gap: 5, fontSize: 12, cursor: 'pointer' }}>
                        <input type="checkbox" checked={diagOpts.run_syntax} onChange={(e) => setDiagOpts((p) => ({ ...p, run_syntax: e.target.checked }))} />
                        Syntax
                      </label>
                      <label style={{ display: 'flex', alignItems: 'center', gap: 5, fontSize: 12, cursor: 'pointer' }}>
                        <input type="checkbox" checked={diagOpts.run_dropouts} onChange={(e) => setDiagOpts((p) => ({ ...p, run_dropouts: e.target.checked }))} />
                        Decoded Dropouts
                      </label>
                      <label style={{ display: 'flex', alignItems: 'center', gap: 5, fontSize: 12, cursor: 'pointer' }}>
                        <input type="checkbox" checked={diagOpts.run_bugs} onChange={(e) => setDiagOpts((p) => ({ ...p, run_bugs: e.target.checked }))} />
                        Multi-BUG Blueprint
                      </label>
                      <button
                        className="btn btn-primary"
                        onClick={runDiagnostics}
                        disabled={diagLoading || !sourceAvailable}
                        title={!sourceAvailable ? 'Source video is no longer available' : undefined}
                        style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: 12.5 }}
                      >
                        {diagLoading ? <Loader2 size={14} className="spin" /> : <Activity size={14} />}
                        {diagLoading ? 'Scanning in GPU VRAM...' : 'Run Diagnostics Scan'}
                      </button>
                    </div>
                  </div>

                  {diagData?.stream_uid && (
                    <div className="mono" style={{ padding: 10, borderRadius: 8, background: 'rgba(15,23,42,0.75)', border: '1px solid rgba(56,189,248,0.28)', fontSize: 11.5, display: 'flex', flexDirection: 'column', gap: 4 }}>
                      <div><strong style={{ color: '#38bdf8' }}>Stream UID:</strong> {diagData.stream_uid}</div>
                      {diagData.content_fp && (
                        <div><strong style={{ color: '#34d399' }}>Content Fingerprint:</strong> {diagData.content_fp} {diagData.audio_fp ? `· Audio: ${diagData.audio_fp}` : ''}</div>
                      )}
                      {Array.isArray(diagData.matching_versions) && diagData.matching_versions.length > 0 && (
                        <div style={{ color: '#fde68a', marginTop: 2 }}>
                          <strong>Matched Alternate Versions in DB:</strong>{' '}
                          {diagData.matching_versions.map((m: any) => `${m.group_title} (${m.resolution}, ${m.similarity_pct}% match)`).join(' · ')}
                        </div>
                      )}
                    </div>
                  )}
                </div>

                {/* Report 1: Bitstream Syntax */}
                {diagData?.reports?.syntax && (
                  <div className="card" style={{ padding: 14, display: 'flex', flexDirection: 'column', gap: 10 }}>
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 8 }}>
                      <div style={{ fontWeight: 700, fontSize: 14 }}>
                        1. Bitstream Syntax &amp; Container Integrity Report —{' '}
                        <span className="mono" style={{ color: diagData.reports.syntax.summary?.total_events ? '#fbbf24' : '#34d399' }}>
                          {diagData.reports.syntax.summary?.total_events || 0} events
                        </span>
                      </div>
                      <a
                        href={`/api/groups/${encodeURIComponent(group.group_id)}/reports/syntax`}
                        download
                        className="btn btn-ghost"
                        style={{ textDecoration: 'none', fontSize: 11.5 }}
                      >
                        Download Syntax JSON
                      </a>
                    </div>
                    <div className="mono" style={{ fontSize: 11.5, color: '#94a3b8' }}>
                      Video Pkts: {(diagData.reports.syntax.summary?.total_video_packets || 0).toLocaleString()} ·
                      Audio Pkts: {(diagData.reports.syntax.summary?.total_audio_packets || 0).toLocaleString()} ·
                      Audio Syntax Errs: {diagData.reports.syntax.summary?.audio_syntax_errors || 0} ·
                      PTS Gaps: {diagData.reports.syntax.summary?.pts_discontinuities || 0} ·
                      {diagData.reports.syntax.summary?.elapsed_sec}s
                    </div>
                    {(diagData.reports.syntax.report?.events || []).length > 0 && (
                      <div style={{ maxHeight: 220, overflowY: 'auto', display: 'flex', flexDirection: 'column', gap: 4 }}>
                        {(diagData.reports.syntax.report?.events || []).slice(0, 60).map((ev: any) => (
                          <div key={ev.id} className="mono" style={{ fontSize: 11.5, padding: '5px 8px', borderRadius: 5, background: 'rgba(15,23,42,0.6)', border: `1px solid ${ev.severity === 'high' ? 'rgba(239,68,68,0.4)' : 'rgba(245,158,11,0.35)'}` }}>
                            <strong style={{ color: ev.severity === 'high' ? '#f87171' : '#fbbf24' }}>[{ev.stream.toUpperCase()} {ev.kind}]</strong>{' '}
                            {fmtTime(ev.start_sec)} → {fmtTime(ev.end_sec)} ({ev.duration_sec}s, {ev.packet_count} pkts) — {ev.detail}
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                )}

                {/* Report 2: Decoded A/V Signal Dropouts */}
                {diagData?.reports?.signal_dropout && (
                  <div className="card" style={{ padding: 14, display: 'flex', flexDirection: 'column', gap: 10 }}>
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 8 }}>
                      <div style={{ fontWeight: 700, fontSize: 14 }}>
                        2. Decoded Audio/Video Dropout &amp; Corruption Report —{' '}
                        <span className="mono" style={{ color: diagData.reports.signal_dropout.summary?.total_events ? '#fbbf24' : '#34d399' }}>
                          {diagData.reports.signal_dropout.summary?.total_events || 0} events
                        </span>
                      </div>
                      <a
                        href={`/api/groups/${encodeURIComponent(group.group_id)}/reports/signal_dropout`}
                        download
                        className="btn btn-ghost"
                        style={{ textDecoration: 'none', fontSize: 11.5 }}
                      >
                        Download Dropouts JSON
                      </a>
                    </div>
                    <div className="mono" style={{ fontSize: 11.5, color: '#94a3b8' }}>
                      Video Dropouts: {diagData.reports.signal_dropout.summary?.video_events || 0} ·
                      Audio Dropouts: {diagData.reports.signal_dropout.summary?.audio_events || 0} ·
                      Frames Inspected: {diagData.reports.signal_dropout.summary?.frames_inspected || 0} ·
                      {diagData.reports.signal_dropout.summary?.elapsed_sec}s
                    </div>
                    {(diagData.reports.signal_dropout.report?.events || []).length > 0 && (
                      <div style={{ maxHeight: 220, overflowY: 'auto', display: 'flex', flexDirection: 'column', gap: 4 }}>
                        {(diagData.reports.signal_dropout.report?.events || []).slice(0, 60).map((ev: any) => (
                          <div key={ev.id} className="mono" style={{ fontSize: 11.5, padding: '5px 8px', borderRadius: 5, background: 'rgba(15,23,42,0.6)', border: `1px solid ${ev.severity === 'high' ? 'rgba(239,68,68,0.4)' : 'rgba(245,158,11,0.35)'}` }}>
                            <strong style={{ color: ev.severity === 'high' ? '#f87171' : '#fbbf24' }}>[{ev.domain.toUpperCase()} {ev.kind}]</strong>{' '}
                            {fmtTime(ev.start_sec)} → {fmtTime(ev.end_sec)} ({ev.duration_sec}s) — {ev.detail}{' '}
                            <span style={{ color: '#38bdf8' }}>→ {ev.recommended_action}</span>
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                )}

                {/* Report 3: Multi-BUG Blueprint */}
                {diagData?.reports?.bug_blueprint && (
                  <div className="card" style={{ padding: 14, display: 'flex', flexDirection: 'column', gap: 10 }}>
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 8 }}>
                      <div style={{ fontWeight: 700, fontSize: 14 }}>
                        3. Multi-BUG Blueprint Report —{' '}
                        <span className="mono" style={{ color: '#38bdf8' }}>
                          {diagData.reports.bug_blueprint.summary?.total_bugs || 0} BUG(s) · max {diagData.reports.bug_blueprint.summary?.max_simultaneous_bugs || 0} simultaneous
                        </span>
                      </div>
                      <a
                        href={`/api/groups/${encodeURIComponent(group.group_id)}/reports/bug_blueprint`}
                        download
                        className="btn btn-ghost"
                        style={{ textDecoration: 'none', fontSize: 11.5 }}
                      >
                        Download BUG Blueprint JSON
                      </a>
                    </div>
                    <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(340px, 1fr))', gap: 12 }}>
                      {(diagData.reports.bug_blueprint.report?.bugs || []).map((b: any) => {
                        const isBanner = b.classification === 'promo_banner';
                        const ivs: any[] = Array.isArray(b.intervals) ? b.intervals : [];
                        const accent = isBanner ? '#f59e0b' : '#38bdf8';
                        const firstJump = (() => {
                          if (Number.isFinite(Number(b.peak_sec))) return Number(b.peak_sec);
                          if (ivs.length > 0) {
                            const iv0 = ivs[0];
                            return Number.isFinite(Number(iv0.peak_sec))
                              ? Number(iv0.peak_sec)
                              : Math.round(((Number(iv0.start_sec || 0) + Number(iv0.end_sec || 0)) * 0.5) * 10) / 10;
                          }
                          return 120;
                        })();
                        return (
                          <div
                            key={b.bug_id}
                            style={{
                              padding: 12,
                              borderRadius: 8,
                              background: 'rgba(15,23,42,0.75)',
                              border: `1px solid ${isBanner ? 'rgba(245,158,11,0.42)' : 'rgba(56,189,248,0.34)'}`,
                              display: 'flex',
                              flexDirection: 'column',
                              gap: 8,
                            }}
                          >
                            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 6 }}>
                              <span className="mono" style={{ fontWeight: 700, fontSize: 13, color: accent }}>
                                {b.bug_id} · {b.region}
                              </span>
                              <span
                                className="mono"
                                style={{
                                  fontSize: 10.5,
                                  padding: '2px 7px',
                                  borderRadius: 4,
                                  background: isBanner ? 'rgba(245,158,11,0.2)' : 'rgba(168,85,247,0.2)',
                                  color: isBanner ? '#fde68a' : '#d8b4fe',
                                }}
                              >
                                {b.classification}
                              </span>
                            </div>
                            {(() => {
                              const bb: number[] = Array.isArray(b.bbox_px) && b.bbox_px.length === 4 ? b.bbox_px : [];
                              const resArr: number[] = Array.isArray(diagData.reports.bug_blueprint.report?.resolution)
                                ? diagData.reports.bug_blueprint.report.resolution
                                : [];
                              const cropUrl = bb.length === 4
                                ? `/api/groups/${encodeURIComponent(group.group_id)}/bug-crop?ts=${firstJump.toFixed(2)}&x=${bb[0]}&y=${bb[1]}&w=${bb[2]}&h=${bb[3]}&pad=${isBanner ? 24 : 18}${resArr.length === 2 ? `&src_w=${resArr[0]}&src_h=${resArr[1]}` : ''}`
                                : null;
                              if (!cropUrl && !b.mask_png_b64) return null;
                              return (
                                <div style={{ display: 'flex', flexDirection: isBanner ? 'column' : 'row', gap: 6 }}>
                                  {cropUrl && (
                                    <div style={{ flex: 1, background: '#020617', padding: 5, borderRadius: 6, textAlign: 'center', border: '1px solid rgba(148,163,184,0.2)' }}>
                                      <div className="mono" style={{ fontSize: 9.5, color: '#94a3b8', marginBottom: 3 }}>
                                        Frame Crop @ {fmtTime(firstJump)}
                                      </div>
                                      <img
                                        src={cropUrl}
                                        alt={`${b.bug_id} color crop`}
                                        loading="lazy"
                                        style={{ maxHeight: isBanner ? 110 : 80, maxWidth: '100%', objectFit: 'contain', borderRadius: 3 }}
                                      />
                                    </div>
                                  )}
                                  {b.mask_png_b64 && (
                                    <div style={{ flex: 1, background: '#020617', padding: 5, borderRadius: 6, textAlign: 'center', border: '1px solid rgba(148,163,184,0.2)' }}>
                                      <div className="mono" style={{ fontSize: 9.5, color: '#94a3b8', marginBottom: 3 }}>
                                        Detected Mask
                                      </div>
                                      <img
                                        src={b.mask_png_b64}
                                        alt={b.bug_id}
                                        style={{ maxHeight: isBanner ? 72 : 80, maxWidth: '100%', objectFit: 'contain' }}
                                      />
                                    </div>
                                  )}
                                </div>
                              );
                            })()}
                            <div className="mono" style={{ fontSize: 11, color: '#cbd5e1' }}>
                              BBox: [{(b.bbox_px || []).join(', ')}] · Alpha: ~{b.estimated_alpha} · On-screen: <strong>{b.presence_pct}%</strong>
                            </div>

                            {/* Visual Timeline Presence Bar across full movie duration */}
                            {durationSec > 1 && ivs.length > 0 && (
                              <div style={{ display: 'flex', flexDirection: 'column', gap: 3 }}>
                                <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 10, color: '#64748b' }} className="mono">
                                  <span>0:00</span>
                                  <span>Active Timeline ({ivs.length} span{ivs.length === 1 ? '' : 's'})</span>
                                  <span>{fmtTime(durationSec)}</span>
                                </div>
                                <div
                                  style={{
                                    position: 'relative',
                                    height: 10,
                                    borderRadius: 4,
                                    background: '#020617',
                                    border: '1px solid rgba(148,163,184,0.22)',
                                    overflow: 'hidden',
                                  }}
                                >
                                  {ivs.map((iv: any, idxIv: number) => {
                                    const leftPct = Math.max(0, Math.min(100, (100 * Number(iv.start_sec || 0)) / durationSec));
                                    const widthPct = Math.max(1.2, Math.min(100 - leftPct, (100 * Math.max(1, Number(iv.end_sec || 0) - Number(iv.start_sec || 0))) / durationSec));
                                    return (
                                      <div
                                        key={idxIv}
                                        title={`${fmtTime(iv.start_sec)} → ${fmtTime(iv.end_sec)}`}
                                        style={{
                                          position: 'absolute',
                                          top: 0,
                                          bottom: 0,
                                          left: `${leftPct}%`,
                                          width: `${widthPct}%`,
                                          background: accent,
                                          opacity: 0.9,
                                        }}
                                      />
                                    );
                                  })}
                                </div>
                              </div>
                            )}

                            {/* All Active Time Offsets (untruncated, clickable to jump directly into Processing Lab!) */}
                            <div style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
                              <div style={{ fontSize: 11, fontWeight: 600, color: '#94a3b8' }}>
                                Active Time Offsets (click any span to inspect in Processing Lab):
                              </div>
                              <div style={{ display: 'flex', flexWrap: 'wrap', gap: 5, maxHeight: 110, overflowY: 'auto' }}>
                                {ivs.map((iv: any, idxIv: number) => {
                                  const s = Number(iv.start_sec || 0);
                                  const e = Number(iv.end_sec || s + 4);
                                  const durIv = Number(iv.duration_sec ?? Math.max(0.1, e - s));
                                  const jumpT = Number.isFinite(Number(iv.peak_sec))
                                    ? Number(iv.peak_sec)
                                    : Math.round(((s + e) * 0.5) * 10) / 10;
                                  return (
                                    <button
                                      key={idxIv}
                                      type="button"
                                      className="btn btn-ghost mono"
                                      onClick={() => jumpToBugOrBannerInLab(jumpT)}
                                      title={`Open Processing Lab @ ${fmtTime(jumpT)} and test current chain`}
                                      style={{
                                        fontSize: 11,
                                        padding: '3px 7px',
                                        borderColor: isBanner ? 'rgba(245,158,11,0.45)' : 'rgba(56,189,248,0.4)',
                                        background: isBanner ? 'rgba(245,158,11,0.1)' : 'rgba(56,189,248,0.08)',
                                        color: '#f1f5f9',
                                      }}
                                    >
                                      {fmtTime(s)} → {fmtTime(e)} <span style={{ color: '#94a3b8' }}>({durIv.toFixed(0)}s)</span>
                                    </button>
                                  );
                                })}
                              </div>
                            </div>

                            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginTop: 2, paddingTop: 6, borderTop: '1px solid rgba(148,163,184,0.14)', gap: 6, flexWrap: 'wrap' }}>
                              <span className="mono" style={{ fontSize: 10.5, color: b.review_status === 'rejected' ? '#f87171' : '#34d399' }}>
                                {b.review_status === 'rejected' ? 'REJECTED (skip)' : 'APPROVED'}
                              </span>
                              <div style={{ display: 'flex', gap: 5, flexWrap: 'wrap' }}>
                                <button
                                  type="button"
                                  className="btn btn-ghost"
                                  onClick={() => jumpToBugOrBannerInLab(firstJump)}
                                  style={{ fontSize: 10.5, padding: '2px 8px', borderColor: accent, color: accent }}
                                >
                                  Inspect in Lab @ {fmtTime(firstJump)}
                                </button>
                                <button
                                  className="btn btn-ghost"
                                  onClick={() => reviewBug(b.bug_id, 'approved')}
                                  style={{ fontSize: 10.5, padding: '2px 7px', borderColor: b.review_status !== 'rejected' ? '#10b981' : undefined, color: '#6ee7b7' }}
                                >
                                  Approve
                                </button>
                                <button
                                  className="btn btn-ghost"
                                  onClick={() => reviewBug(b.bug_id, 'rejected')}
                                  style={{ fontSize: 10.5, padding: '2px 7px', borderColor: b.review_status === 'rejected' ? '#ef4444' : undefined, color: '#fca5a5' }}
                                >
                                  Reject
                                </button>
                              </div>
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  </div>
                )}
              </div>
            )}

            {/* TAB 6: COMMERCIAL ARCHIVE (AI SUMMARIES, TRANSCRIPTS & AIRINGS) */}
            {tab === 'ad_archive' && <CommercialArchivePanel onStatusMessage={setBusyMsg} />}

            {/* TAB 7: V2 DATABASE & RUNTIME INSPECTOR */}
            {tab === 'inspector' && <DbInspectorPanel groupId={group?.group_id} />}

            {tab === 'ai_training' && <AiTrainingPanel />}
          </div>
        ) : (
          <div style={{ flex: 1, display: 'flex', flexDirection: 'column', alignItems: 'center', justifyContent: 'center', gap: 12, color: '#94a3b8' }}>
            <Film size={40} color="#38bdf8" />
            <div style={{ fontSize: 16, fontWeight: 600 }}>Select a video from the queue or click &ldquo;Add File(s) / Batch&rdquo;</div>
            <Activity size={16} />
          </div>
        )}
      </main>

      {/* Fullscreen Live Mastering Monitor (double-click or ESC to exit) */}
      {fullscreenLive && group && (
        <div
          onDoubleClick={() => setFullscreenLive(false)}
          style={{
            position: 'fixed',
            inset: 0,
            zIndex: 2000,
            background: '#000',
            display: 'flex',
            flexDirection: 'column',
            cursor: 'zoom-out',
          }}
        >
          <div style={{ flex: 1, position: 'relative', overflow: 'hidden' }}>
            <img
              src={`/api/groups/${group.group_id}/live-frame?t=${liveTick}`}
              alt="Fullscreen Live Mastering Preview"
              style={{ width: '100%', height: '100%', objectFit: 'contain', display: 'block' }}
            />
            <div
              className="mono"
              style={{
                position: 'absolute',
                top: 16,
                right: 20,
                padding: '6px 12px',
                borderRadius: 6,
                background: 'rgba(2, 6, 23, 0.82)',
                border: '1px solid rgba(148,163,184,0.3)',
                color: '#cbd5e1',
                fontSize: 12,
              }}
            >
              Double-click or press ESC to return to UI
            </div>
          </div>
          <div
            style={{
              padding: '12px 24px',
              background: 'rgba(9, 13, 22, 0.96)',
              borderTop: '1px solid rgba(56,189,248,0.3)',
              display: 'flex',
              flexDirection: 'column',
              gap: 8,
            }}
          >
            <div className="mono" style={{ display: 'flex', justifyContent: 'space-between', fontSize: 14 }}>
              <span>
                {group.title} — Output:{' '}
                <strong style={{ color: '#34d399' }}>{fmtTime(telem?.output_pts_sec ?? 0)}</strong> /{' '}
                {fmtTime(telem?.output_duration_sec ?? expectedRuntimeSec)}
              </span>
              <span style={{ color: '#38bdf8' }}>
                {telem?.fps ? `${telem.fps.toFixed(1)} fps` : 'GPU VRAM'}
                {telem?.total_frames ? ` · ${telem.frames_processed.toLocaleString()} / ${telem.total_frames.toLocaleString()} frames` : ''}
                {telem?.eta_sec != null ? ` · ETA ${fmtTime(telem.eta_sec)}` : ''}
              </span>
            </div>
            <div style={{ height: 8, borderRadius: 4, background: '#1e293b', overflow: 'hidden' }}>
              <div
                style={{
                  width: `${Math.min(100, telem?.stage_progress_pct ?? 0)}%`,
                  height: '100%',
                  background: 'linear-gradient(90deg, #0ea5e9, #34d399)',
                  transition: 'width 0.4s ease',
                }}
              />
            </div>
          </div>
        </div>
      )}

      <AddGroupModal
        open={addOpen}
        onClose={() => setAddOpen(false)}
        onCreated={(gid, outputDirHandles) => {
          if (outputDirHandles) {
            for (const [id, handle] of Object.entries(outputDirHandles)) {
              remoteOutputDirHandlesRef.current.set(id, handle);
            }
          }
          setTab('commercials');
          setSelectedBreakIdx(0);
          setBusyMsg(null);
          fetchGroups();
          if (gid) setSelectedId(gid);
        }}
      />
    </div>
  );
}
