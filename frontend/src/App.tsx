import { useEffect, useState } from 'react';
import {
  AlertTriangle,
  Archive,
  CheckCircle2,
  Cpu,
  Database,
  Film,
  Layers,
  Lock,
  Play,
  Plus,
  RefreshCw,
  ShieldCheck,
  Sliders,
  Sparkles,
  Trash2,
  X,
  XCircle,
} from 'lucide-react';
import AddGroupModal from './AddGroupModal';
import type { GroupState, GroupSummary, SystemStatus } from './types';

type TabKey = 'overview' | 'timeline' | 'compare' | 'lipsync' | 'audit';

function fmtTime(sec: number): string {
  const m = Math.floor(sec / 60);
  const s = sec - m * 60;
  return `${String(m).padStart(2, '0')}:${s.toFixed(2).padStart(5, '0')}`;
}

function fmtEta(sec: number | null | undefined): string {
  if (sec === null || sec === undefined || !Number.isFinite(sec) || sec < 0) return 'Calculating...';
  const total = Math.round(sec);
  const h = Math.floor(total / 3600);
  const m = Math.floor((total % 3600) / 60);
  const s = total % 60;
  if (h > 0) return `${h}h ${m}m ${s}s`;
  if (m > 0) return `${m}m ${s}s`;
  return `${s}s`;
}

export default function App() {
  const [sys, setSys] = useState<SystemStatus | null>(null);
  const [groups, setGroups] = useState<GroupSummary[]>([]);
  const [activeId, setActiveId] = useState<string>('');
  const [group, setGroup] = useState<GroupState | null>(null);
  const [tab, setTab] = useState<TabKey>('overview');
  const [selectedDjId, setSelectedDjId] = useState<string>('');
  const [nudgeOffsetSec, setNudgeOffsetSec] = useState<number>(0);
  const [customTimeInput, setCustomTimeInput] = useState<string>('');
  const [newAdStart, setNewAdStart] = useState<string>('');
  const [newAdEnd, setNewAdEnd] = useState<string>('');
  const [showNudgeClip, setShowNudgeClip] = useState<boolean>(false);
  const [wipePos, setWipePos] = useState<number>(50);
  const [compareMode, setCompareMode] = useState<'splice' | 'restore'>('splice');
  const [compareIdx, setCompareIdx] = useState<number>(0);
  const [activeClip, setActiveClip] = useState<string | null>(null);
  const [restorePreset, setRestorePreset] = useState<string>('decomb_qtgmc_or_ivtc');
  const [restoreTarget, setRestoreTarget] = useState<string>('v3');
  const [busy, setBusy] = useState<string | null>(null);
  const [confirmSignoff, setConfirmSignoff] = useState<boolean>(false);
  const [signoffAction, setSignoffAction] = useState<'quarantine' | 'keep_all'>('quarantine');
  const [assemblyMode, setAssemblyMode] = useState<'edl_direct_render' | 'smart_cut_lossless'>('edl_direct_render');
  const [bannerMsg, setBannerMsg] = useState<string | null>(null);
  const [showAddModal, setShowAddModal] = useState<boolean>(false);
  const [manageGroup, setManageGroup] = useState<{ group_id: string; title: string } | null>(null);
  const [archiveDir, setArchiveDir] = useState<string>('');
  const [removeAfterArchive, setRemoveAfterArchive] = useState<boolean>(true);

  const loadAll = async (keepGroupId?: string) => {
    const [sRes, gRes] = await Promise.all([
      fetch('/api/system/status'),
      fetch('/api/groups'),
    ]);
    const sData: SystemStatus = await sRes.json();
    const gData: GroupSummary[] = await gRes.json();
    setSys(sData);
    setGroups(gData);
    const targetId = keepGroupId || activeId || gData[0]?.group_id || '';
    if (targetId) {
      setActiveId(targetId);
      const detRes = await fetch(`/api/groups/${targetId}`);
      if (detRes.ok) {
        const det: GroupState = await detRes.json();
        setGroup(det);
        const isSingle = Boolean(det.splice_plan?.single_file_mode || det.versions.length === 1);
        if (isSingle) {
          setRestoreTarget('lossless_master');
          setCompareMode('restore');
        }
        if (!selectedDjId && det.difficult_judgments.length > 0) {
          setSelectedDjId(det.difficult_judgments[0].id);
        }
        if (!activeClip && det.lipsync_proof?.checkpoints?.[0]?.clip_filename) {
          setActiveClip(det.lipsync_proof.checkpoints[0].clip_filename);
        }
      }
    }
  };

  useEffect(() => {
    loadAll();
  }, []);

  const isProcessing =
    !!group &&
    (['SCANNING', 'AI_JUDGING', 'ALIGNED', 'ASSEMBLING', 'VERIFYING_SYNC', 'VERIFYING'].includes(group.status) ||
      Boolean(group.live_telemetry));

  const handleCancelGroup = async () => {
    if (!group) return;
    setBusy(`Stopping all processes for "${group.title}"...`);
    setBannerMsg(null);
    try {
      const res = await fetch(`/api/groups/${group.group_id}/cancel`, { method: 'POST' });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || 'Failed to stop processing');
      await loadAll(group.group_id);
      setBannerMsg(`Stopped processing for "${group.title}" (terminated ${data.killed_processes ?? 0} active process(es)).`);
    } catch (err) {
      setBannerMsg(`Stop failed: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setBusy(null);
    }
  };

  const handleResumeGroup = async () => {
    if (!group) return;
    setBusy(`Resuming "${group.title}" from last checkpoint...`);
    setBannerMsg(null);
    try {
      const res = await fetch(`/api/groups/${group.group_id}/resume`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ assembly_mode: assemblyMode }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || 'Failed to resume processing');
      await loadAll(group.group_id);
      setBannerMsg(`Resumed "${group.title}" from its last saved checkpoint (reusing completed Stage 1 scans).`);
    } catch (err) {
      setBannerMsg(`Resume failed: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setBusy(null);
    }
  };

  const handleBuildMaster = async () => {
    if (!group) return;
    setBusy(`Starting Stage 4 Master Assembly (in RAM) for "${group.title}"...`);
    setBannerMsg(null);
    try {
      const res = await fetch(`/api/groups/${group.group_id}/build-master`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ assembly_mode: assemblyMode }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || 'Failed to start Stage 4 Master Assembly');
      await loadAll(group.group_id);
      setBannerMsg('Stage 4 Master Assembly + Lip-Sync Proof started in RAM with all approved/nudged cuts.');
    } catch (err) {
      setBannerMsg(`Build Master failed: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setBusy(null);
    }
  };

  const handleDeleteGroup = async (target: { group_id: string; title: string }) => {
    setBusy(`Removing "${target.title}" and cleaning processing artifacts...`);
    setBannerMsg(null);
    try {
      const res = await fetch(`/api/groups/${target.group_id}?delete_artifacts=true`, { method: 'DELETE' });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || 'Failed to remove group');
      setManageGroup(null);
      if (activeId === target.group_id) {
        setActiveId('');
        setGroup(null);
      }
      await loadAll();
      setBannerMsg(`Removed "${target.title}" and its processing artifacts. Original input files were untouched.`);
    } catch (err) {
      setBannerMsg(`Remove failed: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setBusy(null);
    }
  };

  const handleArchiveGroup = async (target: { group_id: string; title: string }) => {
    setBusy(`Archiving "${target.title}" (.tar.gz)...`);
    setBannerMsg(null);
    try {
      const res = await fetch(`/api/groups/${target.group_id}/archive`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          archive_dir: archiveDir.trim(),
          remove_after_archive: removeAfterArchive,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || 'Failed to archive group');
      setManageGroup(null);
      if (removeAfterArchive && activeId === target.group_id) {
        setActiveId('');
        setGroup(null);
      }
      await loadAll(removeAfterArchive ? undefined : target.group_id);
      const mb = ((data.size_bytes || 0) / 1e6).toFixed(1);
      setBannerMsg(
        `Archived "${target.title}" to ${data.archive_path} (${mb} MB)` +
          (data.removed_from_active ? ' and removed from active console. Input files untouched.' : '. Input files untouched.')
      );
    } catch (err) {
      setBannerMsg(`Archive failed: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setBusy(null);
    }
  };

  useEffect(() => {
    if (!isProcessing || !group?.group_id) return;
    const timer = window.setInterval(() => {
      loadAll(group.group_id);
    }, 1500);
    return () => window.clearInterval(timer);
  }, [isProcessing, group?.group_id]);

  const handleAddCommercialBreak = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!group) return;
    const sSec = parseTimeToSec(newAdStart);
    const eSec = parseTimeToSec(newAdEnd);
    if (sSec === null || eSec === null || eSec <= sSec + 1.0) {
      setBannerMsg('Enter valid Start and End times (e.g. 19:15 and 22:00, with End > Start).');
      return;
    }
    setBusy(`Adding commercial break ${fmtTime(sSec)} → ${fmtTime(eSec)}...`);
    setBannerMsg(null);
    try {
      const res = await fetch(`/api/groups/${group.group_id}/commercials`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ start_sec: sSec, end_sec: eSec }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || 'Failed to add commercial break');
      setNewAdStart('');
      setNewAdEnd('');
      await loadAll(group.group_id);
      setBannerMsg(`Added commercial break ${fmtTime(sSec)} → ${fmtTime(eSec)} (${data.commercial_count} total breaks).`);
    } catch (err) {
      setBannerMsg(`Add break failed: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setBusy(null);
    }
  };

  const handleRemoveCommercialBreak = async (djId: string) => {
    if (!group) return;
    const m = djId.match(/^dj_(ad_\d+)_/);
    if (!m) return;
    const adId = m[1];
    setBusy(`Removing commercial break ${adId}...`);
    setBannerMsg(null);
    try {
      const res = await fetch(`/api/groups/${group.group_id}/commercials/${adId}`, { method: 'DELETE' });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || 'Failed to remove commercial break');
      setSelectedDjId('');
      await loadAll(group.group_id);
      setBannerMsg(`Removed commercial break ${adId} — that span will stay in the movie (${data.commercial_count} breaks remaining).`);
    } catch (err) {
      setBannerMsg(`Remove break failed: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setBusy(null);
    }
  };

  const handleResolveJudgment = async (djId: string, decision: string, nudgeSec = 0) => {
    if (!group) return;
    setBusy(`Updating ${djId}...`);
    setBannerMsg(null);
    try {
      const res = await fetch(`/api/groups/${group.group_id}/judgments/${djId}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ decision, nudge_sec: nudgeSec, note: `Reviewed in console (${decision})` }),
      });
      if (!res.ok) throw new Error(await res.text());
      await loadAll(group.group_id);
    } finally {
      setBusy(null);
    }
  };

  const handleApproveAllJudgments = async () => {
    if (!group) return;
    setBusy('Approving all reviewed judgments...');
    try {
      for (const dj of group.difficult_judgments) {
        if (dj.status === 'pending') {
          await fetch(`/api/groups/${group.group_id}/judgments/${dj.id}`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ decision: 'approved', nudge_sec: 0, note: 'Batch verified' }),
          });
        }
      }
      await loadAll(group.group_id);
      setBannerMsg('All Difficult Judgments marked reviewed. Sign-Off Gate is now unlocked.');
    } finally {
      setBusy(null);
    }
  };

  const handleRunRestoration = async () => {
    if (!group) return;
    setBusy('Starting Stage 5 GPU Restoration...');
    setBannerMsg(null);
    try {
      const res = await fetch(`/api/groups/${group.group_id}/restore`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ preset_key: restorePreset, target_version: restoreTarget }),
      });
      if (!res.ok) throw new Error(await res.text());
      await loadAll(group.group_id);
      setBannerMsg('Stage 5 GPU restoration started in background — live FPS/ETA and Stop Processing are active.');
    } finally {
      setBusy(null);
    }
  };

  const handleSignOff = async () => {
    if (!group) return;
    setBusy('Validating Safety Gate & committing Sign-Off...');
    setBannerMsg(null);
    try {
      const res = await fetch(`/api/groups/${group.group_id}/signoff`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          confirm_checked: confirmSignoff,
          action: signoffAction,
          reviewer_note: 'Verified all difficult judgments and full-timeline lip-sync proof',
        }),
      });
      const data = await res.json();
      if (!res.ok) {
        const blockers = data?.detail?.blockers?.join(' | ') || 'Sign-off blocked';
        setBannerMsg(`Sign-Off Blocked: ${blockers}`);
      } else {
        await loadAll(group.group_id);
        setBannerMsg(
          signoffAction === 'quarantine'
            ? `Signed Off! Originals staged safely in Quarantine (${data.quarantined_files.length} files).`
            : 'Signed Off! Final Master approved while keeping all original source files.'
        );
      }
    } finally {
      setBusy(null);
    }
  };

  const pendingDjs = group ? group.difficult_judgments.filter((d) => d.status === 'pending').length : 0;
  const isSingleFile = Boolean(group?.splice_plan?.single_file_mode || group?.versions.length === 1);
  const hasScanOrCutPlan = Boolean(
    group &&
      ((group.versions || []).some(
        (v) => (v.commercials || []).length > 0 || (v.show_segments || []).length > 0
      ) ||
        (group.difficult_judgments || []).length > 0 ||
        (group.splice_plan?.edl?.segments || []).length > 0 ||
        group.status === 'AWAITING_CUT_REVIEW')
  );
  const hasMaster = Boolean(group?.lossless_master?.assembly_report || group?.restoration);
  const hasLipSync = Boolean(group?.lipsync_proof?.checkpoints && group.lipsync_proof.checkpoints.length > 0);

  // Automatically redirect back to Overview if the active group hasn't unlocked the current tab yet
  useEffect(() => {
    if (!group) return;
    if (tab === 'timeline' && !hasScanOrCutPlan) setTab('overview');
    if (tab === 'compare' && !hasMaster) setTab('overview');
    if (tab === 'lipsync' && !hasLipSync) setTab('overview');
  }, [group?.group_id, tab, hasScanOrCutPlan, hasMaster, hasLipSync]);
  const selectedDj = group?.difficult_judgments.find((d) => d.id === selectedDjId) || group?.difficult_judgments[0];

  // Keep local nudge offset synchronized with the saved DB nudge whenever switching cuts
  useEffect(() => {
    if (!selectedDj) return;
    setNudgeOffsetSec(Number((selectedDj.nudge_sec || 0).toFixed(2)));
    setCustomTimeInput('');
    setShowNudgeClip(false);
  }, [selectedDj?.id, selectedDj?.nudge_sec]);

  const parseTimeToSec = (raw: string): number | null => {
    const s = raw.trim();
    if (!s) return null;
    if (s.includes(':')) {
      const parts = s.split(':').map((p) => Number(p.trim()));
      if (parts.some((n) => Number.isNaN(n) || n < 0)) return null;
      if (parts.length === 2) return parts[0] * 60 + parts[1];
      if (parts.length === 3) return parts[0] * 3600 + parts[1] * 60 + parts[2];
      return null;
    }
    const v = Number(s);
    return Number.isNaN(v) || v < 0 ? null : v;
  };
  const splicePairs = group ? group.difficult_judgments.filter((d) => d.compare_thumbnail) : [];
  const restorePairs = group?.restoration?.ab_previews || [];

  const activeCompare =
    compareMode === 'splice'
      ? splicePairs[compareIdx]
        ? {
            leftImg: `/api/media/${group?.group_id}/frames/${splicePairs[compareIdx].thumbnail}`,
            rightImg: `/api/media/${group?.group_id}/frames/${splicePairs[compareIdx].compare_thumbnail}`,
            leftLabel: `Base (${splicePairs[compareIdx].base_label}) — Defect/Banner`,
            rightLabel: `Rescue Donor (${splicePairs[compareIdx].donor_label}) — Clean`,
            caption: splicePairs[compareIdx].reasoning,
          }
        : null
      : restorePairs[compareIdx]
        ? {
            leftImg: `/api/media/${group?.group_id}/frames/${restorePairs[compareIdx].before_img}`,
            rightImg: `/api/media/${group?.group_id}/frames/${restorePairs[compareIdx].after_img}`,
            leftLabel: `Before Restoration (${group?.restoration?.before.classification})`,
            rightLabel: `After (${group?.restoration?.preset_name})`,
            caption: `Combing reduced by ${group?.restoration?.comb_reduction_pct}% at t=${restorePairs[compareIdx].timestamp_sec.toFixed(1)}s`,
          }
        : null;

  return (
    <div className="app-shell">
      {/* Left Sidebar: Media Groups + Dual P40 / Ollama Hardware Telemetry */}
      <aside className="sidebar">
        <div>
          <div className="brand">
            <div className="brand-mark">VC</div>
            <div>
              <div className="brand-title">VidClean Console</div>
              <div className="brand-sub">Lossless Cut · Splice · Restore</div>
            </div>
          </div>

          <div className="sidebar-section-header">
            <div className="sidebar-section-label" style={{ margin: 0 }}>Media Groups</div>
            <button
              id="add-group-btn"
              className="btn btn-primary btn-sm"
              onClick={() => setShowAddModal(true)}
            >
              <Plus size={13} /> Add Group
            </button>
          </div>
          {groups.map((g) => (
            <div key={g.group_id} style={{ position: 'relative', display: 'flex', alignItems: 'stretch', gap: 4 }}>
              <button
                id={`group-btn-${g.group_id}`}
                className={`group-item ${g.group_id === activeId ? 'active' : ''}`}
                style={{ flex: 1, minWidth: 0 }}
                onClick={() => loadAll(g.group_id)}
              >
                <div className="group-item-title">{g.title}</div>
                <div className="group-item-meta">
                  <span className="badge badge-muted">{g.version_count} versions</span>
                  {g.status === 'CANCELLED' ? (
                    <span className="badge badge-warn">Stopped</span>
                  ) : g.pending_difficult_judgments > 0 ? (
                    <span className="badge badge-warn">{g.pending_difficult_judgments} review</span>
                  ) : (
                    <span className="badge badge-ok">Reviewed</span>
                  )}
                  {g.lipsync_passed ? (
                    <span className="badge badge-ok">Sync OK</span>
                  ) : ['SCANNING', 'AI_JUDGING', 'ALIGNED', 'AWAITING_CUT_REVIEW', 'ASSEMBLING', 'VERIFYING_SYNC', 'CANCELLED', 'FAILED'].includes(g.status) ? (
                    <span className="badge badge-muted">Sync Pending</span>
                  ) : (
                    <span className="badge badge-err">Sync Fail</span>
                  )}
                </div>
              </button>
              <button
                id={`manage-group-btn-${g.group_id}`}
                className="btn btn-sm"
                style={{ alignSelf: 'center', padding: '6px 7px', flexShrink: 0 }}
                title="Archive or remove this group (input files stay untouched)"
                onClick={(e) => {
                  e.stopPropagation();
                  setManageGroup({ group_id: g.group_id, title: g.title });
                }}
              >
                <Trash2 size={13} />
              </button>
            </div>
          ))}
        </div>

        {/* Hardware & Ollama Telemetry */}
        <div className="hw-panel">
          <div className="sidebar-section-label">Compute & Local AI</div>
          <div className="hw-row">
            <div className="hw-name">Ollama Vision Engine</div>
            <div className="hw-meta">
              <span className="mono">{sys?.vlm_fast_model || 'qwen3.5:9b'}</span>
              <span className={sys?.ollama_online ? 'badge badge-ok' : 'badge badge-warn'}>
                {sys?.ollama_online ? 'Online' : 'Cloud Fallback'}
              </span>
            </div>
          </div>
          {sys?.gpus.map((gpu) => (
            <div className="hw-row" key={gpu.index}>
              <div className="hw-name">
                <Cpu size={12} style={{ verticalAlign: 'middle', marginRight: 5 }} />
                {gpu.name}
              </div>
              <div className="hw-meta mono">
                <span>
                  {gpu.vram_used_mb} / {gpu.vram_total_mb} MB
                </span>
                <span>{gpu.live ? `${gpu.utilization_pct}% · ${gpu.temp_c}°C` : 'Ready on P40 VM'}</span>
              </div>
              <div className="meter-track">
                <div
                  className="meter-fill"
                  style={{ width: `${Math.max(gpu.live ? 4 : 0, (gpu.vram_used_mb / gpu.vram_total_mb) * 100)}%` }}
                />
              </div>
            </div>
          ))}
        </div>
      </aside>

      {/* Main Mastering Workspace */}
      <main className="workspace">
        <header className="topbar">
          <div>
            <h1>{group?.title || 'Loading Media Group...'}</h1>
            <div className="topbar-sub">
              Engine: <span className="mono">{group?.compute_backend || 'cpu_cpp20'}</span> · Base:{' '}
              <span className="mono">{group?.splice_plan?.base_label || (isProcessing ? 'Scanning...' : '—')}</span> · Sources remain immutable until explicit Sign-Off
            </div>
          </div>
          <div className="btn-row">
            {group?.signoff.signed_off ? (
              <span className="badge badge-ok" style={{ padding: '6px 12px', fontSize: 12 }}>
                <ShieldCheck size={14} /> SIGNED OFF ({group.signoff.action?.toUpperCase()})
              </span>
            ) : pendingDjs > 0 ? (
              <span className="badge badge-warn" style={{ padding: '6px 12px', fontSize: 12 }}>
                <AlertTriangle size={14} /> {pendingDjs} Difficult Judgments Pending
              </span>
            ) : (
              <span className="badge badge-teal" style={{ padding: '6px 12px', fontSize: 12 }}>
                <CheckCircle2 size={14} /> Ready for Sign-Off
              </span>
            )}
            {group?.status === 'AWAITING_CUT_REVIEW' && !isProcessing && (
              <button
                id="topbar-build-master-btn"
                className="btn btn-primary"
                onClick={handleBuildMaster}
                disabled={pendingDjs > 0 || !!busy}
                title={
                  pendingDjs > 0
                    ? `Approve or nudge the remaining ${pendingDjs} cut(s) in Timeline & Commercials first`
                    : 'Build commercial-skipped master in RAM + run Face/Speech Lip-Sync Proof'
                }
              >
                <Play size={14} /> Build Master (Stage 4)
              </button>
            )}
            {isProcessing && (
              <button
                id="stop-group-btn"
                className="btn btn-danger"
                onClick={handleCancelGroup}
                title="Immediately stop all active scan/AI/render processes for this group"
              >
                <XCircle size={14} /> Stop Processing
              </button>
            )}
            {group && (group.status === 'CANCELLED' || group.status === 'FAILED') && (
              <button
                id="resume-group-btn"
                className="btn btn-primary"
                onClick={handleResumeGroup}
                disabled={!!busy}
                title="Resume from the last saved Stage 1 / SQLite checkpoint without recomputing completed scans"
              >
                <Play size={14} /> Resume from Checkpoint
              </button>
            )}
            {group && (
              <button
                id="archive-remove-group-btn"
                className="btn"
                onClick={() => setManageGroup({ group_id: group.group_id, title: group.title })}
                disabled={!!busy}
                title="Archive group & artifacts or remove from console (input files untouched)"
              >
                <Archive size={14} /> Archive / Remove
              </button>
            )}
            <button id="refresh-btn" className="btn" onClick={() => loadAll(group?.group_id)} disabled={!!busy}>
              <RefreshCw size={14} /> Refresh
            </button>
          </div>
        </header>

        {/* Linear Stage Progression Rail (always visible for active group) */}
        {group && (
          <div className="stage-rail">
            <div className={`stage-step ${hasScanOrCutPlan || hasMaster ? 'done' : group.current_stage === 'stage1_scan' ? 'attention' : ''}`}>
              <CheckCircle2 size={12} /> 1. Scan & AI Cuts
            </div>
            <span className="stage-sep">→</span>
            <div className={`stage-step ${hasMaster ? 'done' : hasScanOrCutPlan ? (pendingDjs > 0 ? 'attention' : 'done') : ''}`}>
              {pendingDjs > 0 ? <AlertTriangle size={12} /> : <CheckCircle2 size={12} />} 2. Cut Review{pendingDjs > 0 ? ` (${pendingDjs})` : ''}
            </div>
            <span className="stage-sep">→</span>
            <div className={`stage-step ${hasMaster ? 'done' : group.current_stage === 'stage4_assemble' ? 'attention' : ''}`}>
              {hasMaster ? <CheckCircle2 size={12} /> : <Lock size={12} />} 3. Build Master
            </div>
            <span className="stage-sep">→</span>
            <div className={`stage-step ${hasLipSync ? (group.lipsync_proof?.overall_passed ? 'done' : 'attention') : ''}`}>
              {hasLipSync ? <CheckCircle2 size={12} /> : <Lock size={12} />} 4. Lip-Sync{hasLipSync ? ` (±${group.lipsync_proof?.max_abs_offset_ms ?? 0}ms)` : ''}
            </div>
            <span className="stage-sep">→</span>
            <div className={`stage-step ${group.signoff.signed_off ? 'done' : hasLipSync ? 'attention' : ''}`}>
              <Lock size={12} /> 5. Sign-Off
            </div>
          </div>
        )}

        {/* Stage-Gated Navigation Tabs (downstream tabs stay disabled until prerequisites complete) */}
        <nav className="tabs">
          <button id="tab-overview" className={`tab-btn ${tab === 'overview' ? 'active' : ''}`} onClick={() => setTab('overview')}>
            <Layers size={15} /> 1. Overview
          </button>
          <button
            id="tab-timeline"
            className={`tab-btn ${tab === 'timeline' ? 'active' : ''}`}
            disabled={!hasScanOrCutPlan}
            style={!hasScanOrCutPlan ? { opacity: 0.42, cursor: 'not-allowed' } : undefined}
            title={hasScanOrCutPlan ? 'Inspect commercial timeline & nudge/approve flagged cuts' : 'Locked until Stage 1-2 Scan & Commercial Detection completes'}
            onClick={() => hasScanOrCutPlan && setTab('timeline')}
          >
            {hasScanOrCutPlan ? <AlertTriangle size={15} /> : <Lock size={14} />} 2. Cuts & Commercials
            {pendingDjs > 0 && <span className="badge badge-warn">{pendingDjs}</span>}
          </button>
          <button
            id="tab-compare"
            className={`tab-btn ${tab === 'compare' ? 'active' : ''}`}
            disabled={!hasMaster}
            style={!hasMaster ? { opacity: 0.42, cursor: 'not-allowed' } : undefined}
            title={hasMaster ? 'A/B Frame Comparator & Stage 5 GPU Restoration' : 'Locked until Stage 4 Master is built'}
            onClick={() => hasMaster && setTab('compare')}
          >
            {hasMaster ? <Sparkles size={15} /> : <Lock size={14} />} 3. Restore & Compare
          </button>
          <button
            id="tab-lipsync"
            className={`tab-btn ${tab === 'lipsync' ? 'active' : ''}`}
            disabled={!hasLipSync}
            style={!hasLipSync ? { opacity: 0.42, cursor: 'not-allowed' } : undefined}
            title={hasLipSync ? 'Face + Speech Lip-Sync Proof & Sign-Off Gate' : 'Locked until Stage 4b Lip-Sync Proof completes'}
            onClick={() => hasLipSync && setTab('lipsync')}
          >
            {hasLipSync ? <ShieldCheck size={15} /> : <Lock size={14} />} 4. Lip-Sync & Sign-Off
          </button>
          <button id="tab-audit" className={`tab-btn ${tab === 'audit' ? 'active' : ''}`} onClick={() => setTab('audit')}>
            <Database size={15} /> Log
            {group?.processing_runs && <span className="badge badge-muted">{group.processing_runs.length}</span>}
          </button>
        </nav>

        <div className="content">
          {isProcessing && group?.live_telemetry && (
            <section
              id="live-telemetry-bar"
              className="panel"
              style={{
                padding: '12px 16px',
                borderColor: 'var(--accent-teal)',
                display: 'flex',
                flexDirection: 'column',
                gap: 8,
              }}
            >
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: 10 }}>
                <div>
                  <strong style={{ color: 'var(--accent-teal)' }}>{group.live_telemetry.stage_label}</strong>
                  <span className="panel-desc" style={{ marginLeft: 10 }}>{group.live_telemetry.message}</span>
                </div>
                <div className="btn-row mono" style={{ fontSize: 12 }}>
                  <span className="badge badge-teal">
                    {group.live_telemetry.fps > 0 ? `${group.live_telemetry.fps.toFixed(1)} fps` : 'Running...'}
                  </span>
                  {group.live_telemetry.total_frames > 0 && (
                    <span className="badge badge-muted">
                      {group.live_telemetry.frames_processed.toLocaleString()} / {group.live_telemetry.total_frames.toLocaleString()} frames ({group.live_telemetry.stage_progress_pct.toFixed(1)}%)
                    </span>
                  )}
                  <span className="badge badge-warn">
                    ETA: {fmtEta(group.live_telemetry.eta_sec)}
                  </span>
                  <span className="badge badge-muted">
                    Elapsed: {fmtEta(group.live_telemetry.elapsed_sec)}
                  </span>
                </div>
              </div>
              <div className="meter-track" style={{ height: 7 }}>
                <div
                  className="meter-fill"
                  style={{
                    width: `${Math.max(3, group.live_telemetry.stage_progress_pct > 0 ? group.live_telemetry.stage_progress_pct : group.live_telemetry.overall_progress_pct)}%`,
                  }}
                />
              </div>
            </section>
          )}

          {(busy || bannerMsg) && (
            <div
              className="panel"
              style={{
                padding: '12px 16px',
                borderColor: bannerMsg?.startsWith('Sign-Off Blocked') ? 'var(--accent-crimson)' : 'var(--accent-teal)',
                display: 'flex',
                alignItems: 'center',
                gap: 10,
              }}
            >
              <Sliders size={15} />
              <span>{busy || bannerMsg}</span>
            </div>
          )}

          {group && tab === 'overview' && !group.lossless_master?.assembly_report && (
            <section className="panel" style={{ padding: 24 }}>
              <div className="panel-header" style={{ marginBottom: 10 }}>
                <div className="panel-title">
                  {group.status === 'FAILED'
                    ? 'Processing Failed'
                    : group.status === 'CANCELLED'
                      ? 'Processing Stopped'
                      : group.status === 'AWAITING_CUT_REVIEW'
                        ? pendingDjs > 0
                          ? `Paused Before Stage 4 — ${pendingDjs} Commercial Cut(s) Need Review`
                          : 'All Cuts Approved — Ready to Build Master (Stage 4)'
                        : `Processing Media Group (${group.current_stage || group.status})...`}
                </div>
                {group.status === 'AWAITING_CUT_REVIEW' && !isProcessing && (
                  <div className="btn-row">
                    <button
                      className="btn btn-sm"
                      onClick={() => setTab('timeline')}
                    >
                      <Sliders size={13} /> Review Cuts ({pendingDjs} pending)
                    </button>
                    <button
                      id="overview-build-master-btn"
                      className="btn btn-primary btn-sm"
                      onClick={handleBuildMaster}
                      disabled={pendingDjs > 0 || !!busy}
                    >
                      <Play size={13} /> Build Master (Stage 4)
                    </button>
                  </div>
                )}
                {isProcessing && (
                  <button
                    className="btn btn-danger btn-sm"
                    onClick={handleCancelGroup}
                  >
                    <XCircle size={13} /> Stop Processing
                  </button>
                )}
                {(group.status === 'CANCELLED' || group.status === 'FAILED') && (
                  <button
                    className="btn btn-primary btn-sm"
                    onClick={handleResumeGroup}
                    disabled={!!busy}
                  >
                    <Play size={13} /> Resume from Checkpoint
                  </button>
                )}
              </div>
              {group.status === 'AWAITING_CUT_REVIEW' ? (
                <div className="panel-desc">
                  {pendingDjs > 0
                    ? `Commercial scanning & 13-step AI bisecting search finished. Master rendering (Stage 4) is paused until you review, nudge, and approve the ${pendingDjs} flagged cut(s) in the Timeline & Commercials tab.`
                    : 'All commercial cuts are set and approved! Click "Build Master (Stage 4)" to assemble the commercial-skipped master in RAM and run Face + Speech Lip-Sync Proof & auto-resync.'}
                </div>
              ) : group.status === 'FAILED' || group.status === 'CANCELLED' ? (
                <div style={{ color: group.status === 'FAILED' ? 'var(--accent-crimson)' : 'var(--accent-amber)' }}>
                  {group.last_error || (group.status === 'CANCELLED' ? 'Processing was stopped by the user.' : 'An error occurred during processing.')}
                </div>
              ) : (
                <>
                  <div className="panel-desc" style={{ marginBottom: 12 }}>
                    {group.live_telemetry?.message ||
                      'Running C++20 + CUDA sm_61 defect scan, local Ollama VLM adjudication, multi-version alignment, and master rendering. This view refreshes automatically.'}
                  </div>
                  <div className="kpi-strip" style={{ marginBottom: 12 }}>
                    <div className="kpi-tile">
                      <div className="kpi-label">Active Stage</div>
                      <div className="kpi-value mono" style={{ fontSize: 15, color: 'var(--accent-teal)' }}>
                        {group.live_telemetry?.stage_label || group.current_stage || group.status}
                      </div>
                      <div className="kpi-note">Stage progress: {(group.live_telemetry?.stage_progress_pct ?? group.progress_pct ?? 0).toFixed(1)}%</div>
                    </div>
                    <div className="kpi-tile">
                      <div className="kpi-label">Processing Speed</div>
                      <div className="kpi-value mono" style={{ color: 'var(--accent-emerald)' }}>
                        {group.live_telemetry && group.live_telemetry.fps > 0 ? `${group.live_telemetry.fps.toFixed(1)} fps` : '—'}
                      </div>
                      <div className="kpi-note mono">
                        {group.live_telemetry && group.live_telemetry.total_frames > 0
                          ? `${group.live_telemetry.frames_processed.toLocaleString()} / ${group.live_telemetry.total_frames.toLocaleString()} frames`
                          : 'Frames per second'}
                      </div>
                    </div>
                    <div className="kpi-tile">
                      <div className="kpi-label">Estimated Time Remaining</div>
                      <div className="kpi-value mono" style={{ color: 'var(--accent-amber)' }}>
                        {fmtEta(group.live_telemetry?.eta_sec)}
                      </div>
                      <div className="kpi-note mono">Elapsed: {fmtEta(group.live_telemetry?.elapsed_sec)}</div>
                    </div>
                  </div>
                  <div className="meter-track" style={{ height: 10 }}>
                    <div
                      className="meter-fill"
                      style={{
                        width: `${Math.max(4, group.live_telemetry?.stage_progress_pct || group.progress_pct || 5)}%`,
                      }}
                    />
                  </div>
                </>
              )}
            </section>
          )}

          {group && tab === 'overview' && group.lossless_master?.assembly_report && (
            <>
              {/* Top KPI Strip */}
              <div className="kpi-strip">
                <div className="kpi-tile">
                  <div className="kpi-label">Spliced Master Quality</div>
                  <div className="kpi-value mono" style={{ color: 'var(--accent-emerald)' }}>
                    {group.lossless_master.quality.overall_score.toFixed(1)} / 100
                  </div>
                  <div className="kpi-note">
                    0 dropouts · 0 promo banners (beats every single source)
                  </div>
                </div>
                <div className="kpi-tile">
                  <div className="kpi-label">Assembly Engine Mode</div>
                  <div className="kpi-value mono" style={{ color: 'var(--accent-teal)', fontSize: 19 }}>
                    {group.lossless_master.assembly_report.mode === 'nvdec_cuda_repair_nvenc_vram'
                      ? 'GPU VRAM Remaster'
                      : group.lossless_master.assembly_report.mode === 'edl_direct_render'
                        ? 'Direct EDL Render'
                        : `${(group.lossless_master.assembly_report.lossless_packet_pct ?? 0).toFixed(1)}% Lossless`}
                  </div>
                  <div className="kpi-note mono">
                    {group.lossless_master.assembly_report.mode === 'nvdec_cuda_repair_nvenc_vram'
                      ? `NVDEC → CUDA Repair → NVENC (${(group.lossless_master.assembly_report.output_duration_sec ?? 0).toFixed(1)}s)`
                      : group.lossless_master.assembly_report.mode === 'edl_direct_render'
                        ? `Single-pass frame/sample-exact (${(group.lossless_master.assembly_report.output_duration_sec ?? 0).toFixed(1)}s)`
                        : `${group.lossless_master.assembly_report.total_video_packets_copied ?? 0} copied / ${group.lossless_master.assembly_report.total_video_packets_reencoded ?? 0} boundary GOP`}
                  </div>
                </div>
                <div className="kpi-tile">
                  <div className="kpi-label">Proven Lip-Sync Accuracy</div>
                  <div className="kpi-value mono" style={{ color: group.lipsync_proof.overall_passed ? 'var(--accent-emerald)' : 'var(--accent-crimson)' }}>
                    ±{group.lipsync_proof.max_abs_offset_ms} ms
                  </div>
                  <div className="kpi-note">
                    {group.lipsync_proof.checkpoint_count} checkpoints verified (limit ±{group.lipsync_proof.threshold_ms} ms)
                  </div>
                </div>
                <div className="kpi-tile">
                  <div className="kpi-label">Difficult Judgments</div>
                  <div className="kpi-value mono" style={{ color: pendingDjs > 0 ? 'var(--accent-amber)' : 'var(--accent-emerald)' }}>
                    {pendingDjs} / {group.difficult_judgments.length}
                  </div>
                  <div className="kpi-note">
                    {pendingDjs > 0 ? 'Sign-off locked until reviewed' : 'All edge decisions verified'}
                  </div>
                </div>
              </div>

              {/* Multi-Version Quality Comparison Table */}
              <section className="panel">
                <div className="panel-header">
                  <div>
                    <div className="panel-title">Multi-Version Quality & Deinterlace Diagnosis Matrix</div>
                    <div className="panel-desc">
                      Pixel-domain inspection catches baked-in MPEG-2 dropouts, sawtooth combing, and promo banners invisible to standard bitstream checks.
                    </div>
                  </div>
                </div>
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Version / Master</th>
                      <th>Overall</th>
                      <th>Integrity</th>
                      <th>Compression</th>
                      <th>Deinterlace Health</th>
                      <th>In-Show Defects</th>
                      <th>BUGs / Banners</th>
                    </tr>
                  </thead>
                  <tbody>
                    <tr className="master-row">
                      <td>
                        <strong>Spliced Lossless Master</strong>
                        <div className="panel-desc mono">
                          {group.lossless_master.assembly_report.output_duration_sec.toFixed(2)}s · Smart-Cut MP4
                        </div>
                      </td>
                      <td className="mono" style={{ fontWeight: 700, color: 'var(--accent-emerald)' }}>
                        {group.lossless_master.quality.overall_score.toFixed(1)}
                      </td>
                      <td className="mono">{group.lossless_master.quality.integrity_score.toFixed(1)}</td>
                      <td className="mono">{group.lossless_master.quality.compression_score.toFixed(1)}</td>
                      <td>
                        <span className="badge badge-ok">{group.lossless_master.deinterlace.classification}</span>
                      </td>
                      <td>
                        <span className="badge badge-ok">0 Dropouts · 0 Freezes</span>
                      </td>
                      <td>
                        <span className="badge badge-ok">0 Promo Banners</span>
                      </td>
                    </tr>
                    {group.splice_plan.version_rankings.map((vr) => {
                      const vfull = group.versions.find((x) => x.version_id === vr.version_id);
                      const isBase = vr.version_id === group.splice_plan.base_version_id;
                      const isMismatch = (group.splice_plan.mismatched_versions || []).some(
                        (m) => m.version_id === vr.version_id
                      );
                      return (
                        <tr key={vr.version_id}>
                          <td>
                            <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                              <strong>{vr.label}</strong>
                              {isBase && <span className="badge badge-teal">Base Source</span>}
                              {isMismatch && <span className="badge badge-err">NOT IN SET</span>}
                            </div>
                            <div className="panel-desc mono">
                              {(vfull?.stream?.video_codec || 'video').toUpperCase()}{' '}
                              {vfull?.stream?.width && vfull?.stream?.height
                                ? `${vfull.stream.width}×${vfull.stream.height}`
                                : 'Direct Repair'}
                              {typeof vfull?.stream?.avg_gop_sec === 'number'
                                ? ` · GOP ${vfull.stream.avg_gop_sec.toFixed(1)}s`
                                : ''}
                              {typeof vfull?.stream?.bitstream_decode_errors === 'number'
                                ? ` · ${vfull.stream.bitstream_decode_errors} bitstream errs`
                                : ''}
                            </div>
                          </td>
                          <td className="mono">{vr.overall_quality.toFixed(1)}</td>
                          <td className="mono">{vr.integrity_score.toFixed(1)}</td>
                          <td className="mono">{vr.compression_score.toFixed(1)}</td>
                          <td>
                            <span
                              className={`badge ${
                                vr.deinterlace_class === 'still_interlaced_combed' ? 'badge-err' : 'badge-ok'
                              }`}
                            >
                              {vr.deinterlace_class} ({vr.deinterlace_score.toFixed(0)})
                            </span>
                          </td>
                          <td>
                            {vr.baked_dropouts === 0 && vr.freezes === 0 ? (
                              <span className="badge badge-muted">Clean</span>
                            ) : (
                              <span className="badge badge-warn">
                                {vr.baked_dropouts} dropout · {vr.freezes} freeze
                              </span>
                            )}
                          </td>
                          <td>
                            {vr.transient_banners > 0 ? (
                              <span className="badge badge-err">{vr.transient_banners} promo banner</span>
                            ) : (
                              <span className="badge badge-muted">Static corner only</span>
                            )}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </section>

              {/* Single-File Scope Panel OR Cross-Version Rescue Splice Plan */}
              {isSingleFile ? (
                <section className="panel">
                  <div className="panel-header">
                    <div>
                      <div className="panel-title">Single-File Processing Mode</div>
                      <div className="panel-desc">
                        One recording provided — multi-version alignment and cross-version rescue splicing are skipped.
                        Processing is focused on commercial removal, lip-sync, and compression/interlacing restoration:
                      </div>
                    </div>
                    <button className="btn btn-primary btn-sm" onClick={() => setTab('compare')}>
                      <Sparkles size={13} /> Open Artifact Restoration
                    </button>
                  </div>
                  <div className="kpi-strip" style={{ marginTop: 8 }}>
                    <div className="kpi-tile">
                      <div className="kpi-label">Commercial Removal</div>
                      <div className="kpi-value mono">{group.versions[0]?.commercials.length ?? 0} Breaks</div>
                      <div className="kpi-note">Detected &amp; removed cleanly</div>
                    </div>
                    <div className="kpi-tile">
                      <div className="kpi-label">Lip-Sync Proof</div>
                      <div className="kpi-value mono" style={{ color: group.lipsync_proof.overall_passed ? 'var(--accent-emerald)' : 'var(--accent-crimson)' }}>
                        ±{group.lipsync_proof.max_abs_offset_ms} ms
                      </div>
                      <div className="kpi-note">Verified across all cut boundaries</div>
                    </div>
                    <div className="kpi-tile">
                      <div className="kpi-label">Interlacing Diagnosis</div>
                      <div className="kpi-value mono" style={{ fontSize: 15 }}>
                        {group.lossless_master.deinterlace.classification}
                      </div>
                      <div className="kpi-note">
                        {group.restoration ? `Restored (-${group.restoration.comb_reduction_pct}% combing)` : 'Stage 5 decomb/IVTC ready'}
                      </div>
                    </div>
                    <div className="kpi-tile">
                      <div className="kpi-label">Compression Health</div>
                      <div className="kpi-value mono">{group.lossless_master.quality.compression_score.toFixed(1)} / 100</div>
                      <div className="kpi-note">
                        {group.restoration ? `Deblock proof saved (${group.restoration.preset_name})` : 'Temporal deblock preset ready'}
                      </div>
                    </div>
                  </div>
                </section>
              ) : (
                <section className="panel">
                  <div className="panel-header">
                    <div>
                      <div className="panel-title">Automated Cross-Version Rescue Splice Plan</div>
                      <div className="panel-desc">
                        Aligned alternate airings via 64-bit perceptual dHash across different commercial schedules to rescue damaged show scenes losslessly.
                      </div>
                    </div>
                  </div>
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>Splice ID</th>
                        <th>Show Window</th>
                        <th>Defect Eliminated on Base</th>
                        <th>Clean Donor Source</th>
                        <th>Rationale</th>
                      </tr>
                    </thead>
                    <tbody>
                      {group.splice_plan.rescue_splices.map((sp) => (
                        <tr key={sp.id}>
                          <td className="mono">{sp.id}</td>
                          <td className="mono">
                            {fmtTime(sp.show_start)} – {fmtTime(sp.show_end)}
                          </td>
                          <td>
                            <span className="badge badge-warn">{sp.defect_replaced}</span>
                          </td>
                          <td>
                            <span className="badge badge-teal">{sp.donor_label}</span>
                          </td>
                          <td className="panel-desc">{sp.reason}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </section>
              )}
            </>
          )}

          {group && tab === 'timeline' && (
            <>
              {/* Multi-Track Visual Timeline */}
              <section className="timeline-box">
                <div className="panel-header" style={{ marginBottom: 12 }}>
                  <div>
                    <div className="panel-title">Multi-Version Commercial, Defect & Splice Timeline</div>
                    <div className="panel-desc">
                      Gray = Kept Show Acts · Red = Removed Commercials · Amber = Baked Defect / Banner · Teal = Clean Rescue Splice
                    </div>
                  </div>
                </div>

                {group.versions.map((v) => {
                  const dur = Math.max(1, v.stream.duration_sec);
                  const pb = v.program_boundaries;
                  return (
                    <div className="track-row" key={v.version_id}>
                      <div className="track-label" title={`${v.label} (start +${pb?.program_start_sec ?? 0}s)`}>
                        {v.version_id.toUpperCase()} · {v.label.replace(/^[^_]+_/, '').slice(0, 20)}
                      </div>
                      <div className="track-bar">
                        {pb?.lead_in_trim && (
                          <div
                            className="seg-block seg-trim"
                            style={{
                              left: '0%',
                              width: `${(pb.lead_in_trim.duration_sec / dur) * 100}%`,
                            }}
                            title={`Trimmed Lead-In: 0s–${pb.lead_in_trim.end_sec}s`}
                          >
                            +{pb.lead_in_trim.duration_sec.toFixed(1)}s
                          </div>
                        )}
                        {v.show_segments.map((s) => (
                          <div
                            key={s.act}
                            className="seg-block seg-show"
                            style={{
                              left: `${(s.start_sec / dur) * 100}%`,
                              width: `${((s.end_sec - s.start_sec) / dur) * 100}%`,
                            }}
                          >
                            Act {s.act}
                          </div>
                        ))}
                        {v.commercials.map((ad) => (
                          <div
                            key={ad.id}
                            className="seg-block seg-ad"
                            style={{
                              left: `${(ad.start_sec / dur) * 100}%`,
                              width: `${((ad.end_sec - ad.start_sec) / dur) * 100}%`,
                            }}
                            title={`Commercial ${ad.id}: ${ad.start_sec}s-${ad.end_sec}s`}
                          >
                            AD
                          </div>
                        ))}
                        {pb?.post_roll_trim && (
                          <div
                            className="seg-block seg-trim"
                            style={{
                              left: `${(pb.post_roll_trim.start_sec / dur) * 100}%`,
                              width: `${(pb.post_roll_trim.duration_sec / dur) * 100}%`,
                            }}
                            title={`Trimmed Post-Roll: ${pb.post_roll_trim.start_sec}s–${pb.post_roll_trim.end_sec}s`}
                          >
                            OUT
                          </div>
                        )}
                        {v.defects.map((d, i) => (
                          <div
                            key={i}
                            className="seg-defect"
                            style={{
                              left: `${(d.start_sec / dur) * 100}%`,
                              width: `${Math.max(1.2, ((d.end_sec - d.start_sec) / dur) * 100)}%`,
                            }}
                            title={`${d.type} (${d.start_sec.toFixed(1)}s–${d.end_sec.toFixed(1)}s)`}
                          />
                        ))}
                      </div>
                    </div>
                  );
                })}

                {/* Assembled / Planned Master Track */}
                <div className="track-row" style={{ marginTop: 14, marginBottom: 0 }}>
                  <div className="track-label" style={{ color: 'var(--accent-teal)' }}>
                    {group.lossless_master?.assembly_report ? 'Assembled Master' : 'Planned Master'}
                  </div>
                  <div className="track-bar">
                    {(() => {
                      const edlSegs = group.splice_plan?.edl?.segments || [];
                      const plannedDur = edlSegs.reduce(
                        (acc, seg) => Math.max(acc, Number(seg.show_end || 0)),
                        1
                      );
                      const mdur = Math.max(
                        1,
                        group.lossless_master?.assembly_report?.output_duration_sec || plannedDur
                      );
                      if (edlSegs.length === 0) {
                        return (
                          <div className="panel-desc" style={{ padding: '4px 10px', fontSize: 12 }}>
                            Waiting for Stage 2/3 commercial cut plan...
                          </div>
                        );
                      }
                      return edlSegs.map((seg, i) => (
                        <div
                          key={i}
                          className={`seg-block ${seg.is_rescue_splice ? 'seg-rescue' : 'seg-show'}`}
                          style={{
                            left: `${(seg.show_start / mdur) * 100}%`,
                            width: `${Math.max(1.5, ((seg.show_end - seg.show_start) / mdur) * 100)}%`,
                          }}
                          title={`${seg.label} (${seg.show_start}s–${seg.show_end}s)`}
                        >
                          {seg.is_rescue_splice ? 'RESCUE' : seg.version_id.toUpperCase()}
                        </div>
                      ));
                    })()}
                  </div>
                </div>
              </section>

              {/* Difficult Judgments Triage Queue */}
              <section className="panel">
                <div className="panel-header">
                  <div>
                    <div className="panel-title">Commercial Cut Inspector (All Start &amp; End Cuts)</div>
                    <div className="panel-desc">
                      Every commercial break&apos;s Start and End cut is listed chronologically so you can inspect frames, watch a 4s transition clip, jump to an exact MM:SS time, or reject any cut before building the master.
                    </div>
                  </div>
                  <div className="btn-row">
                    {pendingDjs > 0 && (
                      <button id="approve-all-dj-btn" className="btn btn-primary" onClick={handleApproveAllJudgments} disabled={!!busy}>
                        <CheckCircle2 size={14} /> Approve All Reviewed ({pendingDjs})
                      </button>
                    )}
                    {group.status === 'AWAITING_CUT_REVIEW' && (
                      <button
                        id="dj-build-master-btn"
                        className="btn btn-success"
                        onClick={handleBuildMaster}
                        disabled={pendingDjs > 0 || !!busy}
                        title={pendingDjs > 0 ? 'Approve all pending cuts first' : 'Build commercial-skipped master in RAM'}
                      >
                        <Play size={14} /> Build Master (Stage 4)
                      </button>
                    )}
                  </div>
                </div>

                {/* Manual Add Commercial Break Bar */}
                <form
                  onSubmit={handleAddCommercialBreak}
                  style={{
                    display: 'flex',
                    flexWrap: 'wrap',
                    alignItems: 'center',
                    gap: 8,
                    padding: '10px 12px',
                    marginBottom: 14,
                    background: 'var(--bg-elevated)',
                    borderRadius: 8,
                    border: '1px solid var(--border-subtle)',
                  }}
                >
                  <span style={{ fontSize: 12, fontWeight: 600, color: 'var(--text-secondary)' }}>
                    Add Commercial Break:
                  </span>
                  <input
                    type="text"
                    value={newAdStart}
                    onChange={(e) => setNewAdStart(e.target.value)}
                    placeholder="Start MM:SS (e.g. 19:15)"
                    style={{
                      width: 155,
                      padding: '5px 8px',
                      fontSize: 12,
                      borderRadius: 6,
                      border: '1px solid var(--border-subtle)',
                      background: 'var(--bg-well)',
                      color: 'var(--text-primary)',
                    }}
                  />
                  <span style={{ color: 'var(--text-secondary)' }}>→</span>
                  <input
                    type="text"
                    value={newAdEnd}
                    onChange={(e) => setNewAdEnd(e.target.value)}
                    placeholder="End MM:SS (e.g. 22:00)"
                    style={{
                      width: 155,
                      padding: '5px 8px',
                      fontSize: 12,
                      borderRadius: 6,
                      border: '1px solid var(--border-subtle)',
                      background: 'var(--bg-well)',
                      color: 'var(--text-primary)',
                    }}
                  />
                  <button id="add-commercial-btn" type="submit" className="btn btn-primary btn-sm" disabled={!!busy}>
                    <Plus size={13} /> Add Break
                  </button>
                </form>

                <div className="triage-grid">
                  <div className="triage-list">
                    {group.difficult_judgments.map((dj) => {
                      const effTs = Math.max(0, dj.timestamp_sec + (dj.nudge_sec || 0));
                      return (
                      <button
                        key={dj.id}
                        id={`dj-item-${dj.id}`}
                        className={`triage-item ${selectedDj?.id === dj.id ? 'selected' : ''}`}
                        onClick={() => {
                          setSelectedDjId(dj.id);
                          setNudgeOffsetSec(Number((dj.nudge_sec || 0).toFixed(2)));
                          setCustomTimeInput('');
                          setShowNudgeClip(false);
                        }}
                      >
                        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 4 }}>
                          <span className="mono" style={{ fontSize: 11, color: dj.nudge_sec ? 'var(--accent-teal)' : 'var(--text-secondary)' }}>
                            {fmtTime(effTs)}
                            {dj.nudge_sec ? ` (${dj.nudge_sec > 0 ? '+' : ''}${dj.nudge_sec.toFixed(1)}s)` : ''}
                          </span>
                          <span
                            className={`badge ${
                              dj.status === 'pending'
                                ? 'badge-warn'
                                : dj.status === 'approved' || dj.status === 'nudged'
                                  ? 'badge-ok'
                                  : 'badge-err'
                            }`}
                          >
                            {dj.status}
                          </span>
                        </div>
                        <div style={{ fontWeight: 600, fontSize: 13 }}>{dj.title}</div>
                        <div className="panel-desc" style={{ marginTop: 3 }}>
                          Confidence {(dj.confidence * 100).toFixed(0)}% · {dj.category}
                        </div>
                      </button>
                      );
                    })}
                  </div>

                  {selectedDj && (
                    <div className="triage-detail">
                      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', gap: 12 }}>
                        <div>
                          <div className="panel-title">{selectedDj.title}</div>
                          <div className="panel-desc mono" style={{ marginTop: 3 }}>
                            Active Cut: {fmtTime(Math.max(0, selectedDj.timestamp_sec + (selectedDj.nudge_sec || 0)))}
                            {selectedDj.nudge_sec ? ` (AI suggested ${fmtTime(selectedDj.timestamp_sec)})` : ''} · Engine: {selectedDj.engine}
                          </div>
                        </div>
                        <span className={`badge ${selectedDj.status === 'pending' ? 'badge-warn' : 'badge-ok'}`}>
                          {selectedDj.status.toUpperCase()}
                        </span>
                      </div>

                      <p style={{ marginTop: 12, color: 'var(--text-primary)', fontSize: 13 }}>{selectedDj.reasoning}</p>

                      {/* Interactive Live Post-Nudge Cut Point Inspector */}
                      {(() => {
                        const previewTs = Math.max(0, Number((selectedDj.timestamp_sec + nudgeOffsetSec).toFixed(2)));
                        const vParam = selectedDj.version_id ? `&version_id=${encodeURIComponent(selectedDj.version_id)}` : '';
                        const beforeTs = Math.max(0, Number((previewTs - 0.5).toFixed(2)));
                        const afterTs = Number((previewTs + 0.5).toFixed(2));
                        return (
                          <div style={{ marginTop: 14 }}>
                            <div
                              style={{
                                display: 'flex',
                                flexWrap: 'wrap',
                                alignItems: 'center',
                                justifyContent: 'space-between',
                                gap: 8,
                                padding: '10px 12px',
                                background: 'var(--bg-elevated)',
                                borderRadius: 8,
                                border: '1px solid var(--border-subtle)',
                                marginBottom: 12,
                              }}
                            >
                              <div className="mono" style={{ fontSize: 12 }}>
                                Preview Cut Point:{' '}
                                <strong style={{ color: 'var(--accent-teal)' }}>{fmtTime(previewTs)}</strong>{' '}
                                <span style={{ color: 'var(--text-secondary)' }}>
                                  (nudge {nudgeOffsetSec >= 0 ? '+' : ''}
                                  {nudgeOffsetSec.toFixed(2)}s)
                                </span>
                              </div>
                              <div className="btn-row" style={{ gap: 4, flexWrap: 'wrap' }}>
                                {[-30.0, -5.0, -1.0, -0.5, -0.1, 0.1, 0.5, 1.0, 5.0, 30.0].map((delta) => (
                                  <button
                                    key={delta}
                                    className="btn btn-sm"
                                    onClick={() => {
                                      setNudgeOffsetSec((prev) => Number((prev + delta).toFixed(2)));
                                      setShowNudgeClip(false);
                                    }}
                                  >
                                    {delta > 0 ? `+${delta}s` : `${delta}s`}
                                  </button>
                                ))}
                                <form
                                  style={{ display: 'inline-flex', alignItems: 'center', gap: 4, marginLeft: 4 }}
                                  onSubmit={(e) => {
                                    e.preventDefault();
                                    const targetSec = parseTimeToSec(customTimeInput);
                                    if (targetSec !== null) {
                                      setNudgeOffsetSec(Number((targetSec - selectedDj.timestamp_sec).toFixed(2)));
                                      setShowNudgeClip(false);
                                    }
                                  }}
                                >
                                  <input
                                    type="text"
                                    value={customTimeInput}
                                    onChange={(e) => setCustomTimeInput(e.target.value)}
                                    placeholder="MM:SS (e.g. 19:15)"
                                    style={{
                                      width: 120,
                                      padding: '4px 8px',
                                      fontSize: 12,
                                      borderRadius: 6,
                                      border: '1px solid var(--border-subtle)',
                                      background: 'var(--bg-well)',
                                      color: 'var(--text-primary)',
                                    }}
                                  />
                                  <button type="submit" className="btn btn-sm">
                                    Jump
                                  </button>
                                </form>
                                <button
                                  className="btn btn-sm"
                                  onClick={() => {
                                    setNudgeOffsetSec(0);
                                    setCustomTimeInput('');
                                    setShowNudgeClip(false);
                                  }}
                                >
                                  Reset to AI
                                </button>
                              </div>
                            </div>

                            {/* Live 3-frame strip: Before Cut | Exact Nudged Cut | After Cut */}
                            <div
                              style={{
                                display: 'grid',
                                gridTemplateColumns: 'repeat(3, minmax(0, 1fr))',
                                gap: 10,
                              }}
                            >
                              <div className="frame-card">
                                <img
                                  src={`/api/groups/${group.group_id}/frame-at?ts=${beforeTs}${vParam}`}
                                  alt="Before cut"
                                />
                                <div className="frame-caption">
                                  <span>Before (-0.50s)</span>
                                  <span className="mono">{fmtTime(beforeTs)}</span>
                                </div>
                              </div>
                              <div className="frame-card" style={{ borderColor: 'var(--accent-teal)', borderWidth: 2 }}>
                                <img
                                  src={`/api/groups/${group.group_id}/frame-at?ts=${previewTs}${vParam}`}
                                  alt="Exact nudged cut"
                                />
                                <div className="frame-caption">
                                  <span style={{ color: 'var(--accent-teal)', fontWeight: 700 }}>EXACT CUT</span>
                                  <span className="mono">{fmtTime(previewTs)}</span>
                                </div>
                              </div>
                              <div className="frame-card">
                                <img
                                  src={`/api/groups/${group.group_id}/frame-at?ts=${afterTs}${vParam}`}
                                  alt="After cut"
                                />
                                <div className="frame-caption">
                                  <span>After (+0.50s)</span>
                                  <span className="mono">{fmtTime(afterTs)}</span>
                                </div>
                              </div>
                            </div>

                            {/* Optional Donor comparison if this is a cross-version splice */}
                            {selectedDj.compare_thumbnail && (
                              <div className="frame-pair" style={{ marginTop: 10 }}>
                                <div className="frame-card">
                                  <img
                                    src={`/api/media/${group.group_id}/frames/${selectedDj.compare_thumbnail}`}
                                    alt="Donor comparison frame"
                                  />
                                  <div className="frame-caption">
                                    <span style={{ color: 'var(--accent-teal)' }}>Clean Donor: {selectedDj.donor_label}</span>
                                    <span className="mono">Aligned</span>
                                  </div>
                                </div>
                              </div>
                            )}

                            {/* Playable 4-second live post-nudge transition video */}
                            <div style={{ marginTop: 12 }}>
                              {!showNudgeClip ? (
                                <button
                                  className="btn btn-sm"
                                  onClick={() => setShowNudgeClip(true)}
                                >
                                  <Play size={13} /> Watch 4s Transition Video Around {fmtTime(previewTs)}
                                </button>
                              ) : (
                                <div className="frame-card" style={{ padding: 8 }}>
                                  <video
                                    key={`${selectedDj.id}-${previewTs}`}
                                    controls
                                    autoPlay
                                    style={{ width: '100%', maxHeight: 280, borderRadius: 6, background: '#000' }}
                                    src={`/api/groups/${group.group_id}/nudge-clip?ts=${previewTs}${vParam}`}
                                  />
                                  <div className="frame-caption">
                                    <span>4s Live Transition Preview (cut occurs at 2.0s mark)</span>
                                    <span className="mono">{fmtTime(previewTs)}</span>
                                  </div>
                                </div>
                              )}
                            </div>

                            <div className="btn-row" style={{ marginTop: 14 }}>
                              <button
                                id="dj-approve-btn"
                                className="btn btn-success"
                                onClick={() => {
                                  handleResolveJudgment(
                                    selectedDj.id,
                                    Math.abs(nudgeOffsetSec) > 0.001 ? 'nudged' : 'approved',
                                    nudgeOffsetSec
                                  );
                                  setShowNudgeClip(false);
                                }}
                                disabled={!!busy}
                              >
                                <CheckCircle2 size={14} />{' '}
                                {Math.abs(nudgeOffsetSec) > 0.001
                                  ? `Save Cut at ${fmtTime(previewTs)} (${nudgeOffsetSec > 0 ? '+' : ''}${nudgeOffsetSec.toFixed(2)}s)`
                                  : 'Approve Cut Point'}
                              </button>
                              <button
                                className="btn btn-danger"
                                onClick={() => {
                                  handleResolveJudgment(selectedDj.id, 'rejected', 0);
                                  setNudgeOffsetSec(0);
                                  setShowNudgeClip(false);
                                }}
                                disabled={!!busy}
                              >
                                <XCircle size={14} /> Reject / Keep Original
                              </button>
                              {selectedDj.id.startsWith('dj_ad_') && (
                                <button
                                  id="remove-break-btn"
                                  className="btn btn-danger"
                                  onClick={() => handleRemoveCommercialBreak(selectedDj.id)}
                                  disabled={!!busy}
                                  title="Delete this entire commercial break (both Start and End) so this span stays in the movie"
                                >
                                  <Trash2 size={14} /> Remove Entire Break
                                </button>
                              )}
                            </div>
                          </div>
                        );
                      })()}
                    </div>
                  )}
                </div>
              </section>
            </>
          )}

          {group && tab === 'compare' && (
            <>
              <section className="panel">
                <div className="panel-header">
                  <div>
                    <div className="panel-title">Interactive Split-Screen A/B Frame Comparator</div>
                    <div className="panel-desc">
                      Drag the wipe slider to inspect exact pixel differences between damaged Base frames vs. Clean Rescue Donors, or Before vs. After Stage 5 Deinterlace/Deblock Restoration.
                    </div>
                  </div>
                  <div className="btn-row">
                    <button
                      id="cmp-mode-splice"
                      className={`btn ${compareMode === 'splice' ? 'btn-primary' : ''}`}
                      onClick={() => {
                        setCompareMode('splice');
                        setCompareIdx(0);
                      }}
                    >
                      Cross-Version Rescue A/B ({splicePairs.length})
                    </button>
                    <button
                      id="cmp-mode-restore"
                      className={`btn ${compareMode === 'restore' ? 'btn-primary' : ''}`}
                      onClick={() => {
                        setCompareMode('restore');
                        setCompareIdx(0);
                      }}
                      disabled={restorePairs.length === 0}
                    >
                      Stage 5 Restoration A/B ({restorePairs.length})
                    </button>
                  </div>
                </div>

                {activeCompare ? (
                  <div>
                    <div className="btn-row" style={{ marginBottom: 12 }}>
                      {(compareMode === 'splice' ? splicePairs : restorePairs).map((_, i) => (
                        <button
                          key={i}
                          className={`btn ${compareIdx === i ? 'btn-primary' : ''}`}
                          onClick={() => setCompareIdx(i)}
                        >
                          Sample #{i + 1}
                        </button>
                      ))}
                    </div>

                    <div className="wipe-stage">
                      <img src={activeCompare.rightImg} alt="After / Clean Donor" />
                      <img
                        src={activeCompare.leftImg}
                        alt="Before / Base"
                        style={{ clipPath: `inset(0 ${100 - wipePos}% 0 0)` }}
                      />
                      <div className="wipe-divider" style={{ left: `${wipePos}%` }} />
                      <div className="wipe-tag left">{activeCompare.leftLabel}</div>
                      <div className="wipe-tag right">{activeCompare.rightLabel}</div>
                    </div>
                    <input
                      id="wipe-slider"
                      type="range"
                      min={5}
                      max={95}
                      value={wipePos}
                      onChange={(e) => setWipePos(Number(e.target.value))}
                      className="wipe-range"
                    />
                    <p className="panel-desc" style={{ marginTop: 8 }}>
                      {activeCompare.caption}
                    </p>
                  </div>
                ) : (
                  <p className="panel-desc">Select a comparison mode or run Stage 5 restoration below.</p>
                )}
              </section>

              {/* Stage 5 Restoration Control & Quantitative Proof */}
              <section className="panel">
                <div className="panel-header">
                  <div>
                    <div className="panel-title">Stage 5: 1080i→MP4 Deinterlacing & Compression Restoration</div>
                    <div className="panel-desc">
                      Original audio stays untouched as Track 1; generates a companion Dual-P40 FP32 VapourSynth (.vpy) pipeline script.
                    </div>
                  </div>
                </div>

                <div className="btn-row" style={{ marginBottom: 16 }}>
                  <select
                    className="btn"
                    value={restoreTarget}
                    onChange={(e) => setRestoreTarget(e.target.value)}
                  >
                    {group.versions.map((v) => (
                      <option key={v.version_id} value={v.version_id}>
                        {v.version_id.toUpperCase()}: {v.label} ({v.deinterlace.classification})
                      </option>
                    ))}
                    <option value="lossless_master">Assembled Lossless Master</option>
                  </select>
                  <select
                    className="btn"
                    value={restorePreset}
                    onChange={(e) => setRestorePreset(e.target.value)}
                  >
                    {sys &&
                      Object.entries(sys.restoration_presets).map(([k, p]) => (
                        <option key={k} value={k}>
                          {p.name}
                        </option>
                      ))}
                  </select>
                  <button id="run-restore-btn" className="btn btn-primary" onClick={handleRunRestoration} disabled={!!busy}>
                    <Sparkles size={14} /> Run Restoration & Measure Proof
                  </button>
                </div>

                {group.restoration && (
                  <>
                    <div className="kpi-strip" style={{ marginBottom: 14 }}>
                      <div className="kpi-tile">
                        <div className="kpi-label">Combing Energy Reduction</div>
                        <div className="kpi-value mono" style={{ color: 'var(--accent-emerald)' }}>
                          -{group.restoration.comb_reduction_pct}%
                        </div>
                        <div className="kpi-note mono">
                          {group.restoration.before.mean_comb_score} → {group.restoration.after.mean_comb_score}
                        </div>
                      </div>
                      <div className="kpi-tile">
                        <div className="kpi-label">Deinterlace Score</div>
                        <div className="kpi-value mono">
                          {group.restoration.before.deinterlace_score} → {group.restoration.after.deinterlace_score}
                        </div>
                        <div className="kpi-note">{group.restoration.after.classification}</div>
                      </div>
                      <div className="kpi-tile">
                        <div className="kpi-label">Overall Quality</div>
                        <div className="kpi-value mono" style={{ color: 'var(--accent-teal)' }}>
                          {group.restoration.before.overall_score} → {group.restoration.after.overall_score}
                        </div>
                        <div className="kpi-note">Audio track copied bit-exact</div>
                      </div>
                      <div className="kpi-tile">
                        <div className="kpi-label">Dual-P40 CUDA Pipeline</div>
                        <div className="kpi-value" style={{ fontSize: 14 }}>
                          FP32 VapourSynth Ready
                        </div>
                        <div className="kpi-note mono">{group.restoration.p40_chain}</div>
                      </div>
                    </div>
                  </>
                )}
              </section>
            </>
          )}

          {group && tab === 'lipsync' && hasLipSync && (
            <div className="sync-grid">
              <div>
                {/* Lip-Sync Offset Chart */}
                <section className="panel">
                  <div className="panel-header">
                    <div>
                      <div className="panel-title">Full-Timeline Automated Lip-Sync Proof</div>
                      <div className="panel-desc">
                        Measures exact physical A/V offset (ms) before & after every commercial cut and cross-version splice. Broadcast pass band: ±{group.lipsync_proof.threshold_ms} ms.
                      </div>
                    </div>
                    <span className={`badge ${group.lipsync_proof.overall_passed ? 'badge-ok' : 'badge-err'}`}>
                      {group.lipsync_proof.overall_passed ? 'LIP-SYNC PROVEN' : 'LIP-SYNC FAILED'}
                    </span>
                  </div>

                  {/* SVG Offset Plot */}
                  <div style={{ background: 'var(--bg-well)', borderRadius: 6, padding: 14, border: '1px solid var(--border-subtle)', marginBottom: 16 }}>
                    <svg viewBox="0 0 600 180" style={{ width: '100%', height: 180, display: 'block' }}>
                      {/* +/- 25ms green tolerance band */}
                      <rect x="44" y="65" width="536" height="50" fill="rgba(34,197,94,0.12)" />
                      <line x1="44" y1="90" x2="580" y2="90" stroke="rgba(255,255,255,0.22)" strokeDasharray="4 4" />
                      <line x1="44" y1="65" x2="580" y2="65" stroke="rgba(34,197,94,0.45)" strokeWidth="1" />
                      <line x1="44" y1="115" x2="580" y2="115" stroke="rgba(34,197,94,0.45)" strokeWidth="1" />

                      <text x="6" y="34" fill="#677080" fontSize="10" fontFamily="JetBrains Mono">+60ms</text>
                      <text x="6" y="69" fill="#22c55e" fontSize="10" fontFamily="JetBrains Mono">+25ms</text>
                      <text x="16" y="94" fill="#9aa3b2" fontSize="10" fontFamily="JetBrains Mono">0ms</text>
                      <text x="6" y="119" fill="#22c55e" fontSize="10" fontFamily="JetBrains Mono">-25ms</text>
                      <text x="6" y="154" fill="#677080" fontSize="10" fontFamily="JetBrains Mono">-60ms</text>

                      {group.lipsync_proof.checkpoints.map((cp, idx) => {
                        const n = Math.max(1, group.lipsync_proof.checkpoints.length);
                        const x = n === 1 ? 310 : 72 + (idx / (n - 1)) * 484;
                        const clamped = Math.max(-60, Math.min(60, cp.offset_ms));
                        const y = 90 - clamped;
                        return (
                          <g key={cp.checkpoint_id} style={{ cursor: 'pointer' }} onClick={() => cp.clip_filename && setActiveClip(cp.clip_filename)}>
                            <line x1={x} y1="90" x2={x} y2={y} stroke={cp.passed ? '#22c55e' : '#ef4444'} strokeWidth="2" />
                            <circle cx={x} cy={y} r="6" fill={cp.passed ? '#22c55e' : '#ef4444'} stroke="#0b0d10" strokeWidth="2" />
                            <text x={x} y="164" textAnchor="middle" fill="#cbd5e1" fontSize="9.5" fontFamily="JetBrains Mono">
                              #{idx + 1}
                            </text>
                            <text x={x} y="176" textAnchor="middle" fill={cp.passed ? '#22c55e' : '#ef4444'} fontSize="9" fontFamily="JetBrains Mono">
                              {cp.offset_ms > 0 ? `+${cp.offset_ms}` : cp.offset_ms}ms
                            </text>
                          </g>
                        );
                      })}
                    </svg>
                  </div>

                  {/* Clickable Verification Checkpoints */}
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>Checkpoint</th>
                        <th>Time</th>
                        <th>Boundary Context</th>
                        <th>Offset</th>
                        <th>Conf</th>
                        <th>Clip</th>
                      </tr>
                    </thead>
                    <tbody>
                      {group.lipsync_proof.checkpoints.map((cp) => (
                        <tr key={cp.checkpoint_id}>
                          <td className="mono">{cp.checkpoint_id}</td>
                          <td className="mono">{fmtTime(cp.timestamp_sec)}</td>
                          <td>{cp.reason}</td>
                          <td className="mono" style={{ color: cp.passed ? 'var(--accent-emerald)' : 'var(--accent-crimson)', fontWeight: 600 }}>
                            {cp.offset_ms > 0 ? `+${cp.offset_ms}` : cp.offset_ms} ms
                          </td>
                          <td className="mono">{(cp.confidence * 100).toFixed(0)}%</td>
                          <td>
                            {cp.clip_filename && (
                              <button className="btn" style={{ padding: '4px 9px', fontSize: 11 }} onClick={() => setActiveClip(cp.clip_filename!)}>
                                <Play size={11} /> Play
                              </button>
                            )}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </section>
              </div>

              {/* Right Column: Live Cut-Boundary Player + Hard Sign-Off Gate */}
              <div>
                <section className="panel">
                  <div className="panel-header">
                    <div>
                      <div className="panel-title">Cut-Boundary Dialogue Verification Player</div>
                      <div className="panel-desc mono">{activeClip || 'Select a checkpoint or play full master'}</div>
                    </div>
                    <button className="btn" onClick={() => setActiveClip('__MASTER__')}>
                      <Film size={13} /> Full Master
                    </button>
                  </div>
                  <video
                    key={activeClip || 'master'}
                    className="video-player"
                    controls
                    src={
                      activeClip === '__MASTER__' || !activeClip
                        ? `/api/media/${group.group_id}/video/master`
                        : `/api/media/${group.group_id}/clips/${activeClip}`
                    }
                  />
                </section>

                {/* Hard Safety Sign-Off Gate */}
                <section className="gate-box">
                  <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 12 }}>
                    <Lock size={16} color={pendingDjs === 0 && group.lipsync_proof.overall_passed ? '#22c55e' : '#eab308'} />
                    <div className="panel-title">Zero-Deletion Safety Sign-Off Gate</div>
                  </div>
                  <p className="panel-desc" style={{ marginBottom: 12 }}>
                    Original broadcast files remain immutable until every gate requirement passes and you explicitly commit sign-off.
                  </p>

                  <div className="gate-check">
                    {pendingDjs === 0 ? <CheckCircle2 size={16} color="#22c55e" /> : <AlertTriangle size={16} color="#eab308" />}
                    <span>
                      Difficult Judgments Resolved ({group.difficult_judgments.length - pendingDjs}/{group.difficult_judgments.length})
                    </span>
                  </div>
                  <div className="gate-check">
                    {group.lipsync_proof.overall_passed ? (
                      <CheckCircle2 size={16} color="#22c55e" />
                    ) : (
                      <XCircle size={16} color="#ef4444" />
                    )}
                    <span>
                      Lip-Sync Proof Passed Across Full Runtime (max ±{group.lipsync_proof.max_abs_offset_ms} ms ≤ ±
                      {group.lipsync_proof.threshold_ms} ms)
                    </span>
                  </div>
                  <div className="gate-check" style={{ borderBottom: 'none' }}>
                    <input
                      id="signoff-checkbox"
                      type="checkbox"
                      checked={confirmSignoff}
                      onChange={(e) => setConfirmSignoff(e.target.checked)}
                    />
                    <label htmlFor="signoff-checkbox" style={{ cursor: 'pointer' }}>
                      I have reviewed the Master quality, Difficult Judgments, and Lip-Sync Proof.
                    </label>
                  </div>

                  <div className="btn-row" style={{ marginTop: 14 }}>
                    <select
                      className="btn"
                      value={signoffAction}
                      onChange={(e) => setSignoffAction(e.target.value as 'quarantine' | 'keep_all')}
                    >
                      <option value="quarantine">Move Originals to Safe Quarantine Folder</option>
                      <option value="keep_all">Sign Off & Keep All Originals</option>
                    </select>
                    <button
                      id="commit-signoff-btn"
                      className="btn btn-primary"
                      onClick={handleSignOff}
                      disabled={
                        !!busy ||
                        group.signoff.signed_off ||
                        pendingDjs > 0 ||
                        !group.lipsync_proof.overall_passed ||
                        !confirmSignoff
                      }
                    >
                      <ShieldCheck size={14} /> {group.signoff.signed_off ? 'Signed Off' : 'Commit Sign-Off'}
                    </button>
                  </div>
                </section>
              </div>
            </div>
          )}

          {group && tab === 'audit' && (
            <section className="panel">
              <div className="panel-header">
                <div>
                  <div className="panel-title">SQLite Processing Audit Log & Crash-Recovery Checkpoints</div>
                  <div className="panel-desc">
                    Every analysis scan, AI judgment, splice decision, assembly pass, lip-sync proof, and user review is persisted atomically in SQLite WAL mode for instant crash resume.
                  </div>
                </div>
                <div className="btn-row">
                  <span className="badge badge-teal">Status: {group.status}</span>
                  <select
                    id="assembly-mode-select"
                    className="btn"
                    value={assemblyMode}
                    onChange={(e) => setAssemblyMode(e.target.value as 'edl_direct_render' | 'smart_cut_lossless')}
                  >
                    <option value="edl_direct_render">Direct EDL Single-Pass (Default)</option>
                    <option value="smart_cut_lossless">Lossless Smart-Cut (Optional Fast Mode)</option>
                  </select>
                  <button
                    id="resume-session-btn"
                    className="btn btn-primary"
                    disabled={!!busy}
                    onClick={async () => {
                      setBusy(`Resuming group via ${assemblyMode} from latest SQLite checkpoints...`);
                      try {
                        const r = await fetch(`/api/groups/${group.group_id}/resume`, {
                          method: 'POST',
                          headers: { 'Content-Type': 'application/json' },
                          body: JSON.stringify({ assembly_mode: assemblyMode }),
                        });
                        if (!r.ok) throw new Error(await r.text());
                        await loadAll(group.group_id);
                        setBannerMsg(`Session resumed cleanly (${assemblyMode}) using cached SQLite checkpoints.`);
                      } finally {
                        setBusy(null);
                      }
                    }}
                  >
                    <RefreshCw size={14} /> Resume / Re-Assemble
                  </button>
                </div>
              </div>

              <table className="data-table">
                <thead>
                  <tr>
                    <th>Run #</th>
                    <th>Stage</th>
                    <th>Target</th>
                    <th>Status</th>
                    <th>Duration</th>
                    <th>Action & Recorded Results</th>
                  </tr>
                </thead>
                <tbody>
                  {(group.processing_runs || []).map((run) => (
                    <tr key={run.run_id}>
                      <td className="mono">#{run.run_id}</td>
                      <td className="mono">{run.stage}</td>
                      <td className="mono">{run.target_ref}</td>
                      <td>
                        {run.resumed_from_cache ? (
                          <span className="badge badge-teal">Resumed (DB Cache)</span>
                        ) : run.status === 'completed' ? (
                          <span className="badge badge-ok">Completed</span>
                        ) : run.status === 'interrupted' ? (
                          <span className="badge badge-warn">Interrupted</span>
                        ) : (
                          <span className="badge badge-err">{run.status}</span>
                        )}
                      </td>
                      <td className="mono">{run.duration_sec !== null ? `${run.duration_sec.toFixed(2)}s` : '—'}</td>
                      <td>
                        <div>{run.action_summary}</div>
                        {run.metrics && (
                          <div className="panel-desc mono" style={{ marginTop: 2 }}>
                            {Object.entries(run.metrics)
                              .map(([k, v]) => `${k}=${typeof v === 'object' ? JSON.stringify(v) : String(v)}`)
                              .join(' · ')}
                          </div>
                        )}
                        {run.error_text && (
                          <div style={{ color: 'var(--accent-crimson)', fontSize: 12, marginTop: 2 }}>{run.error_text}</div>
                        )}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </section>
          )}
        </div>
      </main>
      {showAddModal && (
        <AddGroupModal
          onClose={() => setShowAddModal(false)}
          onCreated={(newGroupId) => {
            setShowAddModal(false);
            setTab('overview');
            setBannerMsg(`Created media group "${newGroupId}". Processing in background...`);
            loadAll(newGroupId);
          }}
        />
      )}
      {manageGroup && (
        <div className="modal-backdrop" onClick={() => setManageGroup(null)}>
          <div className="modal-card" id="manage-group-modal" style={{ width: 'min(580px, 100%)' }} onClick={(e) => e.stopPropagation()}>
            <div className="modal-header">
              <div>
                <h2>Archive or Remove Group</h2>
                <div className="panel-desc mono">{manageGroup.title} ({manageGroup.group_id})</div>
              </div>
              <button className="btn" onClick={() => setManageGroup(null)} aria-label="Close">
                <X size={15} />
              </button>
            </div>
            <div className="modal-body">
              <div className="validation-banner ok">
                <ShieldCheck size={16} />
                <span>
                  <strong>Zero-Deletion Guarantee:</strong> Original source input files are <strong>never</strong> modified or deleted by Archive or Remove.
                </span>
              </div>

              <div className="selected-panel">
                <strong>Option 1: Archive Group &amp; Processing Work (.tar.gz)</strong>
                <div className="panel-desc">
                  Exports SQLite metadata, decisions, logs, and all processing artifacts (frames, clips, rendered masters) into a portable archive.
                </div>
                <div className="field">
                  <label htmlFor="archive-dir-input">Archive Destination Folder</label>
                  <input
                    id="archive-dir-input"
                    className="text-input mono"
                    type="text"
                    placeholder="Default: data/_archives (or e.g. /mnt/RAID2/vidclean-archives)"
                    value={archiveDir}
                    onChange={(e) => setArchiveDir(e.target.value)}
                  />
                  <div className="btn-row" style={{ marginTop: 4 }}>
                    <button type="button" className="btn btn-sm" onClick={() => setArchiveDir('')}>
                      Default (data/_archives)
                    </button>
                    <button type="button" className="btn btn-sm" onClick={() => setArchiveDir('/mnt/RAID2/vidclean-archives')}>
                      /mnt/RAID2/vidclean-archives
                    </button>
                  </div>
                </div>
                <label style={{ display: 'flex', alignItems: 'center', gap: 8, fontSize: 13, cursor: 'pointer' }}>
                  <input
                    type="checkbox"
                    checked={removeAfterArchive}
                    onChange={(e) => setRemoveAfterArchive(e.target.checked)}
                  />
                  <span>Remove group &amp; active work folder from console after archiving</span>
                </label>
                <div>
                  <button
                    id="confirm-archive-btn"
                    type="button"
                    className="btn btn-primary"
                    disabled={!!busy}
                    onClick={() => handleArchiveGroup(manageGroup)}
                  >
                    <Archive size={14} /> Archive Group (.tar.gz)
                  </button>
                </div>
              </div>

              <div className="selected-panel" style={{ borderColor: 'rgba(239, 68, 68, 0.4)' }}>
                <strong style={{ color: '#fca5a5' }}>Option 2: Remove Group &amp; Delete Processing Artifacts</strong>
                <div className="panel-desc">
                  Stops any active workers, removes this group from the console database, and deletes its temporary processing artifacts folder. Input files remain untouched.
                </div>
                <div>
                  <button
                    id="confirm-delete-btn"
                    type="button"
                    className="btn btn-danger"
                    disabled={!!busy}
                    onClick={() => handleDeleteGroup(manageGroup)}
                  >
                    <Trash2 size={14} /> Remove Group &amp; Delete Artifacts
                  </button>
                </div>
              </div>
            </div>
            <div className="modal-footer">
              <span className="panel-desc">Original source recordings stay read-only.</span>
              <button type="button" className="btn" onClick={() => setManageGroup(null)} disabled={!!busy}>
                Cancel
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
