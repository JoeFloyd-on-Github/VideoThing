import { useEffect, useMemo, useRef, useState } from 'react';
import {
  AudioWaveform,
  Calendar,
  CheckCircle2,
  Clock,
  Download,
  Edit3,
  FileText,
  Film,
  Loader2,
  Pause,
  Play,
  RefreshCw,
  Save,
  Search,
  Sparkles,
  Tv,
  Upload,
} from 'lucide-react';

export interface CommercialSpotRecord {
  ad_fp_id: string;
  source_group_id: string;
  duration_sec: number;
  boundary_kind: string;
  landmark_count: number;
  seen_count: number;
  match_count: number;
  label: string;
  brand: string;
  product: string;
  category: string;
  tagline: string;
  summary: string;
  transcript: string;
  visual_notes: string;
  network: string;
  first_aired_date: string;
  last_aired_date: string;
  is_promo: number;
  is_local_ad: number;
  ai_status: string;
  ai_model: string;
  ai_updated_at: string;
}

interface CommercialAiringRecord {
  airing_id: number;
  ad_fp_id: string;
  group_id: string;
  show_title: string;
  network: string;
  broadcast_date: string;
  break_idx: number;
  start_sec: number;
  end_sec: number;
  duration_sec: number;
  match_mode: string;
  confidence: number;
  video_hamming: number | null;
  detected_at: string;
}

interface QueueInfo {
  queue: {
    pending: number;
    running: number;
    done: number;
    failed: number;
    total_airings: number;
    summarized_spots: number;
  };
  machine_idle: boolean;
  idle_reason: string;
  worker_status: string;
  worker_paused: boolean;
}

interface Props {
  onStatusMessage?: (msg: string) => void;
}

function fmtSec(sec: number): string {
  const s = Math.max(0, Math.floor(sec));
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const r = s % 60;
  return h > 0
    ? `${h}:${String(m).padStart(2, '0')}:${String(r).padStart(2, '0')}`
    : `${m}:${String(r).padStart(2, '0')}`;
}

export default function CommercialArchivePanel({ onStatusMessage }: Props) {
  const [spots, setSpots] = useState<CommercialSpotRecord[]>([]);
  const [stats, setStats] = useState<{
    total_spots: number;
    total_hashes: number;
    total_seen: number;
    total_matches: number;
    source_groups: number;
  } | null>(null);
  const [queueInfo, setQueueInfo] = useState<QueueInfo | null>(null);
  const [loading, setLoading] = useState(false);
  const [search, setSearch] = useState('');
  const [categoryFilter, setCategoryFilter] = useState('ALL');
  const [selectedId, setSelectedId] = useState<string>('');
  const [airings, setAirings] = useState<CommercialAiringRecord[]>([]);
  const [airingsLoading, setAiringsLoading] = useState(false);
  const [editing, setEditing] = useState(false);
  const [draft, setDraft] = useState({
    brand: '',
    product: '',
    category: '',
    tagline: '',
    network: '',
    summary: '',
  });
  const [savingMeta, setSavingMeta] = useState(false);
  const importRef = useRef<HTMLInputElement | null>(null);

  const loadArchive = async () => {
    setLoading(true);
    try {
      const [rFp, rQ] = await Promise.all([
        fetch('/api/commercial-fingerprints?limit=500'),
        fetch('/api/commercial-ai-queue'),
      ]);
      if (rFp.ok) {
        const d = await rFp.json();
        setStats(d.stats || null);
        const list: CommercialSpotRecord[] = d.spots || [];
        setSpots(list);
        setSelectedId((prev) => (prev && list.some((s) => s.ad_fp_id === prev) ? prev : list[0]?.ad_fp_id || ''));
      }
      if (rQ.ok) {
        setQueueInfo(await rQ.json());
      }
    } catch {
      /* ignore */
    } finally {
      setLoading(false);
    }
  };

  const lastSummarizedRef = useRef<number>(-1);

  useEffect(() => {
    loadArchive();
    const t = setInterval(async () => {
      try {
        const r = await fetch('/api/commercial-ai-queue');
        if (r.ok) {
          const qi: QueueInfo = await r.json();
          setQueueInfo(qi);
          const curSum = qi?.queue?.summarized_spots ?? 0;
          if (lastSummarizedRef.current >= 0 && curSum !== lastSummarizedRef.current) {
            // Auto-refresh spots list as new AI summaries & transcripts land (no manual refresh needed!)
            const rFp = await fetch('/api/commercial-fingerprints?limit=500');
            if (rFp.ok) {
              const d = await rFp.json();
              setStats(d.stats || null);
              setSpots(d.spots || []);
            }
          }
          lastSummarizedRef.current = curSum;
        }
      } catch {
        /* ignore */
      }
    }, 5000);
    return () => clearInterval(t);
  }, []);

  const selectedSpot = useMemo(
    () => spots.find((s) => s.ad_fp_id === selectedId) || null,
    [spots, selectedId],
  );

  useEffect(() => {
    setEditing(false);
    if (!selectedSpot) {
      setAirings([]);
      return;
    }
    setDraft({
      brand: selectedSpot.brand || '',
      product: selectedSpot.product || '',
      category: selectedSpot.category || '',
      tagline: selectedSpot.tagline || '',
      network: selectedSpot.network || '',
      summary: selectedSpot.summary || '',
    });
    setAiringsLoading(true);
    fetch(`/api/commercial-airings?ad_fp_id=${encodeURIComponent(selectedSpot.ad_fp_id)}&limit=200`)
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => {
        setAirings(d?.airings || []);
      })
      .catch(() => setAirings([]))
      .finally(() => setAiringsLoading(false));
  }, [selectedSpot?.ad_fp_id]);

  const categories = useMemo(() => {
    const s = new Set<string>();
    for (const sp of spots) {
      if (sp.category) s.add(sp.category);
    }
    return ['ALL', ...Array.from(s).sort()];
  }, [spots]);

  const filteredSpots = useMemo(() => {
    const q = search.trim().toLowerCase();
    return spots.filter((sp) => {
      if (categoryFilter !== 'ALL' && (sp.category || 'Uncategorized') !== categoryFilter) {
        return false;
      }
      if (!q) return true;
      const hay = [
        sp.brand,
        sp.product,
        sp.category,
        sp.tagline,
        sp.summary,
        sp.transcript,
        sp.label,
        sp.network,
        sp.first_aired_date,
        sp.last_aired_date,
        sp.ad_fp_id,
      ]
        .join(' ')
        .toLowerCase();
      return hay.includes(q);
    });
  }, [spots, search, categoryFilter]);

  const togglePause = async () => {
    const isPaused = !!queueInfo?.worker_paused;
    await fetch(`/api/commercial-ai-queue/${isPaused ? 'resume' : 'pause'}`, { method: 'POST' });
    onStatusMessage?.(isPaused ? 'Resumed idle AI commercial summarizer.' : 'Paused idle AI commercial summarizer.');
    await loadArchive();
  };

  const handleSaveMeta = async () => {
    if (!selectedSpot) return;
    setSavingMeta(true);
    try {
      const r = await fetch(`/api/commercial-fingerprints/${encodeURIComponent(selectedSpot.ad_fp_id)}/metadata`, {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(draft),
      });
      if (r.ok) {
        onStatusMessage?.(`Saved metadata for ${draft.brand || selectedSpot.ad_fp_id}`);
        setEditing(false);
        await loadArchive();
      }
    } finally {
      setSavingMeta(false);
    }
  };

  const handleImport = async (file: File) => {
    onStatusMessage?.(`Importing ${file.name}...`);
    const buf = await file.arrayBuffer();
    const r = await fetch(
      `/api/commercial-fingerprints/import?source_tag=${encodeURIComponent(file.name.slice(0, 48))}`,
      { method: 'POST', headers: { 'Content-Type': 'application/octet-stream' }, body: buf },
    );
    if (r.ok) {
      const d = await r.json();
      onStatusMessage?.(
        `Imported ${d.imported_new ?? 0} new commercials (${d.deduplicated ?? 0} deduplicated).`,
      );
      await loadArchive();
    } else {
      onStatusMessage?.(`Import failed (HTTP ${r.status}).`);
    }
    if (importRef.current) importRef.current.value = '';
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
      {/* Top KPI & Idle AI Queue Controls */}
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(4, 1fr)', gap: 12 }}>
        <div className="card" style={{ padding: '10px 14px' }}>
          <div style={{ fontSize: 11, color: '#94a3b8' }}>Unique Commercials</div>
          <div className="mono" style={{ fontSize: 18, fontWeight: 700, color: '#e2e8f0', marginTop: 2 }}>
            {stats?.total_spots ?? spots.length}
          </div>
        </div>
        <div className="card" style={{ padding: '10px 14px', borderColor: 'rgba(167,139,250,0.4)' }}>
          <div style={{ fontSize: 11, color: '#c4b5fd' }}>AI Summarized</div>
          <div className="mono" style={{ fontSize: 18, fontWeight: 700, color: '#c4b5fd', marginTop: 2 }}>
            {queueInfo?.queue.summarized_spots ?? spots.filter((s) => s.ai_status === 'done').length} / {stats?.total_spots ?? spots.length}
          </div>
        </div>
        <div className="card" style={{ padding: '10px 14px', borderColor: 'rgba(56,189,248,0.4)' }}>
          <div style={{ fontSize: 11, color: '#7dd3fc' }}>Recorded Airings</div>
          <div className="mono" style={{ fontSize: 18, fontWeight: 700, color: '#38bdf8', marginTop: 2 }}>
            {queueInfo?.queue.total_airings ?? 0}
          </div>
        </div>
        <div className="card" style={{ padding: '10px 14px', borderColor: queueInfo?.machine_idle ? 'rgba(16,185,129,0.4)' : 'rgba(245,158,11,0.4)' }}>
          <div style={{ fontSize: 11, color: '#94a3b8' }}>Idle AI Queue</div>
          <div style={{ fontSize: 13, fontWeight: 700, color: queueInfo?.machine_idle ? '#34d399' : '#fbbf24', marginTop: 4 }}>
            {queueInfo
              ? `${queueInfo.queue.pending} pending · ${queueInfo.queue.running} running · ${queueInfo.worker_paused ? 'PAUSED' : queueInfo.machine_idle ? 'IDLE' : 'BUSY'}`
              : 'Loading...'}
          </div>
        </div>
      </div>

      {/* Toolbar: Search, Filter, Queue Pause/Resume, Export/Import */}
      <div className="card" style={{ padding: '12px 14px', display: 'flex', flexWrap: 'wrap', gap: 10, alignItems: 'center', justifyContent: 'space-between' }}>
        <div style={{ display: 'flex', gap: 8, flex: 1, minWidth: 260, alignItems: 'center' }}>
          <div style={{ position: 'relative', flex: 1, maxWidth: 420 }}>
            <Search size={14} style={{ position: 'absolute', left: 10, top: 9, color: '#94a3b8' }} />
            <input
              type="text"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Search brand, product, transcript, summary, air date..."
              style={{
                width: '100%',
                padding: '7px 10px 7px 30px',
                borderRadius: 6,
                border: '1px solid rgba(148,163,184,0.25)',
                background: 'rgba(15,23,42,0.8)',
                color: '#f8fafc',
                fontSize: 12.5,
              }}
            />
          </div>
          <select
            value={categoryFilter}
            onChange={(e) => setCategoryFilter(e.target.value)}
            style={{
              padding: '7px 10px',
              borderRadius: 6,
              border: '1px solid rgba(148,163,184,0.25)',
              background: 'rgba(15,23,42,0.85)',
              color: '#e2e8f0',
              fontSize: 12.5,
            }}
          >
            {categories.map((c) => (
              <option key={c} value={c}>
                {c === 'ALL' ? 'All Categories' : c}
              </option>
            ))}
          </select>
        </div>

        <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
          <button className="btn btn-ghost" onClick={loadArchive} disabled={loading} style={{ fontSize: 12, display: 'flex', alignItems: 'center', gap: 5 }}>
            {loading ? <Loader2 size={13} className="spin" /> : <RefreshCw size={13} />} Refresh
          </button>
          <button
            className="btn btn-ghost"
            onClick={togglePause}
            style={{ fontSize: 12, display: 'flex', alignItems: 'center', gap: 5, borderColor: 'rgba(250,204,21,0.4)', color: '#fde047' }}
          >
            {queueInfo?.worker_paused ? <Play size={13} /> : <Pause size={13} />}
            {queueInfo?.worker_paused ? 'Resume AI Queue' : 'Pause AI Queue'}
          </button>
          <button
            className="btn btn-ghost"
            onClick={() => {
              window.location.href = '/api/commercial-fingerprints/export?compress=true';
              onStatusMessage?.('Exporting portable .vidclean-ads.json.gz archive...');
            }}
            style={{ fontSize: 12, display: 'flex', alignItems: 'center', gap: 5, borderColor: 'rgba(167,139,250,0.4)', color: '#c4b5fd' }}
          >
            <Download size={13} /> Export DB
          </button>
          <button
            className="btn btn-ghost"
            onClick={() => importRef.current?.click()}
            style={{ fontSize: 12, display: 'flex', alignItems: 'center', gap: 5, borderColor: 'rgba(167,139,250,0.4)', color: '#c4b5fd' }}
          >
            <Upload size={13} /> Import DB
          </button>
          <input
            ref={importRef}
            type="file"
            accept=".gz,.json"
            style={{ display: 'none' }}
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (f) handleImport(f);
            }}
          />
        </div>
      </div>

      {/* Master-Detail Split View */}
      <div style={{ display: 'grid', gridTemplateColumns: '360px 1fr', gap: 14, minHeight: 540 }}>
        {/* Left List of Commercials */}
        <div className="card" style={{ padding: 10, display: 'flex', flexDirection: 'column', gap: 6, maxHeight: 680, overflowY: 'auto' }}>
          <div style={{ fontSize: 11.5, color: '#94a3b8', padding: '2px 4px', display: 'flex', justifyContent: 'space-between' }}>
            <span>Showing {filteredSpots.length} of {spots.length} commercials</span>
          </div>
          {filteredSpots.length === 0 ? (
            <div style={{ padding: 20, textAlign: 'center', color: '#64748b', fontSize: 13 }}>
              No commercials match your filter yet. Use &ldquo;Index Verified Cuts&rdquo; in Tab 1 to populate the archive.
            </div>
          ) : (
            filteredSpots.map((sp) => {
              const active = sp.ad_fp_id === selectedId;
              const title = [sp.brand, sp.product].filter(Boolean).join(' — ') || sp.label || sp.ad_fp_id;
              return (
                <button
                  key={sp.ad_fp_id}
                  onClick={() => setSelectedId(sp.ad_fp_id)}
                  style={{
                    textAlign: 'left',
                    padding: '9px 11px',
                    borderRadius: 8,
                    cursor: 'pointer',
                    background: active ? 'rgba(56,189,248,0.16)' : 'rgba(15,23,42,0.55)',
                    border: active ? '1px solid #38bdf8' : '1px solid rgba(148,163,184,0.14)',
                    color: '#f1f5f9',
                    display: 'flex',
                    flexDirection: 'column',
                    gap: 4,
                  }}
                >
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 6 }}>
                    <span style={{ fontWeight: 700, fontSize: 12.5, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                      {title}
                    </span>
                    <span className="mono" style={{ fontSize: 11, color: '#94a3b8', flexShrink: 0 }}>
                      {sp.duration_sec.toFixed(1)}s
                    </span>
                  </div>
                  <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap', alignItems: 'center', fontSize: 11, color: '#94a3b8' }}>
                    {sp.category && (
                      <span style={{ padding: '1px 6px', borderRadius: 4, background: 'rgba(167,139,250,0.16)', color: '#c4b5fd' }}>
                        {sp.category}
                      </span>
                    )}
                    {sp.first_aired_date && (
                      <span style={{ display: 'inline-flex', alignItems: 'center', gap: 3 }}>
                        <Calendar size={10} /> {sp.first_aired_date}
                      </span>
                    )}
                    <span>seen ×{sp.seen_count}</span>
                    {sp.ai_status === 'done' ? (
                      <span style={{ color: '#34d399', display: 'inline-flex', alignItems: 'center', gap: 2 }}>
                        <CheckCircle2 size={10} /> AI
                      </span>
                    ) : (
                      <span style={{ color: '#fbbf24' }}>{sp.ai_status}</span>
                    )}
                  </div>
                </button>
              );
            })
          )}
        </div>

        {/* Right Detail Panel */}
        <div className="card" style={{ padding: 18, display: 'flex', flexDirection: 'column', gap: 14, maxHeight: 680, overflowY: 'auto' }}>
          {!selectedSpot ? (
            <div style={{ color: '#64748b', fontSize: 13, padding: 24, textAlign: 'center' }}>
              Select a commercial on the left to inspect its AI summary, speech-to-text transcript, and broadcast airing history.
            </div>
          ) : (
            <>
              {/* Header */}
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', gap: 12, borderBottom: '1px solid rgba(148,163,184,0.15)', paddingBottom: 12 }}>
                <div>
                  <div style={{ fontSize: 18, fontWeight: 700, color: '#f8fafc' }}>
                    {[selectedSpot.brand, selectedSpot.product].filter(Boolean).join(' — ') || selectedSpot.label}
                  </div>
                  {selectedSpot.tagline && (
                    <div style={{ fontSize: 13, color: '#7dd3fc', marginTop: 3, fontStyle: 'italic' }}>
                      &ldquo;{selectedSpot.tagline}&rdquo;
                    </div>
                  )}
                  <div style={{ display: 'flex', gap: 12, flexWrap: 'wrap', marginTop: 8, fontSize: 12, color: '#94a3b8' }}>
                    <span style={{ display: 'inline-flex', alignItems: 'center', gap: 4 }}>
                      <Clock size={12} /> {selectedSpot.duration_sec.toFixed(2)}s
                    </span>
                    <span style={{ display: 'inline-flex', alignItems: 'center', gap: 4 }}>
                      <Calendar size={12} /> Aired:{' '}
                      {selectedSpot.first_aired_date
                        ? selectedSpot.last_aired_date && selectedSpot.last_aired_date !== selectedSpot.first_aired_date
                          ? `${selectedSpot.first_aired_date} → ${selectedSpot.last_aired_date}`
                          : selectedSpot.first_aired_date
                        : 'Unknown'}
                    </span>
                    {selectedSpot.network && (
                      <span style={{ display: 'inline-flex', alignItems: 'center', gap: 4 }}>
                        <Tv size={12} /> {selectedSpot.network}
                      </span>
                    )}
                    {selectedSpot.category && (
                      <span style={{ padding: '1px 7px', borderRadius: 4, background: 'rgba(167,139,250,0.18)', color: '#c4b5fd', fontWeight: 600 }}>
                        {selectedSpot.category}
                      </span>
                    )}
                    <span className="mono" style={{ fontSize: 11, color: '#64748b' }}>
                      {selectedSpot.ad_fp_id}
                    </span>
                  </div>
                </div>
                <button
                  className="btn btn-ghost"
                  onClick={() => setEditing((v) => !v)}
                  style={{ fontSize: 12, display: 'flex', alignItems: 'center', gap: 5, flexShrink: 0 }}
                >
                  <Edit3 size={13} /> {editing ? 'Cancel' : 'Edit Metadata'}
                </button>
              </div>

              {/* Inline Metadata Editor */}
              {editing && (
                <div style={{ padding: 12, borderRadius: 8, background: 'rgba(15,23,42,0.75)', border: '1px solid rgba(56,189,248,0.35)', display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 10 }}>
                  {(['brand', 'product', 'category', 'network', 'tagline'] as const).map((field) => (
                    <label key={field} style={{ display: 'flex', flexDirection: 'column', gap: 4, fontSize: 11.5, color: '#94a3b8' }}>
                      {field.toUpperCase()}
                      <input
                        type="text"
                        value={draft[field]}
                        onChange={(e) => setDraft((prev) => ({ ...prev, [field]: e.target.value }))}
                        style={{ padding: '6px 8px', borderRadius: 5, border: '1px solid rgba(148,163,184,0.25)', background: '#0f172a', color: '#f8fafc', fontSize: 12.5 }}
                      />
                    </label>
                  ))}
                  <label style={{ gridColumn: '1 / -1', display: 'flex', flexDirection: 'column', gap: 4, fontSize: 11.5, color: '#94a3b8' }}>
                    SUMMARY
                    <textarea
                      rows={3}
                      value={draft.summary}
                      onChange={(e) => setDraft((prev) => ({ ...prev, summary: e.target.value }))}
                      style={{ padding: '6px 8px', borderRadius: 5, border: '1px solid rgba(148,163,184,0.25)', background: '#0f172a', color: '#f8fafc', fontSize: 12.5 }}
                    />
                  </label>
                  <div style={{ gridColumn: '1 / -1', display: 'flex', justifyContent: 'flex-end' }}>
                    <button className="btn btn-primary" onClick={handleSaveMeta} disabled={savingMeta} style={{ fontSize: 12, display: 'flex', alignItems: 'center', gap: 5 }}>
                      {savingMeta ? <Loader2 size={13} className="spin" /> : <Save size={13} />} Save Metadata
                    </button>
                  </div>
                </div>
              )}

              {/* AI Video Summary & Visual Notes */}
              <div style={{ padding: 12, borderRadius: 8, background: 'rgba(139,92,246,0.08)', border: '1px solid rgba(167,139,250,0.25)' }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 6 }}>
                  <div style={{ fontWeight: 700, fontSize: 13, color: '#c4b5fd', display: 'flex', alignItems: 'center', gap: 6 }}>
                    <Sparkles size={14} /> AI Video Summary
                  </div>
                  {selectedSpot.ai_model && (
                    <span className="mono" style={{ fontSize: 11, color: '#94a3b8' }}>
                      {selectedSpot.ai_model}
                    </span>
                  )}
                </div>
                <div style={{ fontSize: 13, lineHeight: 1.55, color: '#e2e8f0' }}>
                  {selectedSpot.summary || 'Pending idle-time AI video summarization...'}
                </div>
                {selectedSpot.visual_notes && (
                  <div style={{ marginTop: 8, paddingTop: 8, borderTop: '1px solid rgba(148,163,184,0.12)', fontSize: 12, color: '#94a3b8', lineHeight: 1.5 }}>
                    <strong style={{ color: '#cbd5e1' }}>Visual Notes:</strong> {selectedSpot.visual_notes}
                  </div>
                )}
              </div>

              {/* Speech-to-Text Transcript */}
              <div style={{ padding: 12, borderRadius: 8, background: 'rgba(15,23,42,0.7)', border: '1px solid rgba(56,189,248,0.22)' }}>
                <div style={{ fontWeight: 700, fontSize: 13, color: '#7dd3fc', display: 'flex', alignItems: 'center', gap: 6, marginBottom: 6 }}>
                  <FileText size={14} /> Speech-to-Text Transcript (Whisper)
                </div>
                <div style={{ fontSize: 12.5, lineHeight: 1.6, color: '#e2e8f0', whiteSpace: 'pre-wrap' }}>
                  {selectedSpot.transcript || 'No transcript recorded yet.'}
                </div>
              </div>

              {/* Recorded Broadcast Airings */}
              <div style={{ padding: 12, borderRadius: 8, background: 'rgba(15,23,42,0.55)', border: '1px solid rgba(148,163,184,0.18)' }}>
                <div style={{ fontWeight: 700, fontSize: 13, color: '#e2e8f0', display: 'flex', alignItems: 'center', gap: 6, marginBottom: 8 }}>
                  <Film size={14} /> Recorded Broadcast Airings ({airings.length})
                </div>
                {airingsLoading ? (
                  <div style={{ fontSize: 12, color: '#94a3b8' }}>Loading airings...</div>
                ) : airings.length === 0 ? (
                  <div style={{ fontSize: 12, color: '#64748b' }}>No airing records logged yet.</div>
                ) : (
                  <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: 12 }}>
                    <thead>
                      <tr style={{ color: '#94a3b8', borderBottom: '1px solid rgba(148,163,184,0.18)', textAlign: 'left' }}>
                        <th style={{ padding: '5px 6px' }}>Air Date</th>
                        <th style={{ padding: '5px 6px' }}>Program / Recording</th>
                        <th style={{ padding: '5px 6px' }}>Break</th>
                        <th style={{ padding: '5px 6px' }}>Window</th>
                        <th style={{ padding: '5px 6px' }}>Match</th>
                      </tr>
                    </thead>
                    <tbody>
                      {airings.map((a) => (
                        <tr key={a.airing_id} style={{ borderBottom: '1px solid rgba(148,163,184,0.08)', color: '#e2e8f0' }}>
                          <td className="mono" style={{ padding: '6px 6px', color: '#7dd3fc' }}>{a.broadcast_date || '—'}</td>
                          <td style={{ padding: '6px 6px' }}>{a.show_title || a.group_id}</td>
                          <td className="mono" style={{ padding: '6px 6px' }}>#{a.break_idx + 1}</td>
                          <td className="mono" style={{ padding: '6px 6px' }}>
                            {fmtSec(a.start_sec)} – {fmtSec(a.end_sec)}
                          </td>
                          <td style={{ padding: '6px 6px', color: '#94a3b8' }}>
                            <span style={{ display: 'inline-flex', alignItems: 'center', gap: 4 }}>
                              <AudioWaveform size={11} /> {a.match_mode} ({Math.round(a.confidence * 100)}%)
                            </span>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                )}
              </div>
            </>
          )}
        </div>
      </div>
    </div>
  );
}
