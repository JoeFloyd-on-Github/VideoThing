import { useCallback, useEffect, useState } from 'react';
import { Database, RefreshCw, Search, ShieldCheck, AlertTriangle, Cpu, Play } from 'lucide-react';

interface DbInspectorPanelProps {
  groupId?: string | null;
}

type SubView = 'runs' | 'explain' | 'templates' | 'vram' | 'semver' | 'sql';

export default function DbInspectorPanel({ groupId }: DbInspectorPanelProps) {
  const [subView, setSubView] = useState<SubView>('runs');
  const [summary, setSummary] = useState<any>(null);
  const [runs, setRuns] = useState<any[]>([]);
  const [selectedRunUid, setSelectedRunUid] = useState<string>('');
  const [runDetail, setRunDetail] = useState<any>(null);
  const [atSec, setAtSec] = useState<string>('600');
  const [windowSec, setWindowSec] = useState<string>('30');
  const [explainData, setExplainData] = useState<any>(null);
  const [templatesData, setTemplatesData] = useState<any>(null);
  const [vramData, setVramData] = useState<any>(null);
  const [semverData, setSemverData] = useState<any>(null);
  const [sqlText, setSqlText] = useState<string>(
    'SELECT run_uid, group_id, run_kind, status, duration_sec, created_at FROM pipeline_runs ORDER BY created_at DESC LIMIT 20'
  );
  const [sqlResult, setSqlResult] = useState<any>(null);
  const [sqlError, setSqlError] = useState<string>('');
  const [loading, setLoading] = useState<boolean>(false);

  const loadSummaryAndRuns = useCallback(async () => {
    setLoading(true);
    try {
      const [sRes, rRes] = await Promise.all([
        fetch('/api/inspect/summary').then((r) => r.json()),
        fetch(`/api/inspect/runs?limit=40${groupId ? `&group_id=${encodeURIComponent(groupId)}` : ''}`).then((r) => r.json()),
      ]);
      setSummary(sRes);
      setRuns(Array.isArray(rRes.runs) ? rRes.runs : []);
    } catch {
      /* ignore */
    } finally {
      setLoading(false);
    }
  }, [groupId]);

  useEffect(() => {
    loadSummaryAndRuns();
  }, [loadSummaryAndRuns]);

  const loadRunDetail = async (uid: string) => {
    setSelectedRunUid(uid);
    const res = await fetch(`/api/inspect/runs/${encodeURIComponent(uid)}`);
    if (res.ok) setRunDetail(await res.json());
  };

  const runExplain = async () => {
    if (!groupId) return;
    setLoading(true);
    try {
      const res = await fetch(
        `/api/inspect/groups/${encodeURIComponent(groupId)}/explain?at_sec=${encodeURIComponent(atSec)}&window_sec=${encodeURIComponent(windowSec)}`
      );
      if (res.ok) setExplainData(await res.json());
    } finally {
      setLoading(false);
    }
  };

  const loadSubView = async (v: SubView) => {
    setSubView(v);
    setLoading(true);
    try {
      if (v === 'templates') {
        setTemplatesData(await fetch('/api/inspect/templates').then((r) => r.json()));
      } else if (v === 'vram') {
        setVramData(await fetch('/api/inspect/vram').then((r) => r.json()));
      } else if (v === 'semver') {
        setSemverData(await fetch('/api/inspect/semver-audit').then((r) => r.json()));
      }
    } finally {
      setLoading(false);
    }
  };

  const toggleTemplateApproval = async (streamKey: string, idx: number, approved: boolean) => {
    const res = await fetch(`/api/inspect/templates/${encodeURIComponent(streamKey)}/${idx}/approval`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ approved }),
    });
    if (res.ok) {
      setTemplatesData(await fetch('/api/inspect/templates').then((r) => r.json()));
    }
  };

  const runSql = async () => {
    setSqlError('');
    setLoading(true);
    try {
      const res = await fetch('/api/inspect/sql', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ sql: sqlText, limit: 200 }),
      });
      const data = await res.json();
      if (!res.ok) {
        setSqlError(data.detail || 'SQL error');
        setSqlResult(null);
      } else {
        setSqlResult(data);
      }
    } finally {
      setLoading(false);
    }
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
      {/* Header & DB Health Strip */}
      <div className="card" style={{ padding: 14, display: 'flex', flexDirection: 'column', gap: 10 }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 10 }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
            <Database size={18} color="#38bdf8" />
            <div>
              <div style={{ fontWeight: 700, fontSize: 15 }}>VidClean V2 Database &amp; Runtime Inspector</div>
              <div className="mono" style={{ fontSize: 11.5, color: '#94a3b8' }}>
                {summary
                  ? `Schema v${summary.schema_user_version} · ${summary.db_size_human} · ${summary.db_path}`
                  : 'Loading database telemetry...'}
              </div>
            </div>
          </div>
          <button
            className="btn"
            onClick={() => {
              loadSummaryAndRuns();
              if (subView === 'templates' || subView === 'vram' || subView === 'semver') loadSubView(subView);
            }}
            style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: 12 }}
          >
            <RefreshCw size={13} className={loading ? 'spin' : ''} /> Refresh
          </button>
        </div>

        {summary?.table_counts && (
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
            {Object.entries(summary.table_counts).map(([tbl, cnt]) => (
              <span
                key={tbl}
                className="mono"
                style={{
                  fontSize: 11,
                  padding: '3px 8px',
                  borderRadius: 6,
                  background: 'rgba(15,23,42,0.7)',
                  border: '1px solid rgba(148,163,184,0.2)',
                  color: Number(cnt) > 0 ? '#e2e8f0' : '#64748b',
                }}
              >
                {tbl}: <strong style={{ color: '#38bdf8' }}>{String(cnt)}</strong>
              </span>
            ))}
          </div>
        )}

        <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
          {(
            [
              ['runs', 'Pipeline Runs'],
              ['explain', 'Explain Timestamp'],
              ['templates', 'Zero-Disk Templates'],
              ['vram', 'Live GPU VRAM'],
              ['semver', 'SemVer Contract Audit'],
              ['sql', 'Read-Only SQL'],
            ] as [SubView, string][]
          ).map(([id, label]) => (
            <button
              key={id}
              onClick={() => loadSubView(id)}
              className={subView === id ? 'btn btn-primary' : 'btn'}
              style={{ fontSize: 12, padding: '6px 12px' }}
            >
              {label}
            </button>
          ))}
        </div>
      </div>

      {/* SubView: Pipeline Runs */}
      {subView === 'runs' && (
        <div style={{ display: 'grid', gridTemplateColumns: '1fr 1.2fr', gap: 14 }}>
          <div className="card" style={{ padding: 14, maxHeight: 540, overflow: 'auto' }}>
            <div style={{ fontWeight: 700, fontSize: 13.5, marginBottom: 10 }}>
              Recent Pipeline Runs ({runs.length})
            </div>
            {runs.length === 0 ? (
              <div style={{ fontSize: 12.5, color: '#94a3b8' }}>No V2 pipeline runs recorded yet.</div>
            ) : (
              <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
                {runs.map((r) => (
                  <button
                    key={r.run_uid}
                    onClick={() => loadRunDetail(r.run_uid)}
                    style={{
                      textAlign: 'left',
                      padding: 10,
                      borderRadius: 8,
                      cursor: 'pointer',
                      border:
                        selectedRunUid === r.run_uid
                          ? '1px solid #38bdf8'
                          : '1px solid rgba(148,163,184,0.18)',
                      background:
                        selectedRunUid === r.run_uid ? 'rgba(56,189,248,0.12)' : 'rgba(15,23,42,0.55)',
                      color: '#e2e8f0',
                    }}
                  >
                    <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 12.5 }}>
                      <strong className="mono">{r.run_kind}</strong>
                      <span className="mono" style={{ color: r.status === 'completed' ? '#34d399' : '#fbbf24' }}>
                        {r.status} {r.duration_sec != null ? `· ${r.duration_sec}s` : ''}
                      </span>
                    </div>
                    <div className="mono" style={{ fontSize: 11, color: '#94a3b8', marginTop: 3 }}>
                      {r.run_uid} · plugins={r.plugin_count} · evidence={r.evidence_count} · decisions={r.decision_count}
                    </div>
                  </button>
                ))}
              </div>
            )}
          </div>

          <div className="card" style={{ padding: 14, maxHeight: 540, overflow: 'auto' }}>
            <div style={{ fontWeight: 700, fontSize: 13.5, marginBottom: 10 }}>Run Detail &amp; Plugin Graph</div>
            {!runDetail ? (
              <div style={{ fontSize: 12.5, color: '#94a3b8' }}>Select a pipeline run on the left to inspect every plugin invocation, evidence summary, and decision.</div>
            ) : (
              <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
                <div className="mono" style={{ fontSize: 11.5, color: '#94a3b8' }}>
                  Run: <strong style={{ color: '#38bdf8' }}>{runDetail.run.run_uid}</strong> · Group: {runDetail.run.group_id || '—'}
                </div>
                <div>
                  <div style={{ fontSize: 12, fontWeight: 700, marginBottom: 4 }}>Plugin Invocations ({runDetail.plugin_invocations.length})</div>
                  {runDetail.plugin_invocations.map((inv: any) => (
                    <div
                      key={inv.id}
                      className="mono"
                      style={{
                        fontSize: 11.5,
                        padding: '6px 8px',
                        marginBottom: 4,
                        borderRadius: 6,
                        background: 'rgba(15,23,42,0.7)',
                        border: '1px solid rgba(148,163,184,0.16)',
                      }}
                    >
                      #{inv.stage_index} [{inv.plugin_family}] <strong style={{ color: '#38bdf8' }}>{inv.plugin_id}@{inv.plugin_version}</strong> ·{' '}
                      {inv.elapsed_ms} ms · {inv.status}
                    </div>
                  ))}
                </div>
                <div>
                  <div style={{ fontSize: 12, fontWeight: 700, marginBottom: 4 }}>
                    Resolver Decisions ({runDetail.resolver_decisions.length})
                  </div>
                  {runDetail.resolver_decisions.map((d: any) => (
                    <div
                      key={d.id}
                      className="mono"
                      style={{ fontSize: 11, padding: '4px 8px', borderBottom: '1px solid rgba(148,163,184,0.1)' }}
                    >
                      Break #{d.break_index + 1}: {d.start_sec.toFixed(2)}s – {d.end_sec.toFixed(2)}s ({d.duration_sec.toFixed(1)}s) · conf={d.confidence.toFixed(2)} · pinned=[{d.start_pinned_by} / {d.end_pinned_by}]
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        </div>
      )}

      {/* SubView: Explain Timestamp */}
      {subView === 'explain' && (
        <div className="card" style={{ padding: 14, display: 'flex', flexDirection: 'column', gap: 12 }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 10, flexWrap: 'wrap' }}>
            <label style={{ fontSize: 12 }}>
              Timestamp (sec):{' '}
              <input
                value={atSec}
                onChange={(e) => setAtSec(e.target.value)}
                className="mono"
                style={{ width: 90, marginLeft: 4, padding: '4px 8px', borderRadius: 6, background: '#0f172a', color: '#f8fafc', border: '1px solid #334155' }}
              />
            </label>
            <label style={{ fontSize: 12 }}>
              ± Window (sec):{' '}
              <input
                value={windowSec}
                onChange={(e) => setWindowSec(e.target.value)}
                className="mono"
                style={{ width: 70, marginLeft: 4, padding: '4px 8px', borderRadius: 6, background: '#0f172a', color: '#f8fafc', border: '1px solid #334155' }}
              />
            </label>
            <button className="btn btn-primary" onClick={runExplain} disabled={!groupId} style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: 12 }}>
              <Search size={13} /> Explain Evidence
            </button>
          </div>
          {explainData && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
              <div className="mono" style={{ fontSize: 12 }}>
                Verdict at <strong>{explainData.at_sec}s</strong>:{' '}
                <span style={{ color: explainData.verdict_at_timestamp === 'commercial' ? '#f87171' : '#34d399', fontWeight: 700 }}>
                  {String(explainData.verdict_at_timestamp).toUpperCase()}
                </span>{' '}
                · {explainData.total_evidence_items} detector evidence items in [{explainData.window[0]}s .. {explainData.window[1]}s]
              </div>
              <pre
                className="mono"
                style={{
                  fontSize: 11,
                  padding: 12,
                  borderRadius: 8,
                  background: '#0b1120',
                  color: '#cbd5e1',
                  maxHeight: 420,
                  overflow: 'auto',
                  margin: 0,
                }}
              >
                {JSON.stringify(explainData, null, 2)}
              </pre>
            </div>
          )}
        </div>
      )}

      {/* SubView: Zero-Disk Templates */}
      {subView === 'templates' && (
        <div className="card" style={{ padding: 14 }}>
          <div style={{ fontWeight: 700, fontSize: 13.5, marginBottom: 10 }}>
            Zero-Disk SQLite BLOB Stream Templates ({templatesData?.count ?? 0})
          </div>
          <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
            {(templatesData?.templates || []).map((t: any) => (
              <div
                key={`${t.stream_key}_${t.template_index}`}
                className="mono"
                style={{
                  display: 'flex',
                  justifyContent: 'space-between',
                  alignItems: 'center',
                  padding: '8px 10px',
                  borderRadius: 8,
                  background: 'rgba(15,23,42,0.65)',
                  border: '1px solid rgba(148,163,184,0.18)',
                  fontSize: 11.5,
                }}
              >
                <div>
                  <strong style={{ color: '#38bdf8' }}>{t.template_kind}</strong> #{t.template_index} · box=({t.x},{t.y} {t.w}×{t.h}) · α={t.alpha.toFixed(2)} ·{' '}
                  {(t.total_blob_bytes / 1024).toFixed(1)} KB zlib ·{' '}
                  <span style={{ color: t.in_vram ? '#34d399' : '#94a3b8' }}>{t.in_vram ? 'IN VRAM' : 'DB BLOB'}</span>
                </div>
                <button
                  className="btn"
                  style={{ fontSize: 11, padding: '3px 8px' }}
                  onClick={() => toggleTemplateApproval(t.stream_key, t.template_index, !t.approved)}
                >
                  {t.approved ? 'Approved (Click to Reject)' : 'Rejected (Click to Approve)'}
                </button>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* SubView: Live GPU VRAM */}
      {subView === 'vram' && (
        <div className="card" style={{ padding: 14, display: 'flex', flexDirection: 'column', gap: 10 }}>
          <div style={{ fontWeight: 700, fontSize: 13.5, display: 'flex', alignItems: 'center', gap: 6 }}>
            <Cpu size={15} color="#38bdf8" /> Live GPU VRAM Residency &amp; Blob Pool
          </div>
          <pre className="mono" style={{ fontSize: 11.5, padding: 12, borderRadius: 8, background: '#0b1120', color: '#cbd5e1', maxHeight: 460, overflow: 'auto', margin: 0 }}>
            {JSON.stringify(vramData, null, 2)}
          </pre>
        </div>
      )}

      {/* SubView: SemVer Contract Audit */}
      {subView === 'semver' && (
        <div className="card" style={{ padding: 14, display: 'flex', flexDirection: 'column', gap: 10 }}>
          <div style={{ fontWeight: 700, fontSize: 13.5, display: 'flex', alignItems: 'center', gap: 6 }}>
            {semverData?.ok ? <ShieldCheck size={16} color="#34d399" /> : <AlertTriangle size={16} color="#f87171" />}
            Strict SemVer Major-Version Compatibility Audit — {semverData?.ok ? 'PASS' : 'VIOLATIONS DETECTED'}
          </div>
          <pre className="mono" style={{ fontSize: 11.5, padding: 12, borderRadius: 8, background: '#0b1120', color: '#cbd5e1', maxHeight: 460, overflow: 'auto', margin: 0 }}>
            {JSON.stringify(semverData, null, 2)}
          </pre>
        </div>
      )}

      {/* SubView: Read-Only SQL */}
      {subView === 'sql' && (
        <div className="card" style={{ padding: 14, display: 'flex', flexDirection: 'column', gap: 10 }}>
          <div style={{ fontWeight: 700, fontSize: 13.5 }}>Read-Only SQLite Inspector (SELECT / PRAGMA / EXPLAIN)</div>
          <textarea
            value={sqlText}
            onChange={(e) => setSqlText(e.target.value)}
            rows={3}
            className="mono"
            style={{ width: '100%', padding: 10, borderRadius: 8, background: '#0b1120', color: '#f8fafc', border: '1px solid #334155', fontSize: 12 }}
          />
          <div>
            <button className="btn btn-primary" onClick={runSql} style={{ display: 'inline-flex', alignItems: 'center', gap: 6, fontSize: 12 }}>
              <Play size={13} /> Execute Read-Only Query
            </button>
          </div>
          {sqlError && <div style={{ color: '#f87171', fontSize: 12.5 }}>{sqlError}</div>}
          {sqlResult && (
            <div style={{ overflow: 'auto', maxHeight: 380 }}>
              <div className="mono" style={{ fontSize: 11, color: '#94a3b8', marginBottom: 6 }}>
                {sqlResult.row_count} rows returned {sqlResult.truncated ? '(truncated)' : ''}
              </div>
              <table className="mono" style={{ width: '100%', borderCollapse: 'collapse', fontSize: 11 }}>
                <thead>
                  <tr>
                    {(sqlResult.columns || []).map((c: string) => (
                      <th key={c} style={{ textAlign: 'left', padding: '5px 8px', borderBottom: '1px solid #334155', color: '#38bdf8' }}>
                        {c}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {(sqlResult.rows || []).map((row: any, idx: number) => (
                    <tr key={idx}>
                      {(sqlResult.columns || []).map((c: string) => (
                        <td key={c} style={{ padding: '4px 8px', borderBottom: '1px solid rgba(51,65,85,0.45)', maxWidth: 320, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                          {String(row[c] ?? '')}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
