import { useEffect, useState } from 'react';
import {
  AlertTriangle,
  ArrowUp,
  CheckCircle2,
  Film,
  Folder,
  Plus,
  ShieldAlert,
  Trash2,
  X,
  XCircle,
} from 'lucide-react';
import type { FsBrowseResult, SetValidationResult } from './types';

interface AddGroupModalProps {
  onClose: () => void;
  onCreated: (groupId: string) => void;
}

function fmtSize(bytes: number): string {
  if (bytes >= 1e9) return `${(bytes / 1e9).toFixed(2)} GB`;
  if (bytes >= 1e6) return `${(bytes / 1e6).toFixed(1)} MB`;
  if (bytes >= 1e3) return `${(bytes / 1e3).toFixed(0)} KB`;
  return `${bytes} B`;
}

export default function AddGroupModal({ onClose, onCreated }: AddGroupModalProps) {
  const [title, setTitle] = useState('');
  const [assemblyMode, setAssemblyMode] = useState<'edl_direct_render' | 'smart_cut_lossless'>('edl_direct_render');
  const [bypassCommercials, setBypassCommercials] = useState(false);
  const [restorePreset, setRestorePreset] = useState('decomb_qtgmc_or_ivtc');
  const [browse, setBrowse] = useState<FsBrowseResult | null>(null);
  const [browseErr, setBrowseErr] = useState<string | null>(null);
  const [manualPath, setManualPath] = useState('');
  const [selectedPaths, setSelectedPaths] = useState<string[]>([]);
  const [validation, setValidation] = useState<SetValidationResult | null>(null);
  const [validating, setValidating] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const loadDir = async (dirPath?: string) => {
    setBrowseErr(null);
    try {
      const qs = dirPath ? `?path=${encodeURIComponent(dirPath)}` : '';
      const res = await fetch(`/api/fs/browse${qs}`);
      if (!res.ok) {
        const d = await res.json().catch(() => ({}));
        throw new Error(d.detail || `Failed to browse directory (${res.status})`);
      }
      const data: FsBrowseResult = await res.json();
      setBrowse(data);
    } catch (err) {
      setBrowseErr(err instanceof Error ? err.message : String(err));
    }
  };

  useEffect(() => {
    loadDir();
  }, []);

  const toggleFile = (filePath: string) => {
    setValidation(null);
    setErrorMsg(null);
    setSelectedPaths((prev) =>
      prev.includes(filePath) ? prev.filter((p) => p !== filePath) : [...prev, filePath]
    );
  };

  const addManualPath = () => {
    const p = manualPath.trim();
    if (!p) return;
    if (!selectedPaths.includes(p)) {
      setSelectedPaths((prev) => [...prev, p]);
      setValidation(null);
      setErrorMsg(null);
    }
    setManualPath('');
  };

  const removePath = (filePath: string) => {
    setSelectedPaths((prev) => prev.filter((p) => p !== filePath));
    setValidation(null);
    setErrorMsg(null);
  };

  const removeMismatched = () => {
    if (!validation) return;
    const validSet = new Set(validation.files.filter((f) => f.in_set).map((f) => f.path));
    setSelectedPaths((prev) => prev.filter((p) => validSet.has(p)));
    setValidation(null);
    setErrorMsg(null);
  };

  const handleValidate = async () => {
    if (selectedPaths.length === 0) return;
    setValidating(true);
    setErrorMsg(null);
    try {
      const res = await fetch('/api/groups/validate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ recording_paths: selectedPaths }),
      });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.detail || 'Validation failed');
      }
      setValidation(data);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setValidating(false);
    }
  };

  const handleSubmit = async (allowMismatched = false) => {
    if (selectedPaths.length === 0) return;
    setSubmitting(true);
    setErrorMsg(null);
    try {
      const res = await fetch('/api/groups', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          title: title.trim(),
          recording_paths: selectedPaths,
          assembly_mode: assemblyMode,
          allow_mismatched: allowMismatched,
          bypass_commercial_defect_detection: selectedPaths.length === 1 && bypassCommercials,
          restore_preset: restorePreset,
        }),
      });
      const data = await res.json();
      if (res.status === 422 && data?.detail?.validation) {
        setValidation(data.detail.validation);
        setErrorMsg(data.detail.message || 'One or more files do not belong to this recording set.');
        return;
      }
      if (!res.ok) {
        throw new Error(typeof data?.detail === 'string' ? data.detail : data?.detail?.message || 'Failed to create group');
      }
      onCreated(data.group_id);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setSubmitting(false);
    }
  };

  const validationByPath = new Map(validation?.files.map((f) => [f.path, f]) || []);

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal-card" id="add-group-modal" onClick={(e) => e.stopPropagation()}>
        <div className="modal-header">
          <div>
            <h2>Add Media Group</h2>
            <div className="panel-desc">
              Select alternate recordings of the same show or movie. VidClean verifies visual set coherence before processing.
            </div>
          </div>
          <button className="btn" onClick={onClose} aria-label="Close">
            <X size={15} />
          </button>
        </div>

        <div className="modal-body">
          {/* Group Metadata */}
          <div className="modal-row-2">
            <div className="field">
              <label htmlFor="group-title-input">Group Title</label>
              <input
                id="group-title-input"
                className="text-input"
                type="text"
                placeholder="Auto-filled from first filename if blank"
                value={title}
                onChange={(e) => setTitle(e.target.value)}
              />
            </div>
            <div className="field">
              <label htmlFor="group-mode-select">Assembly Engine Mode</label>
              <select
                id="group-mode-select"
                className="text-input"
                value={assemblyMode}
                onChange={(e) => setAssemblyMode(e.target.value as 'edl_direct_render' | 'smart_cut_lossless')}
              >
                <option value="edl_direct_render">Direct EDL Render (Single-pass frame/sample-exact)</option>
                <option value="smart_cut_lossless">Smart-Cut Lossless (Boundary-only re-encode)</option>
              </select>
            </div>
          </div>

          {/* Local File Browser */}
          <div className="fs-browser">
            <div className="fs-toolbar">
              <div className="btn-row">
                {browse?.bookmarks.map((bm) => (
                  <button
                    key={bm.path}
                    type="button"
                    className={`btn btn-sm ${browse.current_path === bm.path ? 'btn-primary' : ''}`}
                    onClick={() => loadDir(bm.path)}
                  >
                    {bm.label}
                  </button>
                ))}
                {browse?.parent_path && (
                  <button
                    type="button"
                    className="btn btn-sm"
                    onClick={() => loadDir(browse.parent_path!)}
                    title="Parent folder"
                  >
                    <ArrowUp size={13} /> Up
                  </button>
                )}
              </div>
              <div className="fs-path mono">{browse?.current_path || 'Loading...'}</div>
            </div>

            {browseErr && <div className="fs-error">{browseErr}</div>}

            <div className="fs-list">
              {browse?.directories.map((d) => (
                <button
                  key={d.path}
                  type="button"
                  className="fs-item fs-dir"
                  onClick={() => loadDir(d.path)}
                >
                  <Folder size={14} />
                  <span>{d.name}/</span>
                </button>
              ))}
              {browse?.files.map((f) => {
                const checked = selectedPaths.includes(f.path);
                return (
                  <label key={f.path} className={`fs-item fs-file ${checked ? 'selected' : ''}`}>
                    <input
                      type="checkbox"
                      checked={checked}
                      onChange={() => toggleFile(f.path)}
                    />
                    <Film size={14} />
                    <span className="fs-file-name">{f.name}</span>
                    <span className="mono fs-file-size">{fmtSize(f.size_bytes)}</span>
                  </label>
                );
              })}
              {browse && browse.directories.length === 0 && browse.files.length === 0 && (
                <div className="fs-empty">No video files or subfolders in this directory.</div>
              )}
            </div>

            <div className="fs-manual-row">
              <input
                className="text-input mono"
                type="text"
                placeholder="Or paste an absolute file path (e.g. /mnt/RAID2/Movie_Airing1.ts)"
                value={manualPath}
                onChange={(e) => setManualPath(e.target.value)}
                onKeyDown={(e) => e.key === 'Enter' && addManualPath()}
              />
              <button type="button" className="btn btn-sm" onClick={addManualPath}>
                <Plus size={13} /> Add Path
              </button>
            </div>
          </div>

          {/* Selected Files & Set Coherence Results */}
          <div className="selected-panel">
            <div className="selected-header">
              <strong>Selected Files ({selectedPaths.length})</strong>
              <div className="btn-row">
                {validation && validation.mismatched_count > 0 && (
                  <button
                    id="remove-mismatched-btn"
                    type="button"
                    className="btn btn-sm btn-danger"
                    onClick={removeMismatched}
                  >
                    <Trash2 size={13} /> Remove Mismatched ({validation.mismatched_count})
                  </button>
                )}
                <button
                  id="validate-set-btn"
                  type="button"
                  className="btn btn-sm"
                  disabled={selectedPaths.length === 0 || validating || submitting}
                  onClick={handleValidate}
                >
                  {validating ? 'Checking visual fingerprints...' : 'Check Set Match'}
                </button>
              </div>
            </div>

            {selectedPaths.length === 1 && (
              <div className="validation-banner ok" style={{ flexDirection: 'column', alignItems: 'flex-start', gap: 8 }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                  <CheckCircle2 size={15} />
                  <span>
                    <strong>Single-file mode:</strong> Limited to commercial detection &amp; removal, lip-sync verification,
                    compression artifact removal, and interlacing artifact removal (multi-version splicing skipped).
                  </span>
                </div>
                <label style={{ display: 'flex', alignItems: 'center', gap: 8, fontSize: 13, cursor: 'pointer', color: '#f1f5f9' }}>
                  <input
                    id="bypass-commercials-checkbox"
                    type="checkbox"
                    checked={bypassCommercials}
                    onChange={(e) => setBypassCommercials(e.target.checked)}
                  />
                  <span>
                    <strong>Bypass commercial &amp; defect detection</strong> — proceed directly to interlacing/compression artifact repair &amp; lip-sync verification
                  </span>
                </label>
                {bypassCommercials && (
                  <div style={{ display: 'flex', alignItems: 'center', gap: 10, width: '100%' }}>
                    <span style={{ fontSize: 12, color: '#94a3b8' }}>Repair Preset:</span>
                    <select
                      id="direct-restore-preset-select"
                      className="text-input"
                      style={{ maxWidth: 420 }}
                      value={restorePreset}
                      onChange={(e) => setRestorePreset(e.target.value)}
                    >
                      <option value="decomb_qtgmc_or_ivtc">Decomb / Deinterlace (bwdif_cuda + h264_nvenc)</option>
                      <option value="ivtc_decimate_23976">IVTC 3:2 Pulldown Removal (23.976 fps)</option>
                      <option value="temporal_deblock_antialias">Compression Deblock &amp; Anti-Alias</option>
                      <option value="light_archival_denoise">Light Archival Denoise &amp; Deband</option>
                    </select>
                  </div>
                )}
              </div>
            )}

            {validation && (
              <div
                id="validation-summary-banner"
                className={`validation-banner ${validation.all_matched ? 'ok' : 'err'}`}
              >
                {validation.all_matched ? <CheckCircle2 size={15} /> : <ShieldAlert size={15} />}
                <span>{validation.summary}</span>
              </div>
            )}

            {errorMsg && !validation && (
              <div className="validation-banner err">
                <AlertTriangle size={15} />
                <span>{errorMsg}</span>
              </div>
            )}

            {selectedPaths.length === 0 ? (
              <div className="fs-empty">Check 1 or more recordings above to build a Media Group.</div>
            ) : (
              <div className="selected-list">
                {selectedPaths.map((p) => {
                  const v = validationByPath.get(p);
                  const fname = p.split('/').pop() || p;
                  return (
                    <div
                      key={p}
                      className={`selected-item ${v ? (v.in_set ? 'item-match' : 'item-mismatch') : ''}`}
                    >
                      <div className="selected-item-main">
                        <div className="selected-item-top">
                          <span className="mono">{fname}</span>
                          {v && v.in_set && v.match_type === 'partial_match' && (
                            <span className="badge badge-teal">
                              <CheckCircle2 size={11} /> Partial Match ({Math.round(v.coverage_pct ?? 0)}% · {v.similarity_pct}%)
                            </span>
                          )}
                          {v && v.in_set && v.match_type !== 'partial_match' && (
                            <span className="badge badge-ok">
                              <CheckCircle2 size={11} /> Match ({v.similarity_pct}%)
                            </span>
                          )}
                          {v && !v.in_set && (
                            <span className="badge badge-err">
                              <XCircle size={11} /> NOT IN SET ({v.similarity_pct}%)
                            </span>
                          )}
                          {v && v.resolution && (
                            <span className="badge badge-muted mono">
                              {v.resolution} · {v.duration_sec.toFixed(1)}s
                            </span>
                          )}
                        </div>
                        <div className="selected-item-sub">
                          {v ? v.reason : p}
                        </div>
                      </div>
                      <button
                        type="button"
                        className="btn btn-sm"
                        onClick={() => removePath(p)}
                        title="Remove file"
                      >
                        <X size={12} />
                      </button>
                    </div>
                  );
                })}
              </div>
            )}
          </div>
        </div>

        <div className="modal-footer">
          <button type="button" className="btn" onClick={onClose} disabled={submitting}>
            Cancel
          </button>
          <div className="btn-row">
            {validation && !validation.all_matched && validation.matched_count >= 1 && (
              <button
                type="button"
                className="btn"
                disabled={submitting || validating}
                onClick={() => handleSubmit(true)}
                title="Process anyway and flag mismatched files as excluded"
              >
                Process Anyway (Flag Mismatches)
              </button>
            )}
            <button
              id="create-group-submit-btn"
              type="button"
              className="btn btn-primary"
              disabled={selectedPaths.length === 0 || submitting || validating}
              onClick={() => handleSubmit(false)}
            >
              {submitting ? 'Validating & Starting Pipeline...' : 'Create & Process Group'}
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
