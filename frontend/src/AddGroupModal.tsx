import { useEffect, useState } from 'react';
import {
  FolderOpen,
  Film,
  X,
  Plus,
  Play,
  ShieldCheck,
  Scissors,
  Sliders,
  ArrowUp,
  CheckSquare,
  Square,
  CheckCircle2,
  Circle,
  Loader2,
  UploadCloud,
  HardDrive,
} from 'lucide-react';
import PluginChainBuilder, {
  type ChainValidation,
  type PluginChainStep,
  type PluginInfo,
} from './PluginChainBuilder';

interface FsDir {
  name: string;
  path: string;
}

interface FsFile {
  name: string;
  path: string;
  size_bytes?: number;
  ext?: string;
}

type WorkflowMode = 'single_file' | 'batch_review' | 'batch_auto';

interface AddGroupModalProps {
  open: boolean;
  onClose: () => void;
  onCreated: (groupId: string) => void;
}

export default function AddGroupModal({ open, onClose, onCreated }: AddGroupModalProps) {
  const [cwd, setCwd] = useState('/home/jfloyd/Desktop');
  const [parentPath, setParentPath] = useState('/home/jfloyd');
  const [directories, setDirectories] = useState<FsDir[]>([]);
  const [files, setFiles] = useState<FsFile[]>([]);
  const [bookmarks, setBookmarks] = useState<{ label: string; path: string }[]>([]);
  const [selectedFiles, setSelectedFiles] = useState<string[]>([]);
  const [sourceOrigin, setSourceOrigin] = useState<'server' | 'remote'>('server');
  const [localUploadFiles, setLocalUploadFiles] = useState<File[]>([]);
  const [uploadProgress, setUploadProgress] = useState<string | null>(null);
  const [workflowMode, setWorkflowMode] = useState<WorkflowMode>('single_file');
  const [plugins, setPlugins] = useState<PluginInfo[]>([]);
  const [batchPluginChain, setBatchPluginChain] = useState<PluginChainStep[]>([
    { id: 'deinterlace', version: '7.0.0', params: {} },
  ]);
  const [batchChainValidation, setBatchChainValidation] = useState<ChainValidation>({
    valid: true,
    errors: [],
    warnings: [],
  });
  const [loadingDir, setLoadingDir] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const loadDir = async (dirPath: string) => {
    setLoadingDir(true);
    setError(null);
    try {
      const r = await fetch(`/api/fs/browse?path=${encodeURIComponent(dirPath)}`);
      if (!r.ok) throw new Error(await r.text());
      const d = await r.json();
      setCwd(d.current_path || dirPath);
      setParentPath(d.parent_path || '/');
      setDirectories(d.directories || []);
      setFiles(d.files || []);
      if (d.bookmarks) setBookmarks(d.bookmarks);
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setLoadingDir(false);
    }
  };

  useEffect(() => {
    if (open) {
      loadDir(cwd);
      setSelectedFiles([]);
      setLocalUploadFiles([]);
      setUploadProgress(null);
      setError(null);
      fetch('/api/lab/plugins')
        .then((r) => (r.ok ? r.json() : null))
        .then((d) => {
          if (d?.plugins) setPlugins(d.plugins);
        })
        .catch(() => {});
    }
  }, [open]);

  useEffect(() => {
    if (!open) return;
    fetch('/api/lab/plugins/validate-chain', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ plugin_chain: batchPluginChain }),
    })
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => {
        if (d) setBatchChainValidation(d);
      })
      .catch(() => {});
  }, [open, batchPluginChain, plugins]);

  // When switching back to single_file mode, keep at most 1 selected file
  useEffect(() => {
    if (workflowMode === 'single_file' && selectedFiles.length > 1) {
      setSelectedFiles([selectedFiles[0]]);
    }
  }, [workflowMode]);

  if (!open) return null;

  const isBatch = workflowMode !== 'single_file';

  const handleFileClick = (p: string) => {
    if (!isBatch) {
      setSelectedFiles((prev) => (prev[0] === p ? [] : [p]));
    } else {
      setSelectedFiles((prev) => (prev.includes(p) ? prev.filter((x) => x !== p) : [...prev, p]));
    }
  };

  const selectAllInFolder = () => {
    const allPaths = files.map((f) => f.path);
    setSelectedFiles(allPaths);
  };

  const uploadOneFile = (file: File, idx: number, total: number): Promise<{ path: string; filename: string; storage: string; remote_stream: boolean }> =>
    new Promise((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      xhr.open('POST', '/api/upload-stream');
      xhr.setRequestHeader('X-Filename', encodeURIComponent(file.name));
      xhr.setRequestHeader('Content-Type', 'application/octet-stream');
      xhr.upload.onprogress = (ev) => {
        if (ev.lengthComputable) {
          const pct = Math.round((100 * ev.loaded) / Math.max(1, ev.total));
          const mb = (ev.loaded / (1024 * 1024)).toFixed(0);
          const totMb = (ev.total / (1024 * 1024)).toFixed(0);
          setUploadProgress(`Streaming [${idx + 1}/${total}] ${file.name}: ${mb} / ${totMb} MB (${pct}%) → Server Memory`);
        }
      };
      xhr.onload = () => {
        if (xhr.status >= 200 && xhr.status < 300) {
          try {
            resolve(JSON.parse(xhr.responseText));
          } catch {
            reject(new Error('Invalid JSON response from /api/upload-stream'));
          }
        } else {
          reject(new Error(`Upload failed (HTTP ${xhr.status}): ${xhr.responseText.slice(0, 200)}`));
        }
      };
      xhr.onerror = () => reject(new Error(`Network error while streaming ${file.name}`));
      xhr.send(file);
    });

  const activeCount = sourceOrigin === 'remote' ? localUploadFiles.length : selectedFiles.length;

  const handleStart = async () => {
    if (activeCount === 0) return;
    setSubmitting(true);
    setError(null);
    setUploadProgress(null);
    try {
      let targetPaths: string[] = selectedFiles;
      const fileMeta: Record<string, { filename: string; remote_stream: boolean; storage: string }> = {};

      if (sourceOrigin === 'remote') {
        targetPaths = [];
        for (let i = 0; i < localUploadFiles.length; i++) {
          const f = localUploadFiles[i];
          const res = await uploadOneFile(f, i, localUploadFiles.length);
          targetPaths.push(res.path);
          fileMeta[res.path] = {
            filename: res.filename || f.name,
            remote_stream: true,
            storage: res.storage || 'memfd',
          };
        }
        setUploadProgress('Starting GPU VRAM processing...');
      }

      const backendMode = workflowMode === 'batch_auto' ? 'auto_conservative' : 'review_then_auto';
      const payload: Record<string, unknown> = {
        files: targetPaths,
        mode: backendMode,
        processing_method: 'auto',
      };
      if (Object.keys(fileMeta).length > 0) {
        payload.file_meta = fileMeta;
      }
      if (isBatch) {
        payload.plugin_chain = batchPluginChain;
      }
      const r = await fetch('/api/batch', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      if (!r.ok) throw new Error(await r.text());
      const d = await r.json();
      const firstId = (d.group_ids && d.group_ids[0]) || '';
      onCreated(firstId);
      onClose();
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setSubmitting(false);
      setUploadProgress(null);
    }
  };

  return (
    <div
      style={{
        position: 'fixed',
        inset: 0,
        zIndex: 1000,
        background: 'rgba(6, 10, 18, 0.78)',
        backdropFilter: 'blur(6px)',
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'center',
        padding: 20,
      }}
    >
      <div
        className="card"
        style={{
          width: '100%',
          maxWidth: isBatch ? 1140 : 860,
          maxHeight: '90vh',
          display: 'flex',
          flexDirection: 'column',
          overflow: 'hidden',
          border: '1px solid rgba(56, 189, 248, 0.35)',
        }}
      >
        <div className="card-header" style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
            <Plus size={18} color="#38bdf8" />
            <span style={{ fontWeight: 700, fontSize: 16 }}>
              {isBatch ? 'Batch Processing Queue' : 'Open Single Video File'}
            </span>
          </div>
          <button className="btn btn-ghost" onClick={onClose} style={{ padding: '4px 8px' }}>
            <X size={16} />
          </button>
        </div>

        <div style={{ padding: 16, flex: 1, minHeight: 0, overflowY: 'auto', display: 'flex', flexDirection: 'column', gap: 14 }}>
          {/* Primary Mode (Single File) + Optional Batch Modes */}
          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr 1fr', gap: 10 }}>
            <button
              type="button"
              onClick={() => setWorkflowMode('single_file')}
              style={{
                textAlign: 'left',
                padding: 12,
                borderRadius: 10,
                cursor: 'pointer',
                background: workflowMode === 'single_file' ? 'rgba(56, 189, 248, 0.16)' : 'rgba(15, 23, 42, 0.6)',
                border: workflowMode === 'single_file' ? '1.5px solid #38bdf8' : '1px solid rgba(148,163,184,0.16)',
                color: '#f8fafc',
              }}
            >
              <div style={{ display: 'flex', alignItems: 'center', gap: 7, fontWeight: 700, fontSize: 13 }}>
                <Sliders size={14} color="#38bdf8" />
                Single File (Primary)
              </div>
              <div style={{ fontSize: 11, color: '#94a3b8', marginTop: 4 }}>
                Full interactive control: commercial detection, mouse cut edits, Same-Frame A/B processing choice &amp; auto lip-sync.
              </div>
            </button>

            <button
              type="button"
              onClick={() => setWorkflowMode('batch_review')}
              style={{
                textAlign: 'left',
                padding: 12,
                borderRadius: 10,
                cursor: 'pointer',
                background: workflowMode === 'batch_review' ? 'rgba(168, 85, 247, 0.16)' : 'rgba(15, 23, 42, 0.6)',
                border: workflowMode === 'batch_review' ? '1.5px solid #a855f7' : '1px solid rgba(148,163,184,0.16)',
                color: '#f8fafc',
              }}
            >
              <div style={{ display: 'flex', alignItems: 'center', gap: 7, fontWeight: 700, fontSize: 13 }}>
                <Scissors size={14} color="#c084fc" />
                Batch Mode 2: Review First
              </div>
              <div style={{ fontSize: 11, color: '#94a3b8', marginTop: 4 }}>
                Select 1+ files. Detects commercials for each &amp; pauses for cut edits (plus optional A/B selection), then auto-finishes.
              </div>
            </button>

            <button
              type="button"
              onClick={() => setWorkflowMode('batch_auto')}
              style={{
                textAlign: 'left',
                padding: 12,
                borderRadius: 10,
                cursor: 'pointer',
                background: workflowMode === 'batch_auto' ? 'rgba(16, 185, 129, 0.16)' : 'rgba(15, 23, 42, 0.6)',
                border: workflowMode === 'batch_auto' ? '1.5px solid #10b981' : '1px solid rgba(148,163,184,0.16)',
                color: '#f8fafc',
              }}
            >
              <div style={{ display: 'flex', alignItems: 'center', gap: 7, fontWeight: 700, fontSize: 13 }}>
                <ShieldCheck size={14} color="#34d399" />
                Batch Mode 1: Fully Auto
              </div>
              <div style={{ fontSize: 11, color: '#94a3b8', marginTop: 4 }}>
                Select 1+ files. Zero user input; conservatively shrinks uncertain commercial cuts so show content is never lost.
              </div>
            </button>
          </div>

          {/* Side-by-side layout in Batch Mode: Files on Left, GPU Plugin Chain on Right */}
          <div
            style={{
              display: 'grid',
              gridTemplateColumns: isBatch ? 'minmax(0, 1fr) 390px' : '1fr',
              gap: 14,
              alignItems: 'start',
              minHeight: 0,
            }}
          >
            {/* Left Column: File Source Toggle + Browser / Remote Local File Streamer */}
            <div style={{ display: 'flex', flexDirection: 'column', gap: 10, minWidth: 0 }}>
              <div style={{ display: 'flex', gap: 6 }}>
                <button
                  type="button"
                  onClick={() => setSourceOrigin('server')}
                  className="btn btn-ghost"
                  style={{
                    flex: 1,
                    justifyContent: 'center',
                    fontSize: 12,
                    padding: '6px 10px',
                    background: sourceOrigin === 'server' ? 'rgba(56,189,248,0.16)' : 'rgba(15,23,42,0.5)',
                    borderColor: sourceOrigin === 'server' ? '#38bdf8' : 'rgba(148,163,184,0.2)',
                    color: sourceOrigin === 'server' ? '#f8fafc' : '#94a3b8',
                  }}
                >
                  <HardDrive size={13} /> Server Disk Files
                </button>
                <button
                  type="button"
                  onClick={() => setSourceOrigin('remote')}
                  className="btn btn-ghost"
                  style={{
                    flex: 1,
                    justifyContent: 'center',
                    fontSize: 12,
                    padding: '6px 10px',
                    background: sourceOrigin === 'remote' ? 'rgba(16,185,129,0.18)' : 'rgba(15,23,42,0.5)',
                    borderColor: sourceOrigin === 'remote' ? '#10b981' : 'rgba(148,163,184,0.2)',
                    color: sourceOrigin === 'remote' ? '#ecfdf5' : '#94a3b8',
                  }}
                >
                  <UploadCloud size={13} /> Stream Local File(s) from This Computer
                </button>
              </div>

              {sourceOrigin === 'remote' ? (
                <div
                  style={{
                    border: '1.5px dashed rgba(16,185,129,0.45)',
                    borderRadius: 10,
                    padding: 18,
                    background: 'rgba(10, 18, 28, 0.8)',
                    display: 'flex',
                    flexDirection: 'column',
                    gap: 12,
                    minHeight: 280,
                  }}
                >
                  <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
                    <UploadCloud size={22} color="#34d399" />
                    <div>
                      <div style={{ fontWeight: 700, fontSize: 13.5, color: '#f8fafc' }}>
                        Zero-Disk Streaming to Server Memory (memfd → GPU VRAM)
                      </div>
                      <div style={{ fontSize: 11.5, color: '#94a3b8', marginTop: 2 }}>
                        Select local video file(s) from your computer. Files stream directly into server RAM/VRAM without touching disk (spills to disk only if &gt; 4× free memory), and the rendered master streams back to you while lip-sync runs.
                      </div>
                    </div>
                  </div>

                  <label
                    style={{
                      display: 'inline-flex',
                      alignItems: 'center',
                      justifyContent: 'center',
                      gap: 8,
                      padding: '10px 14px',
                      borderRadius: 8,
                      cursor: 'pointer',
                      background: 'rgba(16,185,129,0.18)',
                      border: '1px solid #10b981',
                      color: '#6ee7b7',
                      fontWeight: 600,
                      fontSize: 13,
                      width: 'fit-content',
                    }}
                  >
                    <UploadCloud size={15} /> Choose Local Video File{isBatch ? 's' : ''}...
                    <input
                      type="file"
                      multiple={isBatch}
                      accept="video/*,.mp4,.mkv,.ts,.mpg,.mpeg,.mov,.avi,.m4v"
                      style={{ display: 'none' }}
                      onChange={(e) => {
                        const list = Array.from(e.target.files || []);
                        setLocalUploadFiles(isBatch ? list : list.slice(0, 1));
                      }}
                    />
                  </label>

                  {localUploadFiles.length > 0 && (
                    <div style={{ display: 'flex', flexDirection: 'column', gap: 5, maxHeight: 200, overflowY: 'auto' }}>
                      {localUploadFiles.map((f, i) => (
                        <div
                          key={`${f.name}-${i}`}
                          style={{
                            display: 'flex',
                            justifyContent: 'space-between',
                            alignItems: 'center',
                            padding: '7px 10px',
                            borderRadius: 6,
                            background: 'rgba(15,23,42,0.7)',
                            border: '1px solid rgba(16,185,129,0.28)',
                            fontSize: 12.5,
                          }}
                        >
                          <div style={{ display: 'flex', alignItems: 'center', gap: 8, minWidth: 0 }}>
                            <Film size={14} color="#34d399" />
                            <span style={{ overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>{f.name}</span>
                          </div>
                          <span className="mono" style={{ fontSize: 11, color: '#94a3b8', flexShrink: 0 }}>
                            {(f.size / 1e9).toFixed(2)} GB
                          </span>
                        </div>
                      ))}
                    </div>
                  )}

                  {uploadProgress && (
                    <div
                      className="mono"
                      style={{
                        padding: '8px 10px',
                        borderRadius: 6,
                        background: 'rgba(56,189,248,0.14)',
                        border: '1px solid rgba(56,189,248,0.4)',
                        color: '#7dd3fc',
                        fontSize: 11.5,
                        display: 'flex',
                        alignItems: 'center',
                        gap: 8,
                      }}
                    >
                      <Loader2 size={14} className="spin" />
                      <span>{uploadProgress}</span>
                    </div>
                  )}
                </div>
              ) : (
              <>
              {/* Bookmarks & Path Bar */}
              <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6, alignItems: 'center' }}>
                <button className="btn btn-ghost" onClick={() => loadDir(parentPath)} style={{ padding: '4px 10px', fontSize: 12 }}>
                  <ArrowUp size={13} /> Up
                </button>
                {bookmarks.map((b) => (
                  <button
                    key={b.path}
                    className="btn btn-ghost"
                    onClick={() => loadDir(b.path)}
                    style={{ padding: '4px 10px', fontSize: 12 }}
                  >
                    {b.label}
                  </button>
                ))}
                {isBatch && files.length > 0 && (
                  <button className="btn btn-ghost" onClick={selectAllInFolder} style={{ padding: '4px 10px', fontSize: 12, color: '#38bdf8' }}>
                    Select All ({files.length})
                  </button>
                )}
                <span className="mono" style={{ fontSize: 11.5, color: '#94a3b8', marginLeft: 'auto' }}>
                  {cwd}
                </span>
              </div>

              {/* File Browser List */}
              <div
                style={{
                  border: '1px solid rgba(148,163,184,0.2)',
                  borderRadius: 8,
                  minHeight: 280,
                  maxHeight: '48vh',
                  overflowY: 'auto',
                  background: 'rgba(10, 14, 24, 0.75)',
                }}
              >
            {loadingDir ? (
              <div style={{ padding: 24, textAlign: 'center', color: '#94a3b8' }}>
                <Loader2 size={18} className="spin" /> Loading directory...
              </div>
            ) : directories.length === 0 && files.length === 0 ? (
              <div style={{ padding: 24, textAlign: 'center', color: '#94a3b8', fontSize: 13 }}>
                No video files or subfolders in this directory.
              </div>
            ) : (
              <>
                {directories.map((dir) => (
                  <div
                    key={dir.path}
                    onClick={() => loadDir(dir.path)}
                    style={{
                      display: 'flex',
                      alignItems: 'center',
                      gap: 9,
                      padding: '8px 12px',
                      borderBottom: '1px solid rgba(255,255,255,0.04)',
                      cursor: 'pointer',
                    }}
                  >
                    <FolderOpen size={15} color="#f59e0b" />
                    <span style={{ fontSize: 13 }}>{dir.name}/</span>
                  </div>
                ))}
                {files.map((f) => {
                  const isSel = selectedFiles.includes(f.path);
                  return (
                    <div
                      key={f.path}
                      onClick={() => handleFileClick(f.path)}
                      style={{
                        display: 'flex',
                        alignItems: 'center',
                        justifyContent: 'space-between',
                        padding: '9px 12px',
                        borderBottom: '1px solid rgba(255,255,255,0.04)',
                        cursor: 'pointer',
                        background: isSel ? 'rgba(56, 189, 248, 0.16)' : 'transparent',
                      }}
                    >
                      <div style={{ display: 'flex', alignItems: 'center', gap: 9 }}>
                        {isBatch ? (
                          isSel ? <CheckSquare size={15} color="#38bdf8" /> : <Square size={15} color="#64748b" />
                        ) : isSel ? (
                          <CheckCircle2 size={15} color="#38bdf8" />
                        ) : (
                          <Circle size={15} color="#64748b" />
                        )}
                        <Film size={14} color="#38bdf8" />
                        <span style={{ fontSize: 13, fontWeight: isSel ? 600 : 400 }}>{f.name}</span>
                      </div>
                      {f.size_bytes ? (
                        <span className="mono" style={{ fontSize: 11.5, color: '#94a3b8' }}>
                          {(f.size_bytes / 1e9).toFixed(2)} GB
                        </span>
                      ) : null}
                    </div>
                  );
                })}
              </>
            )}
              </div>
              </>
              )}
            </div>

            {/* Right Column: Batch GPU Processor Plugin Chain (independently scrollable) */}
            {isBatch && (
              <div
                style={{
                  padding: 12,
                  borderRadius: 10,
                  background: 'rgba(15, 23, 42, 0.72)',
                  border: '1px solid rgba(56, 189, 248, 0.28)',
                  maxHeight: '54vh',
                  overflowY: 'auto',
                }}
              >
                <div style={{ fontSize: 12.5, fontWeight: 700, color: '#e2e8f0', marginBottom: 4 }}>
                  Batch GPU Plugin Chain ({selectedFiles.length || 'selected'} files)
                </div>
                <div style={{ fontSize: 11, color: '#94a3b8', marginBottom: 10 }}>
                  {workflowMode === 'batch_auto'
                    ? 'Every file in this automatic batch renders in GPU VRAM with this exact chain.'
                    : 'Pre-configured for every batch file (still overridable per file in Tab 2).'}
                </div>
                <PluginChainBuilder
                  plugins={plugins}
                  chain={batchPluginChain}
                  validation={batchChainValidation}
                  onChange={setBatchPluginChain}
                />
              </div>
            )}
          </div>

          <div style={{ fontSize: 12, color: '#94a3b8' }}>
            Selected: <strong style={{ color: '#f8fafc' }}>{activeCount}</strong> file
            {activeCount === 1 ? '' : 's'} —{' '}
            {sourceOrigin === 'remote'
              ? 'streamed directly into server memory (zero disk); rendered master streams back automatically while lip-sync runs.'
              : 'original file is left untouched; clean output saved alongside it as *_vidclean.mp4 + *.vidclean.cutsheet.json.'}
          </div>

          {error && (
            <div style={{ color: '#f87171', fontSize: 12.5, padding: '8px 12px', background: 'rgba(239,68,68,0.12)', borderRadius: 6 }}>
              {error}
            </div>
          )}
        </div>

        <div
          style={{
            padding: '12px 16px',
            borderTop: '1px solid rgba(148,163,184,0.15)',
            display: 'flex',
            justifyContent: 'flex-end',
            gap: 10,
          }}
        >
          <button className="btn btn-ghost" onClick={onClose}>
            Cancel
          </button>
          <button
            className="btn btn-primary"
            disabled={activeCount === 0 || submitting || (isBatch && !batchChainValidation.valid)}
            onClick={handleStart}
            style={{ display: 'flex', alignItems: 'center', gap: 8 }}
          >
            {submitting ? <Loader2 size={15} className="spin" /> : <Play size={15} />}
            {submitting && uploadProgress
              ? 'Streaming to Server...'
              : workflowMode === 'single_file'
                ? 'Open File & Detect Commercials'
                : workflowMode === 'batch_auto'
                  ? `Start Auto Batch (${activeCount})`
                  : `Start Batch Review (${activeCount})`}
          </button>
        </div>
      </div>
    </div>
  );
}
