import { useEffect, useRef, useState } from 'react';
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
  onCreated: (groupId: string, outputDirHandles?: Record<string, any>) => void;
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
  const [localDirHandle, setLocalDirHandle] = useState<any>(null);
  const [localDirFiles, setLocalDirFiles] = useState<File[]>([]);
  const [uploadProgress, setUploadProgress] = useState<string | null>(null);
  const activeUploadAbortRef = useRef<AbortController | null>(null);
  const activeUploadIdsRef = useRef<string[]>([]);
  const [workflowMode, setWorkflowMode] = useState<WorkflowMode>('single_file');
  const [scanOptions, setScanOptions] = useState({
    commercials: true,
    syntax: false,
    dropouts: false,
    bugs: false,
  });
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

  const cancelActiveUpload = async () => {
    if (activeUploadAbortRef.current) {
      activeUploadAbortRef.current.abort();
      activeUploadAbortRef.current = null;
    }
    const ids = [...activeUploadIdsRef.current];
    activeUploadIdsRef.current = [];
    for (const id of ids) {
      fetch(`/api/upload-stream/${encodeURIComponent(id)}`, { method: 'DELETE' }).catch(() => {});
    }
    setUploadProgress(null);
    setSubmitting(false);
    setError('Upload streaming stopped by user (server memory freed).');
  };

  const uploadOneFile = async (
    file: File,
    idx: number,
    total: number,
    abortCtrl: AbortController
  ): Promise<{ path: string; filename: string; storage: string; remote_stream: boolean }> => {
    const initRes = await fetch('/api/upload-stream/init', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ filename: file.name, size_bytes: file.size }),
      signal: abortCtrl.signal,
    });
    if (!initRes.ok) {
      throw new Error(`Upload init failed (HTTP ${initRes.status}): ${await initRes.text()}`);
    }
    const initData = await initRes.json();
    const uploadId: string = initData.upload_id;
    const chunkSize: number = initData.chunk_size || 16 * 1024 * 1024;
    const concurrency: number = initData.concurrency || 4;
    activeUploadIdsRef.current.push(uploadId);

    const offsets: number[] = [];
    for (let off = 0; off < file.size; off += chunkSize) {
      offsets.push(off);
    }

    let nextIdx = 0;
    let uploadedBytes = 0;
    const t0 = performance.now();

    const updateProgress = () => {
      const elapsedSec = Math.max(0.05, (performance.now() - t0) / 1000);
      const mbps = (uploadedBytes * 8) / (elapsedSec * 1e6);
      const mbPerSec = uploadedBytes / (elapsedSec * 1024 * 1024);
      const pct = Math.min(100, Math.round((100 * uploadedBytes) / Math.max(1, file.size)));
      const mb = (uploadedBytes / (1024 * 1024)).toFixed(0);
      const totMb = (file.size / (1024 * 1024)).toFixed(0);
      setUploadProgress(
        `Streaming [${idx + 1}/${total}] ${file.name}: ${mb} / ${totMb} MB (${pct}%) · ${mbPerSec.toFixed(1)} MB/s (${mbps.toFixed(0)} Mbps)`
      );
    };
    updateProgress();

    const worker = async () => {
      while (true) {
        if (abortCtrl.signal.aborted) throw new DOMException('Aborted', 'AbortError');
        const myIdx = nextIdx++;
        if (myIdx >= offsets.length) break;
        const off = offsets[myIdx];
        const slice = file.slice(off, Math.min(file.size, off + chunkSize));
        const r = await fetch(`/api/upload-stream/${encodeURIComponent(uploadId)}/chunk?offset=${off}`, {
          method: 'PUT',
          headers: { 'Content-Type': 'application/octet-stream' },
          body: slice,
          signal: abortCtrl.signal,
        });
        if (!r.ok) {
          throw new Error(`Chunk upload failed at offset ${off} (HTTP ${r.status})`);
        }
        uploadedBytes += slice.size;
        updateProgress();
      }
    };

    try {
      await Promise.all(Array.from({ length: Math.min(concurrency, Math.max(1, offsets.length)) }, () => worker()));
      const compRes = await fetch(`/api/upload-stream/${encodeURIComponent(uploadId)}/complete`, {
        method: 'POST',
        signal: abortCtrl.signal,
      });
      if (!compRes.ok) {
        throw new Error(`Upload finalize failed (HTTP ${compRes.status})`);
      }
      activeUploadIdsRef.current = activeUploadIdsRef.current.filter((x) => x !== uploadId);
      return await compRes.json();
    } catch (err) {
      fetch(`/api/upload-stream/${encodeURIComponent(uploadId)}`, { method: 'DELETE' }).catch(() => {});
      activeUploadIdsRef.current = activeUploadIdsRef.current.filter((x) => x !== uploadId);
      throw err;
    }
  };

  const activeCount = sourceOrigin === 'remote' ? localUploadFiles.length : selectedFiles.length;

  const handleStart = async () => {
    if (activeCount === 0) return;
    setSubmitting(true);
    setError(null);
    setUploadProgress(null);
    const abortCtrl = new AbortController();
    activeUploadAbortRef.current = abortCtrl;
    try {
      let targetPaths: string[] = selectedFiles;
      const fileMeta: Record<string, { filename: string; remote_stream: boolean; storage: string }> = {};

      if (sourceOrigin === 'remote') {
        targetPaths = [];
        for (let i = 0; i < localUploadFiles.length; i++) {
          const f = localUploadFiles[i];
          const res = await uploadOneFile(f, i, localUploadFiles.length, abortCtrl);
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
        scan_options: scanOptions,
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
        signal: abortCtrl.signal,
      });
      if (!r.ok) throw new Error(await r.text());
      const d = await r.json();
      const ids: string[] = Array.isArray(d.group_ids) ? d.group_ids : [];
      const firstId = ids[0] || '';
      const dirMap: Record<string, any> = {};
      if (sourceOrigin === 'remote' && localDirHandle) {
        for (const gid of ids) {
          dirMap[gid] = localDirHandle;
        }
      }
      onCreated(firstId, Object.keys(dirMap).length > 0 ? dirMap : undefined);
      onClose();
    } catch (e: unknown) {
      if (e instanceof DOMException && e.name === 'AbortError') {
        setError('Upload streaming stopped by user.');
      } else {
        setError(e instanceof Error ? e.message : String(e));
      }
    } finally {
      activeUploadAbortRef.current = null;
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

          {/* Pre-Processing Scanner Selection (runs automatically during ingest) */}
          <div
            style={{
              display: 'flex',
              alignItems: 'center',
              flexWrap: 'wrap',
              gap: 14,
              padding: '9px 12px',
              borderRadius: 8,
              background: 'rgba(15, 23, 42, 0.72)',
              border: '1px solid rgba(56, 189, 248, 0.24)',
              fontSize: 12,
            }}
          >
            <span style={{ fontWeight: 700, color: '#cbd5e1', fontSize: 11.5, textTransform: 'uppercase', letterSpacing: 0.4 }}>
              Optional Scanners:
            </span>
            <label style={{ display: 'flex', alignItems: 'center', gap: 5, cursor: 'pointer', color: '#e2e8f0' }}>
              <input
                type="checkbox"
                checked={scanOptions.commercials}
                onChange={(e) => setScanOptions((p) => ({ ...p, commercials: e.target.checked }))}
              />
              Commercial Detection
            </label>
            <label style={{ display: 'flex', alignItems: 'center', gap: 5, cursor: 'pointer', color: '#e2e8f0' }}>
              <input
                type="checkbox"
                checked={scanOptions.syntax}
                onChange={(e) => setScanOptions((p) => ({ ...p, syntax: e.target.checked }))}
              />
              Bitstream Syntax &amp; Fingerprint
            </label>
            <label style={{ display: 'flex', alignItems: 'center', gap: 5, cursor: 'pointer', color: '#e2e8f0' }}>
              <input
                type="checkbox"
                checked={scanOptions.dropouts}
                onChange={(e) => setScanOptions((p) => ({ ...p, dropouts: e.target.checked }))}
              />
              Decoded A/V Dropouts
            </label>
            <label style={{ display: 'flex', alignItems: 'center', gap: 5, cursor: 'pointer', color: '#e2e8f0' }}>
              <input
                type="checkbox"
                checked={scanOptions.bugs}
                onChange={(e) => setScanOptions((p) => ({ ...p, bugs: e.target.checked }))}
              />
              Multi-BUG Blueprint
            </label>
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

                  <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8, alignItems: 'center' }}>
                    {typeof (window as any).showDirectoryPicker === 'function' && (
                      <button
                        type="button"
                        onClick={async () => {
                          try {
                            const dirHandle = await (window as any).showDirectoryPicker({ mode: 'readwrite' });
                            const vids: File[] = [];
                            const videoExts = /\.(mp4|mkv|ts|mpg|mpeg|mov|avi|m4v)$/i;
                            for await (const entry of dirHandle.values()) {
                              if (entry.kind === 'file' && videoExts.test(entry.name)) {
                                vids.push(await entry.getFile());
                              }
                            }
                            vids.sort((a, b) => a.name.localeCompare(b.name));
                            setLocalDirHandle(dirHandle);
                            setLocalDirFiles(vids);
                            setLocalUploadFiles(isBatch ? vids : vids.slice(0, 1));
                            setError(vids.length === 0 ? `No video files found in "${dirHandle.name}".` : null);
                          } catch (err: unknown) {
                            if (!(err instanceof DOMException && err.name === 'AbortError')) {
                              setError(err instanceof Error ? err.message : String(err));
                            }
                          }
                        }}
                        style={{
                          display: 'inline-flex',
                          alignItems: 'center',
                          gap: 8,
                          padding: '9px 13px',
                          borderRadius: 8,
                          cursor: 'pointer',
                          background: 'rgba(16,185,129,0.22)',
                          border: '1px solid #10b981',
                          color: '#6ee7b7',
                          fontWeight: 700,
                          fontSize: 12.5,
                        }}
                      >
                        <FolderOpen size={15} /> Choose Local Folder (Auto-Save Output Here)
                      </button>
                    )}

                    <label
                      style={{
                        display: 'inline-flex',
                        alignItems: 'center',
                        justifyContent: 'center',
                        gap: 8,
                        padding: '9px 13px',
                        borderRadius: 8,
                        cursor: 'pointer',
                        background: 'rgba(56,189,248,0.14)',
                        border: '1px solid rgba(56,189,248,0.45)',
                        color: '#7dd3fc',
                        fontWeight: 600,
                        fontSize: 12.5,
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
                          setLocalDirHandle(null);
                          setLocalDirFiles([]);
                          setLocalUploadFiles(isBatch ? list : list.slice(0, 1));
                        }}
                      />
                    </label>
                  </div>

                  {typeof (window as any).showDirectoryPicker !== 'function' && (
                    <div style={{ fontSize: 11, color: '#94a3b8', lineHeight: 1.4 }}>
                      Tip: Browsers block saving outside <code className="mono">Downloads/</code> on plain HTTP LAN IPs unless you add{' '}
                      <code className="mono">{window.location.origin}</code> to{' '}
                      <code className="mono">chrome://flags/#unsafely-treat-insecure-origin-as-secure</code> (enables direct save back into the original folder).
                    </div>
                  )}

                  {localDirHandle && localDirFiles.length > 0 && (
                    <div style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
                      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', fontSize: 11.5, color: '#6ee7b7' }}>
                        <span>
                          Folder: <strong>{localDirHandle.name}/</strong> — rendered <code className="mono">*_vidclean.mp4</code> will auto-save directly into this folder
                        </span>
                        {isBatch && (
                          <button
                            type="button"
                            className="btn btn-ghost"
                            style={{ fontSize: 11, padding: '2px 7px' }}
                            onClick={() => setLocalUploadFiles(localUploadFiles.length === localDirFiles.length ? [] : [...localDirFiles])}
                          >
                            {localUploadFiles.length === localDirFiles.length ? 'Unselect All' : `Select All (${localDirFiles.length})`}
                          </button>
                        )}
                      </div>
                      <div style={{ display: 'flex', flexDirection: 'column', gap: 4, maxHeight: 190, overflowY: 'auto' }}>
                        {localDirFiles.map((f, i) => {
                          const isSel = localUploadFiles.includes(f);
                          return (
                            <div
                              key={`${f.name}-${i}`}
                              onClick={() => {
                                if (!isBatch) {
                                  setLocalUploadFiles(isSel ? [] : [f]);
                                } else {
                                  setLocalUploadFiles((prev) => (prev.includes(f) ? prev.filter((x) => x !== f) : [...prev, f]));
                                }
                              }}
                              style={{
                                display: 'flex',
                                justifyContent: 'space-between',
                                alignItems: 'center',
                                padding: '6px 10px',
                                borderRadius: 6,
                                cursor: 'pointer',
                                background: isSel ? 'rgba(16,185,129,0.18)' : 'rgba(15,23,42,0.65)',
                                border: isSel ? '1px solid #10b981' : '1px solid rgba(148,163,184,0.16)',
                                fontSize: 12,
                              }}
                            >
                              <div style={{ display: 'flex', alignItems: 'center', gap: 8, minWidth: 0 }}>
                                {isBatch ? (
                                  isSel ? <CheckSquare size={14} color="#34d399" /> : <Square size={14} color="#64748b" />
                                ) : (
                                  isSel ? <CheckCircle2 size={14} color="#34d399" /> : <Circle size={14} color="#64748b" />
                                )}
                                <Film size={13} color="#34d399" />
                                <span style={{ overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>{f.name}</span>
                              </div>
                              <span className="mono" style={{ fontSize: 11, color: '#94a3b8', flexShrink: 0 }}>
                                {(f.size / 1e9).toFixed(2)} GB
                              </span>
                            </div>
                          );
                        })}
                      </div>
                    </div>
                  )}

                  {!localDirHandle && localUploadFiles.length > 0 && (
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
                        justifyContent: 'space-between',
                        gap: 10,
                      }}
                    >
                      <div style={{ display: 'flex', alignItems: 'center', gap: 8, minWidth: 0 }}>
                        <Loader2 size={14} className="spin" style={{ flexShrink: 0 }} />
                        <span style={{ overflow: 'hidden', textOverflow: 'ellipsis' }}>{uploadProgress}</span>
                      </div>
                      <button
                        type="button"
                        className="btn"
                        onClick={cancelActiveUpload}
                        style={{
                          padding: '4px 10px',
                          fontSize: 11.5,
                          background: 'rgba(239,68,68,0.2)',
                          border: '1px solid #ef4444',
                          color: '#fca5a5',
                          whiteSpace: 'nowrap',
                          display: 'inline-flex',
                          alignItems: 'center',
                          gap: 5,
                        }}
                      >
                        <Square size={11} /> Stop Streaming
                      </button>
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
          <button
            className="btn btn-ghost"
            onClick={() => {
              if (submitting && activeUploadAbortRef.current) {
                cancelActiveUpload();
              } else {
                onClose();
              }
            }}
          >
            {submitting && uploadProgress ? 'Stop & Cancel' : 'Cancel'}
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
