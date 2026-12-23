import { useEffect, useState } from 'react';
import {
  FolderOpen,
  Film,
  X,
  Plus,
  Play,
  ShieldCheck,
  Scissors,
  ArrowUp,
  CheckSquare,
  Square,
  Loader2,
} from 'lucide-react';

interface FsEntry {
  name: string;
  path: string;
  is_dir: boolean;
  size_bytes?: number;
}

interface AddGroupModalProps {
  open: boolean;
  onClose: () => void;
  onCreated: (groupId: string) => void;
}

export default function AddGroupModal({ open, onClose, onCreated }: AddGroupModalProps) {
  const [cwd, setCwd] = useState('/home/jfloyd/Desktop');
  const [entries, setEntries] = useState<FsEntry[]>([]);
  const [bookmarks, setBookmarks] = useState<{ label: string; path: string }[]>([]);
  const [selectedFiles, setSelectedFiles] = useState<string[]>([]);
  const [batchMode, setBatchMode] = useState<'review_then_auto' | 'auto_conservative'>('review_then_auto');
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
      setCwd(d.path || dirPath);
      setEntries(d.entries || []);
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
      setError(null);
    }
  }, [open]);

  if (!open) return null;

  const toggleFile = (p: string) => {
    setSelectedFiles((prev) => (prev.includes(p) ? prev.filter((x) => x !== p) : [...prev, p]));
  };

  const handleStartBatch = async () => {
    if (selectedFiles.length === 0) return;
    setSubmitting(true);
    setError(null);
    try {
      const r = await fetch('/api/batch', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          files: selectedFiles,
          mode: batchMode,
          processing_method: 'auto',
        }),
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
    }
  };

  const parentDir = cwd.split('/').slice(0, -1).join('/') || '/';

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
          maxWidth: 820,
          maxHeight: '88vh',
          display: 'flex',
          flexDirection: 'column',
          overflow: 'hidden',
          border: '1px solid rgba(56, 189, 248, 0.35)',
        }}
      >
        <div className="card-header" style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
            <Plus size={18} color="var(--accent-teal)" />
            <span style={{ fontWeight: 700, fontSize: 16 }}>Add Video File(s) — Single-File &amp; Batch Queue</span>
          </div>
          <button className="btn btn-ghost" onClick={onClose} style={{ padding: '4px 8px' }}>
            <X size={16} />
          </button>
        </div>

        <div style={{ padding: 16, overflowY: 'auto', display: 'flex', flexDirection: 'column', gap: 14 }}>
          {/* Batch Mode Selector */}
          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 12 }}>
            <button
              type="button"
              onClick={() => setBatchMode('review_then_auto')}
              style={{
                textAlign: 'left',
                padding: 12,
                borderRadius: 10,
                cursor: 'pointer',
                background: batchMode === 'review_then_auto' ? 'rgba(56, 189, 248, 0.14)' : 'rgba(15, 23, 42, 0.6)',
                border: batchMode === 'review_then_auto' ? '1.5px solid var(--accent-teal)' : '1px solid var(--border-subtle)',
                color: 'var(--text-primary)',
              }}
            >
              <div style={{ display: 'flex', alignItems: 'center', gap: 8, fontWeight: 700, fontSize: 13 }}>
                <Scissors size={15} color="var(--accent-teal)" />
                Mode 2: Detect Commercials → Review → Auto-Finish
              </div>
              <div style={{ fontSize: 11.5, color: 'var(--text-secondary)', marginTop: 4 }}>
                Detects commercials for each selected file and pauses for your review. Once you approve a file&apos;s cuts, it finishes remastering &amp; lip-sync automatically.
              </div>
            </button>

            <button
              type="button"
              onClick={() => setBatchMode('auto_conservative')}
              style={{
                textAlign: 'left',
                padding: 12,
                borderRadius: 10,
                cursor: 'pointer',
                background: batchMode === 'auto_conservative' ? 'rgba(16, 185, 129, 0.14)' : 'rgba(15, 23, 42, 0.6)',
                border: batchMode === 'auto_conservative' ? '1.5px solid var(--accent-emerald)' : '1px solid var(--border-subtle)',
                color: 'var(--text-primary)',
              }}
            >
              <div style={{ display: 'flex', alignItems: 'center', gap: 8, fontWeight: 700, fontSize: 13 }}>
                <ShieldCheck size={15} color="var(--accent-emerald)" />
                Mode 1: Fully Automatic (Conservative Cuts)
              </div>
              <div style={{ fontSize: 11.5, color: 'var(--text-secondary)', marginTop: 4 }}>
                Zero user input. Shrinks uncertain commercial windows inward so show content is never cut by mistake. Outputs alongside each original file + cutsheet.
              </div>
            </button>
          </div>

          {/* Bookmarks & Path Bar */}
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6, alignItems: 'center' }}>
            <button className="btn btn-ghost" onClick={() => loadDir(parentDir)} style={{ padding: '4px 10px', fontSize: 12 }}>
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
            <span className="mono" style={{ fontSize: 11.5, color: 'var(--text-muted)', marginLeft: 'auto' }}>
              {cwd}
            </span>
          </div>

          {/* File Browser List */}
          <div
            style={{
              border: '1px solid var(--border-subtle)',
              borderRadius: 8,
              maxHeight: 280,
              overflowY: 'auto',
              background: 'rgba(10, 14, 24, 0.7)',
            }}
          >
            {loadingDir ? (
              <div style={{ padding: 20, textAlign: 'center', color: 'var(--text-muted)' }}>
                <Loader2 size={18} className="spin" /> Loading directory...
              </div>
            ) : (
              entries.map((ent) => {
                const isSel = selectedFiles.includes(ent.path);
                const isVideo = !ent.is_dir && /\.(mp4|mkv|ts|m2ts|mov|avi)$/i.test(ent.name);
                if (!ent.is_dir && !isVideo) return null;
                return (
                  <div
                    key={ent.path}
                    onClick={() => (ent.is_dir ? loadDir(ent.path) : toggleFile(ent.path))}
                    style={{
                      display: 'flex',
                      alignItems: 'center',
                      justifyContent: 'space-between',
                      padding: '8px 12px',
                      borderBottom: '1px solid rgba(255,255,255,0.04)',
                      cursor: 'pointer',
                      background: isSel ? 'rgba(56, 189, 248, 0.14)' : 'transparent',
                    }}
                  >
                    <div style={{ display: 'flex', alignItems: 'center', gap: 9 }}>
                      {ent.is_dir ? (
                        <FolderOpen size={15} color="#f59e0b" />
                      ) : isSel ? (
                        <CheckSquare size={15} color="var(--accent-teal)" />
                      ) : (
                        <Square size={15} color="var(--text-muted)" />
                      )}
                      {!ent.is_dir && <Film size={14} color="var(--accent-teal)" />}
                      <span style={{ fontSize: 13 }}>{ent.name}</span>
                    </div>
                    {!ent.is_dir && ent.size_bytes ? (
                      <span className="mono" style={{ fontSize: 11.5, color: 'var(--text-muted)' }}>
                        {(ent.size_bytes / 1e9).toFixed(2)} GB
                      </span>
                    ) : null}
                  </div>
                );
              })
            )}
          </div>

          {/* Selected Queue Summary */}
          <div style={{ fontSize: 12, color: 'var(--text-secondary)' }}>
            Selected: <strong>{selectedFiles.length}</strong> file{selectedFiles.length === 1 ? '' : 's'} (each processed independently in GPU VRAM; original preserved as <code className="mono">*_processed_orig.mp4</code> + <code className="mono">*.vidclean.cutsheet.json</code>).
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
            borderTop: '1px solid var(--border-subtle)',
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
            disabled={selectedFiles.length === 0 || submitting}
            onClick={handleStartBatch}
            style={{ display: 'flex', alignItems: 'center', gap: 8 }}
          >
            {submitting ? <Loader2 size={15} className="spin" /> : <Play size={15} />}
            {batchMode === 'auto_conservative'
              ? `Start Auto Batch (${selectedFiles.length})`
              : `Detect Commercials (${selectedFiles.length})`}
          </button>
        </div>
      </div>
    </div>
  );
}
