import React from 'react';

export interface PluginParamSchema {
  name: string;
  label?: string;
  type: 'number' | 'float' | 'int' | 'boolean' | 'select' | 'string';
  default: unknown;
  min?: number;
  max?: number;
  step?: number;
  options?: string[];
  description?: string;
}

export interface PluginInfo {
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

export interface PluginChainStep {
  id: string;
  version: string;
  params: Record<string, unknown>;
}

export interface ChainValidation {
  valid: boolean;
  errors: string[];
  warnings: string[];
  resolved_chain?: PluginChainStep[];
  suggested_order?: PluginChainStep[];
}

interface Props {
  plugins: PluginInfo[];
  chain: PluginChainStep[];
  validation: ChainValidation;
  onChange: (next: PluginChainStep[]) => void;
  passthrough?: boolean;
  onPassthroughChange?: (v: boolean) => void;
}

export default function PluginChainBuilder({
  plugins,
  chain,
  validation,
  onChange,
  passthrough,
  onPassthroughChange,
}: Props) {
  // Group plugins by id (first item per id is highest SemVer since backend sorts newest-first)
  const families: PluginInfo[] = [];
  const seenIds = new Set<string>();
  for (const p of plugins) {
    if (!seenIds.has(p.id)) {
      seenIds.add(p.id);
      families.push(p);
    }
  }

  const latestVersion = (id: string) => plugins.find((p) => p.id === id)?.version || 'latest';

  const addPlugin = (info: PluginInfo) => {
    const defaults: Record<string, unknown> = {};
    for (const sc of info.params_schema || []) {
      defaults[sc.name] = sc.default;
    }
    if (onPassthroughChange && passthrough) onPassthroughChange(false);
    onChange([...chain, { id: info.id, version: info.version, params: defaults }]);
  };

  const applyPreset = (ids: string[]) => {
    if (onPassthroughChange) onPassthroughChange(ids.length === 0);
    const next: PluginChainStep[] = [];
    for (const id of ids) {
      const info = plugins.find((p) => p.id === id);
      if (!info) continue;
      const defaults: Record<string, unknown> = {};
      for (const sc of info.params_schema || []) defaults[sc.name] = sc.default;
      next.push({ id: info.id, version: info.version, params: defaults });
    }
    onChange(next);
  };

  const activeCategories = new Set(
    chain.map((st) => plugins.find((p) => p.id === st.id && p.version === st.version)?.category || st.id),
  );

  return (
    <div
      style={{
        padding: 12,
        borderRadius: 9,
        background: 'rgba(2,6,23,0.6)',
        border: '1px solid rgba(148,163,184,0.18)',
        display: 'flex',
        flexDirection: 'column',
        gap: 10,
        fontSize: 12,
        minWidth: 0,
      }}
    >
      {/* Header + Compatibility Badge */}
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 8 }}>
        <span style={{ fontWeight: 700, color: '#e2e8f0', fontSize: 12.5 }}>
          GPU Processor Chain ({passthrough ? 0 : chain.length} active)
        </span>
        <span
          className="mono"
          style={{
            fontSize: 10.5,
            padding: '2px 7px',
            borderRadius: 99,
            background: validation.valid || passthrough ? 'rgba(16,185,129,0.18)' : 'rgba(239,68,68,0.22)',
            color: validation.valid || passthrough ? '#6ee7b7' : '#fca5a5',
            flexShrink: 0,
          }}
        >
          {passthrough ? 'Passthrough' : validation.valid ? 'Compatible' : 'Incompatible'}
        </span>
      </div>

      {/* Quick Presets */}
      <div style={{ display: 'flex', flexWrap: 'wrap', gap: 5 }}>
        <button
          type="button"
          className="btn"
          style={{ padding: '3px 7px', fontSize: 10.5 }}
          onClick={() => applyPreset(['deinterlace', 'deblock'])}
          title="Chain Deinterlace + Deblock sequentially in VRAM"
        >
          Deinterlace v{latestVersion('deinterlace')} + Deblock
        </button>
        <button
          type="button"
          className="btn"
          style={{ padding: '3px 7px', fontSize: 10.5 }}
          onClick={() => applyPreset(['deinterlace'])}
        >
          Deinterlace Only
        </button>
        <button
          type="button"
          className="btn"
          style={{ padding: '3px 7px', fontSize: 10.5 }}
          onClick={() => applyPreset(['deblock'])}
        >
          Deblock Only
        </button>
        <button
          type="button"
          className="btn"
          style={{ padding: '3px 7px', fontSize: 10.5, color: '#94a3b8' }}
          onClick={() => applyPreset([])}
        >
          None
        </button>
      </div>

      {/* Active Pipeline Steps with Flow Connectors */}
      {passthrough || chain.length === 0 ? (
        <div
          style={{
            padding: '10px 12px',
            borderRadius: 7,
            background: 'rgba(15,23,42,0.55)',
            border: '1px dashed rgba(148,163,184,0.25)',
            fontSize: 11.5,
            color: '#94a3b8',
            textAlign: 'center',
          }}
        >
          No processors active (passthrough). Click any processor below to add it to the GPU pipeline.
        </div>
      ) : (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
          {chain.map((step, idx) => {
            const info = plugins.find((p) => p.id === step.id && p.version === step.version);
            const versions = plugins.filter((p) => p.id === step.id);
            return (
              <React.Fragment key={`${step.id}-${idx}`}>
                <div
                  style={{
                    padding: 9,
                    borderRadius: 7,
                    background: 'rgba(15,23,42,0.9)',
                    border: '1px solid rgba(56,189,248,0.28)',
                    display: 'flex',
                    flexDirection: 'column',
                    gap: 6,
                    minWidth: 0,
                  }}
                >
                  {/* Row 1: Step # + Name */}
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

                  {/* Row 2: Version selector + Reorder / Remove */}
                  <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 6 }}>
                    <select
                      value={step.version}
                      onChange={(e) => {
                        const ver = e.target.value;
                        onChange(chain.map((s, i) => (i === idx ? { ...s, version: ver } : s)));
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
                        type="button"
                        className="btn"
                        title="Move earlier in chain"
                        style={{ padding: '2px 6px', fontSize: 11 }}
                        disabled={idx === 0}
                        onClick={() => {
                          const next = [...chain];
                          [next[idx - 1], next[idx]] = [next[idx], next[idx - 1]];
                          onChange(next);
                        }}
                      >
                        ↑
                      </button>
                      <button
                        type="button"
                        className="btn"
                        title="Move later in chain"
                        style={{ padding: '2px 6px', fontSize: 11 }}
                        disabled={idx === chain.length - 1}
                        onClick={() => {
                          const next = [...chain];
                          [next[idx + 1], next[idx]] = [next[idx], next[idx + 1]];
                          onChange(next);
                        }}
                      >
                        ↓
                      </button>
                      <button
                        type="button"
                        className="btn"
                        title="Remove from chain"
                        style={{ padding: '2px 7px', fontSize: 11, color: '#fca5a5' }}
                        onClick={() => onChange(chain.filter((_, i) => i !== idx))}
                      >
                        ×
                      </button>
                    </div>
                  </div>

                  {/* Metadata badges */}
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
                        VRAM window: -{info?.lookback_frames || 0}f / +{info?.lookahead_frames || 0}f
                      </span>
                    )}
                  </div>

                  {/* Dynamic optional user inputs (only shown if plugin declares params_schema) */}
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
                          onChange(
                            chain.map((s, i) =>
                              i === idx ? { ...s, params: { ...s.params, [sc.name]: newVal } } : s,
                            ),
                          );
                        const isNumeric = sc.type === 'number' || sc.type === 'float' || sc.type === 'int';
                        const isBinaryToggle = isNumeric && sc.min === 0 && sc.max === 1 && sc.step === 1;
                        return (
                          <div key={sc.name} style={{ display: 'flex', flexDirection: 'column', gap: 2 }}>
                            <label
                              style={{
                                fontSize: 11,
                                color: '#cbd5e1',
                                display: 'flex',
                                justifyContent: 'space-between',
                                alignItems: 'center',
                              }}
                              title={sc.description}
                            >
                              <span>{sc.label || sc.name}</span>
                              {isBinaryToggle ? (
                                <button
                                  type="button"
                                  onClick={() => updateParam(Number(val) > 0.5 ? 0 : 1)}
                                  className="mono"
                                  style={{
                                    fontSize: 10.5,
                                    padding: '1px 8px',
                                    borderRadius: 4,
                                    cursor: 'pointer',
                                    border: `1px solid ${Number(val) > 0.5 ? '#34d399' : 'rgba(148,163,184,0.35)'}`,
                                    background: Number(val) > 0.5 ? 'rgba(16,185,129,0.2)' : 'rgba(15,23,42,0.7)',
                                    color: Number(val) > 0.5 ? '#6ee7b7' : '#94a3b8',
                                  }}
                                >
                                  {Number(val) > 0.5 ? 'ON' : 'OFF'}
                                </button>
                              ) : (
                                <span className="mono">{String(val)}</span>
                              )}
                            </label>
                            {isNumeric && !isBinaryToggle && (
                              <input
                                type="range"
                                min={sc.min ?? 0}
                                max={sc.max ?? 100}
                                step={sc.step ?? 0.05}
                                value={Number(val)}
                                onChange={(e) => updateParam(Number(e.target.value))}
                                style={{ width: '100%', accentColor: '#38bdf8', cursor: 'pointer' }}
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

                {/* Flow arrow between chained processors */}
                {idx < chain.length - 1 && (
                  <div style={{ textAlign: 'center', fontSize: 10.5, color: '#38bdf8', lineHeight: '14px' }}>
                    ↓ VRAM pass-through to next processor ↓
                  </div>
                )}
              </React.Fragment>
            );
          })}
        </div>
      )}

      {/* Add Processor Chips (1-click multi-processor chaining) */}
      <div style={{ display: 'flex', flexDirection: 'column', gap: 5 }}>
        <span style={{ fontSize: 11, color: '#94a3b8', fontWeight: 600 }}>
          Add Processor to Chain:
        </span>
        <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
          {families.map((fam) => {
            const alreadyIn = !passthrough && activeCategories.has(fam.category) && fam.compatibility?.exclusive_category;
            return (
              <button
                key={fam.id}
                type="button"
                className="btn"
                onClick={() => addPlugin(fam)}
                title={fam.description}
                style={{
                  padding: '4px 9px',
                  fontSize: 11.5,
                  borderColor: alreadyIn ? 'rgba(148,163,184,0.2)' : 'rgba(56,189,248,0.45)',
                  background: alreadyIn ? 'rgba(15,23,42,0.5)' : 'rgba(56,189,248,0.12)',
                  color: alreadyIn ? '#64748b' : '#bae6fd',
                }}
              >
                {alreadyIn ? `✓ ${fam.id} (in chain)` : `+ Add ${fam.id} v${fam.version}`}
              </button>
            );
          })}
        </div>
      </div>

      {/* Compatibility Errors / Auto-Order */}
      {!passthrough && validation.errors.length > 0 && (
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
          {validation.errors.map((err, i) => (
            <div key={i}>• {err}</div>
          ))}
          {validation.suggested_order && validation.suggested_order.length > 0 && (
            <button
              type="button"
              className="btn"
              style={{ marginTop: 6, fontSize: 11, padding: '3px 8px' }}
              onClick={() => onChange(validation.suggested_order!)}
            >
              Auto-Order Chain
            </button>
          )}
        </div>
      )}
      {!passthrough && validation.warnings.length > 0 && (
        <div
          style={{
            padding: 6,
            borderRadius: 6,
            background: 'rgba(245,158,11,0.12)',
            color: '#fcd34d',
            fontSize: 11,
          }}
        >
          {validation.warnings.map((w, i) => (
            <div key={i}>• {w}</div>
          ))}
        </div>
      )}
    </div>
  );
}
