# VidClean V2 — Unified Plugin, VRAM Tap & Database Architecture Blueprint

> [!IMPORTANT]
> **Purpose of this Document:** Architectural reset and phased engineering plan addressing all **20 requirements** from your architectural review. Nothing has been refactored yet — review this blueprint and approve (or adjust priorities/details) before Phase 1 begins.

---

## 1. Executive Summary & Architectural Philosophy

VidClean is a **perceptual video cleanup and commercial-removal workstation**. Its previous architecture evolved organically across three disconnected planes:
- Disk sidecars (`/tmp/vidclean_bug_priors/*.bin`, ad-hoc JSON manifests),
- A monolithic commercial scanner (`comdetect.cpp`) bolted alongside half-wired plugins,
- Hardcoded UI preview/diagnostic paths (Test Bench vs. Diagnostics vs. Mastering each doing different things).

That fragmentation caused the exact failures we just hit: features silently enabled in one tab and off in another, 5–80 second UI stalls, poor commercial accuracy, slow BUG removal, and impossible-to-debug banner false positives.

**The V2 Architecture separates VidClean cleanly into two high-speed planes and four plugin families:**

```mermaid
flowchart LR
    subgraph MediaPlane["Data Plane: GPU VRAM (Zero Disk I/O)"]
        NVDEC["NVDEC / Audio Decode"] --> TAP0["Tap 0: Source (Video NV12 + Audio PCM)"]
        TAP0 --> P1["Media Plugin 1 (.so)"]
        P1 --> TAP1["Tap 1 (VRAM Ring)"]
        TAP1 --> P2["Media Plugin 2 (.so)"]
        P2 --> TAP2["Tap 2 (VRAM Ring)"]
        TAP2 --> PN["Media Plugin N (.so)"]
        PN --> TAPN["Tap N: Final"]
        TAPN --> NVENC["NVENC / Stream Out"]

        TAP0 -. "Read-Only Zero-Copy" .-> AN["Analyzer / Detector Plugins"]
        TAP0 -. "Any (Tap A, Tap B)" .-> DIAG["Diagnostic Tap Plugins"]
        TAP1 -. "Any (Tap A, Tap B)" .-> DIAG
        TAP2 -. "Any (Tap A, Tap B)" .-> DIAG
        TAPN -. "Any (Tap A, Tap B)" .-> DIAG
    end

    subgraph ControlPlane["Control & Metadata Plane: SQLite (vidclean.db)"]
        DB_RUN["pipeline_runs & run_plugin_invocations"]
        DB_EV["detector_evidence (Intervals, Edges, Tracks)"]
        DB_DEC["resolver_decisions & human_reviews"]
        DB_TPL["stream_templates (BLOBs -> VRAM cache)"]
        DB_FP["commercial_fingerprints & airings"]
        DB_TAP["tap_metrics & telemetry"]
    end

    AN --> DB_EV
    DB_EV --> RES["Resolver Plugin (Fingerprint-First + ComSkip Fuzzy)"]
    DB_FP --> RES
    RES --> DB_DEC
    DB_TPL -. "Upload Once -> GPU Handle" .-> P2
    DIAG --> DB_TAP
    ControlPlane --> INSP["DB Inspector (Web UI + CLI + JSON API)"]
```

### Core Architectural Laws
1. **VRAM is the Data Plane:** Decoded video frames (`NV12`), audio PCM/FFT chunks, BUG/logo templates, and pipeline tap buffers live in GPU VRAM (with pinned host RAM fallback only for CPU-bound encoders/AI bridges). **Zero `/tmp/*.bin` or temp MP4 files.**
2. **SQLite (`vidclean.db`) is the Single Source of Truth:** Every pipeline run, plugin version, parameter payload, detector evidence item, resolver decision, template BLOB, fingerprint hash, and tap telemetry record flows through SQLite. There is no hidden in-memory or tab-local state.
3. **Everything Analytical or Transformative is a Versioned Plugin:** Commercial detection, BUG detection, BUG removal, banner removal, deinterlacing, color restoration, and diagnostic visualizations (heatmaps, bad-edge maps, vectorscopes) are all independently deployable plugins enforcing **strict SemVer major-version compatibility**.
4. **Commercial Detection + Fingerprinting Come First:** Commercial detection is VidClean's primary mission; verified commercial A/V fingerprints hold highest authority over heuristic detectors.
5. **Defect-First Regression Discipline:** No bug fix lands without a committed regression test that fails before the fix and passes across the full suite after — no movie-specific one-off hacks.

---

## 2. Requirements Traceability Matrix (All 20 Points)

| # | User Requirement | V2 Architectural Component | Delivery Phase |
|---|---|---|---|
| **1** | Minimize disk I/O — stay in memory/VRAM | VRAM Media Plane + VRAM Template Store + SQLite BLOB persistence; delete `/tmp/vidclean_bug_priors/*.bin` and temp preview MP4s | Phase 1 & 3 |
| **2** | Every defect fix requires a regression test showing defect & fix | Automated Defect-First Test Harness (`tests/comdetect_truth/`, 74-clip `research/testbench/`, `pytest` gates) | All Phases |
| **3** | SemVer backwards compatibility within same major version; breaking API bumps major | ABI v2 loader with v1 compatibility shim + SemVer contract validator in C++ `PluginManager` and Python `PluginRegistry` | Phase 1 |
| **4** | Commercial detection is the PRIMARY goal | Dedicated ComSkip-grade multi-plugin architecture + top priority in roadmap (Phase 2 immediately after DB foundation) | Phase 2 |
| **5** | Commercial detection accuracy is currently far too low | Fix all 3 failing `comdetect_truth` movies (`boyfriend`, `keller`, `mrs_miracle`) and expand truth suite across the 31-movie library | Phase 2 |
| **6** | Study & adopt ComSkip technology | Modular ComSkip Cutpoint Partitioner, Fuzzy Logic Punish/Reward Block Scorer, AC3 channel-layout transitions, EIA-608/708 CC gaps, uniform/black frames, spot-length priors | Phase 2 |
| **7** | Multiple commercial detector plugins; built-in initial scan MUST become a plugin | Retire monolithic `comdetect.cpp` black box; decompose into independent `ad_black_fade`, `ad_audio_silence_ch`, `ad_aspect_cc`, `ad_logo`, `ad_scene_cadence`, `ad_fingerprint`, and `comskip_blocks` plugins | Phase 2 |
| **8** | A/V commercial fingerprints 100% required & highest authority once verified | `ad_fingerprint@2.0.0` + Fingerprint-First `ad_resolver@2.0.0`: verified fingerprints pin exact edges (`±0.1s`) and rescue missed/promo-bookended breaks unconditionally | Phase 2 |
| **9** | Eliminate 5–30s UI & Test Bench click stalls | Pre-warmed VRAM frame/audio cache, async background jobs (zero synchronous 60s template extraction on HTTP requests), `<200 ms` click targets | Phase 3 |
| **10** | Plugins pass video & audio data via GPU VRAM | `plugin_abi.h` **ABI v2** (`VcGpuFrameView` + `VcGpuAudioView` + `VcGpuBlobView` in VRAM) | Phase 1 & 3 |
| **11** | Plugins pass decision data & metadata via SQLite database | Normalized SQLite v2 schema (`pipeline_runs`, `run_plugin_invocations`, `detector_evidence`, `resolver_decisions`, `stream_templates`, `tap_metrics`) | Phase 1 |
| **12** | Comprehensive DB Inspection Tool for user, tests & AI | `vidclean-inspect` CLI + `/api/inspect/*` JSON API + Web UI **Inspector Tab** (run timelines, detector diffs, evidence at timestamp `T`, VRAM residency, SQLite browser) | Phase 1 |
| **13** | Sample & A/B compare audio/video at ANY two points in processing chain | Unified **VRAM Pipeline Tap Bus** (`Tap 0: Source` .. `Tap N: Final`) serving arbitrary `(Tap A, Tap B)` frame & audio pairs | Phase 3 |
| **14** | Heatmaps, edge issues, color-space occupancy flexible like Tap A/B | Pluggable **Diagnostic Tap Plugins** (`diff_heatmap`, `bad_edge_comb`, `block_grid_8x8`, `color_occupancy_scope`, `luma_chroma_hist`) attachable to any single tap or `(Tap A, Tap B)` pair | Phase 3 |
| **15** | Graphical audio waveform covering ~60s on cut verification page | Fast VRAM audio envelope endpoint (`/api/groups/{id}/audio-waveform?center_sec=...&window_sec=60`) + interactive HTML5 `<canvas>` synced with cut filmstrip, silence dips & fingerprint hits | Phase 2 |
| **16** | Selectable A/B tap points during Master rendering | Mastering Tab (Tab 4) connects to the same VRAM Tap Bus, exposing `(Tap A, Tap B)` dropdowns + A/B slider + live diagnostic overlay during render | Phase 3 |
| **17** | Systematic hard BUG examples in regression suite | Categorized BUG/Banner regression matrix built on our 74-clip library (transparent, opaque, swapped, low-contrast, moving/animated, 1/3 banner, clean control) with automated pass/fail thresholds | Phase 4 |
| **18** | Generic BUG/banner solutions only — no one-off fixes | Decomposed generic primitives + mandatory full-suite regression verification before any BUG PR/commit | Phase 4 |
| **19** | BUG removal is WAY too slow on full movies | Remove per-hint `cudaStreamSynchronize` host stalls inside per-frame loop (single batched async kernel launch), fast multi-grid spatial fill, and port 60s CPU template learner to GPU (`~2–4s`) | Phase 4 |
| **20** | Corner BUG removal is OK; Banner removal is terrible | Extract `banner_removal` into a **separate opt-in experimental plugin** (disabled by default in `bug_removal`) so corner BUG removal is fast, clean, and never corrupted by banner attempts | Phase 4 |

---

## 3. Pillar 1 — Unified Plugin System & Strict SemVer ABI (Req #1, #3, #10, #11)

### 3.1 Four First-Class Plugin Families
Every stage in VidClean belongs to one of four explicit plugin families, all registered in SQLite (`plugin_catalog`) at startup and hot-reloadable without recompiling the core app:

| Family | Runtime Format | Data Plane Input/Output | Control Plane I/O (SQLite) | Examples |
|---|---|---|---|---|
| **`media_processor`** | Native CUDA `.so` (ABI v1 & v2) | VRAM `VcGpuFrameView[]` + `VcGpuAudioView` → VRAM `output` | Reads `stream_templates`, params; writes `run_plugin_invocations`, `tap_metrics` | `deinterlace@7.0.0`, `deblock@1.0.0`, `color_contrast@1.0.0`, `bug_removal@5.0.0`, `banner_removal@0.1.0` (experimental) |
| **`analyzer_detector`** | Native CUDA `.so` **or** Python plugin wrapping CUDA kernels | Read-only VRAM video/audio stream (single shared decode pass!) | Writes `detector_evidence` (`interval`, `edge`, `track`, `cutpoint`), `stream_templates` | `ad_black_fade`, `ad_audio_silence_ch`, `ad_aspect_cc`, `ad_logo`, `ad_scene_cadence`, `ad_fingerprint`, `comskip_blocks`, `bug_detector` |
| **`resolver`** | Python plugin (pure DB → DB; re-runnable in <50 ms without re-decoding!) | None (reads DB only) | Reads `detector_evidence` + `commercial_fingerprints` + `human_reviews`; writes `resolver_decisions` | `ad_resolver@2.0.0` (ComSkip Fuzzy + Fingerprint-First) |
| **`diagnostic_tap`** | Native CUDA `.so` (runs on GPU Tap Bus!) | Any single VRAM Tap `T_a` or pair `(T_a, T_b)` → RGB visualization + scalar metrics | Writes `tap_metrics` | `diff_heatmap`, `bad_edge_comb`, `block_grid_8x8`, `color_occupancy_scope` (YUV/RGB parade + vectorscope), `audio_waveform_fft` |

### 3.2 `plugin_abi.h` — ABI v2 Specification (with 100% v1 Backwards Compatibility)
Per **Req #3 & #10**, we introduce `VIDCLEAN_PLUGIN_ABI_VERSION 2u` while retaining full binary loading support for existing ABI v1 `.so` plugins inside `PluginManager` (`core-cpp/src/plugin_manager.cpp`):

```c
#define VIDCLEAN_PLUGIN_ABI_VERSION_1 1u
#define VIDCLEAN_PLUGIN_ABI_VERSION_2 2u

// Audio chunk resident in GPU VRAM (interleaved float32 PCM + optional STFT magnitude)
typedef struct VcGpuAudioView {
    float*   d_pcm;          // Device pointer: [num_samples * channels] float32 in [-1, 1]
    int      num_samples;    // Samples per channel in this chunk
    int      channels;       // e.g. 2 (stereo) or 6 (5.1 AC3)
    int      sample_rate;    // e.g. 48000
    uint64_t channel_layout; // AVChannelLayout bitmask (tracks 5.1 <-> 2.0 switches!)
    double   pts_sec;
    double   duration_sec;
} VcGpuAudioView;

// Generic immutable VRAM blob (e.g., BUG mask, gx/gy gradient template, LUT) — ZERO disk paths!
typedef struct VcGpuBlobView {
    const char* name;        // e.g. "bug_hint:0:mask", "bug_hint:0:gx"
    const void* d_ptr;       // Device pointer managed by Host VRAM Resource Pool
    size_t      byte_size;
    int         width, height, stride, dtype; // dtype: U8, F32, etc.
} VcGpuBlobView;

// Host VRAM resource & DB-metadata callback table (ABI v2)
typedef int (*VcHostGetBlobFn)(void* user_data, const char* key, VcGpuBlobView* out_blob);
typedef int (*VcHostEmitEventFn)(void* user_data, const char* event_json); // buffered -> SQLite

typedef struct VcHostServicesV2 {
    uint32_t          struct_size;
    VcHostAiInpaintFn ai_inpaint;    // preserved at same offset as v1
    void*             user_data;
    VcHostGetBlobFn   get_vram_blob; // fetch templates directly from VRAM cache (no /tmp/*.bin!)
    VcHostEmitEventFn emit_event;    // structured telemetry/evidence back to SQLite control plane
} VcHostServicesV2;

// ABI v2 Process Request (video + audio + VRAM blobs)
typedef struct VcProcessRequestV2 {
    uint32_t              struct_size;
    const VcGpuFrameView* video_window;
    int                   video_window_len;
    int                   video_center_idx;
    VcGpuFrameView        video_output;
    const VcGpuAudioView* audio_in;      // nullptr if video-only plugin
    VcGpuAudioView*       audio_out;     // nullptr if audio passthrough
    void*                 cuda_stream;
    int                   device_id;
    const VcHostServicesV2* host_services;
} VcProcessRequestV2;
```

### 3.3 Strict SemVer Contract Enforcement (Req #3)
Every plugin declares `(id, version, abi_version, params_schema, compatibility)`:
- **Same Major Version (`1.0.0` → `1.1.0` → `1.2.3`):**
  - MUST accept every parameter key and value range accepted by `1.0.0` (new parameters MUST have safe defaults that preserve backwards-compatible behavior).
  - MUST keep the same output report schema (`detector_evidence` / `tap_metrics`).
  - Automated **SemVer Compatibility Test** in `pytest` loads the previous minor version's saved DB configs and verifies the newer minor version validates and executes them cleanly.
- **Breaking Change → Major Version Bump (`1.x` → `2.0.0`):**
  - Required whenever a parameter is removed/renamed, default semantics materially change (e.g., `ad_resolver@2.0.0` moving to Fingerprint-First ComSkip scoring), or plugin ABI changes.
  - Multiple major versions can coexist side-by-side (`deinterlace@6.0.0` and `@7.0.0`; `ad_resolver@1.0.0` and `@2.0.0`) so you can A/B compare them directly in the Test Bench or DB Inspector!

---

## 4. Pillar 2 — Normalized SQLite V2 Schema & Comprehensive DB Inspector (Req #1, #11, #12)

### 4.1 What Changes in `data/vidclean.db`
Existing tables (`media_groups`, `versions`, `commercial_fingerprints`, `commercial_fp_hashes`, `commercial_airings`) remain intact and migrated cleanly in place (`PRAGMA user_version = 2`), while adding the **normalized runtime & metadata tables** that make every decision transparent and eliminate disk sidecars:

```mermaid
erDiagram
    media_groups ||--o{ pipeline_runs : "executes"
    pipeline_runs ||--o{ run_plugin_invocations : "runs"
    pipeline_runs ||--o{ detector_evidence : "produces"
    pipeline_runs ||--o{ resolver_decisions : "decides"
    pipeline_runs ||--o{ tap_metrics : "measures"
    media_groups ||--o{ stream_templates : "owns"
    commercial_fingerprints ||--o{ commercial_fp_hashes : "indexed_by"
    commercial_fingerprints ||--o{ commercial_airings : "aired_in"
    resolver_decisions }o--o| commercial_fingerprints : "pinned_by"

    pipeline_runs {
        text run_uid PK
        text group_id FK
        text run_kind "scan|testbench|remaster|re_resolve|regression"
        text status "queued|running|completed|failed|cancelled"
        text config_snapshot_json "exact plugin chain + params"
        int  gpu_id
        real duration_sec
        text created_at
        text finished_at
    }

    run_plugin_invocations {
        int  id PK
        text run_uid FK
        int  stage_index
        text plugin_family "media|detector|resolver|diagnostic"
        text plugin_id
        text plugin_version
        text params_json
        text status
        real elapsed_ms
        real fps
        int  vram_mb_peak
        int  pixels_modified
        text summary_json
    }

    detector_evidence {
        int  id PK
        text run_uid FK
        text group_id
        text detector_id
        text detector_version
        text kind "interval|edge|cutpoint|track"
        real start_sec
        real end_sec
        text says "ad|show|cutpoint|logo_on|logo_off|ch_switch|cc_gap|unknown"
        real score
        real confidence
        real edge_error_sec
        text evidence_json
    }

    resolver_decisions {
        int  id PK
        text run_uid FK
        text group_id
        text resolver_id
        text resolver_version
        int  break_index
        real start_sec
        real end_sec
        real confidence
        int  needs_review
        text start_pinned_by
        text end_pinned_by
        text fp_match_ids_json
        text score_breakdown_json
        int  human_verified
        real human_start_sec
        real human_end_sec
    }

    stream_templates {
        text stream_key PK
        int  template_index PK
        text template_kind "corner_bug|swapped_bug|banner_experimental"
        text detector_version
        int  x
        int  y
        int  w
        int  h
        real alpha
        int  deblendable
        real coverage_frac
        int  approved "1=active, 0=rejected_by_user"
        blob mask_blob "zlib-compressed U8 (ZERO /tmp files!)"
        blob gx_blob   "zlib-compressed F32"
        blob gy_blob   "zlib-compressed F32"
        blob alpha_s_blob
        blob alpha_cy_blob
        text meta_json
        text updated_at
    }

    tap_metrics {
        int  id PK
        text run_uid FK
        int  tap_a_index
        int  tap_b_index
        text tap_a_label
        text tap_b_label
        text diagnostic_plugin_id
        real sample_sec
        real ssim
        real psnr
        real sharpness_pct
        real bad_edge_pct
        real block_ratio
        real seam_score
        text payload_json
    }
```

**Why this fixes transparency immediately:**
- `stream_templates` stores masks/gradients as compact zlib BLOBs (`~15–40 KB` per BUG!) directly in SQLite, loaded straight into GPU VRAM via `VcHostGetBlobFn` — **eliminating `/tmp/vidclean_bug_priors/*.bin` forever**.
- When you reject a false-positive BUG in Tab 2 (`approved = 0`), Tab 3, Tab 4, and the Test Bench all query `stream_templates WHERE approved = 1` — it can never silently reappear.
- Every single commercial scan, Test Bench click, and Master render creates a `pipeline_runs` row with exact `run_plugin_invocations` (versions, params, timings, VRAM) so there is **zero guesswork** about what ran or why.

### 4.2 Comprehensive Database Inspection Tool (Req #12)
Built as **one core query engine** (`ai-workers/vidclean_ai/db_inspector.py`) exposed through **three interfaces** so the user, automated tests, and AI all use the exact same truth:

1. **CLI (`vidclean-inspect`)** — scriptable, pipe-friendly, JSON or human tables (ideal for AI agents & CI):
   - `vidclean-inspect runs --group <id> --limit 10` — list pipeline runs, plugin versions, durations, status.
   - `vidclean-inspect explain-cut --group <id> --at 1245.0 --window 30` — dumps **every detector's evidence**, ComSkip block scores, fingerprint matches, and resolver math around `1245.0s`!
   - `vidclean-inspect diff-runs <run_a> <run_b>` — side-by-side diff of breaks, accuracy vs. reviewed ground truth, plugin timings, and tap quality metrics between two plugin versions.
   - `vidclean-inspect templates --group <id>` — inspect all learned BUG/logo templates, sizes, coverage, approval status, and VRAM residency.
   - `vidclean-inspect fingerprints --group <id>` — inspect matched ads, hash scores, offset histograms, and airing history.
   - `vidclean-inspect vram` — live snapshot of active GPU handles, Tap Bus ring buffers, and VRAM consumption per GPU.
   - `vidclean-inspect query "<safe read-only SELECT>"` — bounded read-only SQLite inspection for ad-hoc diagnostics.
2. **REST API (`/api/inspect/*`)** — clean JSON endpoints powering both the UI and `pytest` assertions:
   - `GET /api/inspect/runs`, `GET /api/inspect/runs/{run_uid}`
   - `GET /api/inspect/groups/{group_id}/timeline?start_sec=&end_sec=` (unified evidence + waveform + breaks + fingerprints!)
   - `GET /api/inspect/runs/diff?a={run_a}&b={run_b}`
   - `GET /api/inspect/vram`, `GET /api/inspect/plugins`, `POST /api/inspect/sql` (read-only)
3. **Web UI — "System & DB Inspector" Tab** (in both Production UI and Engineering Lab):
   - **Run Ledger:** click any past scan / testbench / master run → see exact plugin DAG, versions, params, fps, VRAM, and tap metrics.
   - **Timestamp Evidence Explorer:** enter or click any timestamp on a movie → see a synchronized multi-track lane of every detector's output (`black/fade`, `silence/5.1→2.0`, `CC gap`, `logo`, `scene rate`, `fingerprint match`, `ComSkip block score`) and why the resolver cut or kept it!
   - **Run A vs. Run B Diff View:** compare two resolver/detector runs directly against human-verified ground truth.

---

## 5. Pillar 3 — Commercial Detection Overhaul: ComSkip Engine + Fingerprint-First Authority (Req #4, #5, #6, #7, #8, #15)

### 5.1 Why Commercial Detection Fails Today (Root Causes)
1. **Single-signal dependency:** As measured in `docs/COMMERCIAL_DETECTION_PLUGINS.md`, without the logo signal the current scan collapses (`1,272s` movie cut / `9,192s` ads missed). When a channel airs **network promos with the logo still on** (like *A Keller Christmas Vacation*) or **drops the logo during end credits**, a logo-centric heuristic is blind.
2. **Missing broadcast structural signals:** `comdetect.cpp` doesn't extract **AC3/AAC channel-layout transitions (`5.1 ↔ 2.0`)**, **EIA-608/708 closed-caption / subtitle gaps**, or **uniform/black-bounded atomic blocks**.
3. **Fingerprints are subordinated instead of authoritative:** In `ad_resolver@1.0.0`, `ad_gpu_scan` is hardcoded as primary anchor and `ad_fingerprint` can only tweak an edge within `12s` — it cannot override a 40s promo drift or rescue a break!

### 5.2 Shared Single-Pass GPU Feature Bus (Zero Redundant Decoding)
To satisfy **Req #1 & #7** without decoding the movie 6 times:
- A single **GPU Ingest Pass** (`StreamFeatureBus`, running on GPU 0 VRAM) decodes the video + audio + packet side-data **once** (~20–35s for a 2h 1080p movie) and holds compact raw tracks in RAM/VRAM (and optionally saves to SQLite `detector_evidence` `track` rows).
- Every **Commercial Detector Plugin** reads from this shared bus (or directly from GPU VRAM) and emits standardized `DetectorReport` rows into `detector_evidence`:

| Plugin ID | Role | ComSkip Equivalent & Signals Extracted | Edge Precision |
|---|---|---|---|
| **`ad_fingerprint@2.0.0`** *(Highest Authority!)* | Audio constellation (8 kHz peak pairs) + 2 fps video dHash + Chromaprint index | Beyond ComSkip: exact recognition of previously verified commercials & network promos (even with brightness/color/volume variations!) | **`±0.10 s`** |
| **`ad_black_fade@1.0.0`** | Pure GPU luma/variance black-frame & uniform-frame detector | ComSkip `black_frame` + `uniform_frame` (strict `max_brightness`, `test_brightness`, `non_uniformity` thresholds; distinguishes real fade-to-black from dark movie scenes) | `±0.15 s` |
| **`ad_audio_silence_ch@1.0.0`** | GPU/VRAM PCM silence dips, loudness/crest jumps, **AND AC3/AAC channel-layout (`5.1 ↔ 2.0`) transitions** | ComSkip `silence` + `volume` + `audio_channel_change` (classic US broadcast tell: movies air in 5.1 AC3, local/national ads drop to 2.0 stereo!) | `±0.15 s` |
| **`ad_aspect_cc@1.0.0`** | Dynamic letterbox/pillarbox aspect-ratio shifts + **EIA-608/708 closed-caption / subtitle packet cadence & gap detector** | ComSkip `aspect_ratio` + `cc_detection` (commercials have distinct AR/crop borders and distinct CC reset/gap signatures) | `±0.50 s` |
| **`ad_logo@2.0.0`** | Uses shared versioned GPU logo matcher (`logo_match.cuh` v2 + GPU template learner) | ComSkip `logo_detection` (`logo_present_modifier`, per-corner multi-logo tracking including swapped logos like *Hallmark* ↔ *Countdown to Christmas*, explicit **promo-logo classifier** using audio/cut-rate) | `±1.5–3.0 s` |
| **`ad_scene_cadence@1.0.0`** | High-frequency scene-change rate (`cut_rate_per_min`), flash-cut clusters, color histogram velocity | ComSkip `scene_change` + `cut_scene` (ads average 15–35 cuts/min vs. 5–10 for drama) | `±1.0 s` |
| **`comskip_blocks@1.0.0`** | **ComSkip Block Partitioner & Fuzzy Logic Punish/Reward Scorer** | Partitions the entire movie at every strong **cutpoint** (black frame + silence + scene-change + AR/channel switch + logo edge) into atomic blocks `B_0 .. B_M` and scores each block using ComSkip's multiplicative fuzzy scoring! | `±0.20 s` |

*(The legacy monolithic `ad_gpu_scan@1.0.0` remains available as a selectable legacy plugin for A/B benchmarking in the DB Inspector and regression diffing, then retired from the default profile once the new plugin suite beats it on every truth recording!)*

### 5.3 How ComSkip Block Partitioning & Fuzzy Scoring Works in `comskip_blocks@1.0.0` + `ad_resolver@2.0.0`
1. **Step 1 — Exact Fingerprint Anchoring (Req #8, Highest Authority):**
   - `ad_fingerprint@2.0.0` queries SQLite `commercial_fp_hashes` (audio landmarks + video dHash) and emits `verified_ad_spot` intervals with exact `[start_sec, end_sec]` (`edge_error = 0.10s`, `authority = "verified_fingerprint"`).
   - **Rule:** Any span matching a verified human commercial fingerprint (audio + video agreement above threshold) is **pinned unconditionally** as commercial, and its start/end timestamps become **hard cutpoints** in Step 2!
   - Adjacent verified spots separated by `< 2.0s` (or bridged by a single 15/30s unknown local spot inside a valid break window) form a **Fingerprint-Anchored Break** that immediately rescues breaks missed by logo/fade heuristics AND strips logo-bearing network promos that start/end a break!
   - **Promo Fingerprints (`is_promo = 1`):** Because human-verified cuts include network promos (like Hallmark's *"When Calls the Heart"* promo that carries the Hallmark BUG!), fingerprinting the promo itself solves the #1 *Keller* failure mode automatically on future recordings!
2. **Step 2 — ComSkip Cutpoint Block Partitioning:**
   - Merge all cutpoints (`black_frame`, `deep_silence`, `ch_layout_switch`, `aspect_shift`, `logo_edge`, `verified_fp_edge`) within `±0.4s` into canonical cutpoints `t_0 < t_1 < ... < t_M`, defining atomic blocks `B_i = [t_i, t_{i+1}]`.
   - Snap every cutpoint to the exact black+silence minimum within `±0.5s` (`±1` frame precision).
3. **Step 3 — ComSkip Multiplicative Fuzzy Logic Scoring (Per Block):**
   - Every block `B_i` starts at neutral score `S(B_i) = 1.0`, then multiplies by tunable ComSkip-style factors (stored as versioned JSON profiles in SQLite, inspectable in DB Inspector!):
     - **Spot Duration Prior:** `len(B_i) ∈ {10, 15, 20, 30, 45, 60}s ± 1.5s` → `× 1.6` (strong ad spot signature!); `len(B_i) > 180s` → `× 0.15` (almost certainly show act!).
     - **Logo State:** Logo absent → `× 2.0`; Logo present → `× 0.35` (weakened to `× 0.75` if high cut rate + 2.0 stereo indicates a logo-bearing network promo!).
     - **Audio Channel Layout:** `2.0` during a `5.1` movie → `× 2.8`; loudness jump `> +2.5 dB` or compressed crest factor → `× 1.4`.
     - **Closed Captions:** CC gap / reset signature → `× 1.3`.
     - **Scene-Change Rate & Uniformity:** High cut density (`>18/min`) → `× 1.5`; uniform bright frames / slate → `× 1.4`.
     - **Strict Black+Silence Bounding:** Both edges are black+silence cutpoints → `× 1.35`.
     - **Verified Fingerprint Override:** Overlaps verified commercial fingerprint → **Pinned (`S = 100.0`, `pinned_by = "ad_fingerprint"`)**.
4. **Step 4 — Global Break-Level Dynamic Programming (ComSkip Post-Processing):**
   - Group contiguous ad blocks into candidate breaks subject to global broadcast priors:
     - Valid commercial break length (`min_commercial_break = 45s`, `max_commercial_break = 360s`).
     - Reject isolated short non-ad islands (`< 15s`) trapped between two high-confidence ad blocks (fixes *split-break* bugs where a quiet ad looked like show).
     - Reject isolated short fake breaks (`< 25s`) in the middle of a continuous show act unless backed by a verified fingerprint.
     - **End-Credits Guard:** Don't classify the final 60–120s of a movie as a commercial just because the network BUG dropped (fixes *Keller*'s end-credits false cut!).
     - **Historical Accuracy Weighting:** Weights per detector automatically update from `resolver_decisions WHERE human_verified = 1`.
5. **Step 5 — Auto-Learning Fingerprint Feedback Loop (Req #8):**
   - The instant you confirm/save cuts on the Cut Verification page (`POST /api/groups/{id}/review-cuts`), a background job automatically:
     1. Segments each verified break into individual commercial spots using exact internal cutpoints (black+silence + 10/15/30/45/60s spot cadence),
     2. Extracts & indexes audio constellation + 2 fps video dHash fingerprints into `commercial_fingerprints` + `commercial_fp_hashes` (idempotent, deduplicated!),
     3. Immediately upgrades future scans — zero manual button required.

### 5.4 Cut Verification Page — 60-Second Synchronized Audio Waveform (Req #15)
Right alongside the Cut Verification filmstrip (which covers `~60s`, `-30s .. +30s` around each break start/end):
- **Fast VRAM Audio Envelope Endpoint:** `GET /api/groups/{group_id}/audio-waveform?center_sec=T&window_sec=60&bins=600`
  - Reads audio directly from the VRAM/in-memory `TieredMemoryBuffer` (cached per group on first open — `< 15 ms` response, zero FFmpeg subprocesses!).
  - Returns `min_peak[]`, `max_peak[]`, `rms_db[]`, `silence_mask[]`, `channel_count[]` (`5.1` vs `2.0`), plus overlaid `cutpoints[]` and `fingerprint_hits[]` within `[T-30, T+30]`.
- **Interactive HTML5 `<canvas>` Waveform Strip (Frontend):**
  - Displays stereo/mono amplitude envelope in crisp waveform bars (`600` bins = `0.1s` resolution across `60s`),
  - Color-codes **silence dips** (cyan bands), **5.1 → 2.0 switches** (amber markers), **fingerprint-matched ad spans** (green lock bars), and the **active cut cursor** (draggable red line synced 1:1 with the visual filmstrip and `±0.1s / ±1s` nudge buttons!).
  - Clicking anywhere on the waveform immediately snaps the cut point AND updates the preview frame in `< 50 ms`.

---

## 6. Pillar 4 — Instant UI / Test Bench & Unified VRAM Pipeline Tap Bus (Req #9, #13, #14, #16)

### 6.1 Eliminating 5–30s UI & Test Bench Click Stalls (Req #9)
Audit of where every multi-second UI wait currently comes from — and the exact fix:

| Current Stall (5–80s) | Root Cause Today | V2 Fix (`< 200 ms` target) |
|---|---|---|
| Clicking **Test Plugin Chain / Evaluate** stalls 45–80s | `prepare_bug_hints_for_video()` synchronously runs CPU template learning over 64 frames inside the HTTP request! | Templates live as SQLite BLOBs in `stream_templates` (computed once on GPU in `~2–4s` during scan, loaded into VRAM in `< 5 ms`!). Never run template learning inside a preview click! |
| Clicking **Frame Strip / Cut Nudge** stalls 5–15s | Spawns cold `ffmpeg` seek/decode subprocesses on disk for every nudge or filmstrip scroll | Dedicated **VRAM Decode Session Pool** keeps the active movie's `TieredMemoryBuffer` + NVDEC context warm in VRAM/RAM; frame seeks return JPEG in **`15–40 ms`**! |
| Clicking **Tab 2 Diagnostics / Tab 3 Processing Lab** stalls 5–20s | Re-runs analyses or synchronously decodes 3.5s clips before returning HTTP response | All heavy ops return immediately with a `run_uid` + WebSocket/SSE progress stream; cached DB snapshots & VRAM frames render instantly (`< 80 ms`). |
| Test Bench scrubbing / switching diagnostic view stalls 3–10s | Re-runs the entire GPU plugin chain just to switch from A/B to Heatmap or Bad-Edge view! | **VRAM Tap Ring Buffer** retains uncompressed NV12 frames for **every tap** (`Tap 0 .. Tap N`) after one evaluation; switching `(Tap A, Tap B)` or switching Diagnostic Plugin re-renders on GPU in **`< 15 ms`** with zero re-processing! |

### 6.2 Unified VRAM Pipeline Tap Bus — Test Bench & Mastering (Req #13, #14, #16)
Instead of `PluginChainRunner` overwriting intermediate stages with a single ping-pong buffer, `PluginChainRunner` (V2) attaches a lightweight **`PipelineTapBus`** in GPU VRAM:

```mermaid
flowchart LR
    T0["Tap 0: Source (Raw NV12 + Audio)"] --> S1["Stage 1: deinterlace@7.0.0"]
    S1 --> T1["Tap 1: Post-Deinterlace"]
    T1 --> S2["Stage 2: deblock@1.0.0"]
    S2 --> T2["Tap 2: Post-Deblock"]
    T2 --> S3["Stage 3: color_contrast@1.0.0"]
    S3 --> T3["Tap 3: Post-Color"]
    T3 --> S4["Stage 4: bug_removal@5.0.0"]
    S4 --> T4["Tap 4: Final Output"]

    T0 & T1 & T2 & T3 & T4 --> MUX["Tap Selector (Pick ANY Tap A & Tap B)"]
    MUX --> AB["A/B Split View (Test Bench & Mastering)"]
    MUX --> DIAG["Diagnostic Tap Plugin (GPU Kernel)"]
```

- **In Test Bench Mode (`eval_raw_vram`):**
  - Stores uncompressed NV12 frames for all active taps `Tap 0 .. Tap N` across the clip window in VRAM (a 4s @ 30fps 1080p clip = 120 frames × 3 MB = `360 MB` per tap — our dual P40s have **48 GB VRAM**!).
  - User picks **any `Tap A`** (e.g., `Tap 1: Post-Deinterlace`) and **any `Tap B`** (e.g., `Tap 3: Post-Color`) — both visual A/B split AND audio A/B playback switch instantly (`< 15 ms`)!
- **In Mastering Output Mode (Tab 4, Req #16):**
  - During live encoding (`remaster_tiered_segments`), `PipelineTapBus` snapshots one 960×540 preview slot per active stage every ~0.5s (total `< 15 MB` VRAM!).
  - Mastering Tab UI shows **`Tap A` dropdown** (`Original`, `After deinterlace`, `After deblock`, `After color`, `Final`), **`Tap B` dropdown**, interactive **A/B Split Slider**, and optional **Live Diagnostic Overlay** — using the exact same `<TapCompareViewport />` React component as the Test Bench!

### 6.3 Flexible Pluggable Diagnostic Taps (Req #14)
Diagnostic visualizations move out of hardcoded Python/OpenCV code (`testbench_miner.py`) into **GPU CUDA Diagnostic Tap Plugins** callable on any single tap `T` or pair `(Tap A, Tap B)` at `> 200 fps`:
1. **`diag_diff_heatmap@1.0.0`**: Configurable gain (`1×–16×`) pixel difference `|Tap B - Tap A|` with Y / U / V / RGB channel isolation + exact modified pixel count & bounding highlight.
2. **`diag_bad_edge_comb@1.0.0`**: Real-time Sobel edge + 5-row alternating scanline parity comb overlay (Cyan = clean edges, Red/Magenta = interlaced bad edges) for any tap or side-by-side `(Tap A vs Tap B)` delta!
3. **`diag_color_occupancy@1.0.0`**: GPU-computed **Color Space Occupancy & Scope** — RGB/YUV waveform parade, UV chroma vectorscope (Rec.709 gamut box + legal `[16..235]` broadcast range clipping highlights), and luma/chroma histogram comparing `Tap A` vs `Tap B`.
4. **`diag_block_grid@1.0.0`**: 8×8 MPEG/H.264 macroblock boundary discontinuity heatmap showing blocking energy before/after deblock.
5. **`diag_seam_artifact@1.0.0`**: Boundary discontinuity & temporal flicker detector around any modified ROI (used both visually in Test Bench and quantitatively in BUG regression!).

---

## 7. Pillar 5 — BUG Removal Refactor, Speedup & Decoupled Banner Plugin (Req #2, #17, #18, #19, #20)

### 7.1 Honest Separation: `bug_removal` vs. `banner_removal` (Req #20)
- **Corner/Perimeter Static BUG Removal (`bug_removal@5.0.0`):** Focused strictly on network corner logos & translucent/opaque static watermarks. **Zero banner scanning inside `bug_removal`!**
- **Banner Removal (`banner_removal@0.1.0`, Experimental / Opt-In):** Extracted into its own completely separate `.so` plugin (`category = "banner_removal"`, `default_enabled = false`). Users can explicitly add it in the Lab/Test Bench to iterate on generic banner primitives without ever slowing down or corrupting normal BUG removal!

### 7.2 Eliminating the BUG Removal Speed Bottleneck (`35 fps → 150+ fps`, Req #19)
Profiling `bug_removal_v4.cu` and `logo_detect.py` shows exactly why processing a full movie is painfully slow today:

| Bottleneck Today | Cost | V2 Fix | Expected Speedup |
|---|---|---|---|
| **Per-hint `cudaStreamSynchronize()` inside per-frame loop** (`bug_removal_v4.cu`): up to 5 host syncs × N hints × every frame! | Destroys GPU pipelining; stalls CPU↔GPU `150–400×/sec` (`~35 fps`) | **Single Batched Async Kernel Pipeline:** launch `batched_hint_corr_kernel` across all hints at once, write activation weights to device memory (`d_hint_weights[kMaxHints]`), and gate removal kernels **on-device** — **zero mid-frame host syncs!** | **3×–5× faster** (`>150 fps` on P40!) |
| **60-iteration Jacobi diffusion** on every masked pixel even when temporal propagation already recovered the pixel | High ALU/bandwidth cost per frame | **3-level Multi-Grid Pyramid Diffusion** (8 iters coarse → 6 mid → 6 fine = 20 tiny iters instead of 60 full-res iters) + early-out warp skip for empty tiles | **2.5× faster** spatial fill |
| **64-frame CPU template learning (`logo_detect.py`)** pulls 64 full 1080p frames to CPU, runs CPU Sobel + CPU Telea | **45–80 seconds** per movie! | **GPU CUDA Template Learner (`logo_learn_kernels.cu`):** decodes 64 keyframes directly in NVDEC VRAM, accumulates signed Sobel gradients + temporal median + inverse-alpha `(s, c_y)` on GPU 0, writes compact BLOBs directly to SQLite `stream_templates` | **`45–80s → ~2–4s`** (20× faster!) |
| **Loading `.bin` templates from `/tmp`** on every plugin instantiation | Disk I/O + fragile cache invalidation | `VcHostServicesV2::get_vram_blob()` fetches templates straight from the VRAM Template Cache backed by SQLite `stream_templates` | **Zero disk I/O**, `< 1 ms` startup |

### 7.3 Systematic Regression & Generic-Primitives Discipline (Req #2, #17, #18)
Building on our already-mined **74-clip regression library** (`research/testbench/manifest.json` across 26 movies):
1. **Categorized BUG/Banner Challenge Suite (`tests/test_bug_regression_suite.py`):**
   - **Cat A — Clean Controls** (must modify `0` pixels — zero false positives like *Keller* 700s Christmas tree!).
   - **Cat B — Semi-Transparent Single BUG** (*Hallmark*, *Lifetime*, *Great American*).
   - **Cat C — Low-Contrast / Bright-Background BUG** (*Keller* snow/white coat scene — tests known-BUG temporal hysteresis).
   - **Cat D — Swapped / Dual-Corner BUG** (*Hallmark* + *Countdown to Christmas*).
   - **Cat E — Opaque Multi-Color Corner BUG** (*Boyfriend for Christmas* — tests clone-stamp + seam alignment).
   - **Cat F — Experimental Banners** (1/3 screen, animated slide-in, opaque lower bar — tracked separately under `banner_removal@0.1.0` so we measure honest progress without breaking corner BUG removal!).
2. **Hard Quantitative Pass/Fail Gates per Clip:**
   - Clean controls: `modified_pixels == 0`
   - Outside-mask leakage: `outside_roi_modified_px == 0`
   - BUG residual energy reduction: `>= 75%`
   - Boundary seam discontinuity (`diag_seam_artifact`): `<= threshold`
   - Throughput gate: `>= 120 fps` on Tesla P40 at 1080p!
3. **Rule of Generic Primitives (Req #18):** Every fix must be formulated as a general signal-processing primitive (e.g., *multi-frame known-template hysteresis*, *edge-guided patch fill*, *per-column seam alignment*) and verified across **all 6 categories** — never an `if movie == X` or corner-specific hack.

---

## 8. Phased Implementation Roadmap (Prioritized per Req #4)

Each phase ships end-to-end working software with automated `pytest` verification and zero regressions before starting the next phase.

```mermaid
flowchart TD
    P1["Phase 1: Foundation (SQLite V2 Schema + DB Inspector + ABI V2 & SemVer + Zero-Disk Templates)"]
    P2["Phase 2: Commercial Detection Overhaul (ComSkip Modular Plugins + Fingerprint-First Resolver + 60s Audio Waveform)"]
    P3["Phase 3: Instant UI/Test Bench + Unified VRAM Tap Bus (Arbitrary Tap A/B + Flexible Diagnostic Taps + Mastering A/B)"]
    P4["Phase 4: BUG Removal Speedup (Async GPU >150fps + GPU Template Learner) + Decoupled Banner Plugin + 74-Clip Gate"]

    P1 --> P2
    P2 --> P3
    P3 --> P4
```

### Phase 1 — Database V2, DB Inspector & ABI V2 Foundation
- **Deliverables:**
  1. SQLite V2 migration in `ai-workers/vidclean_ai/db.py`: add `pipeline_runs`, `run_plugin_invocations`, `detector_evidence`, `resolver_decisions`, `stream_templates` (zlib BLOBs), `tap_metrics`.
  2. Migrate `logo_detect.py` & `bug_removal` template storage off `/tmp/*.bin` into `stream_templates` BLOBs + VRAM Template Cache.
  3. Extend `core-cpp/include/vidclean/plugin_abi.h` + `plugin_manager.cpp` to **ABI v2** (video + audio + VRAM blobs + SemVer validator) while keeping all existing ABI v1 `.so` plugins 100% functional.
  4. Build **DB Inspector Engine** (`ai-workers/vidclean_ai/db_inspector.py`), **CLI** (`vidclean-inspect`), **REST API** (`/api/inspect/*`), and **Web UI Inspector Tab**.
- **Acceptance Tests:**
  - `tests/test_db_v2_and_inspector.py` (schema migration, zero `/tmp` template writes, `explain-cut`, `diff-runs`, SemVer rejection of breaking minor-version changes, ABI v1+v2 coexistence).

### Phase 2 — Commercial Detection Overhaul (ComSkip + Fingerprint-First + Audio Waveform)
- **Deliverables:**
  1. Shared single-pass GPU `StreamFeatureBus` adding **AC3/AAC channel-layout transitions (`5.1 ↔ 2.0`)**, **EIA-608/708 closed-caption gaps**, and **uniform/black-frame** precision metrics alongside existing luma/scene/audio/logo signals.
  2. Modular commercial detector plugins (`ad_black_fade@1.0.0`, `ad_audio_silence_ch@1.0.0`, `ad_aspect_cc@1.0.0`, `ad_logo@2.0.0`, `ad_scene_cadence@1.0.0`, `ad_fingerprint@2.0.0`, `comskip_blocks@1.0.0`) — retiring the monolithic built-in scan from the default pipeline (kept as optional legacy plugin for diffing).
  3. **Fingerprint-First `ad_resolver@2.0.0`:** verified A/V commercial & promo fingerprints pin exact edges (`±0.1s`) and rescue breaks unconditionally; ComSkip fuzzy Punish/Reward block solver + global break DP + end-credits guard.
  4. Automatic post-review fingerprint indexing hook on `POST /api/groups/{id}/review-cuts`.
  5. **60s Graphical Audio Waveform** (`GET /api/groups/{id}/audio-waveform` from VRAM + synced interactive `<canvas>` on Cut Verification UI).
- **Acceptance Tests:**
  - Fix all 3 failing fixtures in `tests/test_comdetect_regression.py` (`boyfriend`, `keller`, `mrs_miracle` — **10/10 passing**!).
  - New `tests/test_comskip_and_fingerprint_authority.py` proving: (a) verified fingerprint pins exact edge & rescues a promo-bookended break, (b) `5.1 ↔ 2.0` channel switch and black+silence cutpoints cleanly partition spots, (c) re-resolving purely from DB takes `< 50 ms`.
  - Expand ground-truth suite with additional reviewed movies from `/home/jfloyd/Desktop/`.

### Phase 3 — Instant UI / Test Bench & Unified VRAM Pipeline Tap Bus
- **Deliverables:**
  1. **`PipelineTapBus`** in `core-cpp/src/plugin_manager.cpp` + `gpu_remaster.cpp` retaining uncompressed NV12 video + audio taps (`Tap 0 .. Tap N`) in VRAM for both Test Bench and Mastering live preview.
  2. **Pluggable GPU Diagnostic Tap Plugins:** `diag_diff_heatmap@1.0.0`, `diag_bad_edge_comb@1.0.0`, `diag_color_occupancy@1.0.0` (RGB/YUV parade + vectorscope + histogram), `diag_block_grid@1.0.0`, `diag_seam_artifact@1.0.0`.
  3. **Latency Elimination:** Warm VRAM decode session pool for `< 50 ms` frame/waveform seeks; remove all synchronous template extraction from preview HTTP handlers; async background execution with instant cached UI rendering.
  4. Shared `<TapCompareViewport />` React component deployed to **both Test Bench and Mastering Tab (Tab 4)** with selectable `(Tap A, Tap B)` dropdowns, A/B slider, and selectable Diagnostic Tap overlay.
- **Acceptance Tests:**
  - `tests/test_vram_tap_bus.py` verifying arbitrary `(Tap A, Tap B)` extraction, all 5 GPU diagnostic plugins, and `< 200 ms` tap switching / frame seek latency benchmarks.

### Phase 4 — BUG Removal Performance Refactor & Decoupled Banner Plugin
- **Deliverables:**
  1. Extract `banner_removal@0.1.0` out of `bug_removal` into a standalone experimental `.so` plugin.
  2. Build **GPU CUDA Template Learner** (`core-cpp/cuda/logo_learn_kernels.cu`) reducing template learning from `45–80s` to `~2–4s` with zero disk writes (writes BLOBs directly to SQLite `stream_templates`).
  3. Build **`bug_removal@5.0.0`** (ABI v2): zero per-hint `cudaStreamSynchronize` stalls (batched async correlation + device-side gating), 3-level multi-grid spatial fill, VRAM blob loading — targeting **`>= 150 fps`** at 1080p on P40.
  4. Comprehensive 6-category BUG regression suite (`tests/test_bug_regression_suite.py`) running across our 74-clip library with strict throughput, zero-false-positive, and seam gates.

---

## 9. Key Design Decisions for Your Sign-Off

Before we begin Phase 1, please confirm (or tell me what you'd like adjusted) on three quick architectural choices:

1. **Phase Ordering:** The roadmap prioritizes **Phase 1 (DB V2 + Inspector + ABI V2)** → **Phase 2 (ComSkip Commercial Detection + Fingerprint-First + 60s Waveform)** → **Phase 3 (Instant UI + Arbitrary Tap A/B + Diagnostics + Mastering A/B)** → **Phase 4 (BUG Removal Speedup + Separate Banner Plugin)**. Does this priority order match what you want first?
2. **Legacy `ad_gpu_scan@1.0.0` Retention:** Keeping the old monolithic scanner registered as an optional `legacy` detector plugin lets us run `vidclean-inspect diff-runs` directly against the new ComSkip plugin suite to prove quantitative gains on every movie. Good to keep it selectable until Phase 2 passes all gates?
3. **Fingerprint Trust Policy:** Should commercial fingerprints be learned **strictly from human-verified cuts** (`human_verified = 1`), or also auto-learned at lower confidence from unreviewed cuts? *(Recommendation: **strictly human-verified cuts only** so false cuts can never poison the highest-authority fingerprint database!)*
