export interface GpuTelemetry {
  index: number;
  name: string;
  vram_used_mb: number;
  vram_total_mb: number;
  utilization_pct: number;
  temp_c: number;
  live: boolean;
}

export interface RestorationPreset {
  name: string;
  description: string;
  ffmpeg_vf: string;
  p40_vapoursynth_chain: string;
}

export interface SystemStatus {
  service: string;
  version: string;
  runtime_mode: string;
  ollama_host: string;
  ollama_online: boolean;
  vlm_fast_model: string;
  vlm_heavy_model: string;
  gpus: GpuTelemetry[];
  restoration_presets: Record<string, RestorationPreset>;
}

export interface GroupSummary {
  group_id: string;
  title: string;
  status: string;
  version_count: number;
  pending_difficult_judgments: number;
  total_difficult_judgments: number;
  lipsync_passed: boolean;
  max_lipsync_offset_ms: number;
  master_quality: number;
  lossless_packet_pct: number;
  signed_off: boolean;
}

export interface DefectEvent {
  type: string;
  start_sec: number;
  end_sec: number;
  severity: number;
  region: string;
  details: string;
  thumbnail?: string;
}

export interface CommercialInterval {
  id: string;
  start_sec: number;
  end_sec: number;
  duration_sec: number;
  confidence: number;
  is_difficult_judgment: boolean;
  requires_smart_cut_boundary: boolean;
  nearest_kf_dist_end_sec: number;
}

export interface VersionData {
  version_id: string;
  label: string;
  filename: string;
  path: string;
  stream: {
    video_codec: string;
    width: number;
    height: number;
    fps: number;
    video_bitrate: number;
    audio_codec: string;
    audio_channels: number;
    duration_sec: number;
    avg_gop_sec: number;
    max_gop_sec: number;
    bitstream_decode_errors: number;
  };
  deinterlace: {
    classification: string;
    mean_comb_score: number;
    p95_comb_score: number;
    mean_block_score: number;
    recommended_preset: string;
    explanation: string;
  };
  quality: {
    overall_score: number;
    integrity_score: number;
    compression_score: number;
    deinterlace_score: number;
    bug_cleanliness_score: number;
    baked_dropout_count: number;
    freeze_event_count: number;
    transient_banner_count: number;
    banner_duration_sec: number;
  };
  static_bugs: Array<{
    corner: string;
    persistence_ratio: number;
    intrusiveness_score: number;
  }>;
  defects: DefectEvent[];
  program_boundaries?: {
    program_start_sec: number;
    program_end_sec: number;
    lead_in_trim?: { start_sec: number; end_sec: number; duration_sec: number; reason: string } | null;
    post_roll_trim?: { start_sec: number; end_sec: number; duration_sec: number; reason: string } | null;
  };
  commercials: CommercialInterval[];
  show_segments: Array<{
    act: number;
    start_sec: number;
    end_sec: number;
    duration_sec: number;
  }>;
}

export interface DifficultJudgment {
  id: string;
  category: string;
  timestamp_sec: number;
  end_sec: number;
  severity: string;
  title: string;
  reasoning: string;
  engine: string;
  confidence: number;
  status: string;
  recommended_action: string;
  version_id?: string;
  version_label?: string;
  thumbnail?: string;
  compare_thumbnail?: string;
  base_label?: string;
  donor_label?: string;
  nudge_sec?: number;
  reviewer_note?: string;
}

export interface LipSyncCheckpoint {
  checkpoint_id: string;
  timestamp_sec: number;
  reason: string;
  offset_ms: number;
  confidence: number;
  passed: boolean;
  clip_filename?: string;
}

export interface GroupState {
  group_id: string;
  title: string;
  status: string;
  ollama_online: boolean;
  compute_backend: string;
  versions: VersionData[];
  splice_plan: {
    single_file_mode?: boolean;
    allowed_operations?: string[];
    base_version_id: string;
    base_label: string;
    projected_master_score: number;
    version_rankings: Array<{
      version_id: string;
      label: string;
      rank_score: number;
      overall_quality: number;
      integrity_score: number;
      compression_score: number;
      deinterlace_score: number;
      bug_cleanliness_score: number;
      deinterlace_class: string;
      baked_dropouts: number;
      freezes: number;
      transient_banners: number;
      completeness_ratio: number;
    }>;
    alignments: Array<{
      version_id: string;
      label: string;
      aligned: boolean;
      offset_sec: number;
      similarity_pct: number;
      lossless_splice_compatible: boolean;
    }>;
    mismatched_versions?: Array<{
      version_id: string;
      label: string;
      path: string;
      similarity_pct: number;
      mean_hamming: number;
      reason: string;
    }>;
    rescue_splices: Array<{
      id: string;
      show_start: number;
      show_end: number;
      donor_version_id: string;
      donor_label: string;
      reason: string;
      defect_replaced: string;
    }>;
    edl: {
      mode: string;
      segments: Array<{
        version_id: string;
        version_label: string;
        start_sec: number;
        end_sec: number;
        show_start: number;
        show_end: number;
        label: string;
        is_rescue_splice: boolean;
      }>;
    };
  };
  difficult_judgments: DifficultJudgment[];
  lossless_master: {
    path: string;
    assembly_report: {
      mode: string;
      total_video_packets_copied: number;
      total_video_packets_reencoded: number;
      lossless_packet_pct: number;
      max_cumulative_av_drift_ms: number;
      final_av_drift_ms: number;
      output_duration_sec: number;
    };
    quality: VersionData['quality'];
    deinterlace: VersionData['deinterlace'];
    defects: DefectEvent[];
    cut_boundaries_sec: number[];
  };
  lipsync_proof: {
    engine: string;
    threshold_ms: number;
    overall_passed: boolean;
    max_abs_offset_ms: number;
    mean_offset_ms: number;
    checkpoint_count: number;
    failed_checkpoints: string[];
    checkpoints: LipSyncCheckpoint[];
  };
  restoration: {
    preset_key: string;
    preset_name: string;
    p40_chain: string;
    vapoursynth_p40_script: string;
    target_version: string;
    before: {
      overall_score: number;
      deinterlace_score: number;
      compression_score: number;
      mean_comb_score: number;
      mean_block_score: number;
      classification: string;
    };
    after: {
      overall_score: number;
      deinterlace_score: number;
      compression_score: number;
      mean_comb_score: number;
      mean_block_score: number;
      classification: string;
    };
    comb_reduction_pct: number;
    block_reduction_pct: number;
    ab_previews: Array<{
      timestamp_sec: number;
      before_img: string;
      after_img: string;
    }>;
  } | null;
  signoff: {
    signed_off: boolean;
    action: string | null;
    quarantined_files: string[];
    timestamp: string | null;
  };
  assembly_mode?: string;
  current_stage?: string;
  progress_pct?: number;
  last_error?: string | null;
  live_telemetry?: {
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
    updated_at: number;
  } | null;
  processing_runs?: Array<{
    run_id: number;
    stage: string;
    target_ref: string;
    action_summary: string;
    status: string;
    resumed_from_cache: boolean;
    started_at: string;
    finished_at: string | null;
    duration_sec: number | null;
    metrics: Record<string, unknown> | null;
    error_text: string | null;
  }>;
}

export interface FsBrowseResult {
  current_path: string;
  parent_path: string | null;
  bookmarks: Array<{ label: string; path: string }>;
  directories: Array<{ name: string; path: string }>;
  files: Array<{ name: string; path: string; size_bytes: number; ext: string }>;
}

export interface SetValidationFile {
  path: string;
  filename: string;
  status: 'match' | 'mismatch' | 'invalid';
  match_type?: 'full_match' | 'partial_match' | 'mismatch' | 'invalid';
  in_set: boolean;
  similarity_pct: number;
  mean_hamming: number;
  inlier_ratio?: number;
  matched_offset_sec?: number;
  coverage_pct?: number;
  duration_sec: number;
  resolution: string;
  codec: string;
  reason: string;
}

export interface SetValidationResult {
  all_matched: boolean;
  matched_count: number;
  partial_count?: number;
  mismatched_count: number;
  files: SetValidationFile[];
  summary: string;
}
