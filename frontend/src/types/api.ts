export type Verdict = "Likely Real" | "Likely AI-Generated/Manipulated" | "Uncertain";

export interface HealthResponse {
  status: string;
  app: string;
  timestamp: string;
}

export interface VersionResponse {
  name: string;
  version: string;
  model_version: string;
}

export interface ModelInfoResponse {
  model_version: string;
  model_path: string;
  model_loaded: boolean;
  grad_cam_supported: boolean;
  supported_extensions: string[];
  max_upload_size_bytes: number;
}

export interface ImageMetadata {
  filename: string;
  content_type: string;
  width: number;
  height: number;
  file_size: number;
}

export interface AnalysisResponse {
  analysis_id: string;
  verdict: Verdict;
  confidence: number;
  model_probability_fake: number | null;
  uncertainty_band: [number, number];
  metadata: ImageMetadata;
  artifacts: {
    face_preview_url: string | null;
    frequency_visualization_url: string | null;
    grad_cam_url: string | null;
  };
  model_version: string;
  model_loaded: boolean;
  used_trained_model: boolean;
  detector_name: string | null;
  face_bbox: [number, number, number, number] | null;
  frequency_stats: Record<string, number>;
  limitation_notice: string;
  explanation_notice: string;
  analysis_timestamp: string;
}

export interface AnalysisHistoryItem {
  analysis_id: string;
  filename: string;
  verdict: Verdict;
  confidence: number;
  model_version: string;
  analysis_timestamp: string;
  face_detected: boolean;
}

export interface FeedbackPayload {
  analysis_id: string;
  label: "correct" | "incorrect" | "uncertain";
  notes?: string;
  consent_to_retrain: boolean;
  provenance?: string;
}

