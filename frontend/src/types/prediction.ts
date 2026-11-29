export interface CheckpointInfo {
  id: string;
  name: string;
  relative_path: string;
  size_bytes: number;
}

export interface HealthResponse {
  status: string;
  architecture: string;
  checkpoint_name: string;
  checkpoint_relative_path: string;
  model_version: string;
  epoch: number | null;
  num_classes: number;
  input_dimensions: [number, number];
  preprocessing: string;
  device: string;
  gradcam_supported: boolean;
  available_checkpoints: CheckpointInfo[];
}

export interface ClassProbability {
  class_id: number;
  label: string;
  description: string;
  probability: number;
}

export interface PredictionResponse {
  predicted_class: number;
  predicted_label: string;
  severity_description: string;
  confidence: number;
  probabilities: ClassProbability[];
  model_architecture: string;
  model_version: string;
  checkpoint_name: string;
  checkpoint_epoch: number | null;
  input_dimensions: [number, number];
  original_dimensions: [number, number];
  preprocessing: string;
  device: string;
  inference_time_ms: number;
  timestamp: string;
  gradcam_available: boolean;
  preprocessed_image: string | null;
  gradcam_heatmap: string | null;
  gradcam_alpha_heatmap: string | null;
  gradcam_overlay: string | null;
}

export interface AnalysisSessionData {
  prediction: PredictionResponse;
  originalImageDataUrl: string;
  fileName: string;
  fileSizeBytes: number;
}
