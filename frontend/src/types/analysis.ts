export type NavSection =
  | 'overview'
  | 'analyze'
  | 'results'
  | 'xai'
  | 'trust'
  | 'assistant'
  | 'history'
  | 'about';

export interface ClassProbability {
  class_key: string;
  class_name: string;
  probability: number;
  std: number;
  is_predicted: boolean;
  is_glioma: boolean;
}

export interface UncertaintyMetrics {
  normalized_entropy: number;
  predicted_class_std: number;
  mean_std_across_classes: number;
}

export interface LocalizationBox {
  x: number;
  y: number;
  width: number;
  height: number;
  area_percent: number;
}

export interface ExplainabilityMetrics {
  explanation_agreement_score: number;
  faithfulness_gain: number;
  explained_drop: number;
  random_drop: number;
  localization_box: LocalizationBox | null;
  localization_note: string;
}

export interface TrustInfo {
  status: 'HIGH TRUST' | 'REVIEW SUGGESTED' | 'EXPERT REVIEW REQUIRED' | string;
  color: 'green' | 'orange' | 'red' | string;
  flags: string[];
  thresholds: {
    min_confidence: number;
    max_entropy: number;
    min_eas: number;
    min_faithfulness_gain: number;
    glioma_escalation_threshold: number;
  };
}

export interface AnalysisImages {
  original_mri: string;
  cropped_mri: string;
  gradcam_heatmap: string;
  gradcam_overlay: string;
  occlusion_heatmap: string;
  occlusion_overlay: string;
  localization_overlay: string;
  thumbnail: string;
}

export interface AnalysisResult {
  analysis_id: string;
  session_id: string;
  filename: string;
  created_at: string;
  device_used: string;
  inference_time_ms: number;
  predicted_class: string;
  predicted_label: string;
  verdict: string;
  confidence: number;
  tumor_probability: number;
  glioma_probability: number;
  glioma_threshold: number;
  glioma_not_excluded: boolean;
  mc_dropout_passes: number;
  class_probabilities: ClassProbability[];
  uncertainty: UncertaintyMetrics;
  explainability: ExplainabilityMetrics;
  trust: TrustInfo;
  images: AnalysisImages;
  suggested_questions: string[];
  disclaimer: string;
}

export interface HistoryItem {
  analysis_id: string;
  filename: string;
  created_at: string;
  predicted_class: string;
  predicted_label: string;
  verdict: string;
  confidence: number;
  glioma_probability: number;
  glioma_not_excluded: boolean;
  trust_status: string;
  trust_color: string;
  thumbnail: string;
}

export interface ChatTurn {
  role: 'user' | 'assistant';
  content: string;
  retrieved_topics?: string[];
  timestamp?: string;
}

export interface ChatResponse {
  reply: string;
  analysis_id: string | null;
  retrieved_topics: string[];
  suggested_questions: string[];
  model_used: string;
}

export interface HealthResponse {
  status: string;
  app_name: string;
  version: string;
  model_loaded: boolean;
  checkpoint_path: string;
  checkpoint_exists: boolean;
  load_error: string | null;
  device: string;
  gemini_configured: boolean;
  gemini_model: string;
  mc_dropout_passes: number;
  glioma_threshold: number;
  classes: string[];
  colab_export_instructions: string;
}
