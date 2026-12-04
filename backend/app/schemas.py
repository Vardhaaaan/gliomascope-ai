"""Pydantic schemas for GliomaScope AI REST API."""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class ClassProbability(BaseModel):
    class_key: str
    class_name: str
    probability: float
    std: float
    is_predicted: bool
    is_glioma: bool


class UncertaintyMetrics(BaseModel):
    normalized_entropy: float
    predicted_class_std: float
    mean_std_across_classes: float


class LocalizationBox(BaseModel):
    x: int
    y: int
    width: int
    height: int
    area_percent: float


class ExplainabilityMetrics(BaseModel):
    explanation_agreement_score: float
    faithfulness_gain: float
    explained_drop: float
    random_drop: float
    localization_box: Optional[LocalizationBox] = None
    localization_note: str


class TrustInfo(BaseModel):
    status: str
    color: str
    flags: List[str]
    thresholds: Dict[str, float]


class AnalysisImages(BaseModel):
    original_mri: str
    cropped_mri: str
    gradcam_heatmap: str
    gradcam_overlay: str
    occlusion_heatmap: str
    occlusion_overlay: str
    localization_overlay: str
    thumbnail: str


class AnalysisResult(BaseModel):
    analysis_id: str
    session_id: str
    filename: str
    created_at: str
    device_used: str
    inference_time_ms: int
    predicted_class: str
    predicted_label: str
    verdict: str
    confidence: float
    tumor_probability: float
    glioma_probability: float
    glioma_threshold: float
    glioma_not_excluded: bool
    mc_dropout_passes: int
    class_probabilities: List[ClassProbability]
    uncertainty: UncertaintyMetrics
    explainability: ExplainabilityMetrics
    trust: TrustInfo
    images: AnalysisImages
    suggested_questions: List[str]
    disclaimer: str


class HistoryItem(BaseModel):
    analysis_id: str
    filename: str
    created_at: str
    predicted_class: str
    predicted_label: str
    verdict: str
    confidence: float
    glioma_probability: float
    glioma_not_excluded: bool
    trust_status: str
    trust_color: str
    thumbnail: str


class HistoryResponse(BaseModel):
    session_id: str
    items: List[HistoryItem]


class ChatTurn(BaseModel):
    role: str = Field(..., pattern="^(user|assistant)$")
    content: str


class ChatRequest(BaseModel):
    session_id: str = Field(..., min_length=1, max_length=128)
    message: str = Field(..., min_length=1, max_length=4000)
    analysis_id: Optional[str] = None
    history: List[ChatTurn] = Field(default_factory=list)


class ChatResponse(BaseModel):
    reply: str
    analysis_id: Optional[str] = None
    retrieved_topics: List[str]
    suggested_questions: List[str]
    model_used: str


class HealthResponse(BaseModel):
    status: str
    app_name: str
    version: str
    model_loaded: bool
    checkpoint_path: str
    checkpoint_exists: bool
    load_error: Optional[str] = None
    device: str
    gemini_configured: bool
    gemini_model: str
    mc_dropout_passes: int
    glioma_threshold: float
    classes: List[str]
    colab_export_instructions: str
