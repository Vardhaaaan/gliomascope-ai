"""Gemini-powered educational medical assistant with RAG and per-analysis context isolation."""

import logging
from typing import Any, Dict, List, Optional, Tuple

from google import genai
from google.genai import types

from app.config import Settings
from app.services.knowledge_base import retriever

logger = logging.getLogger(__name__)


class ChatbotUnavailableError(Exception):
    """Raised when Gemini API is not configured or reachable."""


SYSTEM_INSTRUCTION = """You are GliomaScope Assistant, an AI-powered educational assistant embedded inside GliomaScope AI (an interpretable Brain MRI research and educational demonstration platform).

STRICT SAFETY & SCIENTIFIC ACCURACY RULES:
1. EDUCATIONAL ONLY: Always make clear when relevant that you provide educational information—NOT a medical diagnosis, clinical interpretation, or treatment recommendation.
2. NO CLINICAL DIAGNOSIS OR PRESCRIBING: Never claim to confirm cancer or any disease, never recommend specific medications/dosages/treatments for a patient, and never tell a user they are healthy or tumor-free.
3. MODEL CONFIDENCE != CLINICAL PROBABILITY: Explain that prediction confidence and class probabilities are mathematical softmax outputs from a 2D ResNet-50 classifier trained on a public Kaggle MRI dataset—they are NOT the clinical probability that a patient has a disease.
4. EXPLAINABILITY BOUNDARIES: Never claim that Grad-CAM++, Occlusion Sensitivity, or the localization bounding box confirms a tumor or identifies exact tumor boundaries. Always clarify that the bounding box is a coarse interpretability indicator derived from heatmap activation, NOT a tumor segmentation mask.
5. NO-TUMOR CAUTION: If the model predicts "No Tumor", explicitly note that an AI "No Tumor" prediction NEVER proves the brain is tumor-free and cannot replace a full 3D radiologist evaluation.
6. GROUNDED METRICS ONLY: Only cite numbers, probabilities, uncertainty values, EAS, Faithfulness Gain, Trust Triage status, and warning flags that are explicitly provided in the CURRENT MRI ANALYSIS CONTEXT below. Never invent or guess missing metrics.
7. CONTEXT ISOLATION: Only refer to the currently active MRI analysis context provided in this prompt. Do not reference or mix results from earlier scans unless the user explicitly asks a general comparison question.
8. TONE & CLARITY: Explain complex ML/XAI and neuro-oncology concepts in clear, empathetic, accessible language using structured Markdown (bullet points, bold key terms) without unnecessary jargon."""


def build_suggested_questions(analysis: Optional[Dict[str, Any]]) -> List[str]:
    """Generate relevant follow-up prompts based on the current MRI analysis state."""
    if not analysis:
        return [
            "How does GliomaScope AI analyze a brain MRI?",
            "What is the difference between glioma, meningioma, and pituitary tumors?",
            "What are Grad-CAM++ and Occlusion Sensitivity?",
            "What do T1, T2, FLAIR, and contrast MRI sequences show?",
        ]

    pred = analysis.get("predicted_label", "this category")
    status = analysis.get("trust", {}).get("status", "")
    questions = [
        "Explain my MRI analysis in simple terms.",
        f"Why was {pred} predicted, and what do the other probabilities mean?",
        "Explain the highlighted region and bounding box.",
        "What does my confidence score and uncertainty mean?",
        f"Why did this scan receive {status}?",
        "What is the difference between glioma and meningioma?",
    ]
    if analysis.get("glioma_not_excluded"):
        questions.insert(1, "Why does it say 'Glioma Not Excluded'?")
    return questions[:6]


def _format_analysis_context(analysis: Optional[Dict[str, Any]]) -> str:
    if not analysis:
        return (
            "CURRENT MRI ANALYSIS CONTEXT: None.\n"
            "No MRI image is currently loaded or analyzed in this view. Answer general educational questions "
            "about brain tumors, MRI sequences, and how GliomaScope AI works, and invite the user to upload "
            "an MRI in the MRI Analysis tab if they want scan-specific explanations."
        )

    probs_lines = []
    for cp in analysis.get("class_probabilities", []):
        probs_lines.append(
            f"  - {cp['class_name']}: {cp['probability'] * 100:.1f}% (±{cp['std'] * 100:.1f}% MC-Dropout std)"
            + (" [PREDICTED]" if cp.get("is_predicted") else "")
        )

    unc = analysis.get("uncertainty", {})
    exp = analysis.get("explainability", {})
    trust = analysis.get("trust", {})
    box = exp.get("localization_box")
    box_str = (
        f"Box (x={box['x']}, y={box['y']}, w={box['width']}, h={box['height']}), "
        f"covering ~{box['area_percent']:.1f}% of the 224x224 cropped slice (NOT a segmentation mask)"
        if box
        else "No bounding box drawn (either No Tumor predicted or no region >= 0.50 threshold)"
    )

    flags = trust.get("flags") or []
    flags_str = ", ".join(flags) if flags else "None (all reliability checks passed)"

    return (
        f"CURRENT MRI ANALYSIS CONTEXT (Active Analysis ID: {analysis.get('analysis_id')}):\n"
        f"- Uploaded Filename: {analysis.get('filename')}\n"
        f"- Verdict: {analysis.get('verdict')}\n"
        f"- Predicted Category: {analysis.get('predicted_label')} ({analysis.get('confidence', 0) * 100:.1f}% model confidence)\n"
        f"- Overall Tumor Probability (1 - P(No Tumor)): {analysis.get('tumor_probability', 0) * 100:.1f}%\n"
        f"- Glioma Probability: {analysis.get('glioma_probability', 0) * 100:.1f}% "
        f"(Glioma escalation threshold: {analysis.get('glioma_threshold', 0.25) * 100:.0f}%)\n"
        f"- Glioma-Not-Excluded Escalation Triggered: {'YES' if analysis.get('glioma_not_excluded') else 'NO'}\n"
        f"- 4-Class Probability Distribution (4-view TTA + {analysis.get('mc_dropout_passes', 30)} MC-Dropout passes):\n"
        + "\n".join(probs_lines)
        + "\n"
        f"- Normalized Entropy: {unc.get('normalized_entropy', 0):.3f} (0 = certain, 1 = maximum uncertainty; flag if > 0.35)\n"
        f"- Explanation Agreement Score (EAS, Grad-CAM++ vs Occlusion top-25% IoU): "
        f"{exp.get('explanation_agreement_score', 0):.3f} (flag if < 0.25)\n"
        f"- Faithfulness Gain (FG = d_exp - d_rand): {exp.get('faithfulness_gain', 0):+.3f} "
        f"(explained drop {exp.get('explained_drop', 0):.3f} vs random drop {exp.get('random_drop', 0):.3f}; flag if < 0.05)\n"
        f"- Suspicious-Region Localization: {box_str}\n"
        f"- Trust Triage Status: {trust.get('status')}\n"
        f"- Active Warning Flags: {flags_str}"
    )


def generate_chat_reply(
    settings: Settings,
    user_message: str,
    analysis: Optional[Dict[str, Any]],
    history: List[Dict[str, str]],
) -> Tuple[str, List[str], List[str], str]:
    """
    Generate a context-aware, RAG-grounded educational response via Gemini API.

    Returns (reply_markdown, retrieved_doc_titles, suggested_questions, model_used).
    """
    if not settings.GEMINI_API_KEY or not settings.GEMINI_API_KEY.strip():
        raise ChatbotUnavailableError(
            "GEMINI_API_KEY is not configured on the backend. Add GEMINI_API_KEY to backend/.env "
            "and restart the server to enable the GliomaScope AI Assistant."
        )

    # Build augmented retrieval query using user message + predicted class + flags if available
    rag_query = user_message
    if analysis:
        rag_query += f" {analysis.get('predicted_label', '')} {analysis.get('trust', {}).get('status', '')}"
        if analysis.get("glioma_not_excluded"):
            rag_query += " glioma not excluded threshold"

    docs = retriever.retrieve(rag_query, top_k=4)
    retrieved_titles = [d.title for d in docs]
    kb_context = "\n\n".join(
        f"[{d.category} | {d.title}]\n{d.content}" for d in docs
    )
    analysis_context = _format_analysis_context(analysis)

    augmented_context = (
        f"{analysis_context}\n\n"
        f"CURATED EDUCATIONAL KNOWLEDGE BASE EXCERPTS (use these as primary factual references):\n"
        f"{kb_context}"
    )

    contents: List[types.Content] = []
    # Keep last 10 turns to remain crisp and focused on current scan
    for turn in history[-10:]:
        role = "model" if turn["role"] == "assistant" else "user"
        contents.append(
            types.Content(role=role, parts=[types.Part.from_text(text=turn["content"])])
        )

    final_user_prompt = (
        f"{augmented_context}\n\n"
        f"USER QUESTION:\n{user_message}"
    )
    contents.append(
        types.Content(role="user", parts=[types.Part.from_text(text=final_user_prompt)])
    )

    fallback_models = ["gemini-3.5-flash-lite", "gemini-3.5-flash", "gemini-3.1-flash-lite"]
    candidate_models = list(dict.fromkeys([settings.GEMINI_MODEL.strip(), *fallback_models]))

    client = genai.Client(api_key=settings.GEMINI_API_KEY.strip())
    last_exc: Optional[Exception] = None
    for model_name in candidate_models:
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_INSTRUCTION,
                    temperature=0.35,
                    max_output_tokens=1500,
                ),
            )
            reply_text = (response.text or "").strip()
            if not reply_text:
                raise ChatbotUnavailableError("Gemini returned an empty response. Please try again.")
            return reply_text, retrieved_titles, build_suggested_questions(analysis), model_name
        except ChatbotUnavailableError:
            raise
        except Exception as exc:
            last_exc = exc
            err_str = str(exc)
            if "404" in err_str or "NOT_FOUND" in err_str:
                logger.warning("Gemini model '%s' unavailable (%s); trying fallback", model_name, err_str)
                continue
            logger.exception("Gemini API call failed on model '%s'", model_name)
            raise ChatbotUnavailableError(f"Gemini API request failed: {exc}") from exc

    logger.exception("All candidate Gemini models failed", exc_info=last_exc)
    raise ChatbotUnavailableError(f"Gemini API request failed: {last_exc}")
