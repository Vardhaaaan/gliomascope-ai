"""Curated educational medical & explainable-AI knowledge base with lightweight RAG retrieval."""

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import List


@dataclass(frozen=True)
class KnowledgeDocument:
    doc_id: str
    title: str
    category: str
    tags: List[str]
    content: str


KNOWLEDGE_DOCS: List[KnowledgeDocument] = [
    KnowledgeDocument(
        doc_id="glioma_overview",
        title="Glioma: Educational Overview",
        category="Brain Tumors",
        tags=["glioma", "astrocytoma", "glioblastoma", "oligodendroglioma", "glial", "tumor"],
        content=(
            "Gliomas are tumors that arise from glial cells, the supportive cells of the central nervous system "
            "(including astrocytes, oligodendrocytes, and ependymal cells). Unlike extra-axial tumors that grow outside "
            "brain tissue, gliomas are typically intra-axial, meaning they develop within the brain parenchyma itself and "
            "can have infiltrative borders. Under World Health Organization (WHO) CNS classification, gliomas span lower-grade "
            "to higher-grade forms (such as glioblastoma) based on histopathology and molecular markers like IDH mutation and "
            "1p/19q codeletion. On MRI, gliomas may show variable T2/FLAIR signal hyperintensity, surrounding edema, mass effect, "
            "or heterogeneous contrast enhancement. General clinical management concepts—determined strictly by neuro-oncology "
            "specialists—may involve maximal safe surgical resection or biopsy, radiation therapy, and systemic therapies."
        ),
    ),
    KnowledgeDocument(
        doc_id="meningioma_overview",
        title="Meningioma: Educational Overview",
        category="Brain Tumors",
        tags=["meningioma", "meninges", "dura", "extra-axial", "benign", "tumor"],
        content=(
            "Meningiomas develop from the meninges, the protective membranous layers covering the brain and spinal cord. "
            "They are extra-axial tumors—located outside the brain tissue itself—and are often slow-growing and benign "
            "(WHO Grade 1), though atypical (Grade 2) and anaplastic (Grade 3) variants occur. On contrast-enhanced MRI, "
            "meningiomas frequently appear as well-circumscribed, dural-based masses that enhance brightly and sometimes show "
            "a 'dural tail'. Because certain 2D MRI slices can make an adjacent tumor or mass effect look visually similar "
            "to an intra-axial lesion, classifiers can occasionally confuse meningiomas and gliomas—which is why GliomaScope AI "
            "includes a glioma-sensitive escalation threshold. General management ranges from active MRI surveillance for small, "
            "asymptomatic lesions to surgery or stereotactic radiosurgery."
        ),
    ),
    KnowledgeDocument(
        doc_id="pituitary_overview",
        title="Pituitary Tumors: Educational Overview",
        category="Brain Tumors",
        tags=["pituitary", "adenoma", "sella", "hormone", "optic", "chiasm"],
        content=(
            "Pituitary tumors—most commonly benign pituitary adenomas—originate in the pituitary gland inside the sella turcica "
            "at the base of the brain. They are typically categorized by size (microadenomas < 10 mm, macroadenomas >= 10 mm) and "
            "hormonal activity (functioning vs non-functioning). Because the pituitary sits just beneath the optic chiasm, larger "
            "tumors can compress visual pathways or alter endocrine hormone balance. Dedicated sellar MRI protocols (thin-slice T1 "
            "before and after contrast) are typically used by radiologists to evaluate them. General treatment concepts depend on "
            "tumor type and symptoms and may include medical therapy (e.g., for prolactinomas), endoscopic transsphenoidal surgery, "
            "or focused radiotherapy."
        ),
    ),
    KnowledgeDocument(
        doc_id="notumor_interpretation",
        title="Interpreting a 'No Tumor Detected' AI Result",
        category="Clinical Safety",
        tags=["notumor", "no tumor", "normal", "negative", "false negative", "screening"],
        content=(
            "A 'No Tumor' output in GliomaScope AI means the ResNet-50 classifier assigned its highest probability to the "
            "non-tumor category from the four classes it was trained on (Glioma, Meningioma, No Tumor, Pituitary). It NEVER "
            "serves as proof that a patient is tumor-free or healthy. A 2D slice classifier only evaluates the single uploaded image "
            "and cannot inspect the full 3D MRI volume, detect non-tumor neurological conditions (such as stroke, demyelination, "
            "vascular anomalies, or infection), or rule out small or atypical lesions outside its training distribution. "
            "Always have full multi-sequence MRI studies interpreted by a board-certified neuroradiologist."
        ),
    ),
    KnowledgeDocument(
        doc_id="mri_sequences",
        title="Brain MRI & Common Imaging Sequences",
        category="Medical Imaging",
        tags=["mri", "t1", "t2", "flair", "dwi", "contrast", "gadolinium", "sequences", "scan"],
        content=(
            "Magnetic Resonance Imaging (MRI) uses strong magnetic fields and radiofrequency pulses—without ionizing radiation—to "
            "produce detailed soft-tissue views of the brain. Radiologists review multiple complementary sequences together:\n"
            "- T1-weighted (T1): Highlights anatomical structure; fat is bright and cerebrospinal fluid (CSF) is dark.\n"
            "- T1 with Contrast (T1+C / Gadolinium): Reveals areas where the blood-brain barrier is disrupted or vascularity is high.\n"
            "- T2-weighted (T2): Highlights fluid and edema as bright signal, helping show tissue swelling or cystic areas.\n"
            "- FLAIR (Fluid-Attenuated Inversion Recovery): Suppresses normal CSF signal so periventricular and cortical lesions/edema stand out.\n"
            "- DWI (Diffusion-Weighted Imaging): Measures water molecule motion, useful for assessing cellularity, abscesses, or acute ischemia."
        ),
    ),
    KnowledgeDocument(
        doc_id="medical_terminology",
        title="Common Neuro-Oncology & MRI Terminology",
        category="Terminology",
        tags=["edema", "enhancement", "mass effect", "biopsy", "resection", "grading", "terminology"],
        content=(
            "Key terms frequently encountered in brain MRI discussions include:\n"
            "- Peritumoral Edema: Fluid accumulation in brain tissue surrounding a lesion.\n"
            "- Contrast Enhancement: Brightening on T1+C MRI where contrast agent accumulates due to blood-brain barrier breakdown.\n"
            "- Mass Effect: Pressure or displacement exerted on adjacent brain structures by a lesion or swelling.\n"
            "- Biopsy vs Resection: A biopsy removes a small tissue sample for pathology diagnosis, while resection aims to remove as much of a lesion safely as possible.\n"
            "- Histopathology & Molecular Grading: Laboratory analysis of tissue and genetic markers used by pathologists to establish a definitive diagnosis."
        ),
    ),
    KnowledgeDocument(
        doc_id="model_and_confidence",
        title="GliomaScope AI Architecture, TTA, & Confidence Interpretation",
        category="AI Methodology",
        tags=["resnet", "confidence", "probability", "tta", "threshold", "glioma not excluded", "cropbrain"],
        content=(
            "GliomaScope AI uses a ResNet-50 convolutional backbone adapted with a two-layer dropout classification head across "
            "four classes: Glioma, Meningioma, No Tumor, and Pituitary. Uploaded images first pass through CropBrain (removing dark "
            "background borders and squaring the brain region) and 224x224 ImageNet normalization. At inference, Test-Time Augmentation "
            "(TTA) evaluates 4 views (original, horizontal flip, and two small spatial shifts) to prevent single-view artifacts.\n"
            "CRITICAL DISTINCTION: Model confidence is a mathematical softmax score reflecting how strongly the image matches patterns "
            "in the training dataset. It is NOT the clinical probability that a patient has a disease. Additionally, if another class "
            "wins but Glioma probability is >= 25% (0.25), GliomaScope triggers 'GLIOMA NOT EXCLUDED' and escalates to EXPERT REVIEW REQUIRED."
        ),
    ),
    KnowledgeDocument(
        doc_id="mc_dropout_uncertainty",
        title="Monte Carlo Dropout & Normalized Entropy (Uncertainty)",
        category="AI Methodology",
        tags=["uncertainty", "monte carlo", "dropout", "entropy", "std", "reliable", "variance"],
        content=(
            "Standard neural networks output a single point prediction without revealing hesitation. GliomaScope AI keeps its Dropout "
            "(p=0.4) layers active during inference and runs 30 stochastic forward passes (Monte Carlo Dropout) across the 4 TTA views.\n"
            "- Class Standard Deviation (±std): Measures how much each class probability fluctuates across the 30 passes.\n"
            "- Normalized Entropy (0 to 1): Summarizes overall uncertainty across all 4 classes. Near 0 means the model is sharply "
            "concentrated on one class; near 1 means probabilities are spread evenly across classes. Entropy > 0.35 raises a 'high uncertainty' trust flag."
        ),
    ),
    KnowledgeDocument(
        doc_id="gradcam_pp",
        title="Grad-CAM++ Explainability Heatmaps",
        category="Explainable AI",
        tags=["grad-cam", "gradcam", "heatmap", "highlighted", "red", "gradient", "attention"],
        content=(
            "Grad-CAM++ (Gradient-weighted Class Activation Mapping Plus Plus) inspects the final 7x7 convolutional feature maps of "
            "ResNet-50 and uses first-, second-, and third-order gradients to weight which spatial regions positively influenced the "
            "predicted class score. Warmer colors (red/yellow) mark regions with stronger positive influence on the AI prediction, while "
            "cooler colors (blue) had minimal influence.\n"
            "IMPORTANT: Grad-CAM++ visualizes what the neural network relied on—it does NOT confirm a tumor, prove pathology, or trace "
            "an exact tumor boundary. A model can sometimes focus on edges, contrast artifacts, or surrounding anatomy."
        ),
    ),
    KnowledgeDocument(
        doc_id="occlusion_sensitivity",
        title="Occlusion Sensitivity Heatmaps",
        category="Explainable AI",
        tags=["occlusion", "sensitivity", "hide", "patch", "mask", "second opinion"],
        content=(
            "Occlusion Sensitivity is a gradient-free 'hide-and-see' explainability test. GliomaScope slides a 32x32 blank patch across "
            "the 224x224 MRI (with stride 16) and measures how much the predicted-class probability drops when each patch is covered. "
            "Areas where hiding the tissue causes a large probability drop appear warm in the occlusion heatmap. Because it does not rely "
            "on gradients, Occlusion Sensitivity serves as an independent second opinion on Grad-CAM++."
        ),
    ),
    KnowledgeDocument(
        doc_id="eas_and_faithfulness",
        title="Explanation Agreement Score (EAS) & Faithfulness Gain",
        category="Explainable AI",
        tags=["eas", "agreement", "faithfulness", "gain", "d_exp", "d_rand", "iou"],
        content=(
            "To test whether visual explanations are trustworthy rather than decorative, GliomaScope computes two quantitative metrics:\n"
            "1. Explanation Agreement Score (EAS): Compares the top 25% most salient pixels from Grad-CAM++ and Occlusion Sensitivity "
            "using Intersection-over-Union (0 to 1). Higher EAS means two independent methods highlight the same region (threshold: < 0.25 raises a flag).\n"
            "2. Faithfulness Gain (FG): Erases the top 20% Grad-CAM++ pixels and measures the confidence drop (d_exp), then compares it "
            "against erasing 5 randomly shifted masks of the exact same shape and area (d_rand). FG = d_exp - d_rand. Positive FG shows the "
            "model truly depends on the highlighted region more than random areas (threshold: < 0.05 raises a flag)."
        ),
    ),
    KnowledgeDocument(
        doc_id="localization_vs_segmentation",
        title="Suspicious-Region Localization Box vs Tumor Segmentation",
        category="Explainable AI",
        tags=["bounding box", "localization", "localisation", "segmentation", "area", "mask", "contour"],
        content=(
            "When a tumor class is predicted, GliomaScope thresholds the normalized Grad-CAM++ heatmap at >= 0.50, finds the largest "
            "connected contour, draws a white bounding box, and calculates the percentage of the 224x224 slice covered. This bounding box "
            "is purely a rough spatial indicator of where the classifier concentrated its attention. Because the underlying ResNet-50 was "
            "trained only on image-level class labels without pixel-level segmentation masks, the bounding box MUST NOT be interpreted "
            "as a precise tumor boundary or clinical segmentation."
        ),
    ),
    KnowledgeDocument(
        doc_id="trust_triage",
        title="Trust Triage Categories & Threshold Rules",
        category="Trust & Safety",
        tags=["trust", "triage", "high trust", "review suggested", "expert review required", "flags"],
        content=(
            "GliomaScope AI evaluates four transparent reliability checks on every scan:\n"
            "- Confidence < 80% (0.80) -> 'low confidence'\n"
            "- Normalized Entropy > 0.35 -> 'high uncertainty'\n"
            "- Explanation Agreement Score (EAS) < 0.25 -> 'XAI methods disagree'\n"
            "- Faithfulness Gain (FG) < 0.05 -> 'weak explanation faithfulness'\n"
            "Plus the v2 Glioma-sensitive safety rule: if another class wins while Glioma probability >= 25%, it flags 'glioma probability >= 25% threshold' "
            "and automatically escalates to EXPERT REVIEW REQUIRED.\n"
            "Status mapping: 0 flags = HIGH TRUST; 1 flag = REVIEW SUGGESTED; 2 or more flags (or glioma escalation) = EXPERT REVIEW REQUIRED. "
            "Even HIGH TRUST results remain research/educational decision-support outputs and require qualified medical review."
        ),
    ),
]


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class KnowledgeRetriever:
    """Lightweight TF-IDF + tag-boost retriever over the curated educational knowledge base."""

    def __init__(self, docs: List[KnowledgeDocument]):
        self.docs = docs
        self.doc_tokens = [_tokenize(f"{d.title} {' '.join(d.tags)} {d.content}") for d in docs]
        n_docs = len(docs)
        df: Counter[str] = Counter()
        for toks in self.doc_tokens:
            df.update(set(toks))
        self.idf = {term: math.log((n_docs + 1) / (freq + 1)) + 1.0 for term, freq in df.items()}

    def retrieve(self, query: str, top_k: int = 4) -> List[KnowledgeDocument]:
        q_tokens = _tokenize(query)
        if not q_tokens:
            return self.docs[:top_k]
        q_set = set(q_tokens)

        scored = []
        for doc, toks in zip(self.docs, self.doc_tokens):
            counts = Counter(toks)
            total = max(len(toks), 1)
            score = 0.0
            for qt in q_tokens:
                tf = counts.get(qt, 0) / total
                score += tf * self.idf.get(qt, 1.0)
            # Tag / title match boost
            tag_tokens = set(_tokenize(" ".join(doc.tags) + " " + doc.title))
            overlap = len(q_set & tag_tokens)
            score += overlap * 0.25
            scored.append((score, doc))

        scored.sort(key=lambda item: item[0], reverse=True)
        # Always return top_k non-zero or fallback to core docs
        results = [doc for s, doc in scored[:top_k] if s > 0]
        if not results:
            return self.docs[:top_k]
        return results


retriever = KnowledgeRetriever(KNOWLEDGE_DOCS)
