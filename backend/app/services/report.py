"""Professional PDF analysis report generator using ReportLab."""

import base64
import io
from typing import Any, Dict

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image as RLImage,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


def _decode_data_url_to_rl_image(data_url: str, width: float, height: float) -> RLImage:
    _, b64 = data_url.split(",", 1)
    raw = base64.b64decode(b64)
    buf = io.BytesIO(raw)
    img = RLImage(buf, width=width, height=height)
    return img


def _trust_color(status: str) -> colors.Color:
    if status == "HIGH TRUST":
        return colors.HexColor("#0F766E")
    if status == "REVIEW SUGGESTED":
        return colors.HexColor("#C2410C")
    return colors.HexColor("#B91C1C")


def generate_pdf_report(analysis: Dict[str, Any]) -> bytes:
    """Render a clean, academic/clinical-prototype PDF report for an MRI analysis."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=letter,
        rightMargin=0.55 * inch,
        leftMargin=0.55 * inch,
        topMargin=0.5 * inch,
        bottomMargin=0.55 * inch,
        title=f"GliomaScope AI Report - {analysis.get('analysis_id', '')}",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "TitleNavy",
        parent=styles["Heading1"],
        fontSize=18,
        leading=22,
        textColor=colors.HexColor("#0F172A"),
        spaceAfter=4,
    )
    subtitle_style = ParagraphStyle(
        "SubtitleCyan",
        parent=styles["Normal"],
        fontSize=9.5,
        textColor=colors.HexColor("#0891B2"),
        spaceAfter=10,
    )
    section_style = ParagraphStyle(
        "SectionHeader",
        parent=styles["Heading2"],
        fontSize=12,
        leading=15,
        textColor=colors.HexColor("#0F172A"),
        spaceBefore=10,
        spaceAfter=6,
    )
    body_style = ParagraphStyle(
        "Body",
        parent=styles["Normal"],
        fontSize=9,
        leading=12.5,
        textColor=colors.HexColor("#334155"),
    )
    caption_style = ParagraphStyle(
        "Caption",
        parent=styles["Normal"],
        fontSize=8,
        leading=10,
        alignment=1,
        textColor=colors.HexColor("#475569"),
    )
    disclaimer_style = ParagraphStyle(
        "Disclaimer",
        parent=styles["Normal"],
        fontSize=8.5,
        leading=11.5,
        textColor=colors.HexColor("#7F1D1D"),
    )

    story = []

    # Header
    story.append(Paragraph("GliomaScope AI — Explainable Brain MRI Analysis Report", title_style))
    story.append(
        Paragraph(
            f"Analysis ID: {analysis['analysis_id']}  |  File: {analysis['filename']}  |  "
            f"Timestamp: {analysis['created_at']}  |  Device: {analysis['device_used']}",
            subtitle_style,
        )
    )

    # Disclaimer Banner
    disclaimer_table = Table(
        [[Paragraph(f"<b>IMPORTANT MEDICAL DISCLAIMER:</b> {analysis['disclaimer']}", disclaimer_style)]],
        colWidths=[7.4 * inch],
    )
    disclaimer_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#FEF2F2")),
                ("BOX", (0, 0), (-1, -1), 0.75, colors.HexColor("#FCA5A5")),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    story.append(disclaimer_table)
    story.append(Spacer(1, 8))

    # Summary Table
    trust = analysis["trust"]
    exp = analysis["explainability"]
    unc = analysis["uncertainty"]

    summary_rows = [
        ["Model Verdict", analysis["verdict"], "Trust Triage Status", trust["status"]],
        [
            "Predicted Category",
            f"{analysis['predicted_label']} ({analysis['confidence'] * 100:.1f}% score)",
            "Overall Tumor Prob.",
            f"{analysis['tumor_probability'] * 100:.1f}%",
        ],
        [
            "Glioma Probability",
            f"{analysis['glioma_probability'] * 100:.1f}% (Threshold: {analysis['glioma_threshold'] * 100:.0f}%)",
            "Glioma Not Excluded",
            "YES — Escalated" if analysis["glioma_not_excluded"] else "No",
        ],
        [
            "Normalized Entropy",
            f"{unc['normalized_entropy']:.3f} (0=certain, 1=unsure)",
            "Inference Config",
            f"4-view TTA + {analysis['mc_dropout_passes']} MC-Dropout passes",
        ],
    ]
    summary_tbl = Table(summary_rows, colWidths=[1.45 * inch, 2.25 * inch, 1.55 * inch, 2.15 * inch])
    summary_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#EFF6FF")),
                ("BACKGROUND", (2, 0), (2, -1), colors.HexColor("#EFF6FF")),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
                ("FONTNAME", (3, 0), (3, 0), "Helvetica-Bold"),
                ("TEXTCOLOR", (3, 0), (3, 0), _trust_color(trust["status"])),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(summary_tbl)

    # Class Probabilities Table
    story.append(Paragraph("1. Class Probability Distribution (MC-Dropout Mean ± Std)", section_style))
    prob_rows = [["Category", "Mean Probability", "MC-Dropout Std (±)", "Status"]]
    for cp in analysis["class_probabilities"]:
        tag = []
        if cp["is_predicted"]:
            tag.append("Predicted Class")
        if cp["is_glioma"] and analysis["glioma_not_excluded"]:
            tag.append("Above Glioma Threshold")
        prob_rows.append(
            [
                cp["class_name"],
                f"{cp['probability'] * 100:.2f}%",
                f"±{cp['std'] * 100:.2f}%",
                ", ".join(tag) if tag else "—",
            ]
        )
    prob_tbl = Table(prob_rows, colWidths=[1.8 * inch, 1.6 * inch, 1.6 * inch, 2.4 * inch])
    prob_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F172A")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    story.append(prob_tbl)
    story.append(
        Paragraph(
            "<i>Note: Model confidence and class probabilities are neural network scores, not clinical disease probabilities.</i>",
            body_style,
        )
    )

    # Visual Explainability Grid
    story.append(Paragraph("2. Explainable AI Visualizations (224×224 Brain-Cropped Pipeline)", section_style))
    imgs = analysis["images"]
    img_w = 1.68 * inch
    img_h = 1.68 * inch
    vis_table = Table(
        [
            [
                _decode_data_url_to_rl_image(imgs["original_mri"], img_w, img_h),
                _decode_data_url_to_rl_image(imgs["cropped_mri"], img_w, img_h),
                _decode_data_url_to_rl_image(imgs["localization_overlay"], img_w, img_h),
                _decode_data_url_to_rl_image(imgs["occlusion_overlay"], img_w, img_h),
            ],
            [
                Paragraph("<b>Uploaded MRI</b>", caption_style),
                Paragraph("<b>CropBrain Preprocessed</b>", caption_style),
                Paragraph("<b>Grad-CAM++ & Box</b>", caption_style),
                Paragraph("<b>Occlusion Sensitivity</b>", caption_style),
            ],
        ],
        colWidths=[1.85 * inch, 1.85 * inch, 1.85 * inch, 1.85 * inch],
    )
    vis_table.setStyle(
        TableStyle(
            [
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    story.append(vis_table)

    # Localization info
    box = exp.get("localization_box")
    if box:
        loc_text = (
            f"<b>Suspicious-Region Localization:</b> Bounding box (x={box['x']}, y={box['y']}, "
            f"w={box['width']}, h={box['height']}), covering ~{box['area_percent']:.1f}% of the 224×224 slice. "
            f"{exp['localization_note']}"
        )
    else:
        loc_text = (
            f"<b>Suspicious-Region Localization:</b> No localization bounding box generated. {exp['localization_note']}"
        )
    story.append(Spacer(1, 4))
    story.append(Paragraph(loc_text, body_style))

    # Trust & Explanation Quality Metrics
    story.append(Paragraph("3. Trust Triage & Explanation Quality Metrics", section_style))
    flags_text = ", ".join(trust["flags"]) if trust["flags"] else "None — all checks passed"
    trust_rows = [
        ["Metric", "Observed Value", "Notebook Threshold Rule", "Interpretation"],
        [
            "Prediction Confidence",
            f"{analysis['confidence'] * 100:.1f}%",
            ">= 80.0% (0.80)",
            "Top-class softmax score from 4-view TTA + MC-Dropout",
        ],
        [
            "Normalized Entropy",
            f"{unc['normalized_entropy']:.3f}",
            "<= 0.350",
            "0 = sharp certainty, 1 = uniform uncertainty across classes",
        ],
        [
            "Explanation Agreement (EAS)",
            f"{exp['explanation_agreement_score']:.3f}",
            ">= 0.250",
            "Top-25% pixel IoU overlap between Grad-CAM++ & Occlusion",
        ],
        [
            "Faithfulness Gain (FG)",
            f"{exp['faithfulness_gain']:+.3f}",
            ">= +0.050",
            f"Explained drop ({exp['explained_drop']:.3f}) minus random drop ({exp['random_drop']:.3f})",
        ],
        [
            "Trust Triage Result",
            trust["status"],
            "0 flags=HIGH, 1=REVIEW, >=2 or Glioma>=25%=EXPERT",
            f"Warning flags: {flags_text}",
        ],
    ]
    trust_tbl = Table(trust_rows, colWidths=[1.55 * inch, 1.05 * inch, 1.8 * inch, 3.0 * inch])
    trust_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F172A")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    story.append(trust_tbl)

    doc.build(story)
    return buf.getvalue()
