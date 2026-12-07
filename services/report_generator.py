"""Scientific PDF Report Generator for CrystalMind AI.

Generates publication-quality, black-and-white minimalist technical reports containing:
- Material Details & Chemical Composition
- Crystal Structure Summary & Lattice Dimensions
- Selected AI Model Architecture & Checkpoint Metrics
- Predicted Properties with 1σ Uncertainty Bounds
- Prediction Timestamps and Limitations Disclaimer
"""

import io
from typing import Dict, Any, Optional
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors


def generate_scientific_pdf_report(
    prediction_record: Dict[str, Any],
    structure_info: Optional[Dict[str, Any]] = None,
) -> bytes:
    """Generate high-contrast, professional monochrome scientific PDF report."""
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        rightMargin=45,
        leftMargin=45,
        topMargin=45,
        bottomMargin=45,
    )

    styles = getSampleStyleSheet()

    # Custom Minimalist Black & White Styles
    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=20,
        leading=24,
        textColor=colors.black,
        spaceAfter=4,
    )

    subtitle_style = ParagraphStyle(
        "ReportSubtitle",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=10,
        leading=14,
        textColor=colors.HexColor("#555555"),
        spaceAfter=15,
    )

    section_style = ParagraphStyle(
        "SectionHeading",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=12,
        leading=16,
        textColor=colors.black,
        spaceBefore=12,
        spaceAfter=6,
    )

    body_style = ParagraphStyle(
        "BodyText",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9,
        leading=13,
        textColor=colors.HexColor("#222222"),
    )

    disclaimer_style = ParagraphStyle(
        "Disclaimer",
        parent=styles["Normal"],
        fontName="Helvetica-Oblique",
        fontSize=8,
        leading=11,
        textColor=colors.HexColor("#666666"),
    )

    story = []

    # Header
    story.append(Paragraph("CrystalMind AI &bull; Material Intelligence Report", title_style))
    story.append(Paragraph("AI-Powered Crystal Structure Analysis and Material Property Prediction Platform", subtitle_style))
    story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#222222"), spaceAfter=14))

    # Section 1: Inferred Material & Property Forecast
    story.append(Paragraph("1. AI Property Forecast", section_style))

    pred_val_str = f"{prediction_record['predicted_value']:.4f} {prediction_record['unit']}"
    uncert_str = f"± {prediction_record['uncertainty_estimate']:.4f} {prediction_record['unit']}"

    forecast_data = [
        [Paragraph("<b>Target Physical Property</b>", body_style), Paragraph(str(prediction_record["target_name"]), body_style)],
        [Paragraph("<b>Predicted Point Estimate</b>", body_style), Paragraph(f"<b>{pred_val_str}</b>", body_style)],
        [Paragraph("<b>Uncertainty Estimate (1σ)</b>", body_style), Paragraph(uncert_str, body_style)],
        [Paragraph("<b>Uncertainty Method</b>", body_style), Paragraph(str(prediction_record["uncertainty_method"]), body_style)],
        [Paragraph("<b>Query Reference ID</b>", body_style), Paragraph(str(prediction_record["prediction_id"]), body_style)],
        [Paragraph("<b>Prediction Date & Time</b>", body_style), Paragraph(str(prediction_record["prediction_date"]), body_style)],
    ]

    t_forecast = Table(forecast_data, colWidths=[170, 350])
    t_forecast.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#FAFAFA")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#E0E0E0")),
        ("PADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(t_forecast)
    story.append(Spacer(1, 12))

    # Section 2: Model Architecture & Evaluation
    story.append(Paragraph("2. Selected Model Architecture & Benchmark Metrics", section_style))

    val_mae = f"{prediction_record.get('val_mae'):.4f}" if prediction_record.get('val_mae') is not None else "N/A"
    test_r2 = f"{prediction_record.get('test_r2'):.4f}" if prediction_record.get('test_r2') is not None else "N/A"

    model_data = [
        [Paragraph("<b>Model Name</b>", body_style), Paragraph(str(prediction_record["selected_model"]), body_style)],
        [Paragraph("<b>Model Architecture Class</b>", body_style), Paragraph(str(prediction_record["model_type"]), body_style)],
        [Paragraph("<b>Software Release Version</b>", body_style), Paragraph(str(prediction_record["model_version"]), body_style)],
        [Paragraph("<b>Validation MAE (Leak-Free Split)</b>", body_style), Paragraph(val_mae, body_style)],
        [Paragraph("<b>Test R² Score</b>", body_style), Paragraph(test_r2, body_style)],
        [Paragraph("<b>Inference Latency</b>", body_style), Paragraph(f"{prediction_record.get('inference_time_ms', 0):.2f} ms", body_style)],
    ]

    t_model = Table(model_data, colWidths=[170, 350])
    t_model.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#FAFAFA")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#E0E0E0")),
        ("PADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(t_model)
    story.append(Spacer(1, 12))

    # Section 3: Crystal Structure Summary
    if structure_info:
        story.append(Paragraph("3. Crystallographic Parameters", section_style))
        lp = structure_info.get("lattice_parameters", {})

        struct_data = [
            [Paragraph("<b>Chemical Formula</b>", body_style), Paragraph(str(structure_info.get("formula")), body_style)],
            [Paragraph("<b>Crystal Symmetry System</b>", body_style), Paragraph(f"{structure_info.get('crystal_system')} ({structure_info.get('space_group_symbol')}, No. {structure_info.get('space_group_number')})", body_style)],
            [Paragraph("<b>Atoms in Unit Cell</b>", body_style), Paragraph(str(structure_info.get("num_atoms")), body_style)],
            [Paragraph("<b>Unit Cell Volume</b>", body_style), Paragraph(f"{structure_info.get('volume', 0):.3f} Å³", body_style)],
            [Paragraph("<b>Lattice Dimensions (a, b, c)</b>", body_style), Paragraph(f"a={lp.get('a', 0):.3f} Å, b={lp.get('b', 0):.3f} Å, c={lp.get('c', 0):.3f} Å", body_style)],
            [Paragraph("<b>Lattice Angles (α, β, γ)</b>", body_style), Paragraph(f"α={lp.get('alpha', 0):.1f}°, β={lp.get('beta', 0):.1f}°, γ={lp.get('gamma', 0):.1f}°", body_style)],
        ]

        t_struct = Table(struct_data, colWidths=[170, 350])
        t_struct.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#FAFAFA")),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#E0E0E0")),
            ("PADDING", (0, 0), (-1, -1), 6),
        ]))
        story.append(t_struct)
        story.append(Spacer(1, 14))

    # Section 4: Scientific Limitations & Disclaimers
    story.append(Paragraph("4. Scientific Limitations & Disclaimers", section_style))
    disclaimer_text = (
        "Notice: Predictions in this report are computational approximations generated via neural graph representations "
        "and machine learning models trained on DFT calculations (NIST JARVIS-DFT). They are intended for high-throughput "
        "materials screening and exploration. Empirical physical synthesis, experimental X-ray diffraction, and lab measurement "
        "are required for definitive physical confirmation."
    )
    story.append(Paragraph(disclaimer_text, disclaimer_style))

    # Build Document
    doc.build(story)
    buffer.seek(0)
    return buffer.getvalue()

