"""Render the technical appendix independently from the recommendation agents."""

from __future__ import annotations

from pathlib import Path
from typing import Any, List
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import (
    HRFlowable,
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


def _safe(v: Any, default: str = "not provided") -> str:
    if v is None:
        return default
    if isinstance(v, float):
        return f"{v:.3f}".rstrip("0").rstrip(".")
    return str(v)


def _clean_text(text: str) -> str:
    if not text:
        return ""
    replacements = {
        "\u2010": "-",
        "\u2011": "-",
        "\u2012": "-",
        "\u2013": "-",
        "\u2014": "-",
        "\u2212": "-",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2022": "*",
        "\u2026": "...",
    }
    for char, replacement in replacements.items():
        text = text.replace(char, replacement)
    return text


def _fmt_paragraph(text: str, style: ParagraphStyle) -> Paragraph:
    return Paragraph(_clean_text(text), style)


def build_combined_pdf(content_report: dict, visual_report: dict, output_path: Path) -> Path:
    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=A4,
        rightMargin=40,
        leftMargin=40,
        topMargin=40,
        bottomMargin=40,
    )

    styles = getSampleStyleSheet()

    color_primary = colors.HexColor("#2C3E50")
    color_accent = colors.HexColor("#16A085")
    color_bg_gray = colors.HexColor("#F2F4F6")
    color_ref_bg = colors.HexColor("#EAECEE")
    color_good = colors.HexColor("#27AE60")
    color_warn = colors.HexColor("#F39C12")
    color_bad = colors.HexColor("#C0392B")

    color_blue = colors.HexColor("#3498DB")
    color_orange = colors.HexColor("#E67E22")
    color_green = colors.HexColor("#27AE60")
    color_yellow = colors.HexColor("#F1C40F")

    title_style = ParagraphStyle(
        "MainTitle",
        parent=styles["Heading1"],
        fontSize=24,
        textColor=color_primary,
        alignment=TA_LEFT,
        spaceAfter=12,
    )
    h2_style = ParagraphStyle(
        "SectionHeader",
        parent=styles["Heading2"],
        fontSize=15,
        textColor=color_accent,
        spaceBefore=8,
        spaceAfter=6,
    )
    normal_style = ParagraphStyle(
        "CustomNormal",
        parent=styles["Normal"],
        fontSize=10,
        leading=13,
        alignment=TA_JUSTIFY,
        spaceAfter=4,
    )
    bullet_style = ParagraphStyle(
        "CustomBullet",
        parent=styles["Normal"],
        fontSize=10,
        leading=13,
        alignment=TA_JUSTIFY,
        leftIndent=14,
        bulletIndent=4,
        spaceAfter=2,
    )
    ref_key_style = ParagraphStyle(
        "RefKey",
        parent=styles["Normal"],
        fontSize=8,
        fontName="Helvetica-Bold",
        textColor=colors.dimgray,
    )
    ref_val_style = ParagraphStyle(
        "RefVal",
        parent=styles["Normal"],
        fontSize=8,
        fontName="Helvetica-Oblique",
        textColor=colors.black,
        leading=10,
        alignment=TA_JUSTIFY,
    )

    def _status_color(text: str) -> colors.Color:
        txt = (text or "").lower()
        if "well" in txt:
            return color_good
        if "partial" in txt:
            return color_warn
        if "not" in txt:
            return color_bad
        return colors.gray

    elements: List[Any] = []
    elements.append(_fmt_paragraph("Presentation Feedback Report", title_style))
    elements.append(Spacer(1, 6))

    # Content Alignment section
    elements.append(_fmt_paragraph("Content Alignment Report", h2_style))
    stats = content_report.get("overall_statistics", {}) or {}
    stat_data = [["Metric", "Value"]]
    stat_data.append(["Slides count", _safe(stats.get("slides_count"))])
    stat_data.append(["Average words per slide", _safe(stats.get("average_words_per_slide"))])
    stat_data.append(
        [
            "Average alignment similarity (jaccard)",
            _safe(stats.get("average_alignment_similarity_jaccard")),
        ]
    )
    stat_data.append(
        [
            "Average alignment similarity (edit)",
            _safe(stats.get("average_alignment_similarity_edit")),
        ]
    )
    stat_data.append(["Global speech WPM", _safe(stats.get("global_speech_wpm"))])
    stat_data.append(["Global intelligibility", _safe(stats.get("global_intelligibility"))])
    stat_data.append(["Global noise fraction", _safe(stats.get("global_noise_fraction"))])
    stat_data.append(["Total fillers", _safe(stats.get("total_fillers"))])
    if "unassigned_speech_count" in content_report:
        stat_data.append(
            ["Unassigned speech units", str(content_report["unassigned_speech_count"])]
        )

    stat_table = Table(stat_data, colWidths=[300, 150])
    stat_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), color_primary),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("BOTTOMPADDING", (0, 0), (-1, 0), 10),
                ("BACKGROUND", (0, 1), (-1, -1), color_bg_gray),
                ("GRID", (0, 0), (-1, -1), 1, colors.white),
                ("PADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    elements.append(stat_table)
    elements.append(Spacer(1, 10))

    elements.append(_fmt_paragraph("Executive Summary", h2_style))
    for item in content_report.get("high_level_summary", []) or []:
        elements.append(_fmt_paragraph(f"- {escape(str(item))}", bullet_style))
    elements.append(Spacer(1, 8))

    elements.append(_fmt_paragraph("Detailed Slide Analysis", h2_style))
    for slide in content_report.get("slides", []) or []:
        header_elements: List[Any] = []
        status_color = _status_color(slide.get("alignment_assessment", ""))
        header_text = (
            f"<b>Slide {slide.get('slide_id', '?')}</b> "
            f"({slide.get('start_time', '?')}s-{slide.get('end_time', '?')}s) "
            f"| Status: {str(slide.get('alignment_assessment', 'unknown')).replace('_', ' ').upper()}"
        )
        header_para = Paragraph(
            header_text,
            ParagraphStyle(
                "SlideHead", textColor=colors.white, fontSize=12, fontName="Helvetica-Bold"
            ),
        )
        head_table = Table([[header_para]], colWidths=[450])
        head_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), status_color),
                    ("PADDING", (0, 0), (-1, -1), 8),
                    ("ROUNDEDCORNERS", [5, 5, 5, 5]),
                ]
            )
        )
        header_elements.append(head_table)
        header_elements.append(Spacer(1, 4))

        ref_rows = []
        for key, val in [
            ("OCR excerpt", slide.get("ocr_excerpt", "")),
            ("Description excerpt", slide.get("description_excerpt", "")),
            ("Speech excerpt", slide.get("speech_excerpt", "")),
        ]:
            ref_rows.append(
                [
                    _fmt_paragraph(f"{key}:", ref_key_style),
                    _fmt_paragraph(escape(val or "not provided"), ref_val_style),
                ]
            )

        ref_table = Table(ref_rows, colWidths=[80, 370])
        ref_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), color_ref_bg),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("PADDING", (0, 0), (-1, -1), 4),
                    ("BOX", (0, 0), (-1, -1), 0.5, colors.lightgrey),
                ]
            )
        )
        header_elements.append(ref_table)
        header_elements.append(Spacer(1, 6))

        metrics = slide.get("metrics", {}) or {}
        metric_text = "<br/>".join(
            [
                f"Text similarity: semantic cosine={_safe(metrics.get('semantic_cosine'))}, jaccard={_safe(metrics.get('jaccard'))}, edit_ratio={_safe(metrics.get('edit_ratio'))}",
                "Speech: wpm={wpm}, intelligibility={intel}, noise_fraction={noise}, fillers={fillers}, coverage={cov}".format(
                    wpm=_safe(metrics.get("wpm")),
                    intel=_safe(metrics.get("intelligibility")),
                    noise=_safe(metrics.get("noise_fraction")),
                    fillers=_safe(metrics.get("fillers")),
                    cov=_safe(metrics.get("speech_coverage_ratio")),
                ),
            ]
        )
        p_metrics = Paragraph(f"<b>Key Metrics:</b><br/>{metric_text}", normal_style)
        m_table = Table([[p_metrics]], colWidths=[450])
        m_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#FAFAFA")),
                    ("BOX", (0, 0), (-1, -1), 0.5, colors.silver),
                    ("PADDING", (0, 0), (-1, -1), 8),
                ]
            )
        )
        header_elements.append(m_table)
        header_elements.append(Spacer(1, 6))

        elements.append(KeepTogether(header_elements))

        evidence = slide.get("evidence", []) or []
        if evidence:
            elements.append(_fmt_paragraph("<b>Evidence & Analysis:</b>", normal_style))
            for item in evidence[:6]:
                elements.append(_fmt_paragraph(f"- {escape(str(item))}", bullet_style))
            elements.append(Spacer(1, 4))

        recs = slide.get("recommendations", []) or []
        if recs:
            rec_style = ParagraphStyle(
                "RecTitle", parent=normal_style, textColor=color_primary, fontName="Helvetica-Bold"
            )
            elements.append(_fmt_paragraph("Actionable Recommendations:", rec_style))
            for rec in recs[:6]:
                elements.append(_fmt_paragraph(f"- {escape(str(rec))}", bullet_style))

        elements.append(Spacer(1, 6))
        elements.append(HRFlowable(width="100%", thickness=0.5, color=colors.lightgrey))
        elements.append(Spacer(1, 6))

    elements.append(Spacer(1, 8))

    # Visual Coaching section
    elements.append(
        _fmt_paragraph(
            "Visual Coaching Report",
            ParagraphStyle(
                "VisualTitle",
                parent=styles["Heading1"],
                fontSize=20,
                textColor=color_primary,
                spaceAfter=16,
            ),
        )
    )
    summary = visual_report.get("summary", {}) or {}

    summary_rows = [
        [
            _fmt_paragraph(
                "<b>Executive Summary</b>",
                ParagraphStyle(
                    "VisualH2",
                    parent=styles["Normal"],
                    fontSize=14,
                    textColor=color_blue,
                    fontName="Helvetica-Bold",
                ),
            )
        ],
        [
            _fmt_paragraph(
                "- Estimated head direction: {slides:.1f}% toward slides, {aud:.1f}% toward audience.".format(
                    slides=summary.get("focus_slides", 0.0),
                    aud=summary.get("focus_audience", 0.0),
                )
                if summary.get("gaze_available")
                else "Head direction unavailable.",
                normal_style,
            )
        ],
    ]
    t_summary = Table(summary_rows, colWidths=[450])
    t_summary.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), color_bg_gray),
                ("BOX", (0, 0), (-1, -1), 1, color_primary),
                ("PADDING", (0, 0), (-1, -1), 10),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ]
        )
    )
    elements.append(t_summary)
    elements.append(Spacer(1, 10))

    elements.append(
        _fmt_paragraph(
            "Detailed Delivery Analysis",
            ParagraphStyle(
                "VisualSection", parent=styles["Heading2"], textColor=color_primary, spaceAfter=6
            ),
        )
    )
    for slide in visual_report.get("slides", []) or []:
        slide_elements = []

        status_clean = str(slide.get("status", "Unknown")).lower()
        if "good" in status_clean or "excellent" in status_clean:
            head_col = color_green
        elif "failed" in status_clean:
            head_col = colors.grey
        else:
            head_col = color_orange

        header_text = (
            f"<b>Slide {slide.get('slide_id', '?')}</b> | Status: {slide.get('status', 'Unknown')}"
        )
        t_head = Table(
            [
                [
                    Paragraph(
                        header_text,
                        ParagraphStyle(
                            "W",
                            parent=normal_style,
                            textColor=colors.white,
                            fontSize=12,
                            fontName="Helvetica-Bold",
                        ),
                    )
                ]
            ],
            colWidths=[450],
        )
        t_head.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), head_col),
                    ("PADDING", (0, 0), (-1, -1), 8),
                    ("ROUNDEDCORNERS", [5, 5, 5, 5]),
                ]
            )
        )
        slide_elements.append(t_head)

        content_rows = [
            [
                _fmt_paragraph("<b>Observation:</b>", normal_style),
                _fmt_paragraph(slide.get("summary", "N/A"), normal_style),
            ],
            [
                _fmt_paragraph("<b>Gaze:</b>", normal_style),
                _fmt_paragraph(slide.get("gaze_feedback", "N/A"), normal_style),
            ],
            [
                _fmt_paragraph("<b>Face:</b>", normal_style),
                _fmt_paragraph(slide.get("facial_feedback", "N/A"), normal_style),
            ],
            [
                _fmt_paragraph("<b>Body:</b>", normal_style),
                _fmt_paragraph(slide.get("gesture_feedback", "N/A"), normal_style),
            ],
        ]

        tbl_style_cmds = [
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.lightgrey),
            ("PADDING", (0, 0), (-1, -1), 6),
            ("BACKGROUND", (0, 0), (0, -1), colors.whitesmoke),
        ]

        tip = slide.get("coaching_tip", "")
        if tip:
            tip_para = _fmt_paragraph(
                f"<b>COACH TIP:</b> {tip}",
                ParagraphStyle("Tip", parent=normal_style, textColor=color_primary),
            )
            content_rows.append([tip_para, ""])
            last_row_idx = len(content_rows) - 1
            tbl_style_cmds.append(("SPAN", (0, last_row_idx), (-1, last_row_idx)))
            tbl_style_cmds.append(
                ("BACKGROUND", (0, last_row_idx), (-1, last_row_idx), color_yellow)
            )

        t_content = Table(content_rows, colWidths=[90, 360])
        t_content.setStyle(TableStyle(tbl_style_cmds))

        slide_elements.append(t_content)
        slide_elements.append(Spacer(1, 6))
        slide_elements.append(HRFlowable(width="100%", thickness=0.5, color=colors.lightgrey))
        slide_elements.append(Spacer(1, 6))
        elements.append(KeepTogether(slide_elements))

    doc.build(elements)
    return output_path
