"""Hackathon Pitch Mode slides, demo checklist, and landscape PDF deck exporter."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any, Dict, List, Optional

from reportlab.lib import colors
from reportlab.lib.pagesizes import landscape, letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image as RLImage,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from modules.research_evaluation import ResearchMetrics

DEMO_CHECKLIST: List[Dict[str, str]] = [
    {"step": "STEP 1", "title": "Open the Product", "detail": "Show the YOGAALIGN Home dashboard and value proposition."},
    {"step": "STEP 2", "title": "Explain the Problem", "detail": "Highlight why remote therapeutic yoga needs continuous alignment feedback."},
    {"step": "STEP 3", "title": "Select an Asana", "detail": "Choose Tadasana or Vrikshasana from the 8-asana library."},
    {"step": "STEP 4", "title": "Show the Reference", "detail": "Display the reference instructor demonstration panel."},
    {"step": "STEP 5", "title": "Start the Camera", "detail": "Activate live webcam streaming with framing and visibility checks."},
    {"step": "STEP 6", "title": "Demonstrate Body Tracking", "detail": "Move an arm or leg to show 33 landmarks updating smoothly."},
    {"step": "STEP 7", "title": "Demonstrate Misalignment", "detail": "Deliberately shift a joint outside its target range."},
    {"step": "STEP 8", "title": "Show AI Correction", "detail": "Point out Current Angle, Target Angle, Deviation, and directional arrows."},
    {"step": "STEP 9", "title": "Correct the Posture", "detail": "Move into the acceptable range and show real-time status turning green."},
    {"step": "STEP 10", "title": "Show Results & Research", "detail": "Review overall score, PDF report export, and live CPU telemetry."},
]

INNOVATION_COMPARISON_ROWS: List[List[str]] = [
    ["Conventional Pose Recognition", "YOGAALIGN"],
    ["Identifies a pose label", "Evaluates joint-by-joint alignment"],
    ["Detects body landmarks only", "Calculates biomechanically grounded joint angles"],
    ["Gives generic static cues", "Provides exact degree & direction guidance"],
    ["Frame-by-frame static check", "Continuous movement & transition tracking"],
    ["Passive video playback", "Side-by-side reference & live visual overlay"],
]


def get_pitch_slides(metrics: Optional[ResearchMetrics] = None) -> List[Dict[str, Any]]:
    """Return the 11 structured slides for Pitch YOGAALIGN."""
    fps_str = f"{metrics.avg_fps:.1f} FPS" if metrics and metrics.avg_fps else "Pending live/video run"
    lat_str = f"{metrics.avg_latency_ms:.1f} ms/frame" if metrics and metrics.avg_latency_ms else "Pending live/video run"
    det_str = f"{metrics.pose_detection_success_rate * 100:.1f}%" if metrics and metrics.pose_detection_success_rate is not None else "Pending live/video run"
    mae_str = f"{metrics.mean_absolute_error_deg:.2f}°" if metrics and metrics.mean_absolute_error_deg is not None else "Awaiting expert validation data"
    agr_str = f"{metrics.expert_agreement_rate * 100:.1f}%" if metrics and metrics.expert_agreement_rate is not None else "Awaiting expert validation data"

    return [
        {
            "number": 1,
            "label": "THE PRODUCT",
            "title": "YOGAALIGN",
            "subtitle": "AI That Doesn't Just Recognize Your Pose. It Helps You Correct It.",
            "summary": "YOGAALIGN pairs real-time 33-landmark pose estimation with expert-configurable joint references and directional visual overlays to guide safe posture alignment on standard CPU hardware.",
            "bullets": [
                "Product: Real-Time Yoga Asana Alignment Assessment Platform",
                "Core Innovation: Movement-aware posture evaluation with exact degree and direction guidance",
                "Target Hardware: Lightweight CPU execution (Apple Silicon M2 & standard laptops)",
            ],
        },
        {
            "number": 2,
            "label": "THE PROBLEM",
            "title": "Why Remote Yoga Needs Automated Alignment Feedback",
            "subtitle": "Video instruction alone cannot see how your joints are aligned.",
            "summary": "Safe therapeutic yoga relies on precise joint positioning, yet remote practitioners have limited access to real-time instructor correction.",
            "bullets": [
                "Yoga is increasingly practiced remotely at home and in guided wellness programs.",
                "Proper postural alignment is essential for comfortable, effective practice.",
                "Beginners often struggle to notice subtle joint deviations on their own.",
                "Conventional video classes cannot analyze individual body geometry in real time.",
                "One-on-one therapeutic instructor availability can be limited or costly.",
            ],
        },
        {
            "number": 3,
            "label": "OUR SOLUTION",
            "title": "An Intelligent Visual Alignment Companion",
            "subtitle": "Grounded in vector biomechanics and expert-defined posture ranges.",
            "summary": "YOGAALIGN watches live movement, measures joint angles continuously, compares against configurable educator targets, and draws visual adjustments directly on the feed.",
            "bullets": [
                "Webcam-based MediaPipe Pose Landmarker tracking 33 body landmarks",
                "Vector-based 3D world & 2D plane joint angle calculations",
                "Expert-configurable acceptable ranges (Provisional -> Reviewed -> Validated)",
                "Color-coded visual skeleton, target guides, angle arcs & directional arrows",
                "Transition-aware AI coach preventing false error alerts during movement",
                "Accessible CPU-only deployment with no dedicated GPU required",
            ],
        },
        {
            "number": 4,
            "label": "HOW IT WORKS",
            "title": "End-to-End Computer Vision & Biomechanics Pipeline",
            "subtitle": "From raw webcam frames to actionable alignment feedback in milliseconds.",
            "summary": "Every corrective cue is computed deterministically by the mathematical engine—never invented by a generative model.",
            "pipeline": [
                "Webcam Input",
                "MediaPipe Pose Estimation",
                "33 Body Landmarks",
                "Joint Angle Calculation",
                "Expert Reference Comparison",
                "Alignment Assessment",
                "Directional Corrective Feedback",
                "Live Visual Overlay",
            ],
            "bullets": [
                "Temporal EMA + rolling median filtering suppresses single-frame landmark jitter.",
                "Hysteresis & frame persistence eliminate flickering coaching instructions.",
                "Missing or occluded landmarks are marked 'Unable to Assess' rather than penalized.",
            ],
        },
        {
            "number": 5,
            "label": "LIVE PRODUCT DEMONSTRATION",
            "title": "See Misalignment, Direction, and Correction in Real Time",
            "subtitle": "Dual-panel instructor reference alongside live visual skeleton overlays.",
            "summary": "Practitioners see their current angle, target range, angular deviation, and directional movement arrows update continuously as they adjust.",
            "bullets": [
                "Left Panel: Reference instructor demonstration with Play, Pause, and Replay",
                "Right Panel: Live webcam with actual skeleton, blue target lines, arcs & arrows",
                "Joint Cards: Current Angle, Target Angle, Deviation, and Alignment Status",
                "AI Coach: Prioritized single instruction confirming when alignment enters range",
            ],
        },
        {
            "number": 6,
            "label": "TECHNOLOGY STACK",
            "title": "Lightweight, Reproducible, CPU-First Architecture",
            "subtitle": "Built for accessibility in therapeutic and home environments.",
            "summary": "By avoiding heavy neural rendering or GPU-only models, YOGAALIGN runs smoothly on standard laptops and Apple Silicon M2.",
            "bullets": [
                "Python 3.11 — Core application and modular pipeline",
                "MediaPipe Pose Landmarker — 33 image & 3D world landmarks on CPU (XNNPACK)",
                "OpenCV — Continuous webcam capture, video processing & overlay rendering",
                "NumPy & SciPy — Vector trigonometry, temporal filtering & smoothing",
                "Streamlit, Matplotlib, Pandas & ReportLab — UI, analytics & PDF reporting",
            ],
        },
        {
            "number": 7,
            "label": "INNOVATION & DIFFERENTIATION",
            "title": "Beyond Pose Classification to Actionable Correction",
            "subtitle": "Knowing the name of a pose is not enough to practice it safely.",
            "summary": "YOGAALIGN focuses on measurable joint geometry and clear visual correction rather than simple whole-pose classification.",
            "comparison_table": INNOVATION_COMPARISON_ROWS,
            "bullets": [],
        },
        {
            "number": 8,
            "label": "VALIDATION & PERFORMANCE",
            "title": "Empirical Evaluation & Research Methodology",
            "subtitle": "Transparent separation of technical performance, accuracy, and clinical validation.",
            "summary": "All performance figures reflect actual recorded sessions and imported expert annotations—no fabricated metrics.",
            "bullets": [
                f"Pose Detection Success Rate: {det_str}",
                f"CPU Throughput: {fps_str} ({lat_str})",
                f"Joint Angle Mean Absolute Error (MAE): {mae_str}",
                f"Expert Classification Agreement: {agr_str}",
                "Evaluation Plan: Compare recorded system angles against yoga educator goniometric labels.",
            ],
        },
        {
            "number": 9,
            "label": "IMPACT & APPLICATIONS",
            "title": "Accessible Posture Guidance Across Care & Learning",
            "subtitle": "Designed to supplement—never replace—qualified yoga and healthcare professionals.",
            "summary": "YOGAALIGN bridges the feedback gap in remote wellness while maintaining clear clinical boundaries.",
            "bullets": [
                "Remote & home-based guided yoga practice",
                "Foundational alignment learning for beginners and yoga students",
                "Support tool for yoga teacher training and posture education",
                "Therapist-supervised rehabilitation adjunct (clinical efficacy requires formal validation)",
                "Reproducible movement analysis dataset generation for biomechanics research",
            ],
        },
        {
            "number": 10,
            "label": "FUTURE ROADMAP",
            "title": "Six-Phase Evolution from Research Prototype to Clinical Validation",
            "subtitle": "Incremental rigor with yoga educators and rehabilitation specialists.",
            "summary": "Each milestone strengthens measurement fidelity, anatomical personalization, and clinical evidence.",
            "bullets": [
                "Phase 1: Eight-asana CPU prototype with live visual correction (Current)",
                "Phase 2: Expert-validated reference angle database with multi-educator consensus",
                "Phase 3: Multi-camera synchronization for more robust 3D rotation analysis",
                "Phase 4: Personalized mobility-aware and proportion-adaptive target ranges",
                "Phase 5: Expanded therapeutic yoga & gentle rehabilitation sequence library",
                "Phase 6: Formal prospective evaluation with yoga educators & rehabilitation clinicians",
            ],
        },
        {
            "number": 11,
            "label": "CLOSING",
            "title": "Better Alignment. Smarter Guidance. More Accessible Yoga.",
            "subtitle": "YOGAALIGN — Bringing intelligent posture guidance closer to everyone.",
            "summary": "Thank you. Ready for live interactive demonstration.",
            "bullets": [
                "8 Therapeutic Asanas • 33 Landmarks • Real-Time Visual Correction",
                "CPU-Powered • Expert-Configurable • Research-Ready",
            ],
        },
    ]


def build_pitch_pdf_bytes(
    metrics: Optional[ResearchMetrics] = None,
    demo_image_path: Optional[Path] = None,
) -> bytes:
    """Export the 11-slide Pitch YOGAALIGN presentation as a landscape PDF."""
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=landscape(letter),
        rightMargin=0.65 * inch,
        leftMargin=0.65 * inch,
        topMargin=0.55 * inch,
        bottomMargin=0.55 * inch,
    )
    styles = getSampleStyleSheet()
    kicker_style = ParagraphStyle(
        "PitchKicker",
        parent=styles["Normal"],
        fontSize=9.5,
        textColor=colors.HexColor("#55715E"),
        fontName="Helvetica-Bold",
        spaceAfter=4,
    )
    title_style = ParagraphStyle(
        "PitchTitle",
        parent=styles["Heading1"],
        fontSize=24,
        leading=28,
        textColor=colors.HexColor("#263D35"),
        spaceAfter=6,
    )
    sub_style = ParagraphStyle(
        "PitchSub",
        parent=styles["Normal"],
        fontSize=13,
        leading=17,
        textColor=colors.HexColor("#8B5E2B"),
        fontName="Helvetica-Bold",
        spaceAfter=10,
    )
    body_style = ParagraphStyle(
        "PitchBody",
        parent=styles["Normal"],
        fontSize=11,
        leading=16,
        textColor=colors.HexColor("#26332C"),
        spaceAfter=8,
    )
    bullet_style = ParagraphStyle(
        "PitchBullet",
        parent=styles["Normal"],
        fontSize=10.5,
        leading=15,
        leftIndent=14,
        textColor=colors.HexColor("#26332C"),
        spaceAfter=5,
    )

    slides = get_pitch_slides(metrics)
    story: List[Any] = []

    for idx, slide in enumerate(slides):
        story.append(Paragraph(f"SLIDE {slide['number']} OF {len(slides)}  •  {slide['label']}", kicker_style))
        story.append(Paragraph(slide["title"], title_style))
        story.append(Paragraph(slide["subtitle"], sub_style))
        story.append(Paragraph(slide["summary"], body_style))

        if "pipeline" in slide:
            flow_str = "  →  ".join(slide["pipeline"])
            story.append(Spacer(1, 6))
            story.append(Paragraph(f"<b>Architecture Flow:</b> {flow_str}", body_style))

        if "comparison_table" in slide:
            tbl = Table(slide["comparison_table"], colWidths=[4.3 * inch, 4.7 * inch])
            tbl.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#263D35")),
                        ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#F5EFE5")),
                        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                        ("FONTSIZE", (0, 0), (-1, -1), 10),
                        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#D8D0C2")),
                        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F5EFE5")]),
                        ("PADDING", (0, 0), (-1, -1), 7),
                    ]
                )
            )
            story.append(Spacer(1, 8))
            story.append(tbl)

        for b in slide.get("bullets", []):
            story.append(Paragraph(f"•  {b}", bullet_style))

        if slide["number"] in (1, 5, 11) and demo_image_path and demo_image_path.exists():
            story.append(Spacer(1, 8))
            story.append(RLImage(str(demo_image_path), width=3.4 * inch, height=2.2 * inch))

        if idx < len(slides) - 1:
            story.append(PageBreak())

    doc.build(story)
    return buffer.getvalue()


if __name__ == "__main__":
    from utils.helpers import IMAGES_DIR, OUTPUTS_DIR

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    demo = IMAGES_DIR / "demo_annotated.jpg"
    out = OUTPUTS_DIR / "YOGAALIGN_Hackathon_Pitch.pdf"
    out.write_bytes(build_pitch_pdf_bytes(demo_image_path=demo if demo.exists() else None))
    print(f"Generated standalone pitch deck: {out}")

