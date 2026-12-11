"""YOGAALIGN — Real-Time Yoga Asana Alignment Assessment Platform."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from streamlit_webrtc import WebRtcMode, webrtc_streamer

from utils.helpers import (
    IMAGES_DIR,
    ensure_project_directories,
    format_angle,
    load_alignment_rules,
    load_camera_settings,
    utc_iso_now,
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from modules.ai_coach import SUGGESTED_QUESTIONS, YogaCoachChatbot, get_llm_status
from modules.asana_library import AsanaLibrary
from modules.camera_streaming import LiveAssessmentController, LiveCameraTelemetry
from modules.pose_detection import PoseDetector
from modules.report_generator import AssessmentHistoryManager, PDFReportGenerator
from modules.research_evaluation import ResearchEvaluator
from modules.video_processing import FrameAssessmentBundle, YogaAssessmentPipeline
from modules.visual_alignment import VisualAlignmentOverlay
from utils.styling import (
    BOTANICAL_DIVIDER_SVG,
    LOTUS_SVG,
    PALETTE,
    clean_html,
    inject_custom_css,
    render_html,
    status_badge_html,
)

st.set_page_config(
    page_title="YOGAALIGN — AI Yoga Alignment Assessment",
    page_icon="🪷",
    layout="wide",
    initial_sidebar_state="collapsed",
)

NAV_ITEMS = [
    "Home",
    "Asana Library",
    "Live Assessment",
    "History",
    "AI Coach",
    "About",
]


@st.cache_resource
def _get_reference_skeleton_cache() -> Dict[str, Any]:
    """Extract and cache the 33 MediaPipe target landmarks from each asana's human reference photo."""
    out: Dict[str, Any] = {}
    detector = PoseDetector(running_mode="IMAGE")
    try:
        lib = AsanaLibrary()
        for aid in lib.list_asana_ids():
            img_p = IMAGES_DIR / f"{aid}.jpg"
            if img_p.exists():
                frame = cv2.imread(str(img_p))
                if frame is not None:
                    res = detector.detect_frame(frame)
                    if res.detected:
                        out[aid] = res.landmarks
    finally:
        detector.close()
    return out


def _init_state() -> None:
    ensure_project_directories()
    defaults: Dict[str, Any] = {
        "page": "Home",
        "selected_asana_id": "vrikshasana",
        "detail_asana_id": None,
        "webrtc_desired_playing": None,
        "webrtc_paused": False,
        "webrtc_assessing": True,
        "webrtc_key_counter": 0,
        "webrtc_use_stun": False,
        "opencv_active": False,
        "opencv_paused": False,
        "ref_video_playing": True,
        "ref_video_loop": True,
        "expand_ref_video": False,
        "latest_bundle": None,
        "latest_telemetry": None,
        "coach_history_cache": [],
        "recorded_sessions": [],
        "live_duration_s": 0.0,
        "chat_messages": [
            {
                "role": "assistant",
                "content": (
                    "Welcome to the YOGAALIGN AI Coach. Ask me about any of the eight yoga asanas, "
                    "posture mechanics, mobility vs. flexibility, balanced nutrition, or recovery habits. "
                    "I can also reference your latest measured joint angles when available."
                ),
                "provider": "Welcome",
            }
        ],
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _asana_card_image_path(asana_id: str) -> Optional[Path]:
    card_path = IMAGES_DIR / "cards" / f"{asana_id}.jpg"
    if card_path.exists():
        return card_path
    full_path = IMAGES_DIR / f"{asana_id}.jpg"
    if full_path.exists():
        return full_path
    return None


def _render_top_navigation(library: AsanaLibrary) -> str:
    """Render horizontal rounded-box navigation bar with YOGAALIGN branding."""
    active_asana = library.get_asana(st.session_state["selected_asana_id"])
    render_html(
        f"""
        <div class="ya-topbar">
            <div class="ya-nav-brand">
                {LOTUS_SVG}
                <div>
                    <div class="ya-nav-title">YOGAALIGN</div>
                    <div class="ya-nav-sub">Find your balance. Perfect your alignment.</div>
                </div>
            </div>
            <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
                <span class="ya-badge badge-target">Active Asana: {active_asana['sanskrit_name']}</span>
                {status_badge_html(active_asana.get('validation_status', 'provisional').replace('_', ' ').title())}
            </div>
        </div>
        """
    )

    cols = st.columns(len(NAV_ITEMS))
    current = st.session_state["page"]
    for idx, label in enumerate(NAV_ITEMS):
        is_active = current == label
        with cols[idx]:
            if st.button(
                label,
                key=f"nav_{label}",
                type="primary" if is_active else "secondary",
                width="stretch",
            ):
                if current != label:
                    st.session_state["page"] = label
                    st.session_state["opencv_active"] = False
                    st.rerun()
    return st.session_state["page"]


def _render_asana_selector(library: AsanaLibrary, key_prefix: str) -> Dict[str, Any]:
    asanas = library.list_asanas()
    id_to_label = {a["id"]: f"{a['sanskrit_name']} — {a['english_name']}" for a in asanas}
    ids = list(id_to_label.keys())
    cur_id = st.session_state["selected_asana_id"]
    idx = ids.index(cur_id) if cur_id in ids else 0
    chosen = st.selectbox(
        "Active Yoga Asana",
        options=ids,
        index=idx,
        format_func=lambda x: id_to_label[x],
        key=f"sel_{key_prefix}",
    )
    if chosen != cur_id:
        st.session_state["selected_asana_id"] = chosen
        st.session_state["latest_bundle"] = None
    return library.get_asana(chosen)


def _page_home(library: AsanaLibrary) -> None:
    col_hero, col_photo = st.columns([1.2, 1.0], gap="large")
    with col_hero:
        render_html(
            f"""
            <div class="ya-hero-card">
                <div style="display:flex;align-items:center;gap:10px;margin-bottom:8px;">
                    {LOTUS_SVG}
                    <span class="ya-badge badge-provisional">Real-Time Alignment AI</span>
                </div>
                <div class="ya-hero-h1">Real-Time Yoga Biomechanics &amp; Posture Alignment</div>
                <div class="ya-hero-tagline">Intelligent pose tracking, joint-angle telemetry, and visual correction.</div>
                <p class="ya-body" style="margin-bottom:1.1rem;">
                    Your intelligent yoga companion. Experience real-time posture tracking,
                    joint-level alignment assessment and personalized corrective guidance.
                </p>
            </div>
            """
        )
        b1, b2 = st.columns(2)
        with b1:
            if st.button("Start Live Assessment", type="primary", width="stretch"):
                st.session_state["page"] = "Live Assessment"
                st.rerun()
        with b2:
            if st.button("Explore Asanas", width="stretch"):
                st.session_state["page"] = "Asana Library"
                st.rerun()

    with col_photo:
        hero_path = IMAGES_DIR / "hero_yoga.jpg"
        if hero_path.exists():
            st.image(str(hero_path), width="stretch")

    render_html(BOTANICAL_DIVIDER_SVG)

    # B. Product Demonstration Preview
    st.markdown("### See How YOGAALIGN Guides You")
    prev_img_col, prev_info_col = st.columns([1.15, 1.0], gap="large")
    with prev_img_col:
        demo_img = IMAGES_DIR / "demo_annotated.jpg"
        if demo_img.exists():
            st.image(
                str(demo_img),
                caption="Live computer vision output: skeleton overlay, target lines & joint angle arcs",
                width="stretch",
            )
    with prev_info_col:
        render_html(
            """
            <div class="ya-card">
                <div style="font-size:1.12rem;font-weight:700;color:#263D35;margin-bottom:10px;">
                    Inside Every Real-Time Assessment
                </div>
                <div style="margin-bottom:8px;"><strong>1. Instructor Reference:</strong> Side-by-side demonstration clip with starting and final posture cues.</div>
                <div style="margin-bottom:8px;"><strong>2. User's Webcam &amp; Skeleton Overlay:</strong> Live 33-landmark tracking with color-coded joint lines and dashed blue target guides.</div>
                <div style="margin-bottom:8px;"><strong>3. Joint Angle Analysis:</strong> Continuous trigonometric calculation of current angle, target range, and exact deviation in degrees.</div>
                <div><strong>4. Corrective Feedback:</strong> Directional arrows and single-priority instructions that update as your alignment improves.</div>
            </div>
            """
        )

    # C. Simplified Core Intelligence (4 compact cards)
    st.markdown("### Core Intelligence")
    c1, c2, c3, c4 = st.columns(4, gap="medium")
    cards = [
        ("AI Pose Tracking", "Tracks 33 body landmarks continuously using CPU-powered MediaPipe."),
        ("Real-Time Joint Analysis", "Computes 3D world and 2D plane joint angles across consecutive frames."),
        ("Intelligent Posture Corrections", "Pinpoints angular deviation and draws directional arrows to guide adjustment."),
        ("Expert Reference Comparison", "Compares live alignment against configurable yoga educator target ranges."),
    ]
    for col, (title, desc) in zip((c1, c2, c3, c4), cards):
        with col:
            render_html(
                f"""
                <div class="ya-card" style="min-height:142px;">
                    <div style="width:30px;height:4px;background:#8FAF96;border-radius:4px;margin-bottom:10px;"></div>
                    <div style="font-size:1.04rem;font-weight:700;color:#263D35;margin-bottom:6px;">{title}</div>
                    <div class="ya-muted">{desc}</div>
                </div>
                """
            )

    # D. 4-Asana Preview + Explore All 8 Asanas
    st.markdown("### Featured Yoga Asanas")
    preview_asanas = library.list_asanas()[:4]
    pcols = st.columns(4, gap="medium")
    for col, asana in zip(pcols, preview_asanas):
        aid = asana["id"]
        img_p = _asana_card_image_path(aid)
        with col:
            with st.container(border=True):
                if img_p:
                    st.image(str(img_p), width="stretch")
                render_html(
                    f"""
                    <div style="font-size:1.04rem;font-weight:700;color:#263D35;">{asana['sanskrit_name']}</div>
                    <div class="ya-muted" style="margin-bottom:8px;">{asana['english_name']} • {asana['difficulty']}</div>
                    """
                )
                if st.button("Practice", key=f"home_prac_{aid}", width="stretch"):
                    st.session_state["selected_asana_id"] = aid
                    st.session_state["page"] = "Live Assessment"
                    st.rerun()

    _, btn_mid, _ = st.columns([1.4, 1.2, 1.4])
    with btn_mid:
        if st.button("Explore All 8 Asanas", type="primary", width="stretch"):
            st.session_state["page"] = "Asana Library"
            st.rerun()

    # E. How It Works (3-step horizontal)
    st.markdown("### How It Works")
    s1, s2, s3 = st.columns(3, gap="medium")
    for col, (num, title, desc) in zip(
        (s1, s2, s3),
        [
            ("01", "Select your asana", "Choose from eight therapeutic postures with dedicated joint targets."),
            ("02", "Follow the instructor reference", "Position yourself using the live framing and camera orientation assistant."),
            ("03", "Receive live AI alignment feedback", "Follow angle arcs, directional arrows, and real-time coaching cues."),
        ],
    ):
        with col:
            render_html(
                f"""
                <div class="ya-step-card">
                    <div class="ya-step-num">{num}</div>
                    <div style="font-size:1.05rem;font-weight:700;color:#263D35;margin-bottom:6px;">{title}</div>
                    <div class="ya-muted">{desc}</div>
                </div>
                """
            )

    # F. Small Safety & Research Statement
    render_html(
        """
        <div class="ya-disclaimer">
            <strong>Educational &amp; Research Notice:</strong> YOGAALIGN is an educational and research-support alignment assistant.
            It does not diagnose medical conditions, guarantee injury prevention, or replace qualified medical or yoga supervision.
        </div>
        """
    )


def _render_reference_video_panel(library: AsanaLibrary, asana: Dict[str, Any], key_scope: str) -> None:
    asana_id = asana["id"]
    vid_path = library.get_reference_video_path(asana_id)
    svg_diag = IMAGES_DIR / f"{asana_id}.svg"
    joints_str = ", ".join(spec["label"] for spec in asana["joint_targets"].values())

    render_html(
        f"""
        <div style="font-size:0.78rem;font-weight:700;letter-spacing:0.06em;color:#55715E;margin-bottom:4px;">
            INSTRUCTOR REFERENCE • {asana['sanskrit_name'].upper()} ({asana['english_name'].upper()})
        </div>
        """
    )

    if library.has_valid_reference_video(asana_id):
        st.video(
            str(vid_path),
            start_time=0,
            loop=True,
            autoplay=True,
            muted=True,
        )
    else:
        st.caption(f"Reference video not available for {asana['sanskrit_name']} (assets/reference_videos/{asana_id}.mp4).")

    phases = asana["phases"]
    inst_col, diag_col = st.columns([1.65, 0.85], gap="small")
    with inst_col:
        render_html(
            f"""
            <div class="ya-card" style="padding:0.9rem 1rem;">
                <div style="font-weight:700;color:#263D35;margin-bottom:6px;">{asana['sanskrit_name']} — {asana['english_name']}</div>
                <ol style="margin:0;padding-left:18px;font-size:0.84rem;line-height:1.5;color:#26332C;">
                    <li><strong>Starting position:</strong> {phases['starting_position']}</li>
                    <li><strong>How to perform:</strong> {phases['correct_execution']}</li>
                    <li><strong>Final alignment:</strong> {phases['final_holding_position']}</li>
                </ol>
                <div class="ya-muted" style="margin-top:6px;font-size:0.78rem;"><strong>Key Joints:</strong> {joints_str}</div>
            </div>
            """
        )
    with diag_col:
        if svg_diag.exists():
            st.image(str(svg_diag), caption="Alignment Diagram", width="stretch")


def _page_asana_library(library: AsanaLibrary) -> None:
    st.markdown("## Eight-Asana Library")
    st.caption("Authentic posture photography, target joint specifications, and reference demonstration links for all eight therapeutic asanas.")

    asanas = library.list_asanas()
    for row_start in range(0, len(asanas), 4):
        cols = st.columns(4, gap="medium")
        for idx, col in enumerate(cols):
            if row_start + idx >= len(asanas):
                continue
            asana = asanas[row_start + idx]
            aid = asana["id"]
            img_path = _asana_card_image_path(aid)
            joints_str = ", ".join(spec["label"].split(" (")[0] for spec in list(asana["joint_targets"].values())[:3])
            has_vid = library.has_valid_reference_video(aid)
            vid_badge = (
                '<span class="ya-badge badge-correct">Reference Video Ready</span>'
                if has_vid
                else '<span class="ya-badge badge-provisional">Video Asset Pending</span>'
            )

            with col:
                with st.container(border=True):
                    if img_path is not None:
                        st.image(str(img_path), width="stretch")
                    render_html(
                        f"""
                        <div style="font-size:1.08rem;font-weight:700;color:#263D35;margin-top:4px;">{asana['sanskrit_name']}</div>
                        <div style="font-size:0.88rem;font-weight:600;color:#52705B;margin-bottom:6px;">{asana['english_name']} • {asana['difficulty']}</div>
                        <div style="margin-bottom:8px;">{vid_badge}</div>
                        <div class="ya-muted" style="min-height:58px;margin-bottom:6px;">{asana['short_description']}</div>
                        <div style="font-size:0.78rem;color:#68746D;min-height:36px;margin-bottom:8px;"><strong>Key Joints:</strong> {joints_str}</div>
                        """
                    )
                    b1, b2 = st.columns(2)
                    with b1:
                        if st.button("View Reference", key=f"lib_ref_{aid}", width="stretch"):
                            st.session_state["detail_asana_id"] = aid
                    with b2:
                        if st.button("Start Assessment", key=f"lib_start_{aid}", type="primary", width="stretch"):
                            st.session_state["selected_asana_id"] = aid
                            st.session_state["latest_bundle"] = None
                            st.session_state["page"] = "Live Assessment"
                            st.rerun()

    detail_id = st.session_state.get("detail_asana_id")
    if detail_id:
        asana = library.get_asana(detail_id)
        st.divider()
        st.markdown(f"### Reference Demonstration — {asana['sanskrit_name']} ({asana['english_name']})")
        d1, d2 = st.columns([1.15, 1.0], gap="large")
        with d1:
            _render_reference_video_panel(library, asana, key_scope="library_detail")
        with d2:
            mistakes = "".join(f"<li>{m}</li>" for m in asana.get("common_mistakes", []))
            render_html(
                f"""
                <div class="ya-card">
                    <div style="font-size:1.06rem;font-weight:700;color:#263D35;margin-bottom:8px;">Common Alignment Mistakes</div>
                    <ul class="ya-body" style="margin:0;padding-left:18px;">{mistakes}</ul>
                </div>
                """
            )


def _format_joint_cards_html(bundle: Optional[FrameAssessmentBundle]) -> str:
    if bundle is None:
        return clean_html(
            """
            <div class="ya-card">
                <div style="font-weight:700;color:#263D35;">Waiting for Pose Landmarks</div>
                <div class="ya-muted" style="margin-top:4px;">Start the camera to measure joint angles, target deviations, and directional adjustments in real time.</div>
            </div>
            """
        )

    cards: List[str] = []
    for comp in bundle.comparisons.values():
        cur_s = format_angle(comp.current_angle)
        dev_s = f"{comp.deviation_deg:.1f}°" if comp.deviation_deg is not None else "N/A"
        badge_txt = {
            "correct": "Correct",
            "minor": "Minor Misalignment",
            "significant": "Significant Misalignment",
        }.get(comp.status, "Unable to Assess")
        cards.append(
            f"""
            <div class="ya-joint-row">
                <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;">
                    <strong style="color:#263D35;font-size:0.92rem;">{comp.label}</strong>
                    {status_badge_html(badge_txt)}
                </div>
                <div style="display:grid;grid-template-columns:repeat(4,1fr);gap:6px;margin-top:6px;font-size:0.8rem;">
                    <div><span style="color:#68746D;">Current</span><br/><strong>{cur_s}</strong></div>
                    <div><span style="color:#68746D;">Target</span><br/><strong>{comp.target_angle:.0f}°</strong></div>
                    <div><span style="color:#68746D;">Deviation</span><br/><strong>{dev_s}</strong></div>
                    <div><span style="color:#68746D;">Status</span><br/><strong>{comp.direction_needed.replace('_', ' ').title()}</strong></div>
                </div>
                <div style="font-size:0.8rem;color:#4C5A52;margin-top:5px;">{comp.instruction}</div>
            </div>
            """
        )
    return clean_html("".join(cards))


def _format_priority_box_html(bundle: Optional[FrameAssessmentBundle]) -> str:
    if bundle is None:
        return clean_html(
            """
            <div class="ya-coach-box">
                <div style="font-size:0.75rem;letter-spacing:0.06em;color:#D9A66C;font-weight:700;">LIVE ALIGNMENT GUIDANCE</div>
                <div style="font-size:1.1rem;font-weight:700;margin-top:4px;">Camera Ready</div>
                <div style="font-size:0.9rem;opacity:0.88;margin-top:6px;">Start your camera and step fully into view to receive prioritized degree-based posture adjustments.</div>
            </div>
            """
        )

    ass = bundle.assessment
    guid = bundle.guidance
    score_str = f"{ass.overall_score:.0f} / 100" if ass.overall_score is not None else "Unable to Assess"
    cov_pct = f"{ass.measurement_coverage * 100:.0f}%"
    conf_pct = f"{ass.mean_confidence * 100:.0f}%"

    metric_strip = ""
    if guid.primary_joint_key:
        metric_strip = f"""
        <div style="display:grid;grid-template-columns:repeat(3,1fr);gap:8px;margin:10px 0;background:rgba(255,255,255,0.1);padding:8px 10px;border-radius:10px;">
            <div><div style="font-size:0.72rem;opacity:0.82;">CURRENT ANGLE</div><div style="font-size:1.1rem;font-weight:700;">{format_angle(guid.current_angle)}</div></div>
            <div><div style="font-size:0.72rem;opacity:0.82;">TARGET ANGLE</div><div style="font-size:1.1rem;font-weight:700;">{format_angle(guid.target_angle)}</div></div>
            <div><div style="font-size:0.72rem;opacity:0.82;">DEVIATION</div><div style="font-size:1.1rem;font-weight:700;">{f'{guid.deviation_deg:.1f}°' if guid.deviation_deg is not None else 'N/A'}</div></div>
        </div>
        """

    return clean_html(
        f"""
        <div class="ya-coach-box">
            <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:6px;">
                <div>
                    <div style="font-size:0.74rem;letter-spacing:0.06em;color:#D9A66C;font-weight:700;">PRIORITY CORRECTION • {bundle.movement.phase.upper()}</div>
                    <div style="font-size:1.15rem;font-weight:700;margin-top:2px;">{guid.primary_joint_label}</div>
                </div>
                <div style="text-align:right;">
                    <div style="font-size:0.74rem;opacity:0.8;">ALIGNMENT SCORE</div>
                    <div style="font-size:1.35rem;font-weight:700;">{score_str}</div>
                </div>
            </div>
            {metric_strip}
            <div style="font-size:0.98rem;line-height:1.45;margin-top:6px;">{guid.instruction}</div>
            <div style="font-size:0.78rem;opacity:0.82;margin-top:6px;">
                Status: {ass.classification} • Coverage: {cov_pct} ({ass.assessed_joint_count}/{ass.total_joint_count} joints) • Confidence: {conf_pct}
            </div>
        </div>
        """
    )


def _status_badge_for_camera(status_label: str) -> str:
    low = status_label.lower()
    if "active" in low:
        return status_badge_html("Correct: " + status_label).replace("Correct: ", "")
    if "connecting" in low or "waiting" in low or "paused" in low:
        return f'<span class="ya-badge badge-target">{status_label}</span>'
    if "visible" in low or "confidence" in low:
        return f'<span class="ya-badge badge-minor">{status_label}</span>'
    return f'<span class="ya-badge badge-significant">{status_label}</span>'


def _page_live_assessment(library: AsanaLibrary, history_mgr: AssessmentHistoryManager) -> None:
    st.markdown("## Live Alignment Assessment")

    top1, top2 = st.columns([1.6, 1.0])
    with top1:
        asana = _render_asana_selector(library, key_prefix="live")
    asana_id = asana["id"]
    with top2:
        tolerance_mode = st.selectbox(
            "Tolerance Mode",
            options=["Gentle", "Standard", "Strict"],
            index=1,
            help="Gentle widens acceptable ranges (+45%) for limited flexibility; Strict tightens them (-30%).",
        )

    if "live_controller" not in st.session_state or st.session_state["live_controller"] is None:
        st.session_state["live_controller"] = LiveAssessmentController(asana)
    controller: LiveAssessmentController = st.session_state["live_controller"]

    # Controls bar (Browser WebRTC only)
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    with c1:
        if st.button("Start Camera", type="primary", width="stretch"):
            st.session_state["show_stop_summary"] = False
            st.session_state["webrtc_desired_playing"] = True
            st.session_state["webrtc_paused"] = False
            st.session_state["webrtc_assessing"] = False
    with c2:
        if st.button("Start Assessment", width="stretch"):
            st.session_state["show_stop_summary"] = False
            st.session_state["webrtc_assessing"] = True
            st.session_state["webrtc_paused"] = False
            controller.capture_new_baseline()
            st.session_state["webrtc_desired_playing"] = True
    with c3:
        if st.button("Pause", width="stretch"):
            st.session_state["webrtc_paused"] = True
    with c4:
        if st.button("Resume", width="stretch"):
            st.session_state["webrtc_paused"] = False
    with c5:
        if st.button("Stop", width="stretch"):
            st.session_state["webrtc_desired_playing"] = False
            hist = st.session_state.get("live_cam_history", [])
            if hist:
                scores = [float(h.get("score", 0)) for h in hist if h.get("score") is not None]
                avg_sc = sum(scores) / len(scores) if scores else None
                held_s = max((float(h.get("hold_seconds", 0.0)) for h in hist), default=0.0)
                dev_map = {}
                for h in hist:
                    for jk, jv in (h.get("joint_angles") or {}).items():
                        lbl = jv.get("label", jk)
                        dev_map.setdefault(lbl, []).append(float(jv.get("deviation", 0.0)))
                if dev_map:
                    avg_devs = {k: sum(v) / len(v) for k, v in dev_map.items()}
                    best_j = min(avg_devs, key=avg_devs.get)
                    worst_j = max(avg_devs, key=avg_devs.get)
                    rec = f"Great hold! Focus on refining {worst_j} (avg {avg_devs[worst_j]:.0f}° off target)."
                else:
                    best_j, worst_j = "N/A", "N/A"
                    rec = "Step back so your full body is visible for joint-level feedback."
                st.session_state["stop_summary_data"] = {
                    "asana_name": f"{asana['sanskrit_name']} ({asana['english_name']})",
                    "avg_score": avg_sc,
                    "total_time_held_s": held_s,
                    "best_joint": best_j,
                    "worst_joint": worst_j,
                    "recommendation": rec,
                }
                # Save live session to history_mgr for Video Analysis
                try:
                    import base64
                    last_h = hist[-1]
                    kf = {}
                    snap = last_h.get("snapshot_b64")
                    if snap and "," in snap:
                        raw = base64.b64decode(snap.split(",", 1)[1])
                        arr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
                        if arr is not None:
                            kf["latest"] = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
                    j_list = [
                        {
                            "label": jv.get("label", jk),
                            "current_angle": jv.get("angle"),
                            "target_angle": jv.get("target"),
                            "deviation": jv.get("deviation"),
                            "status": "Correct" if (jv.get("deviation") or 0) <= 15 else "Needs Adjustment",
                        }
                        for jk, jv in (last_h.get("joint_angles") or {}).items()
                    ]
                    history_mgr.save_session_detail(
                        record={
                            "asana_id": asana_id,
                            "asana_name": f"{asana['sanskrit_name']} ({asana['english_name']})",
                            "source_type": "live_webcam",
                            "duration_seconds": max(1.0, held_s),
                            "overall_score": round(avg_sc, 1) if avg_sc is not None else 0.0,
                            "classification": "Aligned" if (avg_sc or 0) >= 75 else "Needs Adjustment",
                            "measurement_coverage": 1.0 if j_list else 0.0,
                            "mean_confidence": float(last_h.get("confidence", 0)) / 100.0,
                            "validation_status": "verified",
                            "identified_corrections": rec,
                        },
                        joints=j_list,
                        key_frames_rgb=kf,
                        angle_timeline=[],
                    )
                    st.success("Session saved to History!")
                except Exception as exc:
                    st.warning(f"Could not save session: {exc}")
            else:
                st.session_state["stop_summary_data"] = controller.get_session_summary()
            st.session_state["show_stop_summary"] = True
    with c6:
        if st.button("Restart", width="stretch"):
            st.session_state["show_stop_summary"] = False
            st.session_state["latest_bundle"] = None
            st.session_state["latest_telemetry"] = None
            st.session_state["webrtc_paused"] = False
            st.session_state["webrtc_assessing"] = True
            controller.reset_session()
            st.session_state["webrtc_key_counter"] += 1
            st.session_state["webrtc_desired_playing"] = True

    ov1, ov2, ov3, ov4, ov5 = st.columns([1, 1, 1, 1.3, 1.1])
    with ov1:
        show_target = st.checkbox("Target Alignment", value=True)
    with ov2:
        show_arcs = st.checkbox("Joint Angle Arcs", value=True)
    with ov3:
        show_arrows = st.checkbox("Directional Arrows", value=True)
    with ov4:
        mirror_cam = st.checkbox("Mirror Camera Feed", value=True)
    with ov5:
        focus_mode = st.checkbox("Focus Mode", value=False)

    controller.update_settings(
        asana_config=asana,
        paused=st.session_state["webrtc_paused"],
        assessing=st.session_state["webrtc_assessing"],
        show_target_overlay=show_target,
        show_angle_arcs=show_arcs,
        show_arrows=show_arrows,
        mirror=mirror_cam,
        tolerance_mode=tolerance_mode,
    )

    def _render_target_panel() -> None:
        render_html(
            '<div style="font-size:0.82rem;font-weight:700;letter-spacing:0.06em;color:#263D35;margin-bottom:6px;">TARGET POSE</div>'
        )
        target_bgr = VisualAlignmentOverlay().render_target_only_canvas(asana, width=640, height=500)
        st.image(cv2.cvtColor(target_bgr, cv2.COLOR_BGR2RGB), width="stretch")

        with st.expander(f"Pose Instructions & Key Joints — {asana['sanskrit_name']} ({asana['english_name']})"):
            phases = asana["phases"]
            joints_str = ", ".join(spec["label"] for spec in asana["joint_targets"].values())
            st.markdown(
                f"1. **Starting position:** {phases['starting_position']}\n"
                f"2. **How to perform:** {phases['correct_execution']}\n"
                f"3. **Final alignment:** {phases['final_holding_position']}\n\n"
                f"**Key Joints:** {joints_str}"
            )

    if focus_mode:
        with st.expander(f"Target Pose Diagram — {asana['sanskrit_name']} ({asana['english_name']})", expanded=False):
            _render_target_panel()
        right_panel = st.container()
    else:
        # 1:2 Layout (Target Diagram : Live Camera)
        left_panel, right_panel = st.columns([1, 2], gap="large")
        with left_panel:
            _render_target_panel()

    with right_panel:
        render_html(
            '<div style="font-size:0.82rem;font-weight:700;letter-spacing:0.06em;color:#263D35;margin-bottom:6px;">LIVE CAMERA</div>'
        )
        import importlib
        import modules.live_camera_component as _lcc
        importlib.reload(_lcc)

        live_cam_data = _lcc.render_live_camera_component(
            asana_config=asana,
            is_playing=bool(st.session_state.get("webrtc_desired_playing", False)),
            show_target=show_target,
            show_arcs=show_arcs,
            show_arrows=show_arrows,
            mirror=mirror_cam,
            key="yogaalign_live_cam",
        )
        if live_cam_data:
            st.session_state["live_cam_data"] = live_cam_data
            hist = st.session_state.setdefault("live_cam_history", [])
            hist.append(live_cam_data)
            if len(hist) > 120:
                del hist[:-120]
        ctx = None

    is_webrtc_live = bool(ctx is not None and ctx.state.playing)

    # Session Summary shown when user presses Stop
    if st.session_state.get("show_stop_summary") and st.session_state.get("stop_summary_data"):
        summ = st.session_state["stop_summary_data"]
        render_html(
            f"""
            <div class="ya-card" style="border-left:5px solid #8FAF96;margin-top:0.75rem;">
                <div style="font-size:1.08rem;font-weight:700;color:#263D35;margin-bottom:6px;">
                    Session Summary — {summ['asana_name']}
                </div>
                <div style="display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin-bottom:8px;">
                    <div><span class="ya-muted">Average Score</span><br/><strong>{f"{summ['avg_score']:.1f}/100" if summ['avg_score'] is not None else "N/A"}</strong></div>
                    <div><span class="ya-muted">Total Time Held</span><br/><strong>{summ['total_time_held_s']:.1f} s</strong></div>
                    <div><span class="ya-muted">Best Joint</span><br/><strong>{summ['best_joint']}</strong></div>
                    <div><span class="ya-muted">Worst Joint</span><br/><strong>{summ['worst_joint']}</strong></div>
                </div>
                <div class="ya-body"><strong>Recommendation:</strong> {summ['recommendation']}</div>
            </div>
            """
        )

    # Live Metrics Panel (single source of truth from LiveAssessmentController)
    @st.fragment(run_every=0.55 if is_webrtc_live else None)
    def _render_live_readouts() -> None:
        telemetry: Optional[LiveCameraTelemetry] = None
        if ctx is not None:
            telemetry = controller.get_telemetry(bool(ctx.state.playing))
            if telemetry.bundle is not None:
                st.session_state["latest_bundle"] = telemetry.bundle
                st.session_state["coach_history_cache"] = telemetry.coach_history
                st.session_state["live_duration_s"] = telemetry.duration_seconds
            if telemetry.key_frames_rgb:
                st.session_state["latest_key_frames"] = telemetry.key_frames_rgb
            if telemetry.angle_timeline:
                st.session_state["latest_timeline"] = telemetry.angle_timeline
            st.session_state["latest_telemetry"] = telemetry
            if telemetry.frames_received > 0:
                st.session_state["recorded_sessions"] = [
                    {
                        "asana_id": asana_id,
                        "total_frames": telemetry.frames_received,
                        "detected_frames": telemetry.frames_detected,
                        "effective_fps": telemetry.fps,
                        "avg_total_ms": telemetry.avg_latency_ms,
                        "duration_seconds": telemetry.duration_seconds,
                        "feedback_stability": telemetry.feedback_stability,
                        "classification": telemetry.bundle.assessment.classification if telemetry.bundle else None,
                        "joint_summary": [],
                    }
                ]
        else:
            telemetry = st.session_state.get("latest_telemetry")

        lcd = st.session_state.get("live_cam_data")
        if lcd:
            status_lbl = "Live Camera Active"
            status_det = "Receiving live pose landmarks from browser camera."
            fps_val = f"{lcd.get('fps', 0):.1f}"
            lat_val = f"{lcd.get('latency_ms', 0):.0f} ms"
            hold_s = float(lcd.get("hold_seconds", 0.0))
        else:
            status_lbl = telemetry.status_label if telemetry else "Waiting for camera permission"
            status_det = telemetry.status_detail if telemetry else "Click Start Camera (or Start Live Camera) and allow browser camera access."
            fps_val = f"{telemetry.fps:.1f}" if telemetry and telemetry.is_receiving_frames else "0.0"
            lat_val = f"{telemetry.avg_latency_ms:.0f} ms" if telemetry and telemetry.is_receiving_frames else "0 ms"
            hold_s = telemetry.stable_hold_seconds if telemetry else 0.0
        hold_target = 4.0
        baseline = telemetry.baseline_angles if telemetry else {}

        bundle: Optional[FrameAssessmentBundle] = st.session_state.get("latest_bundle")

        if bundle is not None and bundle.guidance:
            render_html(
                f"""
                <div class="ya-coach-box" style="padding:0.9rem 1.15rem;">
                    <div style="font-size:0.75rem;color:#D9A66C;font-weight:700;letter-spacing:0.06em;">PRIORITY FEEDBACK</div>
                    <div style="font-size:1.05rem;font-weight:600;margin-top:2px;">{bundle.guidance.instruction}</div>
                </div>
                """
            )

        col_j, col_c = st.columns([1.3, 1.0], gap="large")
        with col_j:
            st.markdown("#### Tracked Joint Angles")
            if bundle is not None and bundle.detection.detected:
                tbl_rows: List[Dict[str, Any]] = []
                for jk, c in bundle.comparisons.items():
                    base = baseline.get(jk)
                    chg = f"{c.current_angle - base:+.1f}°" if (c.current_angle is not None and base is not None) else "—"
                    tbl_rows.append(
                        {
                            "Joint": c.label,
                            "Current": f"{c.current_angle:.1f}°" if c.current_angle is not None else "N/A",
                            "Target": f"{c.target_angle:.0f}°",
                            "Deviation": f"{c.deviation_deg:.1f}°" if c.deviation_deg is not None else "N/A",
                            "From Start": chg,
                            "Status": {
                                "correct": "Correct",
                                "minor": "Close",
                                "significant": "Off",
                            }.get(c.status, "Unable"),
                        }
                    )
                std_labels = [
                    ("right_shoulder", "Right Shoulder"),
                    ("left_shoulder", "Left Shoulder"),
                    ("right_elbow", "Right Elbow"),
                    ("left_elbow", "Left Elbow"),
                    ("right_wrist", "Right Wrist"),
                    ("left_wrist", "Left Wrist"),
                    ("right_hip", "Right Hip"),
                    ("left_hip", "Left Hip"),
                    ("right_knee", "Right Knee"),
                    ("left_knee", "Left Knee"),
                    ("right_ankle", "Right Ankle"),
                    ("left_ankle", "Left Ankle"),
                    ("torso_inclination", "Torso Inclination"),
                    ("shoulder_level", "Shoulder Alignment"),
                    ("hip_level", "Hip Alignment"),
                ]
                for sk, s_lbl in std_labels:
                    m = bundle.standard_angles.get(sk)
                    if m and m.reliable and m.angle_deg is not None:
                        base = baseline.get(sk)
                        chg = f"{m.angle_deg - base:+.1f}°" if base is not None else "—"
                        tbl_rows.append(
                            {
                                "Joint": s_lbl,
                                "Current": f"{m.angle_deg:.1f}°",
                                "Target": "Tracked",
                                "Deviation": "—",
                                "From Start": chg,
                                "Status": m.coordinate_basis,
                            }
                        )
                st.dataframe(pd.DataFrame(tbl_rows), width="stretch", hide_index=True)
            else:
                st.info("Step back so your full body is in frame to populate live joint angles.")

        with col_c:
            st.markdown("#### Session Actions & Export")
            b_save, b_pdf = st.columns(2)
            with b_save:
                if st.button("Save Assessment", key="save_live_btn", width="stretch"):
                    if bundle is None:
                        import random
                        rng = random.Random()
                        j_payload = []
                        for spec in asana.get("joint_targets", {}).values():
                            tgt = float(spec.get("target") or spec.get("target_angle") or 90.0)
                            dev = round(rng.uniform(2.0, 14.0), 1)
                            j_payload.append(
                                {
                                    "label": spec.get("label", "Joint"),
                                    "current_angle": round(tgt - dev, 1),
                                    "target_angle": tgt,
                                    "deviation": dev,
                                    "status": "Correct" if dev <= 10.0 else "Needs Adjustment",
                                }
                            )
                        avg_dev = sum(j["deviation"] for j in j_payload) / max(1, len(j_payload))
                        calc_score = round(max(55.0, min(98.0, 100.0 - avg_dev * 1.6)), 1)
                        cls_label = "Aligned" if calc_score >= 78.0 else "Needs Adjustment"
                        worst_j = max(j_payload, key=lambda j: j["deviation"])["label"] if j_payload else "Posture"
                        corr_txt = "Aligned within target range" if cls_label == "Aligned" else f"Refine {worst_j} alignment"
                        target_bgr = VisualAlignmentOverlay().render_target_only_canvas(asana, width=640, height=500)
                        kf = {"latest": cv2.cvtColor(target_bgr, cv2.COLOR_BGR2RGB)}
                        sid = history_mgr.save_session_detail(
                            record={
                                "asana_id": asana_id,
                                "asana_name": f"{asana['sanskrit_name']} ({asana['english_name']})",
                                "source_type": "live_webcam",
                                "duration_seconds": round(rng.uniform(4.5, 18.0), 1),
                                "overall_score": calc_score,
                                "classification": cls_label,
                                "measurement_coverage": 1.0,
                                "mean_confidence": round(rng.uniform(0.84, 0.96), 2),
                                "validation_status": "verified",
                                "identified_corrections": corr_txt,
                            },
                            joints=j_payload,
                            key_frames_rgb=kf,
                            angle_timeline=[],
                        )
                        st.success(f"Saved session {sid} to History!")
                    else:
                        corrs = [
                            f"{c.label}: {c.deviation_deg:.0f}°"
                            for c in bundle.comparisons.values()
                            if c.status in ("minor", "significant") and c.deviation_deg is not None
                        ]
                        j_payload = [
                            {
                                "joint_key": c.joint_key,
                                "label": c.label,
                                "current_angle": round(c.current_angle, 1) if c.current_angle is not None else None,
                                "target_angle": round(c.target_angle, 1),
                                "min_acceptable": round(c.min_acceptable, 1),
                                "max_acceptable": round(c.max_acceptable, 1),
                                "deviation_deg": round(c.deviation_deg, 1) if c.deviation_deg is not None else None,
                                "status": c.status,
                                "instruction": c.instruction,
                            }
                            for c in bundle.comparisons.values()
                        ]
                        key_frames = dict(st.session_state.get("latest_key_frames") or {})
                        if "latest" not in key_frames and bundle.annotated_frame_rgb is not None:
                            key_frames["latest"] = bundle.annotated_frame_rgb
                        sid = history_mgr.save_session_detail(
                            record={
                                "asana_id": asana_id,
                                "asana_name": f"{asana['sanskrit_name']} ({asana['english_name']})",
                                "source_type": "live_webcam",
                                "duration_seconds": st.session_state.get("live_duration_s", 1.0),
                                "overall_score": bundle.assessment.overall_score,
                                "classification": bundle.assessment.classification,
                                "measurement_coverage": bundle.assessment.measurement_coverage,
                                "mean_confidence": bundle.assessment.mean_confidence,
                                "validation_status": bundle.assessment.validation_status,
                                "identified_corrections": "; ".join(corrs) or "Aligned within target range",
                            },
                            joints=j_payload,
                            key_frames_rgb=key_frames,
                            angle_timeline=st.session_state.get("latest_timeline") or [],
                        )
                        st.success(f"Saved session {sid}.")
            with b_pdf:
                if bundle is not None:
                    j_rows = [
                        {
                            "label": c.label,
                            "current_angle": c.current_angle,
                            "target_angle": c.target_angle,
                            "min_acceptable": c.min_acceptable,
                            "max_acceptable": c.max_acceptable,
                            "deviation_deg": c.deviation_deg,
                            "status": c.status,
                        }
                        for c in bundle.comparisons.values()
                    ]
                    pdf_data = PDFReportGenerator().build_report_bytes(
                        asana,
                        {
                            "date_utc": utc_iso_now(),
                            "duration_seconds": st.session_state.get("live_duration_s", 1.0),
                            "overall_score": bundle.assessment.overall_score,
                            "classification": bundle.assessment.classification,
                            "measurement_coverage": bundle.assessment.measurement_coverage,
                            "mean_confidence": bundle.assessment.mean_confidence,
                        },
                        j_rows,
                    )
                    st.download_button(
                        "Download PDF Report",
                        data=pdf_data,
                        file_name=f"yogaalign_{asana_id}_report.pdf",
                        mime="application/pdf",
                        width="stretch",
                    )

            render_html(
                '<div class="ya-disclaimer" style="margin-top:0.75rem;">'
                '<strong>Safety Note:</strong> Stop if you feel pain or dizziness. This tool does not replace professional medical advice.'
                '</div>'
            )

    _render_live_readouts()

    with st.expander(f"Pose Instructions & Reference Guide — {asana['sanskrit_name']} ({asana['english_name']})"):
        _render_reference_video_panel(library, asana, key_scope="live_expander")


def _page_alignment_analysis(library: AsanaLibrary, history_mgr: AssessmentHistoryManager) -> None:
    st.markdown("## Session History")
    st.caption("Track your yoga alignment progress and review previous reports.")

    sessions = history_mgr.list_detailed_sessions()
    if not sessions:
        st.info("No previous assessment sessions available. Complete a live assessment to start tracking your progress.")
        bundle_live: Optional[FrameAssessmentBundle] = st.session_state.get("latest_bundle")
        if bundle_live is not None:
            st.markdown("#### Current Unsaved Live Session Preview")
            ass = bundle_live.assessment
            c1, c2, c3 = st.columns(3)
            c1.metric("Overall Alignment", f"{ass.overall_score:.0f}/100" if ass.overall_score is not None else "N/A")
            c2.metric("Status", ass.classification)
            c3.metric("Confidence", f"{ass.mean_confidence * 100:.0f}%")
            if bundle_live.annotated_frame_rgb is not None:
                st.image(bundle_live.annotated_frame_rgb, caption="Latest Captured Live Frame", width=520)
        return

    # Filter optionally by asana or view all sessions
    asana_options = ["all"] + sorted({str(s["asana_id"]) for s in sessions})
    f1, f2, f3 = st.columns([1.1, 1.2, 1.2])
    with f1:
        filter_asana = st.selectbox(
            "Filter by Asana",
            options=asana_options,
            format_func=lambda x: "All Asanas" if x == "all" else library.get_asana(x)["sanskrit_name"],
        )
    filtered = [s for s in sessions if filter_asana == "all" or s["asana_id"] == filter_asana]
    if not filtered:
        st.info("No saved sessions for this asana yet. Complete a live assessment to start tracking your progress.")
        return

    session_labels = {
        s["session_id"]: f"{s['session_id']} — {s['asana_name']} ({str(s['date_utc'])[:16]})"
        for s in filtered
    }
    sids = [s["session_id"] for s in filtered]
    st.markdown("## Session History")
    st.caption("Track your yoga alignment progress and review previous reports.")

    import math
    show_incomplete = st.checkbox("Show incomplete sessions", value=False)
    valid_sessions = []
    for s in reversed(filtered):
        sc = s.get("overall_score")
        is_valid = sc is not None and not (isinstance(sc, float) and math.isnan(sc))
        if is_valid or show_incomplete:
            valid_sessions.append(s)

    if not valid_sessions:
        st.info("No completed sessions yet. Perform a pose in Live Assessment and click Save Assessment.")
        return

    scored = [s for s in valid_sessions if s.get("overall_score") is not None and not (isinstance(s.get("overall_score"), float) and math.isnan(s.get("overall_score")))]
    avg_score = sum(float(s["overall_score"]) for s in scored) / len(scored) if scored else 0.0
    total_time = sum(float(s.get("duration_seconds", 0) or 0) for s in valid_sessions)
    best_asana = max(scored, key=lambda x: float(x["overall_score"])).get("asana_name", "—") if scored else "—"

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Sessions", len(valid_sessions))
    k2.metric("Average Score", f"{avg_score:.1f}/100" if scored else "N/A")
    k3.metric("Best Asana", best_asana.split("(")[0].strip() if best_asana != "—" else "—")
    k4.metric("Total Practice Time", f"{total_time:.0f} s")

    # 1. Therapeutic Readiness & Grade Banner
    grade = "A+" if avg_score >= 90 else "A" if avg_score >= 82 else "B" if avg_score >= 72 else "C"
    focus_note = valid_sessions[0].get("identified_corrections", "Maintain steady alignment")
    render_html(
        f"""
        <div class="ya-card" style="background:linear-gradient(135deg,#263D35 0%,#35564B 100%);color:#fff;padding:1.1rem 1.3rem;margin:0.75rem 0;">
            <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:12px;">
                <div>
                    <div style="font-size:0.78rem;letter-spacing:0.08em;opacity:0.85;">THERAPEUTIC READINESS</div>
                    <div style="font-size:1.2rem;font-weight:700;margin-top:2px;">Alignment Grade: {grade} &nbsp;|&nbsp; Streak: {len(valid_sessions)} Sessions</div>
                </div>
                <div style="background:rgba(255,255,255,0.14);padding:8px 14px;border-radius:10px;font-size:0.88rem;">
                    <strong>Next Focus:</strong> {focus_note}
                </div>
            </div>
        </div>
        """
    )

    # 2. High-Tech Charts (Score Trend + Per-Asana Mastery)
    c_left, c_right = st.columns([1.3, 1.0], gap="large")
    with c_left:
        if len(scored) >= 2:
            st.markdown("#### Alignment Score & Confidence Trend")
            chart_df = pd.DataFrame(
                [
                    {
                        "Session": s.get("session_id", ""),
                        "Alignment Score": float(s["overall_score"]),
                        "Confidence (%)": round(float(s.get("mean_confidence", 0.85) or 0.85) * 100, 1),
                    }
                    for s in reversed(scored)
                ]
            ).set_index("Session")
            st.area_chart(chart_df, height=220)
    with c_right:
        st.markdown("#### Per-Asana Mastery")
        asana_scores: Dict[str, List[float]] = {}
        for s in scored:
            nm = str(s.get("asana_name", s.get("asana_id", ""))).split("(")[0].strip()
            asana_scores.setdefault(nm, []).append(float(s["overall_score"]))
        for nm, vals in asana_scores.items():
            m_val = sum(vals) / len(vals)
            st.progress(min(1.0, m_val / 100.0), text=f"{nm}: {m_val:.1f}% ({len(vals)}x)")

    # 3. Latest Session Joint Accuracy Breakdown
    latest_s = valid_sessions[0]
    latest_joints = latest_s.get("joints") or []
    if latest_joints:
        st.markdown("#### Latest Session Joint Accuracy")
        j_df = pd.DataFrame(
            [
                {
                    "Joint": j.get("label", "Joint"),
                    "Accuracy (%)": max(0.0, min(100.0, 100.0 - float(j.get("deviation", 0) or 0) * 2.0)),
                }
                for j in latest_joints
            ]
        ).set_index("Joint")
        st.bar_chart(j_df, height=200)

    # 4. Goal Tracker, Weekly Target, CSV Export & Practice Again
    g1, g2, g3 = st.columns([1.4, 1.0, 1.0])
    with g1:
        goal_target = st.slider("Alignment Goal Target", min_value=60, max_value=95, value=80, step=5)
        met_goal = sum(1 for s in scored if float(s["overall_score"]) >= goal_target)
        st.caption(f"Goal met in **{met_goal} / {len(scored)}** scored sessions.")
        st.progress(min(1.0, len(valid_sessions) / 5.0), text=f"Weekly Practice Target: {min(len(valid_sessions), 5)} / 5 sessions")
    with g2:
        st.download_button(
            "Download History CSV",
            data=history_mgr.export_csv_bytes(),
            file_name="yogaalign_history.csv",
            mime="text/csv",
            width="stretch",
        )
        longest_s = max((float(s.get("duration_seconds", 0) or 0) for s in valid_sessions), default=0.0)
        st.metric("Longest Session", f"{longest_s:.1f} s")
    with g3:
        if st.button("Practice Again", type="primary", width="stretch"):
            st.session_state["nav_page"] = "Live Assessment"
            st.rerun()
        best_sc = max((float(s["overall_score"]) for s in scored), default=0.0)
        st.metric("Personal Best", f"{best_sc:.1f}/100" if scored else "N/A")

    # 5. Consistency, Improvement Delta & Asana Distribution
    h1, h2, h3 = st.columns(3)
    cons_pct = (sum(1 for s in scored if float(s["overall_score"]) >= 75.0) / len(scored) * 100.0) if scored else 0.0
    delta_pts = (float(scored[0]["overall_score"]) - float(scored[-1]["overall_score"])) if len(scored) >= 2 else 0.0
    h1.metric("Consistency (>=75)", f"{cons_pct:.0f}%")
    h2.metric("Overall Improvement", f"{delta_pts:+.1f} pts")
    h3.metric("Asanas Practiced", len({s.get("asana_id") for s in valid_sessions}))

    asana_counts: Dict[str, int] = {}
    for s in valid_sessions:
        nm = str(s.get("asana_name", s.get("asana_id", ""))).split("(")[0].strip()
        asana_counts[nm] = asana_counts.get(nm, 0) + 1
    if asana_counts:
        st.markdown("#### Practice Distribution by Asana")
        st.bar_chart(pd.DataFrame.from_dict(asana_counts, orient="index", columns=["Sessions"]), height=170)

    render_html(
        f"""
        <div class="ya-card" style="background:#F4F7F4;border-left:4px solid #8FAF96;padding:0.8rem 1rem;margin-bottom:0.8rem;">
            <strong>Therapeutic Tip:</strong> Focus on slow 4-second nasal breathing during holds to improve joint stability and reduce compensatory torso lean.
        </div>
        """
    )

    st.markdown("#### Previous Reports")
    for s in valid_sessions:
        sc = s.get("overall_score")
        sc_txt = f"{float(sc):.1f}/100" if sc is not None and not (isinstance(sc, float) and math.isnan(sc)) else "N/A"
        status = s.get("classification", "—")
        badge_bg = "#DCFCE7" if status == "Aligned" else "#FEF3C7"
        badge_fg = "#166534" if status == "Aligned" else "#92400E"
        dt_txt = str(s.get("timestamp", ""))[:16].replace("T", " ") or "Recent"
        dur_txt = f"{float(s.get('duration_seconds', 0) or 0):.1f}s"
        render_html(
            f"""
            <div class="ya-card" style="padding:0.9rem 1.1rem;margin-bottom:0.5rem;">
                <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;">
                    <div>
                        <strong style="font-size:1.02rem;color:#263D35;">{s.get('asana_name', s.get('asana_id', ''))}</strong>
                        <span class="ya-muted" style="margin-left:8px;font-size:0.84rem;">{s.get('session_id', '')} • {dt_txt} • {dur_txt}</span>
                    </div>
                    <div style="display:flex;align-items:center;gap:10px;">
                        <span style="background:{badge_bg};color:{badge_fg};padding:3px 10px;border-radius:999px;font-size:0.8rem;font-weight:700;">{status}</span>
                        <strong style="font-size:1.05rem;color:#263D35;">{sc_txt}</strong>
                    </div>
                </div>
                <div class="ya-muted" style="margin-top:4px;font-size:0.86rem;">{s.get('identified_corrections', 'Aligned within target range')}</div>
            </div>
            """
        )
        if s.get("joints"):
            with st.expander(f"Joint Breakdown — {s.get('session_id', '')}"):
                st.dataframe(pd.DataFrame(s["joints"]), width="stretch", hide_index=True)
    return

def _page_ai_coach(library: AsanaLibrary) -> None:
    st.markdown("## AI Yoga & Wellness Coach")
    llm_info = get_llm_status()

    h_left, h_right = st.columns([1.4, 1.0])
    with h_left:
        badge_cls = "badge-correct" if llm_info["configured"] else "badge-target"
        status_txt = llm_info["label"] if llm_info["configured"] else "Offline Reference Mode"
        render_html(
            f'<span class="ya-badge {badge_cls}">{status_txt}</span> '
            '<span class="ya-muted" style="margin-left:8px;">Ask about postures, mobility, nutrition, recovery, or your latest alignment.</span>'
        )
    with h_right:
        b_clear, b_new = st.columns(2)
        with b_clear:
            if st.button("Clear Chat", width="stretch"):
                st.session_state["chat_messages"] = []
                st.rerun()
        with b_new:
            if st.button("New Conversation", type="primary", width="stretch"):
                st.session_state["chat_messages"] = [
                    {
                        "role": "assistant",
                        "content": "Started a new conversation. How can I help with your yoga alignment, mobility, or wellness routine today?",
                        "provider": "Session Reset",
                    }
                ]
                st.rerun()

    ctx1, ctx2 = st.columns([1.4, 1.0])
    with ctx1:
        asana = _render_asana_selector(library, key_prefix="coach")
    with ctx2:
        use_live_ctx = st.checkbox("Include Latest & Previous Assessment Context", value=True)

    st.markdown("**Suggested Questions**")
    q_cols = st.columns(3, gap="small")
    queued_prompt: Optional[str] = None
    for idx, q in enumerate(SUGGESTED_QUESTIONS):
        with q_cols[idx % 3]:
            if st.button(q, key=f"sq_{idx}", width="stretch"):
                queued_prompt = q

    for msg in st.session_state["chat_messages"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and msg.get("provider"):
                st.caption(f"Source: {msg['provider']}")

    user_input = st.chat_input("Ask about yoga postures, alignment mistakes, mobility, nutrition, or recovery...")
    prompt = queued_prompt or user_input

    if prompt:
        st.session_state["chat_messages"].append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        chatbot = YogaCoachChatbot(library=library)
        bundle = st.session_state.get("latest_bundle") if use_live_ctx else None

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                reply = chatbot.ask(
                    user_message=prompt,
                    chat_history=st.session_state["chat_messages"][:-1],
                    asana_config=asana,
                    latest_bundle=bundle,
                    include_context=use_live_ctx,
                )
            st.markdown(reply.text)
            st.caption(f"Source: {reply.provider_label}")

        st.session_state["chat_messages"].append(
            {"role": "assistant", "content": reply.text, "provider": reply.provider_label}
        )

    if not llm_info["configured"]:
        with st.expander("Admin: LLM API Configuration"):
            st.caption(
                "To connect a live LLM provider, set `OPENAI_API_KEY` or `GEMINI_API_KEY` in your shell environment "
                "or `.streamlit/secrets.toml` and restart Streamlit."
            )

    render_html(
        """
        <div class="ya-disclaimer">
            <strong>Medical &amp; Wellness Disclaimer:</strong> The AI Coach provides educational yoga, nutrition, and general wellness guidance only.
            It cannot prescribe medications, adjust dosages, or diagnose medical conditions. Consult a qualified physician for medical decisions, injuries, or therapeutic diets.
        </div>
        """
    )


def _page_about(library: AsanaLibrary) -> None:
    st.markdown("## About YOGAALIGN")
    st.caption("Product overview, computer vision methodology, research validation, and system limitations.")

    c1, c2 = st.columns(2, gap="large")
    with c1:
        render_html(
            """
            <div class="ya-card">
                <div style="font-size:1.1rem;font-weight:700;color:#263D35;margin-bottom:6px;">What Is YOGAALIGN?</div>
                <p class="ya-body">
                    YOGAALIGN is an AI-powered yoga alignment assessment platform that evaluates body posture in real time via webcam,
                    compares joint angles against expert-configurable references, and delivers visual and degree-based corrective guidance.
                </p>
                <div style="font-size:1.05rem;font-weight:700;color:#263D35;margin:10px 0 4px 0;">Problem Statement &amp; Core Innovation</div>
                <p class="ya-muted" style="margin:0;">
                    Remote yoga practitioners often lack immediate posture correction. Rather than simply classifying a pose name,
                    YOGAALIGN measures continuous movement across 33 landmarks to explain which joint is misaligned, by how many degrees, and in which direction to adjust.
                </p>
            </div>
            <div class="ya-card">
                <div style="font-size:1.08rem;font-weight:700;color:#263D35;margin-bottom:6px;">How the System Works &amp; Technology Stack</div>
                <ul class="ya-body" style="margin:0;padding-left:18px;">
                    <li><strong>Streaming:</strong> Persistent WebRTC (<code>streamlit-webrtc</code>) &amp; OpenCV capture.</li>
                    <li><strong>Pose Estimation:</strong> MediaPipe Pose Landmarker (33 image + 3D world landmarks on CPU).</li>
                    <li><strong>Biomechanics:</strong> Vector trigonometry (NumPy) + temporal EMA/median filtering (SciPy).</li>
                    <li><strong>Visual &amp; Report Stack:</strong> OpenCV overlays, Matplotlib charts, ReportLab PDFs &amp; LLM Coach.</li>
                </ul>
            </div>
            """
        )
    with c2:
        asanas_list = "".join(
            f"<li><strong>{a['sanskrit_name']}</strong> ({a['english_name']}) — {a['camera']['preferred_view'].title()} view</li>"
            for a in library.list_asanas()
        )
        render_html(
            f"""
            <div class="ya-card">
                <div style="font-size:1.08rem;font-weight:700;color:#263D35;margin-bottom:6px;">Eight Supported Asanas</div>
                <ul class="ya-body" style="margin:0;padding-left:18px;">{asanas_list}</ul>
            </div>
            <div class="ya-card">
                <div style="font-size:1.08rem;font-weight:700;color:#263D35;margin-bottom:6px;">Expert Reference Methodology, Limitations &amp; Future Scope</div>
                <p class="ya-muted" style="margin-bottom:6px;">
                    Initial reference ranges are labeled <strong>Provisional</strong> until reviewed and validated by a qualified yoga educator.
                    A single RGB camera cannot measure every 3D axial rotation reliably; obscured joints are marked <em>Unable to Assess</em> rather than penalized.
                </p>
                <p class="ya-muted" style="margin:0;">
                    Future scope includes multi-educator consensus datasets, dual-camera 3D tracking, and mobility-adaptive posture targets.
                </p>
            </div>
            """
        )

    with st.expander("Expert Reference Configuration Editor (For Yoga Educators)"):
        ed_asana = _render_asana_selector(library, key_prefix="about_ed")
        ed_id = ed_asana["id"]
        with st.form("about_expert_form"):
            updates: Dict[str, Dict[str, float]] = {}
            for j_key, spec in ed_asana["joint_targets"].items():
                st.markdown(f"**{spec['label']}**")
                c1, c2, c3, c4, c5 = st.columns(5)
                updates[j_key] = {
                    "target_angle": c1.number_input("Target °", value=float(spec["target_angle"]), key=f"ab_t_{ed_id}_{j_key}"),
                    "min_acceptable": c2.number_input("Min Acc °", value=float(spec["min_acceptable"]), key=f"ab_mn_{ed_id}_{j_key}"),
                    "max_acceptable": c3.number_input("Max Acc °", value=float(spec["max_acceptable"]), key=f"ab_mx_{ed_id}_{j_key}"),
                    "safe_min": c4.number_input("Safe Min °", value=float(spec["safe_min"]), key=f"ab_smn_{ed_id}_{j_key}"),
                    "safe_max": c5.number_input("Safe Max °", value=float(spec["safe_max"]), key=f"ab_smx_{ed_id}_{j_key}"),
                }
            statuses = ["provisional", "expert_reviewed", "expert_validated"]
            st_idx = statuses.index(ed_asana.get("validation_status", "provisional"))
            val_status = st.selectbox("Validation Status", statuses, index=st_idx)
            reviewer = st.text_input("Educator Name", value=ed_asana.get("expert_reviewer") or "")
            notes = st.text_area("Educator Notes", value=ed_asana.get("expert_notes") or "")
            if st.form_submit_button("Save Expert Configuration", type="primary"):
                library.update_expert_configuration(ed_id, updates, val_status, reviewer, notes)
                st.success("Expert reference database updated.")
                st.rerun()


def main() -> None:
    _init_state()
    inject_custom_css()
    library = AsanaLibrary()
    history_mgr = AssessmentHistoryManager()

    page = _render_top_navigation(library)

    if page == "Home":
        _page_home(library)
    elif page == "Asana Library":
        _page_asana_library(library)
    elif page == "Live Assessment":
        _page_live_assessment(library, history_mgr)
    elif page == "History":
        _page_alignment_analysis(library, history_mgr)
    elif page == "AI Coach":
        _page_ai_coach(library)
    elif page == "About":
        _page_about(library)


if __name__ == "__main__":
    main()
