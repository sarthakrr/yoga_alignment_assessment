"""Comprehensive unit and end-to-end tests for YOGAALIGN."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Dict

import cv2
import numpy as np
import pytest

from modules.alignment_assessment import AlignmentAssessor
from modules.angle_calculation import (
    AngleCalculationEngine,
    LandmarkPoint,
    compute_signed_angle_2d,
    compute_three_point_angle,
)
from modules.asana_library import AsanaLibrary
from modules.camera_calibration import CameraCalibrator
from modules.corrective_feedback import CorrectiveFeedbackEngine
from modules.movement_tracking import MovementTracker
from modules.pose_detection import PoseDetector
from modules.reference_comparison import ReferenceComparator
from modules.report_generator import AssessmentHistoryManager, PDFReportGenerator
from modules.research_evaluation import ResearchEvaluator
from modules.video_processing import YogaAssessmentPipeline
from modules.visual_alignment import VisualAlignmentOverlay
from utils.filters import TemporalAngleFilter
from utils.helpers import IMAGES_DIR, POSE_LANDMARK_NAMES


def _make_standing_landmarks(knee_angle_bend: bool = False) -> Dict[str, LandmarkPoint]:
    """Create a synthetic 33-landmark upright person for deterministic testing."""
    pts: Dict[str, tuple[float, float]] = {
        "nose": (0.50, 0.14),
        "left_eye_inner": (0.49, 0.13),
        "left_eye": (0.48, 0.13),
        "left_eye_outer": (0.47, 0.13),
        "right_eye_inner": (0.51, 0.13),
        "right_eye": (0.52, 0.13),
        "right_eye_outer": (0.53, 0.13),
        "left_ear": (0.46, 0.14),
        "right_ear": (0.54, 0.14),
        "mouth_left": (0.49, 0.16),
        "mouth_right": (0.51, 0.16),
        "left_shoulder": (0.42, 0.26),
        "right_shoulder": (0.58, 0.26),
        "left_elbow": (0.40, 0.39),
        "right_elbow": (0.60, 0.39),
        "left_wrist": (0.39, 0.51),
        "right_wrist": (0.61, 0.51),
        "left_pinky": (0.39, 0.53),
        "right_pinky": (0.61, 0.53),
        "left_index": (0.39, 0.53),
        "right_index": (0.61, 0.53),
        "left_thumb": (0.40, 0.52),
        "right_thumb": (0.60, 0.52),
        "left_hip": (0.45, 0.52),
        "right_hip": (0.55, 0.52),
        "left_knee": (0.45, 0.72),
        "right_knee": (0.55, 0.72),
        "left_ankle": (0.45, 0.90),
        "right_ankle": (0.55, 0.90),
        "left_heel": (0.45, 0.92),
        "right_heel": (0.55, 0.92),
        "left_foot_index": (0.44, 0.93),
        "right_foot_index": (0.56, 0.93),
    }
    if knee_angle_bend:
        pts["left_knee"] = (0.36, 0.70)
        pts["left_ankle"] = (0.45, 0.88)

    out: Dict[str, LandmarkPoint] = {}
    for name in POSE_LANDMARK_NAMES:
        x, y = pts[name]
        out[name] = LandmarkPoint(
            name=name,
            x=x,
            y=y,
            z=0.0,
            visibility=0.95,
            world_x=x - 0.5,
            world_y=y - 0.5,
            world_z=0.0,
        )
    return out


def test_geometric_angle_engine_cases() -> None:
    assert compute_three_point_angle([1, 0], [0, 0], [1, 0]) == pytest.approx(0.0, abs=1e-4)
    assert compute_three_point_angle([1, 0], [0, 0], [0, 1]) == pytest.approx(90.0, abs=1e-4)
    assert compute_three_point_angle([-1, 0], [0, 0], [1, 0]) == pytest.approx(180.0, abs=1e-4)
    assert compute_three_point_angle([1, 0], [0, 0], [1, 1]) == pytest.approx(45.0, abs=1e-4)
    # Zero-length vector handling
    assert compute_three_point_angle([0, 0], [0, 0], [1, 0]) is None
    # Non-finite handling
    assert compute_three_point_angle([np.nan, 0], [0, 0], [1, 0]) is None
    # Signed 2D angle
    assert compute_signed_angle_2d([0, -1], [1, -1]) == pytest.approx(45.0, abs=1e-4)
    assert compute_signed_angle_2d([0, -1], [-1, -1]) == pytest.approx(-45.0, abs=1e-4)


def test_eight_asanas_configured_and_provisional() -> None:
    lib = AsanaLibrary()
    ids = lib.list_asana_ids()
    expected = {
        "tadasana",
        "vrikshasana",
        "trikonasana",
        "virabhadrasana_ii",
        "adho_mukha_svanasana",
        "bhujangasana",
        "setu_bandhasana",
        "balasana",
    }
    assert set(ids) == expected
    for aid in ids:
        cfg = lib.get_asana(aid)
        assert cfg["validation_status"] in ("provisional", "expert_reviewed", "expert_validated")
        assert len(cfg["joint_targets"]) >= 3
        assert aid in cfg["reference_video"]


def test_temporal_filter_and_movement_tracker() -> None:
    filt = TemporalAngleFilter(alpha=0.5, window_size=5, max_jump_deg=35.0)
    assert filt.update("k", 170.0) == pytest.approx(170.0)
    # Single-frame spike should be rejected
    assert filt.update("k", 40.0) == pytest.approx(170.0)

    tracker = MovementTracker(transition_velocity_threshold=45.0)
    lms = _make_standing_landmarks()
    engine = AngleCalculationEngine()
    std = engine.compute_standard_angles(lms, aspect_ratio=1.0)
    s1 = tracker.update(0.0, lms, std, 0.95)
    assert s1.phase in ("holding", "adjusting")

    # Rapid change triggers transitioning state
    std2 = dict(std)
    std2["left_knee"] = type(std["left_knee"])("left_knee", 95.0, "3d_world", 0.95, True)
    s2 = tracker.update(0.2, lms, std2, 0.95)
    assert s2.is_transitioning is True
    assert s2.phase == "transitioning"


def test_scoring_coverage_and_corrective_feedback() -> None:
    lib = AsanaLibrary()
    tadasana = lib.get_asana("tadasana")
    engine = AngleCalculationEngine()
    comp = ReferenceComparator()
    assessor = AlignmentAssessor()
    coach = CorrectiveFeedbackEngine(min_persistence_frames=1)
    tracker = MovementTracker()

    # Good standing pose
    good_lms = _make_standing_landmarks(knee_angle_bend=False)
    meas, roles = engine.compute_asana_angles(good_lms, tadasana, aspect_ratio=1.0)
    comparisons = comp.compare(meas, tadasana)
    result = assessor.evaluate(comparisons, tadasana)
    assert result.overall_score is not None and result.overall_score >= 82.0
    assert result.classification == "Correct Alignment"
    mv = tracker.update(0.0, good_lms, engine.compute_standard_angles(good_lms, 1.0), 0.95)
    guid = coach.generate(comparisons, result, mv)
    assert "correct alignment" in guid.instruction.lower()

    # Low visibility must NOT give artificial high score or penalize as posture error
    hidden_lms = {
        k: LandmarkPoint(k, v.x, v.y, v.z, 0.10) for k, v in good_lms.items()
    }
    meas_low, _ = engine.compute_asana_angles(hidden_lms, tadasana, aspect_ratio=1.0)
    comp_low = comp.compare(meas_low, tadasana)
    res_low = assessor.evaluate(comp_low, tadasana)
    assert res_low.overall_score is None
    assert res_low.classification == "Unable to Assess"


def test_camera_calibrator_and_visual_overlay() -> None:
    lib = AsanaLibrary()
    cal = CameraCalibrator()
    lms = _make_standing_landmarks()
    st = cal.assess_framing(lms, lib.get_asana("tadasana"))
    assert st.ready is True
    assert st.detected_view == "front"

    # Out-of-frame foot test
    lms_clip = dict(lms)
    lms_clip["left_ankle"] = LandmarkPoint("left_ankle", 0.45, 0.99, 0.0, 0.9)
    st_clip = cal.assess_framing(lms_clip, lib.get_asana("tadasana"))
    assert any("outside the camera edge" in msg for msg in st_clip.instructions)

    # Visual overlay drawing
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    engine = AngleCalculationEngine()
    tadasana = lib.get_asana("tadasana")
    meas, roles = engine.compute_asana_angles(lms, tadasana, aspect_ratio=640 / 360)
    comparisons = ReferenceComparator().compare(meas, tadasana)
    overlay = VisualAlignmentOverlay()
    rendered = overlay.render(frame, lms, tadasana, comparisons, roles)
    assert rendered.shape == frame.shape
    assert np.sum(rendered) > 0


def test_pose_landmarker_on_real_hero_image() -> None:
    hero_path = IMAGES_DIR / "hero_yoga.jpg"
    assert hero_path.exists()
    img = cv2.imread(str(hero_path))
    assert img is not None

    lib = AsanaLibrary()
    vrikshasana = lib.get_asana("vrikshasana")
    pipe = YogaAssessmentPipeline(running_mode="IMAGE")
    try:
        bundle = pipe.process_frame(img, vrikshasana)
    finally:
        pipe.close()

    assert bundle.detection.detected is True
    assert len(bundle.detection.landmarks) == 33
    assert bundle.detection.inference_ms > 0.0
    assert bundle.assessment.measurement_coverage > 0.5
    assert bundle.annotated_frame_rgb.shape[:2] == img.shape[:2]


def test_webrtc_camera_processor_lifecycle() -> None:
    import av
    from modules.camera_streaming import YogaWebRTCProcessor

    lib = AsanaLibrary()
    vrik = lib.get_asana("vrikshasana")
    proc = YogaWebRTCProcessor(vrik)

    # Before any frames arrive
    t_wait = proc.get_telemetry(is_webrtc_playing=False)
    assert t_wait.status_label == "Waiting for camera permission"
    assert t_wait.is_receiving_frames is False

    t_conn = proc.get_telemetry(is_webrtc_playing=True)
    assert t_conn.status_label == "Camera connecting"

    # Feed a real human yoga frame via av.VideoFrame with explicit PTS & time_base
    from fractions import Fraction

    img_bgr = cv2.imread(str(IMAGES_DIR / "vrikshasana.jpg"))
    assert img_bgr is not None
    av_frame = av.VideoFrame.from_ndarray(img_bgr, format="bgr24")
    av_frame.pts = 1001
    av_frame.time_base = Fraction(1, 30)
    out_frame = proc.recv(av_frame)
    assert out_frame.pts == 1001
    assert out_frame.time_base == Fraction(1, 30)
    out_bgr = out_frame.to_ndarray(format="bgr24")
    assert out_bgr.shape[2] == 3

    t_live = proc.get_telemetry(is_webrtc_playing=True)
    assert t_live.is_receiving_frames is True
    assert t_live.frames_received == 1
    assert t_live.bundle is not None and t_live.bundle.detection.detected is True

    # Pause keeps live frame flowing without destroying stream
    proc.update_settings(vrik, paused=True)
    paused_frame = proc.recv(av_frame)
    assert paused_frame.pts == 1001
    t_paused = proc.get_telemetry(is_webrtc_playing=True)
    assert "paused" in t_paused.status_label.lower()

    t_disc = proc.get_telemetry(is_webrtc_playing=False)
    assert t_disc.status_label == "Camera disconnected"
    proc.on_ended()


def test_all_eight_asanas_webrtc_and_posture_change() -> None:
    import av
    from fractions import Fraction
    from modules.camera_streaming import YogaWebRTCProcessor

    lib = AsanaLibrary()
    for aid in lib.list_asana_ids():
        cfg = lib.get_asana(aid)
        assert "assets/reference_videos/" in cfg["reference_video"]
        img = cv2.imread(str(IMAGES_DIR / f"{aid}.jpg"))
        assert img is not None, f"Missing photo for {aid}"
        proc = YogaWebRTCProcessor(cfg)
        try:
            av_f = av.VideoFrame.from_ndarray(img, format="bgr24")
            av_f.pts = 100
            av_f.time_base = Fraction(1, 30)
            out_f = proc.recv(av_f)
            assert out_f.pts == 100
            tel = proc.get_telemetry(is_webrtc_playing=True)
            assert tel.is_receiving_frames is True
            assert tel.bundle is not None
            assert tel.bundle.detection.detected is True, f"Pose not detected for {aid}"
            assert len(tel.bundle.comparisons) >= 3
        finally:
            proc.on_ended()


def test_ai_coach_chatbot_and_medical_safety() -> None:
    from modules.ai_coach import YogaCoachChatbot

    lib = AsanaLibrary()
    bot = YogaCoachChatbot(library=lib)

    # Medical safety enforcement
    unsafe = bot.ask("What medicine should I take and what mg dosage to cure my back pain?", [])
    assert unsafe.safety_notice_triggered is True
    assert "cannot prescribe" in unsafe.text.lower()

    # Yoga & wellness fallback responses
    resp_pose = bot.ask("How do I perform Vrikshasana correctly?", [], asana_config=lib.get_asana("vrikshasana"))
    assert "vrikshasana" in resp_pose.text.lower()

    resp_nutr = bot.ask("What should I eat before yoga?", [])
    assert "before practice" in resp_nutr.text.lower()


def test_mirror_display_preserves_anatomical_angles() -> None:
    lib = AsanaLibrary()
    tri = lib.get_asana("trikonasana")
    img = cv2.imread(str(IMAGES_DIR / "trikonasana.jpg"))
    assert img is not None

    pipe = YogaAssessmentPipeline(running_mode="IMAGE")
    try:
        b_norm = pipe.process_frame(img, tri, mirror_display=False)
        b_mir = pipe.process_frame(img, tri, mirror_display=True)
    finally:
        pipe.close()

    for k in b_norm.comparisons:
        assert b_norm.comparisons[k].current_angle == pytest.approx(b_mir.comparisons[k].current_angle, abs=1e-4)
    assert not np.array_equal(b_norm.annotated_frame_rgb, b_mir.annotated_frame_rgb)


def test_session_detail_storage_and_coach_comparison(tmp_path: Path) -> None:
    from modules.ai_coach import YogaCoachChatbot

    hist_csv = tmp_path / "assessment_history.csv"
    mgr = AssessmentHistoryManager(csv_path=hist_csv)
    assert mgr.list_detailed_sessions() == []

    fake_frame_1 = np.full((120, 160, 3), 80, dtype=np.uint8)
    fake_frame_2 = np.full((120, 160, 3), 180, dtype=np.uint8)
    sid1 = mgr.save_session_detail(
        record={
            "asana_id": "vrikshasana",
            "asana_name": "Vrikshasana (Tree Pose)",
            "source_type": "live_webcam",
            "duration_seconds": 10.0,
            "overall_score": 70.0,
            "classification": "Slight Misalignment",
            "measurement_coverage": 1.0,
            "mean_confidence": 0.9,
            "validation_status": "provisional",
            "identified_corrections": "Standing Knee: 12°",
        },
        joints=[{"joint_key": "standing_knee", "label": "Standing Knee", "current_angle": 153.0, "target_angle": 175.0, "deviation_deg": 12.0, "status": "minor"}],
        key_frames_rgb={"initial": fake_frame_1},
        angle_timeline=[{"time_s": 0.5, "overall_score": 70.0}],
    )
    sid2 = mgr.save_session_detail(
        record={
            "asana_id": "vrikshasana",
            "asana_name": "Vrikshasana (Tree Pose)",
            "source_type": "live_webcam",
            "duration_seconds": 12.0,
            "overall_score": 88.0,
            "classification": "Correct Alignment",
            "measurement_coverage": 1.0,
            "mean_confidence": 0.95,
            "validation_status": "provisional",
            "identified_corrections": "Aligned within target range",
        },
        joints=[{"joint_key": "standing_knee", "label": "Standing Knee", "current_angle": 173.0, "target_angle": 175.0, "deviation_deg": 0.0, "status": "correct"}],
        key_frames_rgb={"peak": fake_frame_2},
        angle_timeline=[{"time_s": 0.5, "overall_score": 82.0}, {"time_s": 1.0, "overall_score": 88.0}],
    )

    loaded = mgr.list_detailed_sessions("vrikshasana")
    assert len(loaded) == 2
    assert loaded[0]["session_id"] == sid1 and Path(loaded[0]["frames"]["initial"]).exists()
    assert loaded[1]["session_id"] == sid2 and Path(loaded[1]["frames"]["peak"]).exists()

    bot = YogaCoachChatbot(library=AsanaLibrary(), history_mgr=mgr)
    rep = bot.ask("What improvements have I made compared with my previous session?", [])
    assert "+18.0" in rep.text or "88.0" in rep.text


def test_mandatory_live_movement_and_sync_scenarios() -> None:
    """Verify dynamic arm/knee/torso movement, synchronized Target-vs-Current canvas, and pause/resume/restart."""
    import av
    from fractions import Fraction
    from modules.camera_streaming import LiveAssessmentController

    lib = AsanaLibrary()
    vrik = lib.get_asana("vrikshasana")
    tad = lib.get_asana("tadasana")
    ctrl = LiveAssessmentController(vrik)

    # 1-2. Start Camera preview then Start Assessment
    ctrl.update_settings(vrik, paused=False, assessing=False)
    img_vrik = cv2.imread(str(IMAGES_DIR / "vrikshasana.jpg"))
    av_v = av.VideoFrame.from_ndarray(img_vrik, format="bgr24")
    av_v.pts = 10
    av_v.time_base = Fraction(1, 30)
    prev_out = ctrl.process_av_frame(av_v)
    assert prev_out.pts == 10
    tel_prev = ctrl.get_telemetry(True)
    assert "Preview mode" in tel_prev.status_label

    ctrl.update_settings(vrik, paused=False, assessing=True)
    ctrl.capture_new_baseline()
    av_v.pts = 20
    _ = ctrl.process_av_frame(av_v)
    tel_vrik = ctrl.get_telemetry(True)
    assert tel_vrik.bundle is not None and tel_vrik.bundle.detection.detected
    assert "right_wrist" in tel_vrik.bundle.standard_angles
    assert "left_wrist" in tel_vrik.bundle.standard_angles

    # 3-6. Dynamic movement verification across arm raising, arm lowering, knee bend, torso tilt
    engine = AngleCalculationEngine()
    overlay = VisualAlignmentOverlay()
    lms_base = _make_standing_landmarks(knee_angle_bend=False)
    lms_bent = _make_standing_landmarks(knee_angle_bend=True)

    # Raise right arm (wrist & elbow higher than shoulder) vs lowered right arm
    lms_arm_low = dict(lms_base)
    lms_arm_low["right_elbow"] = LandmarkPoint("right_elbow", 0.61, 0.39, 0.0, 0.95, 0.11, -0.11, 0.0)
    lms_arm_low["right_wrist"] = LandmarkPoint("right_wrist", 0.62, 0.51, 0.0, 0.95, 0.12, 0.01, 0.0)

    lms_arm_high = dict(lms_base)
    lms_arm_high["right_elbow"] = LandmarkPoint("right_elbow", 0.63, 0.14, 0.0, 0.95, 0.13, -0.36, 0.0)
    lms_arm_high["right_wrist"] = LandmarkPoint("right_wrist", 0.63, 0.05, 0.0, 0.95, 0.13, -0.45, 0.0)

    ang_low = engine.compute_standard_angles(lms_arm_low, 1.0)["right_shoulder"].angle_deg
    ang_high = engine.compute_standard_angles(lms_arm_high, 1.0)["right_shoulder"].angle_deg
    assert ang_high is not None and ang_low is not None and ang_high > ang_low + 80.0

    # Knee bend updates knee angle
    k_straight = engine.compute_standard_angles(lms_base, 1.0)["left_knee"].angle_deg
    k_bent = engine.compute_standard_angles(lms_bent, 1.0)["left_knee"].angle_deg
    assert k_straight is not None and k_bent is not None and k_straight > k_bent + 15.0

    # Torso lateral tilt updates torso_lateral_tilt
    lms_tilt = dict(lms_base)
    lms_tilt["left_shoulder"] = LandmarkPoint("left_shoulder", 0.50, 0.27, 0.0, 0.95)
    lms_tilt["right_shoulder"] = LandmarkPoint("right_shoulder", 0.66, 0.25, 0.0, 0.95)
    tilt_base = engine.compute_standard_angles(lms_base, 1.0)["torso_lateral_tilt"].angle_deg
    tilt_moved = engine.compute_standard_angles(lms_tilt, 1.0)["torso_lateral_tilt"].angle_deg
    assert tilt_base is not None and tilt_moved is not None and abs(tilt_moved - tilt_base) > 5.0

    # 12. Synchronized Target vs Current diagram matches live frame data
    meas, roles = engine.compute_asana_angles(lms_base, tad, 640 / 480)
    comps = ReferenceComparator().compare(meas, tad)
    diag = overlay.render_target_vs_current_canvas(tad, lms_base, lms_base, comps, roles)
    assert diag.shape == (480, 640, 3)

    # 9-11. Switch asana, pause/resume, restart
    ctrl.update_settings(tad, paused=True, assessing=True)
    av_v.pts = 30
    _ = ctrl.process_av_frame(av_v)
    assert "paused" in ctrl.get_telemetry(True).status_label.lower()

    ctrl.update_settings(tad, paused=False, assessing=True)
    ctrl.reset_session()
    assert ctrl.get_telemetry(False).frames_received == 0
    ctrl.close()


def test_target_only_fk_canvas_and_tolerance_modes() -> None:
    lib = AsanaLibrary()
    overlay = VisualAlignmentOverlay()
    for aid in lib.list_asana_ids():
        cfg = lib.get_asana(aid)
        canvas = overlay.render_target_only_canvas(cfg, width=640, height=500)
        assert canvas.shape == (500, 640, 3)

    # Tolerance mode Gentle vs Strict
    comp = ReferenceComparator(hysteresis_deg=3.0)
    tad = lib.get_asana("tadasana")
    engine = AngleCalculationEngine()
    lms = _make_standing_landmarks(knee_angle_bend=True)
    meas, _ = engine.compute_asana_angles(lms, tad, 1.0)
    c_gentle = comp.compare(meas, tad, tolerance_mode="Gentle")
    c_strict = comp.compare(meas, tad, tolerance_mode="Strict")
    assert c_gentle["left_knee"].max_acceptable >= c_strict["left_knee"].max_acceptable


def test_eight_human_asana_card_thumbnails() -> None:
    lib = AsanaLibrary()
    for aid in lib.list_asana_ids():
        card_p = IMAGES_DIR / "cards" / f"{aid}.jpg"
        assert card_p.exists(), f"Missing human photo card for {aid}"
        img = cv2.imread(str(card_p))
        assert img is not None and img.shape[:2] == (600, 800)


def test_reports_history_and_research_evaluation(tmp_path: Path) -> None:
    hist_csv = tmp_path / "history.csv"
    mgr = AssessmentHistoryManager(csv_path=hist_csv)
    assert mgr.load_history().empty
    df = mgr.append_record(
        {
            "asana_id": "tadasana",
            "asana_name": "Tadasana (Mountain Pose)",
            "source_type": "pytest",
            "duration_seconds": 12.5,
            "overall_score": 88.0,
            "classification": "Correct Alignment",
            "measurement_coverage": 1.0,
            "mean_confidence": 0.92,
            "validation_status": "provisional",
            "identified_corrections": "None",
        }
    )
    assert len(df) == 1
    assert b"Tadasana" in mgr.export_csv_bytes()

    lib = AsanaLibrary()
    pdf_bytes = PDFReportGenerator().build_report_bytes(
        lib.get_asana("tadasana"),
        df.iloc[0].to_dict(),
        [{"label": "Left Knee", "current_angle": 175.0, "target_angle": 176.0, "min_acceptable": 168.0, "max_acceptable": 180.0, "deviation_deg": 0.0, "status": "correct"}],
    )
    assert pdf_bytes.startswith(b"%PDF")

    evaluator = ResearchEvaluator()
    no_exp = evaluator.evaluate(
        [{"asana_id": "tadasana", "total_frames": 10, "detected_frames": 9, "effective_fps": 22.0, "avg_total_ms": 45.0, "duration_seconds": 2.0, "feedback_stability": 0.9, "joint_summary": []}],
        expert_annotations=[],
    )
    assert no_exp.has_expert_annotations is False
    assert no_exp.status_message == "Awaiting expert validation data."

    with_exp = evaluator.evaluate(
        [{"asana_id": "tadasana", "total_frames": 10, "detected_frames": 10, "effective_fps": 22.0, "avg_total_ms": 45.0, "duration_seconds": 2.0, "feedback_stability": 1.0, "classification": "Correct Alignment", "joint_summary": [{"joint_key": "left_knee", "mean_detected_angle": 174.0, "mean_deviation_deg": 0.0}]}],
        expert_annotations=[{"asana_id": "tadasana", "joint_key": "left_knee", "expert_angle_deg": 176.0, "expert_classification": "Correct Alignment"}],
    )
    assert with_exp.mean_absolute_error_deg == pytest.approx(2.0)
    assert with_exp.expert_agreement_rate == pytest.approx(1.0)


def test_all_eight_asanas_pipeline_execution() -> None:
    lib = AsanaLibrary()
    engine = AngleCalculationEngine()
    comparator = ReferenceComparator()
    assessor = AlignmentAssessor()
    coach = CorrectiveFeedbackEngine(min_persistence_frames=1)
    overlay = VisualAlignmentOverlay()
    lms = _make_standing_landmarks()
    blank = np.zeros((360, 640, 3), dtype=np.uint8)

    for aid in lib.list_asana_ids():
        cfg = lib.get_asana(aid)
        meas, roles = engine.compute_asana_angles(lms, cfg, aspect_ratio=640 / 360)
        comps = comparator.compare(meas, cfg)
        ass = assessor.evaluate(comps, cfg)
        mv = MovementTracker().update(0.0, lms, engine.compute_standard_angles(lms, 640 / 360), 0.95)
        guid = coach.generate(comps, ass, mv)
        vis = overlay.render(blank, lms, cfg, comps, roles, guidance=guid)
        assert len(comps) >= 3
        assert ass.classification in (
            "Correct Alignment",
            "Slight Misalignment",
            "Significant Misalignment",
            "Unable to Assess",
        )
        assert vis.shape == blank.shape


def test_pitch_presentation_and_pdf_export() -> None:
    from modules.pitch_presentation import DEMO_CHECKLIST, build_pitch_pdf_bytes, get_pitch_slides

    slides = get_pitch_slides()
    assert len(slides) == 11
    assert len(DEMO_CHECKLIST) == 10
    pdf_bytes = build_pitch_pdf_bytes(demo_image_path=IMAGES_DIR / "demo_annotated.jpg")
    assert pdf_bytes.startswith(b"%PDF")


def test_pose_landmarker_across_generated_asana_photos() -> None:
    lib = AsanaLibrary()
    pipe = YogaAssessmentPipeline(running_mode="IMAGE")
    try:
        for aid in ("tadasana", "vrikshasana", "trikonasana", "virabhadrasana_ii", "balasana"):
            img_path = IMAGES_DIR / f"{aid}.jpg"
            assert img_path.exists()
            frame = cv2.imread(str(img_path))
            assert frame is not None
            bundle = pipe.process_frame(frame, lib.get_asana(aid))
            assert bundle.detection.detected is True, f"Pose not detected in {aid}.jpg"
            assert len(bundle.detection.landmarks) == 33
    finally:
        pipe.close()


