"""Real-time frame assessment pipeline linking MediaPipe, angle engine, scoring, coaching, and overlays."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Dict, Optional

import cv2
import numpy as np

from modules.alignment_assessment import AlignmentAssessmentResult, AlignmentAssessor
from modules.angle_calculation import AngleCalculationEngine, AngleMeasurement
from modules.camera_calibration import CameraCalibrationStatus, CameraCalibrator
from modules.corrective_feedback import CorrectiveFeedbackEngine, CorrectiveGuidance
from modules.movement_tracking import MovementState, MovementTracker
from modules.pose_detection import PoseDetectionResult, PoseDetector
from modules.reference_comparison import JointComparison, ReferenceComparator
from modules.visual_alignment import VisualAlignmentOverlay
from utils.filters import TemporalAngleFilter
from utils.helpers import load_alignment_rules


@dataclass
class FrameAssessmentBundle:
    """Complete per-frame output linking CV, math, coaching, and overlay rendering."""

    annotated_frame_rgb: np.ndarray
    detection: PoseDetectionResult
    standard_angles: Dict[str, AngleMeasurement]
    asana_angles: Dict[str, AngleMeasurement]
    comparisons: Dict[str, JointComparison]
    assessment: AlignmentAssessmentResult
    movement: MovementState
    guidance: CorrectiveGuidance
    calibration: CameraCalibrationStatus
    roles: Dict[str, str]
    total_frame_ms: float


class YogaAssessmentPipeline:
    """Coordinates real-time CPU pose estimation, angle math, scoring, and visual overlays."""

    def __init__(self, running_mode: str = "VIDEO") -> None:
        rules = load_alignment_rules().get("temporal_feedback", {})
        self.detector = PoseDetector(running_mode=running_mode)
        self.angle_engine = AngleCalculationEngine()
        self.temporal_filter = TemporalAngleFilter(
            alpha=float(rules.get("smoothing_alpha", 0.35)),
            window_size=int(rules.get("window_size", 5)),
        )
        self.movement_tracker = MovementTracker(
            transition_velocity_threshold=float(
                rules.get("transition_velocity_threshold_deg_per_sec", 45.0)
            )
        )
        self.comparator = ReferenceComparator(
            hysteresis_deg=float(rules.get("hysteresis_degrees", 3.0))
        )
        self.assessor = AlignmentAssessor()
        self.coach = CorrectiveFeedbackEngine()
        self.calibrator = CameraCalibrator()
        self.overlay = VisualAlignmentOverlay()
        self._prev_statuses: Dict[str, str] = {}

    def reset_session(self) -> None:
        self.temporal_filter.reset()
        self.movement_tracker.reset()
        self.coach.reset()
        self._prev_statuses.clear()

    def close(self) -> None:
        self.detector.close()

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        asana_config: Dict[str, Any],
        timestamp_ms: Optional[int] = None,
        show_target_overlay: bool = True,
        show_angle_arcs: bool = True,
        show_arrows: bool = True,
        secondary_view_enabled: bool = False,
        mirror_display: bool = False,
        tolerance_mode: str = "Standard",
        baseline_angles: Optional[Dict[str, float]] = None,
        fps: float = 0.0,
    ) -> FrameAssessmentBundle:
        t0 = time.perf_counter()
        h, w = frame_bgr.shape[:2]
        aspect_ratio = float(w) / max(1.0, float(h))

        detection = self.detector.detect_frame(frame_bgr, timestamp_ms=timestamp_ms)
        t_sec = detection.timestamp_ms / 1000.0

        standard_angles = self.angle_engine.compute_standard_angles(
            detection.landmarks, aspect_ratio=aspect_ratio
        )
        asana_angles, roles = self.angle_engine.compute_asana_angles(
            detection.landmarks, asana_config, aspect_ratio=aspect_ratio
        )

        for key, meas in list(standard_angles.items()):
            if meas.reliable and meas.angle_deg is not None:
                meas.angle_deg = self.temporal_filter.update(f"std_{key}", meas.angle_deg)
        for key, meas in list(asana_angles.items()):
            if meas.reliable and meas.angle_deg is not None:
                meas.angle_deg = self.temporal_filter.update(f"asana_{key}", meas.angle_deg)

        movement = self.movement_tracker.update(
            timestamp_s=t_sec,
            landmarks=detection.landmarks,
            standard_angles=standard_angles,
            overall_visibility=detection.overall_visibility,
        )
        calibration = self.calibrator.assess_framing(
            detection.landmarks,
            asana_config,
            secondary_view_enabled=secondary_view_enabled,
        )
        comparisons = self.comparator.compare(
            asana_angles,
            asana_config,
            previous_statuses=self._prev_statuses,
            tolerance_mode=tolerance_mode,
        )
        self._prev_statuses = {k: v.status for k, v in comparisons.items()}

        assessment = self.assessor.evaluate(comparisons, asana_config)
        guidance = self.coach.generate(comparisons, assessment, movement)

        annotated_bgr = self.overlay.render(
            frame_bgr=frame_bgr,
            landmarks=detection.landmarks,
            asana_config=asana_config,
            comparisons=comparisons,
            roles=roles,
            guidance=guidance,
            standard_angles=standard_angles,
            baseline_angles=baseline_angles,
            fps=fps,
            show_target_overlay=show_target_overlay,
            show_angle_arcs=show_angle_arcs,
            show_arrows=show_arrows,
            mirror_display=mirror_display,
        )
        annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
        total_ms = (time.perf_counter() - t0) * 1000.0

        return FrameAssessmentBundle(
            annotated_frame_rgb=annotated_rgb,
            detection=detection,
            standard_angles=standard_angles,
            asana_angles=asana_angles,
            comparisons=comparisons,
            assessment=assessment,
            movement=movement,
            guidance=guidance,
            calibration=calibration,
            roles=roles,
            total_frame_ms=total_ms,
        )
