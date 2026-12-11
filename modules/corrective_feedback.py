"""Intelligent real-time corrective feedback engine with hysteresis and prioritization."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional

from modules.alignment_assessment import AlignmentAssessmentResult
from modules.movement_tracking import MovementState
from modules.reference_comparison import JointComparison
from utils.filters import HysteresisGate
from utils.helpers import load_alignment_rules, utc_iso_now


@dataclass
class CorrectiveGuidance:
    """Structured real-time coaching instruction for the practitioner."""

    primary_joint_key: Optional[str]
    primary_joint_label: str
    current_angle: Optional[float]
    target_angle: Optional[float]
    deviation_deg: Optional[float]
    instruction: str
    status: str  # "correct" | "minor" | "significant" | "transitioning" | "unable"
    reliability_note: str
    secondary_notes: List[str] = field(default_factory=list)


class CorrectiveFeedbackEngine:
    """Generates prioritized, stable, mathematically grounded corrective guidance."""

    def __init__(self, min_persistence_frames: Optional[int] = None) -> None:
        cfg = load_alignment_rules().get("temporal_feedback", {})
        safety = load_alignment_rules().get("safety_and_limitations", {})
        persistence = (
            min_persistence_frames
            if min_persistence_frames is not None
            else int(cfg.get("min_persistence_frames", 5))
        )
        self.confirmation_message = str(
            cfg.get("confirmation_message", "Good! Your alignment is within the target range.")
        )
        self.low_conf_msg = str(
            safety.get(
                "low_confidence_message",
                "Some landmarks cannot be measured reliably from this view.",
            )
        )
        self.max_step_deg = float(safety.get("max_recommended_step_degrees", 15.0))
        self._gate = HysteresisGate(min_persistence_frames=persistence)
        self._history: Deque[Dict[str, str]] = deque(maxlen=40)
        self._last_recorded_msg: Optional[str] = None

    def reset(self) -> None:
        self._gate.reset()
        self._history.clear()
        self._last_recorded_msg = None

    @property
    def history(self) -> List[Dict[str, str]]:
        return list(self._history)

    def generate(
        self,
        comparisons: Dict[str, JointComparison],
        assessment: AlignmentAssessmentResult,
        movement_state: MovementState,
    ) -> CorrectiveGuidance:
        # 1. Never treat low-visibility frames or active transitions as alignment errors.
        if assessment.classification == "Unable to Assess" or movement_state.phase == "unreliable":
            self._gate.update("unable")
            return CorrectiveGuidance(
                primary_joint_key=None,
                primary_joint_label="Body Visibility",
                current_angle=None,
                target_angle=None,
                deviation_deg=None,
                instruction=self.low_conf_msg,
                status="unable",
                reliability_note=f"Coverage: {assessment.measurement_coverage * 100:.0f}% (insufficient for full-asana assessment).",
            )

        if movement_state.is_transitioning:
            active_desc = ", ".join(movement_state.active_movements) if movement_state.active_movements else "Changing posture"
            return CorrectiveGuidance(
                primary_joint_key=None,
                primary_joint_label="Movement Transition",
                current_angle=None,
                target_angle=None,
                deviation_deg=None,
                instruction=f"Transitioning ({active_desc}). Move steadily into the holding posture.",
                status="transitioning",
                reliability_note="Tracking live flexion/extension across consecutive frames.",
            )

        # 2. Rank misaligned joints by severity, priority, and weighted deviation.
        misaligned = [
            c
            for c in comparisons.values()
            if c.status in ("minor", "significant") and c.deviation_deg is not None
        ]
        misaligned.sort(
            key=lambda c: (
                0 if c.status == "significant" else 1,
                c.priority,
                -(c.deviation_deg or 0.0) * c.weight,
            )
        )

        desired_key = misaligned[0].joint_key if misaligned else "in_range"
        active_key = self._gate.update(desired_key)

        if active_key == "in_range" or not misaligned:
            guidance = CorrectiveGuidance(
                primary_joint_key=None,
                primary_joint_label="Correct Alignment",
                current_angle=None,
                target_angle=None,
                deviation_deg=0.0,
                instruction="Correct alignment — posture is within the target reference range.",
                status="correct",
                reliability_note=(
                    f"Coverage {assessment.measurement_coverage * 100:.0f}% | "
                    f"Mean confidence {assessment.mean_confidence * 100:.0f}%"
                ),
            )
            self._record_history(guidance.instruction, "correct")
            return guidance

        chosen = comparisons.get(active_key, misaligned[0])
        if chosen.status in ("correct", "unable") or chosen.deviation_deg is None:
            chosen = misaligned[0]

        dev = chosen.deviation_deg or 0.0
        step_note = ""
        if dev > self.max_step_deg:
            step_note = f" Adjust gradually (~{min(dev, self.max_step_deg):.0f}° at a time)."

        instruction = f"{chosen.instruction}{step_note}"
        secondary = [
            f"{c.label}: {c.current_angle:.0f}° (target {c.min_acceptable:.0f}°–{c.max_acceptable:.0f}°)"
            for c in misaligned[1:3]
            if c.current_angle is not None
        ]

        guidance = CorrectiveGuidance(
            primary_joint_key=chosen.joint_key,
            primary_joint_label=chosen.label,
            current_angle=chosen.current_angle,
            target_angle=chosen.target_angle,
            deviation_deg=chosen.deviation_deg,
            instruction=instruction,
            status=chosen.status,
            reliability_note=(
                f"Basis: {chosen.coordinate_basis} | "
                f"Coverage {assessment.measurement_coverage * 100:.0f}% | "
                f"Confidence {chosen.confidence * 100:.0f}%"
            ),
            secondary_notes=secondary,
        )
        self._record_history(f"{chosen.label}: {instruction}", chosen.status)
        return guidance

    def _record_history(self, message: str, status: str) -> None:
        if message != self._last_recorded_msg:
            self._history.appendleft(
                {
                    "timestamp": utc_iso_now(),
                    "status": status,
                    "message": message,
                }
            )
            self._last_recorded_msg = message
