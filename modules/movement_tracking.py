"""Multi-frame body movement tracking and posture-state classification."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional

import numpy as np

from modules.angle_calculation import AngleMeasurement, LandmarkPoint


@dataclass
class MovementState:
    """Describes continuous movement dynamics across consecutive frames."""

    phase: str  # "holding" | "adjusting" | "transitioning" | "unreliable"
    active_movements: List[str] = field(default_factory=list)
    angular_velocities_deg_s: Dict[str, float] = field(default_factory=dict)
    center_of_mass_sway: float = 0.0
    is_transitioning: bool = False
    is_stable_hold: bool = False


class MovementTracker:
    """Tracks joint angular velocities, limb trajectories, and transition states over time."""

    def __init__(
        self,
        window_size: int = 8,
        transition_velocity_threshold: float = 45.0,
        hold_velocity_threshold: float = 12.0,
    ) -> None:
        self.window_size = max(3, int(window_size))
        self.transition_velocity_threshold = float(transition_velocity_threshold)
        self.hold_velocity_threshold = float(hold_velocity_threshold)
        self._angle_history: Deque[tuple[float, Dict[str, float]]] = deque(maxlen=self.window_size)
        self._com_history: Deque[tuple[float, float]] = deque(maxlen=self.window_size)

    def reset(self) -> None:
        self._angle_history.clear()
        self._com_history.clear()

    def update(
        self,
        timestamp_s: float,
        landmarks: Dict[str, LandmarkPoint],
        standard_angles: Dict[str, AngleMeasurement],
        overall_visibility: float,
    ) -> MovementState:
        """Analyze consecutive frames to distinguish transitions, intentional adjustments, and holds."""
        if not landmarks or overall_visibility < 0.35:
            return MovementState(phase="unreliable", active_movements=["Low body visibility"])

        current_angles: Dict[str, float] = {
            k: m.angle_deg
            for k, m in standard_angles.items()
            if m.reliable and m.angle_deg is not None
        }

        lh = landmarks.get("left_hip")
        rh = landmarks.get("right_hip")
        if lh and rh and lh.is_visible(0.35) and rh.is_visible(0.35):
            com_x = (lh.x + rh.x) / 2.0
            com_y = (lh.y + rh.y) / 2.0
            self._com_history.append((com_x, com_y))

        velocities: Dict[str, float] = {}
        if self._angle_history:
            prev_t, prev_angles = self._angle_history[-1]
            dt = max(1e-3, timestamp_s - prev_t)
            for k, val in current_angles.items():
                if k in prev_angles:
                    velocities[k] = (val - prev_angles[k]) / dt

        self._angle_history.append((timestamp_s, current_angles))

        sway = 0.0
        if len(self._com_history) >= 3:
            pts = np.asarray(self._com_history, dtype=float)
            sway = float(np.mean(np.std(pts, axis=0)))

        movements = self._describe_movements(velocities)
        max_abs_vel = max((abs(v) for v in velocities.values()), default=0.0)
        mean_abs_vel = float(np.mean([abs(v) for v in velocities.values()])) if velocities else 0.0

        if max_abs_vel >= self.transition_velocity_threshold or sway > 0.045:
            phase = "transitioning"
            is_transitioning = True
            is_stable_hold = False
        elif mean_abs_vel <= self.hold_velocity_threshold and sway <= 0.015:
            phase = "holding"
            is_transitioning = False
            is_stable_hold = True
        else:
            phase = "adjusting"
            is_transitioning = False
            is_stable_hold = False

        return MovementState(
            phase=phase,
            active_movements=movements,
            angular_velocities_deg_s=velocities,
            center_of_mass_sway=sway,
            is_transitioning=is_transitioning,
            is_stable_hold=is_stable_hold,
        )

    @staticmethod
    def _describe_movements(velocities: Dict[str, float]) -> List[str]:
        descriptions: List[str] = []
        rules = [
            ("left_shoulder", 14.0, "Raising left arm", "Lowering left arm"),
            ("right_shoulder", 14.0, "Raising right arm", "Lowering right arm"),
            ("left_elbow", 14.0, "Straightening left elbow", "Bending left elbow"),
            ("right_elbow", 14.0, "Straightening right elbow", "Bending right elbow"),
            ("left_knee", 14.0, "Straightening left knee", "Bending left knee"),
            ("right_knee", 14.0, "Straightening right knee", "Bending right knee"),
            ("left_hip", 12.0, "Extending left hip", "Flexing left hip"),
            ("right_hip", 12.0, "Extending right hip", "Flexing right hip"),
            ("torso_inclination", 10.0, "Tilting torso away from vertical", "Bringing torso upright"),
        ]
        for key, thresh, pos_msg, neg_msg in rules:
            vel = velocities.get(key)
            if vel is None:
                continue
            if vel > thresh:
                descriptions.append(pos_msg)
            elif vel < -thresh:
                descriptions.append(neg_msg)
        return descriptions[:4]
