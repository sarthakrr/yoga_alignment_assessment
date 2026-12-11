"""Camera framing, visibility, view orientation, and calibration assistant."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from modules.angle_calculation import LandmarkPoint
from utils.helpers import load_camera_settings


@dataclass
class CameraCalibrationStatus:
    """Result of evaluating user framing, distance, and view angle."""

    ready: bool
    detected_view: str  # "front" | "side" | "uncertain"
    preferred_view: str
    coverage_ratio: float
    mean_visibility: float
    instructions: List[str] = field(default_factory=list)
    missing_parts: List[str] = field(default_factory=list)
    view_match: bool = True
    dual_camera_recommended: bool = False


class CameraCalibrator:
    """Checks body framing, landmark visibility, distance, and front/side camera orientation."""

    KEY_BODY_GROUPS = {
        "head": ["nose", "left_ear", "right_ear"],
        "left arm": ["left_shoulder", "left_elbow", "left_wrist"],
        "right arm": ["right_shoulder", "right_elbow", "right_wrist"],
        "hips": ["left_hip", "right_hip"],
        "left leg & foot": ["left_knee", "left_ankle", "left_foot_index"],
        "right leg & foot": ["right_knee", "right_ankle", "right_foot_index"],
    }

    def __init__(self) -> None:
        self.settings = load_camera_settings().get("framing_checks", {})

    def assess_framing(
        self,
        landmarks: Dict[str, LandmarkPoint],
        asana_config: Dict[str, Any],
        secondary_view_enabled: bool = False,
    ) -> CameraCalibrationStatus:
        cam_cfg = asana_config.get("camera", {})
        preferred_view = cam_cfg.get("preferred_view", "front")
        supported_views = cam_cfg.get("supported_views", [preferred_view])
        rec_height = cam_cfg.get("recommended_height", "hip")
        vis_thresh = float(cam_cfg.get("min_visibility", 0.50))

        if not landmarks:
            return CameraCalibrationStatus(
                ready=False,
                detected_view="uncertain",
                preferred_view=preferred_view,
                coverage_ratio=0.0,
                mean_visibility=0.0,
                instructions=[
                    "No practitioner detected. Step into the camera frame.",
                    f"Position the camera at approximately {rec_height} height ({preferred_view} view).",
                ],
                missing_parts=["full body"],
                view_match=False,
            )

        margin = float(self.settings.get("edge_margin_norm", 0.03))
        min_h = float(self.settings.get("min_body_height_norm", 0.42))
        max_h = float(self.settings.get("max_body_height_norm", 0.94))

        relevant_names = asana_config.get("relevant_landmarks", list(landmarks.keys()))
        relevant_vis = [
            landmarks[n].visibility for n in relevant_names if n in landmarks
        ]
        visible_count = sum(1 for v in relevant_vis if v >= vis_thresh)
        coverage_ratio = visible_count / max(1, len(relevant_names))
        mean_vis = sum(relevant_vis) / max(1, len(relevant_vis))

        instructions: List[str] = []
        missing_parts: List[str] = []

        # 1. Check out-of-frame or invisible body regions
        for group_label, names in self.KEY_BODY_GROUPS.items():
            pts = [landmarks.get(n) for n in names if n in landmarks]
            if not pts or all(p.visibility < vis_thresh for p in pts):
                # In side view, the far side can naturally be occluded; only flag if BOTH sides missing
                if preferred_view == "side" and ("left" in group_label or "right" in group_label):
                    continue
                missing_parts.append(group_label)
                verb = "are" if group_label == "hips" else "is"
                instructions.append(f"Your {group_label} {verb} not clearly visible.")
                continue

            out_of_frame = any(
                p.visibility >= vis_thresh
                and (p.x < margin or p.x > 1.0 - margin or p.y < margin or p.y > 1.0 - margin)
                for p in pts
            )
            if out_of_frame:
                instructions.append(
                    f"Part of your {group_label} is near or outside the camera edge—adjust framing."
                )

        # 2. Check vertical body span (distance to camera)
        visible_pts = [p for p in landmarks.values() if p.visibility >= vis_thresh]
        if len(visible_pts) >= 4:
            ys = [p.y for p in visible_pts]
            xs = [p.x for p in visible_pts]
            span_y = max(ys) - min(ys)
            span_x = max(xs) - min(xs)
            primary_span = max(span_y, span_x)
            if primary_span < min_h:
                instructions.append("Move closer to the camera so pose landmarks are larger and clearer.")
            elif span_y > max_h or span_x > max_h:
                instructions.append("Move your camera slightly farther away so your whole body fits cleanly.")

        # 3. Estimate camera view orientation (front vs side)
        detected_view = self._estimate_view_orientation(landmarks, vis_thresh)
        view_match = detected_view in supported_views or detected_view == "uncertain"
        if not view_match:
            instructions.append(
                f"Detected {detected_view} view, but {asana_config.get('english_name')} works best in a {preferred_view} view."
            )

        if not instructions:
            instructions.append(
                f"Framing looks good ({detected_view} view). Camera height recommendation: {rec_height} level."
            )

        dual_rec = asana_config.get("id") in ("trikonasana", "virabhadrasana_ii", "vrikshasana") and not secondary_view_enabled
        ready = coverage_ratio >= 0.65 and view_match and len(missing_parts) == 0

        return CameraCalibrationStatus(
            ready=ready,
            detected_view=detected_view,
            preferred_view=preferred_view,
            coverage_ratio=coverage_ratio,
            mean_visibility=mean_vis,
            instructions=instructions,
            missing_parts=missing_parts,
            view_match=view_match,
            dual_camera_recommended=dual_rec,
        )

    def _estimate_view_orientation(
        self,
        landmarks: Dict[str, LandmarkPoint],
        vis_thresh: float,
    ) -> str:
        ls = landmarks.get("left_shoulder")
        rs = landmarks.get("right_shoulder")
        lh = landmarks.get("left_hip")
        rh = landmarks.get("right_hip")
        if not (ls and rs and ls.is_visible(vis_thresh * 0.7) and rs.is_visible(vis_thresh * 0.7)):
            return "side"

        shoulder_dx = abs(ls.x - rs.x)
        hip_dx = abs(lh.x - rh.x) if (lh and rh) else shoulder_dx
        torso_h = abs(((ls.y + rs.y) / 2.0) - ((lh.y + rh.y) / 2.0)) if (lh and rh) else 0.25

        # When horizontal poses (Cobra, Bridge, Downward Dog) have shoulders stacked in x, shoulder_dx is small.
        ratio = max(shoulder_dx, hip_dx) / max(torso_h, 0.12)
        if shoulder_dx < 0.08 or ratio < 0.35:
            return "side"
        return "front"
