"""Mathematical joint angle calculation engine for 2D image and 3D world landmarks."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class LandmarkPoint:
    """Single body landmark with image-normalized and optional 3D world coordinates."""

    name: str
    x: float
    y: float
    z: float
    visibility: float
    world_x: Optional[float] = None
    world_y: Optional[float] = None
    world_z: Optional[float] = None

    def is_visible(self, threshold: float = 0.50) -> bool:
        return (
            np.isfinite(self.x)
            and np.isfinite(self.y)
            and np.isfinite(self.visibility)
            and self.visibility >= threshold
        )

    def has_world(self) -> bool:
        return (
            self.world_x is not None
            and self.world_y is not None
            and self.world_z is not None
            and np.isfinite(self.world_x)
            and np.isfinite(self.world_y)
            and np.isfinite(self.world_z)
        )

    def vec_2d(self, aspect_ratio: float = 1.0) -> np.ndarray:
        """Return aspect-corrected 2D vector [x * aspect_ratio, y]."""
        return np.array([self.x * aspect_ratio, self.y], dtype=float)

    def vec_3d(self) -> Optional[np.ndarray]:
        if not self.has_world():
            return None
        return np.array([self.world_x, self.world_y, self.world_z], dtype=float)


@dataclass
class AngleMeasurement:
    """Computed joint angle with coordinate basis and reliability metadata."""

    key: str
    angle_deg: Optional[float]
    coordinate_basis: str  # "3d_world" | "2d_image" | "unavailable"
    confidence: float
    reliable: bool
    note: str = ""


def compute_three_point_angle(
    a: Sequence[float],
    b: Sequence[float],
    c: Sequence[float],
) -> Optional[float]:
    """Calculate the interior angle at vertex B (in degrees [0, 180]) from points A, B, C.

    Angle = arccos((BA . BC) / (|BA| * |BC|)) * 180 / pi
    """
    pa = np.asarray(a, dtype=float)
    pb = np.asarray(b, dtype=float)
    pc = np.asarray(c, dtype=float)

    if not (np.all(np.isfinite(pa)) and np.all(np.isfinite(pb)) and np.all(np.isfinite(pc))):
        return None

    ba = pa - pb
    bc = pc - pb
    norm_ba = float(np.linalg.norm(ba))
    norm_bc = float(np.linalg.norm(bc))

    if norm_ba < 1e-6 or norm_bc < 1e-6:
        return None

    cosine = float(np.dot(ba, bc) / (norm_ba * norm_bc))
    cosine = float(np.clip(cosine, -1.0, 1.0))
    angle_rad = math.acos(cosine)
    return float(math.degrees(angle_rad))


def compute_signed_angle_2d(v1: Sequence[float], v2: Sequence[float]) -> Optional[float]:
    """Compute signed angle (degrees in [-180, 180]) from 2D vector v1 to v2."""
    a = np.asarray(v1, dtype=float)
    b = np.asarray(v2, dtype=float)
    if a.shape[0] < 2 or b.shape[0] < 2:
        return None
    norm_a = float(np.linalg.norm(a[:2]))
    norm_b = float(np.linalg.norm(b[:2]))
    if norm_a < 1e-6 or norm_b < 1e-6:
        return None
    dot = float(a[0] * b[0] + a[1] * b[1])
    det = float(a[0] * b[1] - a[1] * b[0])
    return float(math.degrees(math.atan2(det, dot)))


def _midpoint(p1: LandmarkPoint, p2: LandmarkPoint, name: str) -> LandmarkPoint:
    vis = min(p1.visibility, p2.visibility)
    wx = (p1.world_x + p2.world_x) / 2.0 if p1.has_world() and p2.has_world() else None
    wy = (p1.world_y + p2.world_y) / 2.0 if p1.has_world() and p2.has_world() else None
    wz = (p1.world_z + p2.world_z) / 2.0 if p1.has_world() and p2.has_world() else None
    return LandmarkPoint(
        name=name,
        x=(p1.x + p2.x) / 2.0,
        y=(p1.y + p2.y) / 2.0,
        z=(p1.z + p2.z) / 2.0,
        visibility=vis,
        world_x=wx,
        world_y=wy,
        world_z=wz,
    )


class AngleCalculationEngine:
    """Computes standard anatomical angles and asana-specific measurements."""

    STANDARD_TRIPLETS: Dict[str, Tuple[str, str, str]] = {
        "left_elbow": ("left_shoulder", "left_elbow", "left_wrist"),
        "right_elbow": ("right_shoulder", "right_elbow", "right_wrist"),
        "left_wrist": ("left_elbow", "left_wrist", "left_index"),
        "right_wrist": ("right_elbow", "right_wrist", "right_index"),
        "left_shoulder": ("left_hip", "left_shoulder", "left_elbow"),
        "right_shoulder": ("right_hip", "right_shoulder", "right_elbow"),
        "left_hip": ("left_shoulder", "left_hip", "left_knee"),
        "right_hip": ("right_shoulder", "right_hip", "right_knee"),
        "left_knee": ("left_hip", "left_knee", "left_ankle"),
        "right_knee": ("right_hip", "right_knee", "right_ankle"),
        "left_ankle": ("left_knee", "left_ankle", "left_foot_index"),
        "right_ankle": ("right_knee", "right_ankle", "right_foot_index"),
    }

    def __init__(self, visibility_threshold: float = 0.50) -> None:
        self.visibility_threshold = visibility_threshold

    def _get_point(
        self,
        landmarks: Dict[str, LandmarkPoint],
        name: str,
        roles: Optional[Dict[str, str]] = None,
    ) -> Optional[LandmarkPoint]:
        if name == "mid_shoulder":
            ls = landmarks.get("left_shoulder")
            rs = landmarks.get("right_shoulder")
            if ls and rs:
                return _midpoint(ls, rs, "mid_shoulder")
            return ls or rs
        if name == "mid_hip":
            lh = landmarks.get("left_hip")
            rh = landmarks.get("right_hip")
            if lh and rh:
                return _midpoint(lh, rh, "mid_hip")
            return lh or rh

        if roles:
            for prefix in ("standing", "raised", "front", "back", "top", "bottom", "side"):
                if name.startswith(prefix + "_"):
                    side = roles.get(prefix)
                    if side in ("left", "right"):
                        actual_name = name.replace(prefix + "_", side + "_", 1)
                        return landmarks.get(actual_name)
        return landmarks.get(name)

    def resolve_asana_roles(
        self,
        landmarks: Dict[str, LandmarkPoint],
        asana_config: Dict[str, Any],
    ) -> Dict[str, str]:
        """Infer anatomical left/right roles dynamically (e.g., raised vs standing leg)."""
        roles: Dict[str, str] = {}
        bilateral_mode = asana_config.get("bilateral_role_detection")
        side_mode = asana_config.get("camera_side_selection")

        la = landmarks.get("left_ankle")
        ra = landmarks.get("right_ankle")
        lh = landmarks.get("left_hip")
        rh = landmarks.get("right_hip")
        lk = landmarks.get("left_knee")
        rk = landmarks.get("right_knee")
        ls = landmarks.get("left_shoulder")
        rs = landmarks.get("right_shoulder")
        lw = landmarks.get("left_wrist")
        rw = landmarks.get("right_wrist")

        # Determine dominant visible profile side for sagittal-plane asanas
        left_vis_sum = sum(
            landmarks[k].visibility
            for k in ("left_shoulder", "left_hip", "left_knee", "left_ankle")
            if k in landmarks
        )
        right_vis_sum = sum(
            landmarks[k].visibility
            for k in ("right_shoulder", "right_hip", "right_knee", "right_ankle")
            if k in landmarks
        )
        if side_mode == "visible_profile_side":
            roles["side"] = "left" if left_vis_sum >= right_vis_sum else "right"

        if bilateral_mode == "standing_vs_raised_leg" and la and ra:
            # In image coordinates, larger y is lower (closer to floor).
            if la.y >= ra.y:
                roles["standing"] = "left"
                roles["raised"] = "right"
            else:
                roles["standing"] = "right"
                roles["raised"] = "left"
        elif bilateral_mode == "front_vs_back_leg":
            # Detect front leg by knee flexion first (Warrior II) or wrist vertical drop (Trikonasana)
            if asana_config.get("id") == "trikonasana" and lw and rw:
                # Whichever wrist is lower in image (larger y) is the bottom side; front leg matches bottom side.
                if lw.y >= rw.y:
                    roles["front"] = "left"
                    roles["back"] = "right"
                    roles["bottom"] = "left"
                    roles["top"] = "right"
                else:
                    roles["front"] = "right"
                    roles["back"] = "left"
                    roles["bottom"] = "right"
                    roles["top"] = "left"
            elif lh and lk and la and rh and rk and ra:
                l_knee_ang = compute_three_point_angle(lh.vec_2d(), lk.vec_2d(), la.vec_2d()) or 180.0
                r_knee_ang = compute_three_point_angle(rh.vec_2d(), rk.vec_2d(), ra.vec_2d()) or 180.0
                if l_knee_ang <= r_knee_ang:
                    roles["front"] = "left"
                    roles["back"] = "right"
                else:
                    roles["front"] = "right"
                    roles["back"] = "left"
            elif ls and rs:
                roles["front"] = "left"
                roles["back"] = "right"

        return roles

    def measure_three_point(
        self,
        key: str,
        pa: Optional[LandmarkPoint],
        pb: Optional[LandmarkPoint],
        pc: Optional[LandmarkPoint],
        prefer_3d: bool = True,
        aspect_ratio: float = 16.0 / 9.0,
        vis_threshold: Optional[float] = None,
    ) -> AngleMeasurement:
        """Compute angle at pb using 3D world landmarks when reliable, else 2D."""
        thresh = self.visibility_threshold if vis_threshold is None else vis_threshold
        if pa is None or pb is None or pc is None:
            return AngleMeasurement(key, None, "unavailable", 0.0, False, "Missing landmark(s)")

        min_vis = min(pa.visibility, pb.visibility, pc.visibility)
        if not (pa.is_visible(thresh) and pb.is_visible(thresh) and pc.is_visible(thresh)):
            return AngleMeasurement(
                key,
                None,
                "unavailable",
                float(min_vis),
                False,
                "Low landmark visibility",
            )

        if prefer_3d and pa.has_world() and pb.has_world() and pc.has_world():
            ang = compute_three_point_angle(pa.vec_3d(), pb.vec_3d(), pc.vec_3d())
            if ang is not None:
                return AngleMeasurement(
                    key, ang, "3d_world", float(min_vis), True, "3D world coordinates"
                )

        ang_2d = compute_three_point_angle(
            pa.vec_2d(aspect_ratio), pb.vec_2d(aspect_ratio), pc.vec_2d(aspect_ratio)
        )
        if ang_2d is None:
            return AngleMeasurement(key, None, "unavailable", float(min_vis), False, "Degenerate joint vector")

        return AngleMeasurement(
            key, ang_2d, "2d_image", float(min_vis), True, "2D projected plane angle"
        )

    def measure_torso_inclination(
        self,
        key: str,
        p_hip: Optional[LandmarkPoint],
        p_shoulder: Optional[LandmarkPoint],
        aspect_ratio: float = 16.0 / 9.0,
        vis_threshold: Optional[float] = None,
    ) -> AngleMeasurement:
        """Angle (0..180 deg) of torso segment from upward vertical (0=upright, 90=horizontal)."""
        thresh = self.visibility_threshold if vis_threshold is None else vis_threshold
        if p_hip is None or p_shoulder is None:
            return AngleMeasurement(key, None, "unavailable", 0.0, False, "Missing torso landmarks")
        min_vis = min(p_hip.visibility, p_shoulder.visibility)
        if not (p_hip.is_visible(thresh) and p_shoulder.is_visible(thresh)):
            return AngleMeasurement(key, None, "unavailable", float(min_vis), False, "Low torso visibility")

        v = p_shoulder.vec_2d(aspect_ratio) - p_hip.vec_2d(aspect_ratio)
        norm = float(np.linalg.norm(v))
        if norm < 1e-6:
            return AngleMeasurement(key, None, "unavailable", float(min_vis), False, "Zero torso vector")
        # Upward vertical in image coordinates is (0, -1)
        cos_val = float(np.clip(np.dot(v, np.array([0.0, -1.0])) / norm, -1.0, 1.0))
        ang = float(math.degrees(math.acos(cos_val)))
        return AngleMeasurement(key, ang, "2d_image", float(min_vis), True, "Angle from vertical")

    def measure_torso_lateral_tilt(
        self,
        key: str,
        p_hip: Optional[LandmarkPoint],
        p_shoulder: Optional[LandmarkPoint],
        aspect_ratio: float = 16.0 / 9.0,
        vis_threshold: Optional[float] = None,
    ) -> AngleMeasurement:
        """Signed lateral torso tilt in degrees from upward vertical (-left, +right)."""
        thresh = self.visibility_threshold if vis_threshold is None else vis_threshold
        if p_hip is None or p_shoulder is None:
            return AngleMeasurement(key, None, "unavailable", 0.0, False, "Missing torso landmarks")
        min_vis = min(p_hip.visibility, p_shoulder.visibility)
        if not (p_hip.is_visible(thresh) and p_shoulder.is_visible(thresh)):
            return AngleMeasurement(key, None, "unavailable", float(min_vis), False, "Low torso visibility")

        v = p_shoulder.vec_2d(aspect_ratio) - p_hip.vec_2d(aspect_ratio)
        ang = compute_signed_angle_2d(np.array([0.0, -1.0]), v)
        if ang is None:
            return AngleMeasurement(key, None, "unavailable", float(min_vis), False, "Zero torso vector")
        return AngleMeasurement(key, ang, "2d_image", float(min_vis), True, "Signed frontal tilt")

    def measure_horizontal_level(
        self,
        key: str,
        p_left: Optional[LandmarkPoint],
        p_right: Optional[LandmarkPoint],
        aspect_ratio: float = 16.0 / 9.0,
        vis_threshold: Optional[float] = None,
    ) -> AngleMeasurement:
        """Signed tilt angle from horizontal line between left and right paired landmarks."""
        thresh = self.visibility_threshold if vis_threshold is None else vis_threshold
        if p_left is None or p_right is None:
            return AngleMeasurement(key, None, "unavailable", 0.0, False, "Missing paired landmarks")
        min_vis = min(p_left.visibility, p_right.visibility)
        if not (p_left.is_visible(thresh) and p_right.is_visible(thresh)):
            return AngleMeasurement(key, None, "unavailable", float(min_vis), False, "Low paired landmark visibility")

        v = p_right.vec_2d(aspect_ratio) - p_left.vec_2d(aspect_ratio)
        if float(np.linalg.norm(v)) < 1e-6:
            return AngleMeasurement(key, None, "unavailable", float(min_vis), False, "Zero horizontal span")
        # Normalize direction so slight left/right mirror flips stay within [-90, 90]
        slope_deg = float(math.degrees(math.atan2(v[1], abs(v[0]) + 1e-6)))
        return AngleMeasurement(key, slope_deg, "2d_image", float(min_vis), True, "Horizontal level offset")

    def compute_standard_angles(
        self,
        landmarks: Dict[str, LandmarkPoint],
        aspect_ratio: float = 16.0 / 9.0,
    ) -> Dict[str, AngleMeasurement]:
        """Compute all standard bilateral joint angles plus torso tilt/inclination."""
        results: Dict[str, AngleMeasurement] = {}
        for joint_key, (a_name, b_name, c_name) in self.STANDARD_TRIPLETS.items():
            results[joint_key] = self.measure_three_point(
                joint_key,
                landmarks.get(a_name),
                landmarks.get(b_name),
                landmarks.get(c_name),
                prefer_3d=True,
                aspect_ratio=aspect_ratio,
            )

        mid_hip = self._get_point(landmarks, "mid_hip")
        mid_shoulder = self._get_point(landmarks, "mid_shoulder")
        results["torso_inclination"] = self.measure_torso_inclination(
            "torso_inclination", mid_hip, mid_shoulder, aspect_ratio=aspect_ratio
        )
        results["torso_lateral_tilt"] = self.measure_torso_lateral_tilt(
            "torso_lateral_tilt", mid_hip, mid_shoulder, aspect_ratio=aspect_ratio
        )
        results["shoulder_level"] = self.measure_horizontal_level(
            "shoulder_level", landmarks.get("left_shoulder"), landmarks.get("right_shoulder"), aspect_ratio
        )
        results["hip_level"] = self.measure_horizontal_level(
            "hip_level", landmarks.get("left_hip"), landmarks.get("right_hip"), aspect_ratio
        )
        return results

    def compute_asana_angles(
        self,
        landmarks: Dict[str, LandmarkPoint],
        asana_config: Dict[str, Any],
        aspect_ratio: float = 16.0 / 9.0,
    ) -> Tuple[Dict[str, AngleMeasurement], Dict[str, str]]:
        """Compute all joint measurements defined in `asana_config['joint_targets']`."""
        roles = self.resolve_asana_roles(landmarks, asana_config)
        vis_thresh = float(asana_config.get("camera", {}).get("min_visibility", self.visibility_threshold))
        measurements: Dict[str, AngleMeasurement] = {}

        for joint_key, spec in asana_config.get("joint_targets", {}).items():
            m_type = spec.get("measurement_type", "3d_world_angle")
            lm_names: List[str] = spec.get("landmarks", [])
            pts = [self._get_point(landmarks, name, roles=roles) for name in lm_names]

            if m_type in ("3d_world_angle", "2d_frontal_angle", "2d_sagittal_angle") and len(pts) == 3:
                prefer_3d = m_type == "3d_world_angle"
                meas = self.measure_three_point(
                    joint_key,
                    pts[0],
                    pts[1],
                    pts[2],
                    prefer_3d=prefer_3d,
                    aspect_ratio=aspect_ratio,
                    vis_threshold=vis_thresh,
                )
            elif m_type == "torso_inclination" and len(pts) == 2:
                meas = self.measure_torso_inclination(
                    joint_key, pts[0], pts[1], aspect_ratio=aspect_ratio, vis_threshold=vis_thresh
                )
            elif m_type == "torso_lateral_tilt" and len(pts) == 2:
                meas = self.measure_torso_lateral_tilt(
                    joint_key, pts[0], pts[1], aspect_ratio=aspect_ratio, vis_threshold=vis_thresh
                )
            elif m_type == "horizontal_level" and len(pts) == 2:
                meas = self.measure_horizontal_level(
                    joint_key, pts[0], pts[1], aspect_ratio=aspect_ratio, vis_threshold=vis_thresh
                )
            else:
                meas = AngleMeasurement(joint_key, None, "unavailable", 0.0, False, "Unsupported joint specification")

            measurements[joint_key] = meas

        return measurements, roles
