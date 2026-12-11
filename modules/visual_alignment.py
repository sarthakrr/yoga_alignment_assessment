"""Visual alignment overlay engine: 33 landmarks, skeleton, target rays, angle arcs, arrows, and Target-vs-Current canvas."""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np

from modules.angle_calculation import AngleMeasurement, LandmarkPoint
from modules.corrective_feedback import CorrectiveGuidance
from modules.reference_comparison import JointComparison
from utils.helpers import POSE_CONNECTIONS, load_alignment_rules
from utils.visualization import (
    draw_angle_arc,
    draw_curved_rotation_arrow,
    draw_dashed_line,
    draw_directional_arrow,
    draw_pill_label,
)


def _to_px(lm: LandmarkPoint, width: int, height: int, mirror: bool = False) -> Tuple[int, int]:
    nx = 1.0 - lm.x if mirror else lm.x
    return (
        int(round(np.clip(nx, 0.0, 1.0) * width)),
        int(round(np.clip(lm.y, 0.0, 1.0) * height)),
    )


class VisualAlignmentOverlay:
    """Renders live MediaPipe overlays and synchronized Target-vs-Current alignment canvases."""

    STANDARD_ARC_TRIPLETS: Dict[str, Tuple[str, str, str, str]] = {
        "left_shoulder": ("left_hip", "left_shoulder", "left_elbow", "L Sh"),
        "right_shoulder": ("right_hip", "right_shoulder", "right_elbow", "R Sh"),
        "left_elbow": ("left_shoulder", "left_elbow", "left_wrist", "L Elb"),
        "right_elbow": ("right_shoulder", "right_elbow", "right_wrist", "R Elb"),
        "left_hip": ("left_shoulder", "left_hip", "left_knee", "L Hip"),
        "right_hip": ("right_shoulder", "right_hip", "right_knee", "R Hip"),
        "left_knee": ("left_hip", "left_knee", "left_ankle", "L Knee"),
        "right_knee": ("right_hip", "right_knee", "right_ankle", "R Knee"),
    }

    def __init__(self) -> None:
        rules = load_alignment_rules()
        bgr = rules.get("color_palette_bgr", {})
        self.colors = {
            "correct": (95, 178, 72),      # Vibrant Green (BGR)
            "minor": (0, 165, 245),        # Clear Orange (BGR)
            "significant": (64, 68, 224),  # Red (BGR)
            "target": tuple(bgr.get("target", [210, 145, 70])),  # Blue (BGR)
            "unable": (155, 160, 155),
            "tracked": (140, 170, 145),    # Sage-teal for non-target active joints
            "bone": (240, 244, 240),       # White/light grey neutral skeleton
            "node": (255, 255, 255),
            "spine": (235, 215, 120),      # Crisp cyan-gold spine line
        }

    def _resolve_pt(
        self,
        landmarks: Dict[str, LandmarkPoint],
        name: str,
        roles: Dict[str, str],
        vis_thresh: float = 0.45,
    ) -> Optional[LandmarkPoint]:
        if name == "mid_shoulder":
            ls, rs = landmarks.get("left_shoulder"), landmarks.get("right_shoulder")
            if ls and rs and ls.is_visible(vis_thresh) and rs.is_visible(vis_thresh):
                return LandmarkPoint(
                    "mid_shoulder",
                    (ls.x + rs.x) / 2.0,
                    (ls.y + rs.y) / 2.0,
                    (ls.z + rs.z) / 2.0,
                    min(ls.visibility, rs.visibility),
                )
            return None
        if name == "mid_hip":
            lh, rh = landmarks.get("left_hip"), landmarks.get("right_hip")
            if lh and rh and lh.is_visible(vis_thresh) and rh.is_visible(vis_thresh):
                return LandmarkPoint(
                    "mid_hip",
                    (lh.x + rh.x) / 2.0,
                    (lh.y + rh.y) / 2.0,
                    (lh.z + rh.z) / 2.0,
                    min(lh.visibility, rs.visibility if (rs := rh) else rh.visibility),
                )
            return None

        for prefix in ("standing", "raised", "front", "back", "top", "bottom", "side"):
            if name.startswith(prefix + "_"):
                side = roles.get(prefix)
                if side in ("left", "right"):
                    return landmarks.get(name.replace(prefix + "_", side + "_", 1))
        return landmarks.get(name)

    def render(
        self,
        frame_bgr: np.ndarray,
        landmarks: Dict[str, LandmarkPoint],
        asana_config: Dict[str, Any],
        comparisons: Dict[str, JointComparison],
        roles: Dict[str, str],
        guidance: Optional[CorrectiveGuidance] = None,
        standard_angles: Optional[Dict[str, AngleMeasurement]] = None,
        baseline_angles: Optional[Dict[str, float]] = None,
        fps: float = 0.0,
        show_target_overlay: bool = True,
        show_angle_arcs: bool = True,
        show_arrows: bool = True,
        mirror_display: bool = False,
    ) -> np.ndarray:
        """Draw full 33-landmark skeleton, alignment lines, joint angle arcs, and correction arrows."""
        canvas = cv2.flip(frame_bgr, 1) if mirror_display else frame_bgr.copy()
        h, w = canvas.shape[:2]
        vis_thresh = float(asana_config.get("camera", {}).get("min_visibility", 0.45))
        draw_thresh = min(0.35, vis_thresh)

        if not landmarks:
            draw_pill_label(canvas, "No person detected", (16, 32), bg_color=(38, 61, 53), font_scale=0.55)
            self._draw_live_fps_badge(canvas, fps)
            return canvas

        # 1. Neutral skeleton connections (shoulder-elbow-wrist, hip-knee-ankle, face, torso, feet)
        for a_name, b_name in POSE_CONNECTIONS:
            pa = landmarks.get(a_name)
            pb = landmarks.get(b_name)
            if pa and pb and pa.is_visible(draw_thresh) and pb.is_visible(draw_thresh):
                cv2.line(
                    canvas,
                    _to_px(pa, w, h, mirror_display),
                    _to_px(pb, w, h, mirror_display),
                    self.colors["bone"],
                    2,
                    cv2.LINE_AA,
                )

        # 2. Spine alignment line, shoulder/hip horizontal lines & vertical reference plumb line
        self._draw_structural_alignment_lines(
            canvas, landmarks, asana_config, roles, draw_thresh, mirror_display, show_target_overlay
        )

        # 3. Color-coded asana target joints, angle arcs, target limb rays & labels
        highlighted_vertices: Dict[Tuple[int, int], Tuple[int, int, int]] = {}
        drawn_vertices: set[str] = set()

        for joint_key, comp in comparisons.items():
            color = self.colors.get(comp.status, self.colors["unable"])
            lm_names = comp.landmarks
            if len(lm_names) == 3:
                pa = self._resolve_pt(landmarks, lm_names[0], roles, draw_thresh)
                pb = self._resolve_pt(landmarks, lm_names[1], roles, draw_thresh)
                pc = self._resolve_pt(landmarks, lm_names[2], roles, draw_thresh)
                if pa and pb and pc and pa.is_visible(draw_thresh) and pb.is_visible(draw_thresh) and pc.is_visible(draw_thresh):
                    px_a = _to_px(pa, w, h, mirror_display)
                    px_b = _to_px(pb, w, h, mirror_display)
                    px_c = _to_px(pc, w, h, mirror_display)
                    cv2.line(canvas, px_a, px_b, color, 4, cv2.LINE_AA)
                    cv2.line(canvas, px_b, px_c, color, 4, cv2.LINE_AA)
                    highlighted_vertices[px_b] = color
                    drawn_vertices.add(pb.name)

                    if show_target_overlay and comp.status in ("minor", "significant"):
                        self._draw_target_limb_ray(canvas, px_a, px_b, px_c, comp.target_angle)

                    if show_angle_arcs and comp.current_angle is not None:
                        base_val = (baseline_angles or {}).get(joint_key)
                        delta_txt = f" ({comp.current_angle - base_val:+.0f}°)" if base_val is not None else ""
                        tag = (
                            f"{comp.current_angle:.0f}°{delta_txt} / Tgt {comp.target_angle:.0f}°"
                            if comp.status in ("minor", "significant")
                            else f"{comp.current_angle:.0f}°{delta_txt}"
                        )
                        draw_angle_arc(canvas, px_b, px_a, px_c, radius=30, color=color, label=tag, thickness=3)
            elif len(lm_names) == 2:
                pa = self._resolve_pt(landmarks, lm_names[0], roles, draw_thresh)
                pb = self._resolve_pt(landmarks, lm_names[1], roles, draw_thresh)
                if pa and pb and pa.is_visible(draw_thresh) and pb.is_visible(draw_thresh):
                    px_a = _to_px(pa, w, h, mirror_display)
                    px_b = _to_px(pb, w, h, mirror_display)
                    cv2.line(canvas, px_a, px_b, color, 4, cv2.LINE_AA)
                    highlighted_vertices[px_b] = color
                    if show_angle_arcs and comp.current_angle is not None:
                        mid = ((px_a[0] + px_b[0]) // 2, (px_a[1] + px_b[1]) // 2)
                        draw_pill_label(canvas, f"{comp.label.split()[0]}: {comp.current_angle:+.1f}°", mid, bg_color=color, font_scale=0.5)

        # 4. Also draw live arcs/labels for remaining visible standard joints (shoulders, elbows, hips, knees)
        if show_angle_arcs and standard_angles:
            for std_key, (a_n, b_n, c_n, short_lbl) in self.STANDARD_ARC_TRIPLETS.items():
                if b_n in drawn_vertices:
                    continue
                meas = standard_angles.get(std_key)
                if not meas or not meas.reliable or meas.angle_deg is None:
                    continue
                pa, pb, pc = landmarks.get(a_n), landmarks.get(b_n), landmarks.get(c_n)
                if pa and pb and pc and pa.is_visible(draw_thresh) and pb.is_visible(draw_thresh) and pc.is_visible(draw_thresh):
                    px_a = _to_px(pa, w, h, mirror_display)
                    px_b = _to_px(pb, w, h, mirror_display)
                    px_c = _to_px(pc, w, h, mirror_display)
                    base_val = (baseline_angles or {}).get(std_key)
                    delta_txt = f" ({meas.angle_deg - base_val:+.0f}°)" if base_val is not None else ""
                    draw_angle_arc(
                        canvas,
                        px_b,
                        px_a,
                        px_c,
                        radius=24,
                        color=self.colors["tracked"],
                        label=f"{short_lbl}: {meas.angle_deg:.0f}°{delta_txt}",
                        thickness=2,
                    )
                    highlighted_vertices[px_b] = self.colors["tracked"]

        # 5. Directional correction arrows (automatically omitted for green/correct joints)
        if show_arrows:
            self._draw_correction_arrows(canvas, landmarks, comparisons, roles, guidance, draw_thresh, mirror_display)

        # 6. Draw all 33 visible landmark markers + color-coded joint rings
        for lm in landmarks.values():
            if lm.is_visible(draw_thresh):
                pt = _to_px(lm, w, h, mirror_display)
                cv2.circle(canvas, pt, 5, (38, 61, 53), -1, cv2.LINE_AA)
                cv2.circle(canvas, pt, 3, self.colors["node"], -1, cv2.LINE_AA)

        for pt, col in highlighted_vertices.items():
            cv2.circle(canvas, pt, 10, col, 2, cv2.LINE_AA)

        # 7. Crisp top & bottom HUD status + LIVE & FPS corner badge
        self._draw_hud_bar(canvas, asana_config, comparisons, guidance)
        self._draw_live_fps_badge(canvas, fps)
        return canvas

    @staticmethod
    def _draw_live_fps_badge(canvas: np.ndarray, fps: float) -> None:
        _, w = canvas.shape[:2]
        badge_x = max(12, w - 165)
        cv2.rectangle(canvas, (badge_x, 10), (w - 10, 40), (38, 61, 53), -1)
        cv2.circle(canvas, (badge_x + 14, 25), 5, (72, 72, 235), -1, cv2.LINE_AA)
        cv2.putText(
            canvas,
            f"LIVE | {fps:.1f} FPS",
            (badge_x + 26, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (245, 239, 229),
            1,
            cv2.LINE_AA,
        )

    def render_target_only_canvas(
        self,
        asana_config: Dict[str, Any],
        width: int = 640,
        height: int = 500,
    ) -> np.ndarray:
        """Render a clean, static Target-Only blue skeleton from forward kinematics & normalized proportions."""
        canvas = np.full((height, width, 3), (242, 246, 249), dtype=np.uint8)
        for gx in range(80, width, 80):
            cv2.line(canvas, (gx, 0), (gx, height), (230, 235, 238), 1)
        for gy in range(80, height, 80):
            cv2.line(canvas, (0, gy), (width, gy), (230, 235, 238), 1)

        blue = self.colors["target"]
        draw_dashed_line(canvas, (width // 2, 32), (width // 2, height - 32), (185, 200, 212), thickness=2)

        pts, head_center, head_r = self._build_fk_target_skeleton(str(asana_config.get("id", "tadasana")), width, height)

        bones = [
            ("ls", "rs"), ("ls", "le"), ("le", "lw"),
            ("rs", "re"), ("re", "rw"), ("ls", "lh"), ("rs", "rh"),
            ("lh", "rh"), ("lh", "lk"), ("lk", "la"),
            ("rh", "rk"), ("rk", "ra"),
        ]
        for a, b in bones:
            if a in pts and b in pts:
                cv2.line(canvas, pts[a], pts[b], blue, 3, cv2.LINE_AA)

        # Spine line
        if "ls" in pts and "rs" in pts and "lh" in pts and "rh" in pts:
            ms = ((pts["ls"][0] + pts["rs"][0]) // 2, (pts["ls"][1] + pts["rs"][1]) // 2)
            mh = ((pts["lh"][0] + pts["rh"][0]) // 2, (pts["lh"][1] + pts["rh"][1]) // 2)
            draw_dashed_line(canvas, ms, mh, (140, 175, 215), thickness=2, dash_length=6, gap_length=4)

        # Single clean head circle
        cv2.circle(canvas, head_center, head_r, blue, 3, cv2.LINE_AA)
        for pt in pts.values():
            cv2.circle(canvas, pt, 5, blue, -1, cv2.LINE_AA)

        draw_pill_label(
            canvas,
            f"TARGET POSE: {asana_config.get('sanskrit_name', '')} ({asana_config.get('english_name', '')})",
            (14, 28),
            bg_color=blue,
            font_scale=0.48,
        )
        return canvas

    @staticmethod
    def _seg_end(origin: Tuple[float, float], angle_deg: float, length: float) -> Tuple[float, float]:
        """Forward-kinematics helper: angle_deg=0 is straight down (+y), +90 is right (+x), -90 is left (-x), 180 is up (-y)."""
        rad = math.radians(angle_deg)
        return (origin[0] + length * math.sin(rad), origin[1] + length * math.cos(rad))

    def _build_fk_target_skeleton(
        self,
        asana_id: str,
        width: int,
        height: int,
    ) -> Tuple[Dict[str, Tuple[int, int]], Tuple[int, int], int]:
        """Compute normalized target skeleton from anatomical proportions and joint angles."""
        s = min(width, height) * 0.88
        torso_len = 0.25 * s
        sh_half = 0.085 * s
        hip_half = 0.058 * s
        u_arm = 0.135 * s
        f_arm = 0.125 * s
        thigh = 0.195 * s
        shin = 0.190 * s
        neck_len = 0.065 * s
        head_r = max(14, int(round(0.042 * s)))

        # Default upright Tadasana angles (deg from straight down: 0=down, +90=right, -90=left, 180=up)
        torso_ang = 180.0
        l_sh_ang, l_elb_ang = -12.0, -8.0
        r_sh_ang, r_elb_ang = 12.0, 8.0
        l_hip_ang, l_knee_ang = -3.0, 0.0
        r_hip_ang, r_knee_ang = 3.0, 0.0
        pelvis = (width * 0.5, height * 0.57)

        if asana_id == "vrikshasana":
            l_sh_ang, l_elb_ang = -148.0, 165.0
            r_sh_ang, r_elb_ang = 148.0, -165.0
            l_hip_ang, l_knee_ang = 0.0, 0.0
            r_hip_ang, r_knee_ang = 58.0, -48.0
        elif asana_id == "trikonasana":
            pelvis = (width * 0.54, height * 0.53)
            torso_ang = -102.0
            l_sh_ang, l_elb_ang = 0.0, 0.0
            r_sh_ang, r_elb_ang = 180.0, 180.0
            l_hip_ang, l_knee_ang = -32.0, -32.0
            r_hip_ang, r_knee_ang = 32.0, 32.0
        elif asana_id == "virabhadrasana_ii":
            pelvis = (width * 0.50, height * 0.53)
            l_sh_ang, l_elb_ang = -90.0, -90.0
            r_sh_ang, r_elb_ang = 90.0, 90.0
            l_hip_ang, l_knee_ang = -52.0, 0.0
            r_hip_ang, r_knee_ang = 34.0, 34.0
        elif asana_id == "adho_mukha_svanasana":
            pelvis = (width * 0.52, height * 0.30)
            torso_ang = -132.0
            l_sh_ang = r_sh_ang = -132.0
            l_elb_ang = r_elb_ang = -132.0
            l_hip_ang = r_hip_ang = 32.0
            l_knee_ang = r_knee_ang = 32.0
        elif asana_id == "bhujangasana":
            pelvis = (width * 0.48, height * 0.72)
            torso_ang = -118.0
            l_sh_ang = r_sh_ang = -25.0
            l_elb_ang = r_elb_ang = 5.0
            l_hip_ang = r_hip_ang = 88.0
            l_knee_ang = r_knee_ang = 90.0
        elif asana_id == "setu_bandhasana":
            pelvis = (width * 0.46, height * 0.56)
            torso_ang = -68.0
            l_sh_ang = r_sh_ang = 90.0
            l_elb_ang = r_elb_ang = 90.0
            l_hip_ang = r_hip_ang = 74.0
            l_knee_ang = r_knee_ang = 0.0
        elif asana_id == "balasana":
            pelvis = (width * 0.62, height * 0.62)
            torso_ang = -104.0
            l_sh_ang = r_sh_ang = -94.0
            l_elb_ang = r_elb_ang = -90.0
            l_hip_ang = r_hip_ang = -45.0
            l_knee_ang = r_knee_ang = 88.0

        mid_sh = self._seg_end(pelvis, torso_ang, torso_len)
        head_f = self._seg_end(mid_sh, torso_ang, neck_len)

        # Side-profile poses collapse left/right offset cleanly
        is_side = asana_id in ("adho_mukha_svanasana", "bhujangasana", "setu_bandhasana", "balasana")
        sx_off = 0.0 if is_side else sh_half
        hx_off = 0.0 if is_side else hip_half

        ls = (mid_sh[0] - sx_off, mid_sh[1])
        rs = (mid_sh[0] + sx_off, mid_sh[1])
        lh = (pelvis[0] - hx_off, pelvis[1])
        rh = (pelvis[0] + hx_off, pelvis[1])

        le = self._seg_end(ls, l_sh_ang, u_arm)
        lw = self._seg_end(le, l_elb_ang, f_arm)
        re = self._seg_end(rs, r_sh_ang, u_arm)
        rw = self._seg_end(re, r_elb_ang, f_arm)

        lk = self._seg_end(lh, l_hip_ang, thigh)
        la = self._seg_end(lk, l_knee_ang, shin)
        rk = self._seg_end(rh, r_hip_ang, thigh)
        ra = self._seg_end(rk, r_knee_ang, shin)

        raw = {"ls": ls, "rs": rs, "le": le, "re": re, "lw": lw, "rw": rw, "lh": lh, "rh": rh, "lk": lk, "rk": rk, "la": la, "ra": ra}
        pts = {k: (int(round(v[0])), int(round(v[1]))) for k, v in raw.items()}
        head_center = (int(round(head_f[0])), int(round(head_f[1])))
        return pts, head_center, head_r

    def render_target_vs_current_canvas(
        self,
        asana_config: Dict[str, Any],
        target_landmarks: Dict[str, LandmarkPoint],
        current_landmarks: Dict[str, LandmarkPoint],
        comparisons: Dict[str, JointComparison],
        roles: Dict[str, str],
        guidance: Optional[CorrectiveGuidance] = None,
        mirror_display: bool = False,
        width: int = 640,
        height: int = 480,
    ) -> np.ndarray:
        """Render synchronized Target (blue) vs Current (green/orange/red) skeleton canvas."""
        canvas = np.full((height, width, 3), (242, 246, 249), dtype=np.uint8)
        # Subtle studio grid lines
        for gx in range(80, width, 80):
            cv2.line(canvas, (gx, 0), (gx, height), (232, 236, 238), 1)
        for gy in range(80, height, 80):
            cv2.line(canvas, (0, gy), (width, gy), (232, 236, 238), 1)

        blue = self.colors["target"]
        # Vertical center plumb line
        draw_dashed_line(canvas, (width // 2, 28), (width // 2, height - 28), (195, 205, 210), thickness=1)

        # Normalize and draw Target Reference Skeleton (Blue)
        norm_tgt = self._normalize_skeleton_to_canvas(target_landmarks, width, height, mirror=False)
        for a_n, b_n in POSE_CONNECTIONS:
            if a_n in norm_tgt and b_n in norm_tgt:
                draw_dashed_line(canvas, norm_tgt[a_n], norm_tgt[b_n], blue, thickness=2, dash_length=7, gap_length=5)
        for pt in norm_tgt.values():
            cv2.circle(canvas, pt, 4, blue, -1, cv2.LINE_AA)

        # Overlay User's Current Live Skeleton from the SAME frame
        if current_landmarks:
            norm_cur = self._normalize_skeleton_to_canvas(current_landmarks, width, height, mirror=mirror_display)
            for a_n, b_n in POSE_CONNECTIONS:
                if a_n in norm_cur and b_n in norm_cur:
                    cv2.line(canvas, norm_cur[a_n], norm_cur[b_n], (115, 130, 120), 2, cv2.LINE_AA)

            # Color-coded joints matching live camera comparisons
            for comp in comparisons.values():
                col = self.colors.get(comp.status, self.colors["unable"])
                lm_names = comp.landmarks
                if len(lm_names) == 3:
                    pts = [self._resolve_norm_pt(norm_cur, n, roles) for n in lm_names]
                    if all(p is not None for p in pts):
                        pa, pb, pc = pts[0], pts[1], pts[2]
                        cv2.line(canvas, pa, pb, col, 4, cv2.LINE_AA)
                        cv2.line(canvas, pb, pc, col, 4, cv2.LINE_AA)
                        cv2.circle(canvas, pb, 7, col, -1, cv2.LINE_AA)
                        if comp.current_angle is not None:
                            draw_pill_label(
                                canvas,
                                f"{comp.current_angle:.0f}° / {comp.target_angle:.0f}°",
                                (pb[0] + 10, pb[1] - 6),
                                bg_color=col,
                                font_scale=0.45,
                            )

            for pt in norm_cur.values():
                cv2.circle(canvas, pt, 3, (38, 61, 53), -1, cv2.LINE_AA)
        else:
            draw_pill_label(
                canvas,
                "Target Reference Loaded — Awaiting Live Landmarks",
                (18, height - 24),
                bg_color=(38, 61, 53),
                font_scale=0.48,
            )

        # Legend
        draw_pill_label(canvas, f"TARGET ({asana_config.get('sanskrit_name', '')}) = BLUE", (14, 26), bg_color=blue, font_scale=0.45)
        draw_pill_label(canvas, "YOUR POSE = GREEN / ORANGE / RED", (14, 52), bg_color=(38, 61, 53), font_scale=0.44)
        if guidance and guidance.primary_joint_key and guidance.deviation_deg is not None:
            draw_pill_label(
                canvas,
                f"Priority: {guidance.primary_joint_label} ({guidance.deviation_deg:.0f}°)",
                (14, height - 22),
                bg_color=self.colors.get(guidance.status, (38, 61, 53)),
                font_scale=0.48,
            )
        return canvas

    @staticmethod
    def _resolve_norm_pt(
        norm_pts: Dict[str, Tuple[int, int]],
        name: str,
        roles: Dict[str, str],
    ) -> Optional[Tuple[int, int]]:
        if name == "mid_shoulder" and "left_shoulder" in norm_pts and "right_shoulder" in norm_pts:
            p1, p2 = norm_pts["left_shoulder"], norm_pts["right_shoulder"]
            return ((p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2)
        if name == "mid_hip" and "left_hip" in norm_pts and "right_hip" in norm_pts:
            p1, p2 = norm_pts["left_hip"], norm_pts["right_hip"]
            return ((p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2)
        for prefix in ("standing", "raised", "front", "back", "top", "bottom", "side"):
            if name.startswith(prefix + "_"):
                side = roles.get(prefix)
                if side in ("left", "right"):
                    return norm_pts.get(name.replace(prefix + "_", side + "_", 1))
        return norm_pts.get(name)

    @staticmethod
    def _normalize_skeleton_to_canvas(
        landmarks: Dict[str, LandmarkPoint],
        width: int,
        height: int,
        mirror: bool = False,
        vis_thresh: float = 0.35,
    ) -> Dict[str, Tuple[int, int]]:
        visible = {k: lm for k, lm in landmarks.items() if lm.is_visible(vis_thresh)}
        if len(visible) < 3:
            return {}
        xs = [(1.0 - lm.x if mirror else lm.x) for lm in visible.values()]
        ys = [lm.y for lm in visible.values()]
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        span = max(max_x - min_x, max_y - min_y, 0.25)
        scale = min(width * 0.62, height * 0.72) / span
        cx = (min_x + max_x) / 2.0
        cy = (min_y + max_y) / 2.0
        out: Dict[str, Tuple[int, int]] = {}
        for k, lm in visible.items():
            lx = 1.0 - lm.x if mirror else lm.x
            px = int(round(width * 0.5 + (lx - cx) * scale))
            py = int(round(height * 0.52 + (lm.y - cy) * scale))
            out[k] = (int(np.clip(px, 12, width - 12)), int(np.clip(py, 12, height - 12)))
        return out

    def _draw_target_limb_ray(
        self,
        canvas: np.ndarray,
        px_a: Tuple[int, int],
        px_b: Tuple[int, int],
        px_c: Tuple[int, int],
        target_deg: float,
    ) -> None:
        """Draw a dashed blue target limb vector from vertex B at `target_deg` from ray B->A."""
        ang_ba = math.atan2(px_a[1] - px_b[1], px_a[0] - px_b[0])
        ang_bc = math.atan2(px_c[1] - px_b[1], px_c[0] - px_b[0])
        signed_diff = (ang_bc - ang_ba + math.pi) % (2.0 * math.pi) - math.pi
        sign = 1.0 if signed_diff >= 0.0 else -1.0
        target_rad = ang_ba + sign * math.radians(target_deg)
        limb_len = max(42.0, math.hypot(px_c[0] - px_b[0], px_c[1] - px_b[1]))
        tx = int(round(px_b[0] + limb_len * math.cos(target_rad)))
        ty = int(round(px_b[1] + limb_len * math.sin(target_rad)))
        draw_dashed_line(canvas, px_b, (tx, ty), self.colors["target"], thickness=3, dash_length=8, gap_length=6)

    def _draw_structural_alignment_lines(
        self,
        canvas: np.ndarray,
        landmarks: Dict[str, LandmarkPoint],
        asana_config: Dict[str, Any],
        roles: Dict[str, str],
        vis_thresh: float,
        mirror_display: bool = False,
        show_target_overlay: bool = True,
    ) -> None:
        h, w = canvas.shape[:2]
        blue = self.colors["target"]
        asana_id = asana_config.get("id", "")

        mid_hip = self._resolve_pt(landmarks, "mid_hip", roles, vis_thresh)
        mid_sh = self._resolve_pt(landmarks, "mid_shoulder", roles, vis_thresh)
        ls = landmarks.get("left_shoulder")
        rs = landmarks.get("right_shoulder")
        lh = landmarks.get("left_hip")
        rh = landmarks.get("right_hip")

        # Shoulder horizontal line & target level reference
        if ls and rs and ls.is_visible(vis_thresh) and rs.is_visible(vis_thresh):
            p1, p2 = _to_px(ls, w, h, mirror_display), _to_px(rs, w, h, mirror_display)
            cv2.line(canvas, p1, p2, self.colors["spine"], 2, cv2.LINE_AA)
            if show_target_overlay:
                avg_y = (p1[1] + p2[1]) // 2
                draw_dashed_line(canvas, (min(p1[0], p2[0]) - 20, avg_y), (max(p1[0], p2[0]) + 20, avg_y), blue, thickness=2)

        # Hip horizontal line & target level reference
        if lh and rh and lh.is_visible(vis_thresh) and rh.is_visible(vis_thresh):
            p1, p2 = _to_px(lh, w, h, mirror_display), _to_px(rh, w, h, mirror_display)
            cv2.line(canvas, p1, p2, self.colors["spine"], 2, cv2.LINE_AA)
            if show_target_overlay:
                avg_y = (p1[1] + p2[1]) // 2
                draw_dashed_line(canvas, (min(p1[0], p2[0]) - 18, avg_y), (max(p1[0], p2[0]) + 18, avg_y), blue, thickness=2)

        # Spine alignment line (mid_hip <-> mid_shoulder) + vertical body reference plumb line
        if mid_hip and mid_sh:
            hp, sp = _to_px(mid_hip, w, h, mirror_display), _to_px(mid_sh, w, h, mirror_display)
            cv2.line(canvas, hp, sp, self.colors["spine"], 3, cv2.LINE_AA)
            if show_target_overlay:
                draw_dashed_line(canvas, (hp[0], min(h - 10, hp[1] + 24)), (hp[0], max(12, sp[1] - 42)), blue, thickness=2)
        elif mid_sh and show_target_overlay:
            # Even when sitting at a desk (hips below frame), draw vertical center reference through mid_shoulder!
            sp = _to_px(mid_sh, w, h, mirror_display)
            draw_dashed_line(canvas, (sp[0], max(12, sp[1] - 40)), (sp[0], h - 12), blue, thickness=2)

        if show_target_overlay:
            if asana_id == "virabhadrasana_ii":
                front_ankle = self._resolve_pt(landmarks, "front_ankle", roles, vis_thresh)
                front_knee = self._resolve_pt(landmarks, "front_knee", roles, vis_thresh)
                if front_ankle and front_knee:
                    ax, ay = _to_px(front_ankle, w, h, mirror_display)
                    kx, ky = _to_px(front_knee, w, h, mirror_display)
                    draw_dashed_line(canvas, (ax, ay), (ax, min(ky, ay - 70)), blue, thickness=2)
            elif asana_id == "trikonasana":
                bot_wrist = self._resolve_pt(landmarks, "bottom_wrist", roles, vis_thresh)
                top_wrist = self._resolve_pt(landmarks, "top_wrist", roles, vis_thresh)
                if bot_wrist and top_wrist:
                    bx, by = _to_px(bot_wrist, w, h, mirror_display)
                    tx, ty = _to_px(top_wrist, w, h, mirror_display)
                    draw_dashed_line(canvas, (bx, by), (bx, ty), blue, thickness=2)
            elif asana_id == "adho_mukha_svanasana":
                wrist = self._resolve_pt(landmarks, "side_wrist", roles, vis_thresh)
                hip = self._resolve_pt(landmarks, "side_hip", roles, vis_thresh)
                ankle = self._resolve_pt(landmarks, "side_ankle", roles, vis_thresh)
                if wrist and hip:
                    draw_dashed_line(canvas, _to_px(wrist, w, h, mirror_display), _to_px(hip, w, h, mirror_display), blue, thickness=2)
                if hip and ankle:
                    draw_dashed_line(canvas, _to_px(hip, w, h, mirror_display), _to_px(ankle, w, h, mirror_display), blue, thickness=2)
            elif asana_id == "setu_bandhasana":
                sh = self._resolve_pt(landmarks, "side_shoulder", roles, vis_thresh)
                kn = self._resolve_pt(landmarks, "side_knee", roles, vis_thresh)
                ak = self._resolve_pt(landmarks, "side_ankle", roles, vis_thresh)
                if sh and kn:
                    draw_dashed_line(canvas, _to_px(sh, w, h, mirror_display), _to_px(kn, w, h, mirror_display), blue, thickness=2)
                if ak and kn:
                    ax, ay = _to_px(ak, w, h, mirror_display)
                    draw_dashed_line(canvas, (ax, ay), (ax, max(10, ay - 90)), blue, thickness=2)

    def _draw_correction_arrows(
        self,
        canvas: np.ndarray,
        landmarks: Dict[str, LandmarkPoint],
        comparisons: Dict[str, JointComparison],
        roles: Dict[str, str],
        guidance: Optional[CorrectiveGuidance],
        vis_thresh: float,
        mirror_display: bool = False,
    ) -> None:
        h, w = canvas.shape[:2]
        # Draw directional arrows ONLY for the worst 1-2 misaligned joints
        misaligned = [
            comp for comp in comparisons.values()
            if comp.status in ("minor", "significant") and comp.arrow_hint and comp.deviation_deg is not None
        ]
        misaligned.sort(
            key=lambda c: (0 if c.status == "significant" else 1, c.priority, -(c.deviation_deg or 0.0))
        )
        for comp in misaligned[:2]:
            color = self.colors[comp.status]
            anchor_name = comp.landmarks[1] if len(comp.landmarks) == 3 else comp.landmarks[-1]
            anchor = self._resolve_pt(landmarks, anchor_name, roles, vis_thresh)
            if not anchor or not anchor.is_visible(vis_thresh):
                continue

            origin = _to_px(anchor, w, h, mirror_display)
            vec = self._arrow_vector_for_hint(comp.arrow_hint, anchor, landmarks)
            if mirror_display:
                vec = (-vec[0], vec[1])
            dev_label = f"{comp.deviation_deg:.0f}°" if comp.deviation_deg is not None else ""

            if comp.arrow_hint in ("bend_knee", "soften_knee", "soften_elbow", "hinge_deeper"):
                draw_curved_rotation_arrow(canvas, origin, clockwise=True, color=color)
                if dev_label:
                    draw_pill_label(canvas, f"Adj {dev_label}", (origin[0] + 22, origin[1] - 12), bg_color=color, font_scale=0.52)
            else:
                draw_directional_arrow(canvas, origin, vec, length_px=52, color=color, thickness=3, label=dev_label)

    @staticmethod
    def _arrow_vector_for_hint(
        hint: str,
        anchor: LandmarkPoint,
        landmarks: Dict[str, LandmarkPoint],
    ) -> Tuple[float, float]:
        mid_hip = landmarks.get("left_hip")
        mid_x = mid_hip.x if mid_hip else 0.5
        outward_x = 1.0 if anchor.x >= mid_x else -1.0

        mapping = {
            "arm_up": (0.0, -1.0),
            "arm_down": (0.0, 1.0),
            "arm_out": (outward_x, 0.3),
            "arm_in": (-outward_x, 0.3),
            "lift_hips_up": (0.0, -1.0),
            "lift_hips_up_back": (-0.6, -0.8),
            "lower_hips_slightly": (0.0, 1.0),
            "lift_chest": (0.0, -1.0),
            "lift_chest_up": (0.0, -1.0),
            "lower_chest_slightly": (0.0, 1.0),
            "hips_back_down": (-0.5, 0.7),
            "tilt_right": (1.0, 0.0),
            "tilt_left": (-1.0, 0.0),
            "open_knee_out": (outward_x, 0.0),
            "bring_knee_in": (-outward_x, 0.0),
            "bend_knee_down": (0.0, 1.0),
            "lift_from_lunge": (0.0, -1.0),
            "torso_up": (0.0, -1.0),
            "center_torso": (mid_x - anchor.x, -0.2),
            "straighten_leg": (0.0, -0.8),
            "extend_arm": (0.0, -0.8),
            "reach_forward": (0.8, 0.2),
            "press_chest_back": (-0.7, 0.5),
            "lower_heels": (0.0, 1.0),
            "level_shoulders": (0.0, 0.8),
            "level_hips": (0.0, 0.8),
        }
        return mapping.get(hint, (0.0, -1.0))

    def _draw_hud_bar(
        self,
        canvas: np.ndarray,
        asana_config: Dict[str, Any],
        comparisons: Dict[str, JointComparison],
        guidance: Optional[CorrectiveGuidance],
    ) -> None:
        h, _ = canvas.shape[:2]
        ok_cnt = sum(1 for c in comparisons.values() if c.status == "correct")
        tot_cnt = len(comparisons)
        title = f"{asana_config.get('sanskrit_name', '')} | {ok_cnt}/{tot_cnt} Targets Aligned"
        draw_pill_label(canvas, title, (12, 28), bg_color=(38, 61, 53), text_color=(245, 239, 229), font_scale=0.52)

        if guidance:
            if guidance.status == "correct":
                draw_pill_label(canvas, "Correct alignment", (12, h - 18), bg_color=self.colors["correct"], text_color=(255, 255, 255), font_scale=0.54)
            elif guidance.primary_joint_key and guidance.deviation_deg is not None:
                msg = f"{guidance.primary_joint_label}: {guidance.deviation_deg:.0f} deg off target"
                draw_pill_label(canvas, msg, (12, h - 18), bg_color=self.colors.get(guidance.status, (38, 61, 53)), text_color=(255, 255, 255), font_scale=0.52)
