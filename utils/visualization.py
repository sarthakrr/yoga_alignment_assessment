"""OpenCV drawing primitives for YOGAALIGN visual alignment overlays."""

from __future__ import annotations

import math
from typing import Tuple

import cv2
import numpy as np

BGRColor = Tuple[int, int, int]
Point2D = Tuple[int, int]


def draw_dashed_line(
    img: np.ndarray,
    pt1: Point2D,
    pt2: Point2D,
    color: BGRColor,
    thickness: int = 2,
    dash_length: int = 10,
    gap_length: int = 7,
) -> None:
    """Draw a clean dashed line between two pixel coordinates."""
    x1, y1 = pt1
    x2, y2 = pt2
    dist = math.hypot(x2 - x1, y2 - y1)
    if dist < 1e-3:
        return
    dx = (x2 - x1) / dist
    dy = (y2 - y1) / dist
    step = dash_length + gap_length
    pos = 0.0
    while pos < dist:
        start_x = int(round(x1 + dx * pos))
        start_y = int(round(y1 + dy * pos))
        end_pos = min(pos + dash_length, dist)
        end_x = int(round(x1 + dx * end_pos))
        end_y = int(round(y1 + dy * end_pos))
        cv2.line(img, (start_x, start_y), (end_x, end_y), color, thickness, cv2.LINE_AA)
        pos += step


def draw_angle_arc(
    img: np.ndarray,
    center: Point2D,
    pt_a: Point2D,
    pt_c: Point2D,
    radius: int,
    color: BGRColor,
    label: str = "",
    thickness: int = 2,
) -> None:
    """Draw the interior angle arc at `center` between rays center->pt_a and center->pt_c."""
    ang_a = math.degrees(math.atan2(pt_a[1] - center[1], pt_a[0] - center[0]))
    ang_c = math.degrees(math.atan2(pt_c[1] - center[1], pt_c[0] - center[0]))

    # Compute shortest angular sweep in [-180, 180]
    diff = (ang_c - ang_a + 180.0) % 360.0 - 180.0
    start_angle = ang_a
    end_angle = ang_a + diff

    if end_angle < start_angle:
        start_angle, end_angle = end_angle, start_angle

    cv2.ellipse(
        img,
        center,
        (radius, radius),
        0.0,
        start_angle,
        end_angle,
        color,
        thickness,
        cv2.LINE_AA,
    )

    if label:
        mid_rad = math.radians((start_angle + end_angle) / 2.0)
        tx = int(round(center[0] + (radius + 16) * math.cos(mid_rad)))
        ty = int(round(center[1] + (radius + 16) * math.sin(mid_rad)))
        draw_pill_label(img, label, (tx, ty), bg_color=(38, 61, 53), text_color=(245, 239, 229))


def draw_directional_arrow(
    img: np.ndarray,
    origin: Point2D,
    vector_xy: Tuple[float, float],
    length_px: int = 44,
    color: BGRColor = (82, 88, 224),
    thickness: int = 3,
    label: str = "",
) -> None:
    """Draw a high-contrast directional correction arrow from `origin`."""
    vx, vy = vector_xy
    mag = math.hypot(vx, vy)
    if mag < 1e-5:
        return
    ux, uy = vx / mag, vy / mag
    end_pt = (
        int(round(origin[0] + ux * length_px)),
        int(round(origin[1] + uy * length_px)),
    )
    # Dark outline for contrast over any background
    cv2.arrowedLine(img, origin, end_pt, (28, 36, 32), thickness + 3, cv2.LINE_AA, tipLength=0.32)
    cv2.arrowedLine(img, origin, end_pt, color, thickness, cv2.LINE_AA, tipLength=0.32)
    if label:
        label_pt = (end_pt[0] + 8, end_pt[1] - 6)
        draw_pill_label(img, label, label_pt, bg_color=color, text_color=(255, 255, 255))


def draw_curved_rotation_arrow(
    img: np.ndarray,
    center: Point2D,
    clockwise: bool = True,
    radius: int = 28,
    color: BGRColor = (90, 185, 235),
) -> None:
    """Draw a curved arrow indicating rotational or hinge adjustment."""
    start = -30 if clockwise else 210
    end = 150 if clockwise else 30
    cv2.ellipse(img, center, (radius, radius), 0, min(start, end), max(start, end), color, 2, cv2.LINE_AA)
    tip_angle = math.radians(end)
    tip_pt = (
        int(round(center[0] + radius * math.cos(tip_angle))),
        int(round(center[1] + radius * math.sin(tip_angle))),
    )
    tangent = (-math.sin(tip_angle), math.cos(tip_angle)) if clockwise else (math.sin(tip_angle), -math.cos(tip_angle))
    prev_pt = (
        int(round(tip_pt[0] - tangent[0] * 10)),
        int(round(tip_pt[1] - tangent[1] * 10)),
    )
    cv2.arrowedLine(img, prev_pt, tip_pt, color, 2, cv2.LINE_AA, tipLength=0.65)


def draw_pill_label(
    img: np.ndarray,
    text: str,
    pos: Point2D,
    bg_color: BGRColor = (38, 61, 53),
    text_color: BGRColor = (245, 239, 229),
    font_scale: float = 0.45,
) -> None:
    """Draw a compact rounded-style pill badge at `pos` clamped inside frame bounds."""
    h, w = img.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, 1)
    pad_x, pad_y = 6, 4
    x1 = max(4, min(pos[0], w - tw - pad_x * 2 - 4))
    y1 = max(th + pad_y + 4, min(pos[1], h - baseline - pad_y - 4))
    cv2.rectangle(
        img,
        (x1 - pad_x, y1 - th - pad_y),
        (x1 + tw + pad_x, y1 + baseline + pad_y),
        bg_color,
        -1,
    )
    cv2.putText(img, text, (x1, y1), font, font_scale, text_color, 1, cv2.LINE_AA)
