"""MediaPipe Pose Landmarker wrapper supporting 33 image and 3D world landmarks on CPU."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core.base_options import BaseOptions

from modules.angle_calculation import LandmarkPoint
from utils.helpers import POSE_LANDMARK_NAMES, PROJECT_ROOT, load_camera_settings


@dataclass
class PoseDetectionResult:
    """Output of a single frame pose inference."""

    detected: bool
    landmarks: Dict[str, LandmarkPoint]
    inference_ms: float
    timestamp_ms: int
    overall_visibility: float
    error_message: Optional[str] = None


class PoseDetector:
    """CPU-optimized MediaPipe Pose Landmarker (Tasks API) for live webcam and video."""

    def __init__(
        self,
        model_path: Optional[Path] = None,
        running_mode: str = "VIDEO",
        min_detection_confidence: Optional[float] = None,
        min_presence_confidence: Optional[float] = None,
        min_tracking_confidence: Optional[float] = None,
    ) -> None:
        settings = load_camera_settings().get("pose_landmarker", {})
        resolved = model_path or (PROJECT_ROOT / settings.get("model_path", "models/pose_landmarker_full.task"))
        if not resolved.exists():
            fallback = PROJECT_ROOT / settings.get("fallback_model_path", "models/pose_landmarker_lite.task")
            if fallback.exists():
                resolved = fallback
            else:
                raise FileNotFoundError(
                    f"MediaPipe Pose Landmarker model not found at {resolved}. "
                    "Place pose_landmarker_full.task inside models/."
                )

        self.model_path = resolved
        self._mode_name = running_mode.upper()
        mode_enum = (
            vision.RunningMode.VIDEO
            if self._mode_name == "VIDEO"
            else vision.RunningMode.IMAGE
        )

        options = vision.PoseLandmarkerOptions(
            base_options=BaseOptions(
                model_asset_path=str(self.model_path),
                delegate=BaseOptions.Delegate.CPU,
            ),
            running_mode=mode_enum,
            num_poses=int(settings.get("num_poses", 1)),
            min_pose_detection_confidence=float(
                min_detection_confidence
                if min_detection_confidence is not None
                else settings.get("min_detection_confidence", 0.5)
            ),
            min_pose_presence_confidence=float(
                min_presence_confidence
                if min_presence_confidence is not None
                else settings.get("min_presence_confidence", 0.5)
            ),
            min_tracking_confidence=float(
                min_tracking_confidence
                if min_tracking_confidence is not None
                else settings.get("min_tracking_confidence", 0.5)
            ),
            output_segmentation_masks=False,
        )
        self._landmarker = vision.PoseLandmarker.create_from_options(options)
        self._last_timestamp_ms: int = -1

    def close(self) -> None:
        if getattr(self, "_landmarker", None) is not None:
            self._landmarker.close()
            self._landmarker = None

    def __enter__(self) -> "PoseDetector":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def detect_frame(
        self,
        frame_bgr: np.ndarray,
        timestamp_ms: Optional[int] = None,
    ) -> PoseDetectionResult:
        """Run CPU pose estimation on a BGR frame and return 33 landmarks."""
        if frame_bgr is None or frame_bgr.size == 0:
            return PoseDetectionResult(
                detected=False,
                landmarks={},
                inference_ms=0.0,
                timestamp_ms=0,
                overall_visibility=0.0,
                error_message="Empty frame received.",
            )

        t0 = time.perf_counter()
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        if timestamp_ms is None:
            timestamp_ms = int(time.monotonic() * 1000.0)
        if timestamp_ms <= self._last_timestamp_ms:
            timestamp_ms = self._last_timestamp_ms + 1
        self._last_timestamp_ms = timestamp_ms

        if self._mode_name == "VIDEO":
            result = self._landmarker.detect_for_video(mp_image, timestamp_ms)
        else:
            result = self._landmarker.detect(mp_image)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        if not result.pose_landmarks:
            return PoseDetectionResult(
                detected=False,
                landmarks={},
                inference_ms=elapsed_ms,
                timestamp_ms=timestamp_ms,
                overall_visibility=0.0,
            )

        img_lms = result.pose_landmarks[0]
        world_lms = result.pose_world_landmarks[0] if result.pose_world_landmarks else None

        landmarks: Dict[str, LandmarkPoint] = {}
        visibilities: list[float] = []
        for idx, name in enumerate(POSE_LANDMARK_NAMES):
            if idx >= len(img_lms):
                break
            lm = img_lms[idx]
            vis = float(getattr(lm, "visibility", 1.0) or 0.0)
            pres = float(getattr(lm, "presence", 1.0) or 0.0)
            eff_vis = min(vis, pres) if pres > 0 else vis
            w_x = w_y = w_z = None
            if world_lms is not None and idx < len(world_lms):
                wlm = world_lms[idx]
                w_x = float(wlm.x)
                w_y = float(wlm.y)
                w_z = float(wlm.z)

            landmarks[name] = LandmarkPoint(
                name=name,
                x=float(lm.x),
                y=float(lm.y),
                z=float(lm.z),
                visibility=float(eff_vis),
                world_x=w_x,
                world_y=w_y,
                world_z=w_z,
            )
            visibilities.append(float(eff_vis))

        mean_vis = float(np.mean(visibilities)) if visibilities else 0.0
        return PoseDetectionResult(
            detected=True,
            landmarks=landmarks,
            inference_ms=elapsed_ms,
            timestamp_ms=timestamp_ms,
            overall_visibility=mean_vis,
        )
