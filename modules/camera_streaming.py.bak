"""Thread-safe live WebRTC video_frame_callback controller & telemetry manager."""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List, Optional

import av
import cv2
import numpy as np
from streamlit_webrtc import VideoProcessorBase

from modules.video_processing import FrameAssessmentBundle, YogaAssessmentPipeline

logger = logging.getLogger(__name__)


@dataclass
class LiveCameraTelemetry:
    """Thread-safe snapshot of live webcam stream state and latest assessment bundle."""

    status_label: str
    status_detail: str
    is_receiving_frames: bool
    frames_received: int
    frames_detected: int
    fps: float
    avg_latency_ms: float
    duration_seconds: float
    stable_hold_seconds: float
    feedback_stability: float
    bundle: Optional[FrameAssessmentBundle]
    baseline_angles: Dict[str, float] = field(default_factory=dict)
    coach_history: List[Dict[str, str]] = field(default_factory=list)
    last_error: Optional[str] = None
    key_frames_rgb: Optional[Dict[str, np.ndarray]] = None
    angle_timeline: Optional[List[Dict[str, Any]]] = None


def _wrap_output_frame(bgr_image: np.ndarray, src_frame: av.VideoFrame) -> av.VideoFrame:
    """Create an output VideoFrame preserving source PTS & time_base so WebRTC never stalls."""
    out = av.VideoFrame.from_ndarray(bgr_image, format="bgr24")
    out.pts = src_frame.pts
    out.time_base = src_frame.time_base
    return out


class LiveAssessmentController:
    """Thread-safe controller shared between streamlit-webrtc video_frame_callback and UI."""

    def __init__(self, initial_asana_config: Dict[str, Any]) -> None:
        self._lock = threading.Lock()
        self._asana_config: Dict[str, Any] = initial_asana_config
        self._latest_bundle: Optional[FrameAssessmentBundle] = None

        self._paused: bool = False
        self._assessing: bool = True
        self._show_target_overlay: bool = True
        self._show_angle_arcs: bool = True
        self._show_arrows: bool = True
        self._mirror: bool = True
        self._tolerance_mode: str = "Standard"
        self._hold_threshold_s: float = 4.0
        self._total_time_held: float = 0.0
        self._last_hold_tick: Optional[float] = None
        self._score_samples: Deque[float] = deque(maxlen=300)
        self._joint_dev_accum: Dict[str, List[float]] = {}

        self._frames_received: int = 0
        self._frames_detected: int = 0
        self._last_frame_time: Optional[float] = None
        self._session_start_time: Optional[float] = None
        self._hold_start_time: Optional[float] = None
        self._stable_hold_seconds: float = 0.0
        self._frame_timestamps: Deque[float] = deque(maxlen=30)
        self._latencies_ms: Deque[float] = deque(maxlen=60)
        self._guidance_msgs: Deque[str] = deque(maxlen=120)
        self._baseline_angles: Dict[str, float] = {}
        self._last_error: Optional[str] = None

        self._key_frames_rgb: Dict[str, np.ndarray] = {}
        self._best_score: float = -1.0
        self._worst_score: float = 101.0
        self._angle_timeline: Deque[Dict[str, Any]] = deque(maxlen=180)
        self._last_timeline_sample: float = 0.0

        try:
            self._pipeline: Optional[YogaAssessmentPipeline] = YogaAssessmentPipeline(running_mode="VIDEO")
        except Exception as exc:
            logger.exception("Failed to initialize PoseLandmarker: %s", exc)
            self._pipeline = None
            self._last_error = f"Pose model init error: {exc}"

    def update_settings(
        self,
        asana_config: Dict[str, Any],
        paused: bool = False,
        assessing: bool = True,
        show_target_overlay: bool = True,
        show_angle_arcs: bool = True,
        show_arrows: bool = True,
        mirror: bool = True,
        tolerance_mode: str = "Standard",
    ) -> None:
        with self._lock:
            asana_changed = asana_config.get("id") != self._asana_config.get("id")
            self._asana_config = asana_config
            self._paused = paused
            self._assessing = assessing
            self._show_target_overlay = show_target_overlay
            self._show_angle_arcs = show_angle_arcs
            self._show_arrows = show_arrows
            self._mirror = mirror
            self._tolerance_mode = tolerance_mode
            if asana_changed:
                self._baseline_angles.clear()
                self._hold_start_time = None
                self._stable_hold_seconds = 0.0
                if self._pipeline is not None:
                    self._pipeline.reset_session()

    def reset_session(self) -> None:
        with self._lock:
            if self._pipeline is not None:
                self._pipeline.reset_session()
            self._latest_bundle = None
            self._frames_received = 0
            self._frames_detected = 0
            self._session_start_time = None
            self._hold_start_time = None
            self._stable_hold_seconds = 0.0
            self._total_time_held = 0.0
            self._last_hold_tick = None
            self._score_samples.clear()
            self._joint_dev_accum.clear()
            self._frame_timestamps.clear()
            self._latencies_ms.clear()
            self._guidance_msgs.clear()
            self._baseline_angles.clear()
            self._key_frames_rgb.clear()
            self._best_score = -1.0
            self._worst_score = 101.0
            self._angle_timeline.clear()
            self._last_timeline_sample = 0.0
            self._last_error = None

    def capture_new_baseline(self) -> None:
        with self._lock:
            self._baseline_angles.clear()
            self._hold_start_time = None
            self._stable_hold_seconds = 0.0
            self._total_time_held = 0.0
            self._last_hold_tick = None
            self._score_samples.clear()
            self._joint_dev_accum.clear()

    def process_av_frame(self, frame: av.VideoFrame) -> av.VideoFrame:
        """Main streamlit-webrtc video_frame_callback. Never touches Streamlit UI APIs."""
        now = time.monotonic()
        try:
            img_bgr = frame.to_ndarray(format="bgr24")
            with self._lock:
                # Resize efficiently to ~640x480 for CPU inference
                h, w = img_bgr.shape[:2]
                if w > 640 or h > 480:
                    scale = min(640.0 / max(1, w), 480.0 / max(1, h))
                    nw = max(2, int(round(w * scale)) // 2 * 2)
                    nh = max(2, int(round(h * scale)) // 2 * 2)
                    img_bgr = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_AREA)

                self._frames_received += 1
                self._last_frame_time = now
                if self._session_start_time is None:
                    self._session_start_time = now
                self._frame_timestamps.append(now)

                if self._paused:
                    paused_bgr = cv2.flip(img_bgr, 1) if self._mirror else img_bgr.copy()
                    cv2.rectangle(paused_bgr, (12, 12), (250, 46), (38, 61, 53), -1)
                    cv2.putText(
                        paused_bgr,
                        "ASSESSMENT PAUSED",
                        (22, 35),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (217, 166, 108),
                        2,
                        cv2.LINE_AA,
                    )
                    return _wrap_output_frame(paused_bgr, frame)

                if self._pipeline is None:
                    self._pipeline = YogaAssessmentPipeline(running_mode="VIDEO")

                ts_ms = int((now - self._session_start_time) * 1000.0)
                cur_fps = 0.0
                if len(self._frame_timestamps) >= 2:
                    sp = self._frame_timestamps[-1] - self._frame_timestamps[0]
                    if sp > 1e-3:
                        cur_fps = (len(self._frame_timestamps) - 1) / sp
                # Always draw skeleton & angles as soon as camera starts;
                # self._assessing controls scoring/baseline tracking.
                bundle = self._pipeline.process_frame(
                    img_bgr,
                    self._asana_config,
                    timestamp_ms=ts_ms,
                    show_target_overlay=self._show_target_overlay,
                    show_angle_arcs=self._show_angle_arcs,
                    show_arrows=self._show_arrows,
                    mirror_display=self._mirror,
                    tolerance_mode=self._tolerance_mode,
                    baseline_angles=self._baseline_angles if self._assessing else {},
                    fps=cur_fps,
                )
                self._latest_bundle = bundle
                out_bgr = cv2.cvtColor(bundle.annotated_frame_rgb, cv2.COLOR_RGB2BGR)

                if bundle.detection.detected:
                    self._frames_detected += 1
                    # Record starting-position baseline angles once detected
                    for k, m in bundle.standard_angles.items():
                        if k not in self._baseline_angles and m.reliable and m.angle_deg is not None:
                            self._baseline_angles[k] = round(m.angle_deg, 1)
                    for k, c in bundle.comparisons.items():
                        if k not in self._baseline_angles and c.current_angle is not None:
                            self._baseline_angles[k] = round(c.current_angle, 1)

                    if bundle.assessment.classification == "Correct Alignment":
                        if self._hold_start_time is None:
                            self._hold_start_time = now
                        self._stable_hold_seconds = now - self._hold_start_time
                        if self._last_hold_tick is not None:
                            self._total_time_held += min(1.0, now - self._last_hold_tick)
                        self._last_hold_tick = now
                    else:
                        self._hold_start_time = None
                        self._stable_hold_seconds = 0.0
                        self._last_hold_tick = None

                    if bundle.assessment.overall_score is not None:
                        self._score_samples.append(float(bundle.assessment.overall_score))
                    for c in bundle.comparisons.values():
                        if c.deviation_deg is not None:
                            self._joint_dev_accum.setdefault(c.label, []).append(float(c.deviation_deg))

                    if "initial" not in self._key_frames_rgb:
                        self._key_frames_rgb["initial"] = bundle.annotated_frame_rgb.copy()
                    sc = bundle.assessment.overall_score
                    if sc is not None:
                        if sc >= self._best_score:
                            self._best_score = sc
                            self._key_frames_rgb["peak"] = bundle.annotated_frame_rgb.copy()
                        if sc <= self._worst_score:
                            self._worst_score = sc
                            self._key_frames_rgb["mistake"] = bundle.annotated_frame_rgb.copy()
                    if now - self._last_timeline_sample >= 0.5:
                        self._last_timeline_sample = now
                        sample: Dict[str, Any] = {
                            "time_s": round(now - self._session_start_time, 1),
                            "overall_score": sc,
                        }
                        for jk, comp in bundle.comparisons.items():
                            if comp.current_angle is not None:
                                sample[jk] = round(comp.current_angle, 1)
                        self._angle_timeline.append(sample)

                self._latencies_ms.append(bundle.total_frame_ms)
                self._guidance_msgs.append(bundle.guidance.instruction)
                self._last_error = None
                return _wrap_output_frame(out_bgr, frame)
        except Exception as exc:
            logger.exception("WebRTC video_frame_callback error: %s", exc)
            with self._lock:
                self._last_error = str(exc)
            return frame

    def get_session_summary(self) -> Dict[str, Any]:
        """Compute summary metrics when the user presses Stop."""
        with self._lock:
            avg_score = round(float(np.mean(self._score_samples)), 1) if self._score_samples else None
            joint_means = {
                lbl: round(float(np.mean(devs)), 1)
                for lbl, devs in self._joint_dev_accum.items()
                if devs
            }
            best_joint = min(joint_means, key=lambda k: joint_means[k]) if joint_means else "N/A"
            worst_joint = max(joint_means, key=lambda k: joint_means[k]) if joint_means else "N/A"
            if avg_score is None:
                rec = "Complete a visible full-body hold in front of the camera to generate a personalized recommendation."
            elif avg_score >= 82.0:
                rec = f"Strong alignment overall. Keep refining {worst_joint} for even steadier holds."
            else:
                rec = f"Focus on {worst_joint} in your next session (average deviation {joint_means.get(worst_joint, 0.0):.1f}°), moving gradually within comfort."
            return {
                "asana_name": f"{self._asana_config.get('sanskrit_name', '')} ({self._asana_config.get('english_name', '')})",
                "avg_score": avg_score,
                "total_time_held_s": round(self._total_time_held, 1),
                "best_joint": best_joint,
                "worst_joint": worst_joint,
                "recommendation": rec,
                "frames_detected": self._frames_detected,
            }

    def close(self) -> None:
        with self._lock:
            if self._pipeline is not None:
                self._pipeline.close()
                self._pipeline = None

    def get_telemetry(self, is_webrtc_playing: bool) -> LiveCameraTelemetry:
        now = time.monotonic()
        with self._lock:
            fps = 0.0
            if len(self._frame_timestamps) >= 2:
                span = self._frame_timestamps[-1] - self._frame_timestamps[0]
                if span > 1e-3:
                    fps = (len(self._frame_timestamps) - 1) / span

            avg_lat = float(np.mean(self._latencies_ms)) if self._latencies_ms else 0.0
            dur = (now - self._session_start_time) if self._session_start_time else 0.0
            msgs = list(self._guidance_msgs)
            if len(msgs) >= 2:
                stab = sum(1 for a, b in zip(msgs, msgs[1:]) if a == b) / (len(msgs) - 1)
            else:
                stab = 1.0

            recent_frame = (
                self._last_frame_time is not None and (now - self._last_frame_time) <= 3.0
            )
            bundle = self._latest_bundle
            coach_hist = self._pipeline.coach.history if self._pipeline is not None else []

            if self._last_error:
                status_label = "Camera error"
                status_detail = f"Frame processing error: {self._last_error}"
            elif not is_webrtc_playing and self._frames_received == 0:
                status_label = "Waiting for camera permission"
                status_detail = "Click Start Camera (or START on the live feed) and allow camera permission."
            elif not is_webrtc_playing and self._frames_received > 0:
                status_label = "Camera disconnected"
                status_detail = "Stream stopped. Click Start Camera or Restart to reconnect."
            elif is_webrtc_playing and not recent_frame:
                if self._frames_received == 0:
                    status_label = "Camera connecting"
                    status_detail = "Negotiating WebRTC video stream..."
                else:
                    status_label = "Camera disconnected"
                    status_detail = "No new frames arrived in the last 3s. Check camera permissions or click Restart."
            elif self._paused:
                status_label = "Camera active — Assessment paused"
                status_detail = "Live video stream stays open; click Resume to continue alignment tracking."
            elif not self._assessing:
                status_label = "Camera active — Preview mode"
                status_detail = "Receiving live video. Click Start Assessment to activate skeleton & angle tracking."
            elif bundle is None or not bundle.detection.detected:
                status_label = "Camera active — Detecting body landmarks"
                status_detail = "Receiving live frames. Step into view so MediaPipe detects your body."
            elif bundle.calibration.missing_parts:
                status_label = "Full body not visible"
                status_detail = " | ".join(bundle.calibration.instructions[:2])
            elif bundle.assessment.measurement_coverage < 0.50:
                status_label = "Low landmark confidence"
                status_detail = "Improve lighting or step back so more joints fit inside the frame."
            else:
                status_label = "Camera active — Detecting body landmarks"
                status_detail = (
                    f"{bundle.calibration.detected_view.title()} view detected "
                    f"(recommended: {bundle.calibration.preferred_view.title()})."
                )

            return LiveCameraTelemetry(
                status_label=status_label,
                status_detail=status_detail,
                is_receiving_frames=bool(is_webrtc_playing and recent_frame),
                frames_received=self._frames_received,
                frames_detected=self._frames_detected,
                fps=round(fps, 1),
                avg_latency_ms=round(avg_lat, 1),
                duration_seconds=round(dur, 1),
                stable_hold_seconds=round(self._stable_hold_seconds, 1),
                feedback_stability=round(stab, 4),
                bundle=bundle,
                baseline_angles=dict(self._baseline_angles),
                coach_history=coach_hist,
                last_error=self._last_error,
                key_frames_rgb={k: v.copy() for k, v in self._key_frames_rgb.items()},
                angle_timeline=list(self._angle_timeline),
            )


class YogaWebRTCProcessor(VideoProcessorBase):
    """Processor wrapper delegating to LiveAssessmentController for backward compatibility."""

    def __init__(self, initial_asana_config: Dict[str, Any]) -> None:
        self.controller = LiveAssessmentController(initial_asana_config)

    def update_settings(self, *args: Any, **kwargs: Any) -> None:
        self.controller.update_settings(*args, **kwargs)

    def reset_session(self) -> None:
        self.controller.reset_session()

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        return self.controller.process_av_frame(frame)

    def on_ended(self) -> None:
        self.controller.close()

    def get_telemetry(self, is_webrtc_playing: bool) -> LiveCameraTelemetry:
        return self.controller.get_telemetry(is_webrtc_playing)
