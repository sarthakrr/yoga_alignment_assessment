"""Research evaluation and validation metrics against expert educator annotations."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from utils.helpers import EXPERT_ANNOTATIONS_DIR


@dataclass
class ResearchMetrics:
    """Empirical performance and validation metrics computed strictly from recorded data."""

    pose_detection_success_rate: Optional[float]
    mean_absolute_error_deg: Optional[float]
    mean_joint_deviation_deg: Optional[float]
    expert_agreement_rate: Optional[float]
    avg_fps: Optional[float]
    avg_latency_ms: Optional[float]
    total_processed_frames: int
    total_duration_seconds: float
    feedback_stability: Optional[float]
    has_expert_annotations: bool
    expert_comparison_rows: List[Dict[str, Any]] = field(default_factory=list)
    status_message: str = ""


class ResearchEvaluator:
    """Computes technical performance, angle agreement, and expert-validation metrics."""

    def load_expert_annotations(self) -> List[Dict[str, Any]]:
        """Load any JSON or CSV expert annotation files placed in data/expert_annotations/."""
        EXPERT_ANNOTATIONS_DIR.mkdir(parents=True, exist_ok=True)
        records: List[Dict[str, Any]] = []

        for path in sorted(EXPERT_ANNOTATIONS_DIR.glob("*.json")):
            try:
                with open(path, "r", encoding="utf-8") as fh:
                    payload = json.load(fh)
                if isinstance(payload, list):
                    records.extend(payload)
                elif isinstance(payload, dict) and "annotations" in payload:
                    records.extend(payload["annotations"])
                elif isinstance(payload, dict):
                    records.append(payload)
            except Exception:
                continue

        for path in sorted(EXPERT_ANNOTATIONS_DIR.glob("*.csv")):
            try:
                df = pd.read_csv(path)
                records.extend(df.to_dict(orient="records"))
            except Exception:
                continue

        return records

    def save_expert_annotation_file(self, filename: str, content: bytes) -> Path:
        """Persist an uploaded expert annotation JSON/CSV file."""
        EXPERT_ANNOTATIONS_DIR.mkdir(parents=True, exist_ok=True)
        dest = EXPERT_ANNOTATIONS_DIR / Path(filename).name
        with open(dest, "wb") as fh:
            fh.write(content)
        return dest

    def evaluate(
        self,
        session_logs: List[Dict[str, Any]],
        expert_annotations: Optional[List[Dict[str, Any]]] = None,
    ) -> ResearchMetrics:
        """Compute empirical metrics from recorded session/video logs and optional expert labels."""
        annotations = (
            expert_annotations if expert_annotations is not None else self.load_expert_annotations()
        )
        has_expert = len(annotations) > 0

        if not session_logs:
            return ResearchMetrics(
                pose_detection_success_rate=None,
                mean_absolute_error_deg=None,
                mean_joint_deviation_deg=None,
                expert_agreement_rate=None,
                avg_fps=None,
                avg_latency_ms=None,
                total_processed_frames=0,
                total_duration_seconds=0.0,
                feedback_stability=None,
                has_expert_annotations=has_expert,
                status_message=(
                    "Run a live webcam session or upload a video to record technical metrics. "
                    + ("Expert annotations loaded." if has_expert else "Awaiting expert validation data.")
                ),
            )

        total_frames = sum(int(s.get("total_frames", 0)) for s in session_logs)
        detected_frames = sum(int(s.get("detected_frames", 0)) for s in session_logs)
        total_dur = sum(float(s.get("duration_seconds", 0.0)) for s in session_logs)

        det_rate = (detected_frames / total_frames) if total_frames > 0 else None
        fps_vals = [float(s["effective_fps"]) for s in session_logs if s.get("effective_fps")]
        lat_vals = [float(s["avg_total_ms"]) for s in session_logs if s.get("avg_total_ms")]
        stab_vals = [
            float(s["feedback_stability"])
            for s in session_logs
            if s.get("feedback_stability") is not None
        ]

        all_devs: List[float] = []
        system_joint_means: Dict[tuple[str, str], float] = {}
        system_classifications: Dict[str, str] = {}
        for s in session_logs:
            asana_id = str(s.get("asana_id", ""))
            if s.get("classification"):
                system_classifications[asana_id] = str(s["classification"])
            for js in s.get("joint_summary", []):
                if js.get("mean_deviation_deg") is not None:
                    all_devs.append(float(js["mean_deviation_deg"]))
                if js.get("mean_detected_angle") is not None:
                    system_joint_means[(asana_id, str(js["joint_key"]))] = float(
                        js["mean_detected_angle"]
                    )

        mae: Optional[float] = None
        agreement: Optional[float] = None
        comparison_rows: List[Dict[str, Any]] = []

        if has_expert:
            abs_errors: List[float] = []
            agreements: List[int] = []
            for ann in annotations:
                a_id = str(ann.get("asana_id", ""))
                j_key = str(ann.get("joint_key", ""))
                exp_ang = ann.get("expert_angle_deg")
                sys_ang = ann.get("system_angle_deg", system_joint_means.get((a_id, j_key)))
                exp_cls = ann.get("expert_classification")
                sys_cls = ann.get("system_classification", system_classifications.get(a_id))

                err = None
                if exp_ang is not None and sys_ang is not None:
                    err = abs(float(sys_ang) - float(exp_ang))
                    abs_errors.append(err)

                cls_match = None
                if exp_cls and sys_cls:
                    cls_match = int(str(exp_cls).strip().lower() == str(sys_cls).strip().lower())
                    agreements.append(cls_match)

                comparison_rows.append(
                    {
                        "asana_id": a_id,
                        "joint_key": j_key,
                        "expert_angle_deg": exp_ang,
                        "system_angle_deg": sys_ang,
                        "abs_error_deg": round(err, 2) if err is not None else None,
                        "expert_classification": exp_cls,
                        "system_classification": sys_cls,
                        "classification_match": bool(cls_match) if cls_match is not None else None,
                    }
                )

            if abs_errors:
                mae = round(float(np.mean(abs_errors)), 2)
            if agreements:
                agreement = round(float(np.mean(agreements)), 4)

        status_msg = (
            "Expert validation data compared against recorded assessments."
            if has_expert
            else "Awaiting expert validation data."
        )

        return ResearchMetrics(
            pose_detection_success_rate=round(det_rate, 4) if det_rate is not None else None,
            mean_absolute_error_deg=mae,
            mean_joint_deviation_deg=round(float(np.mean(all_devs)), 2) if all_devs else None,
            expert_agreement_rate=agreement,
            avg_fps=round(float(np.mean(fps_vals)), 1) if fps_vals else None,
            avg_latency_ms=round(float(np.mean(lat_vals)), 2) if lat_vals else None,
            total_processed_frames=total_frames,
            total_duration_seconds=round(total_dur, 2),
            feedback_stability=round(float(np.mean(stab_vals)), 4) if stab_vals else None,
            has_expert_annotations=has_expert,
            expert_comparison_rows=comparison_rows,
            status_message=status_msg,
        )
