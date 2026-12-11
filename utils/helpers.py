"""Shared path, configuration, and MediaPipe landmark mapping helpers."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = PROJECT_ROOT / "config"
DATA_DIR = PROJECT_ROOT / "data"
EXPERT_ANNOTATIONS_DIR = DATA_DIR / "expert_annotations"
REFERENCE_VIDEOS_DIR = PROJECT_ROOT / "assets" / "reference_videos"
ASSETS_DIR = PROJECT_ROOT / "assets"
IMAGES_DIR = ASSETS_DIR / "images"
ICONS_DIR = ASSETS_DIR / "icons"
FONTS_DIR = ASSETS_DIR / "fonts"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
ASSESSMENT_HISTORY_CSV = DATA_DIR / "assessment_history.csv"

# Ensure writable MPLCONFIGDIR inside project/temp if default ~/.matplotlib is unwritable.
if "MPLCONFIGDIR" not in os.environ:
    mpl_dir = PROJECT_ROOT / ".cache" / "matplotlib"
    mpl_dir.mkdir(parents=True, exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(mpl_dir)

# Official 33 MediaPipe Pose Landmarks
POSE_LANDMARK_NAMES: List[str] = [
    "nose",
    "left_eye_inner",
    "left_eye",
    "left_eye_outer",
    "right_eye_inner",
    "right_eye",
    "right_eye_outer",
    "left_ear",
    "right_ear",
    "mouth_left",
    "mouth_right",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_pinky",
    "right_pinky",
    "left_index",
    "right_index",
    "left_thumb",
    "right_thumb",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
    "left_heel",
    "right_heel",
    "left_foot_index",
    "right_foot_index",
]

LANDMARK_NAME_TO_INDEX: Dict[str, int] = {
    name: idx for idx, name in enumerate(POSE_LANDMARK_NAMES)
}

POSE_CONNECTIONS: List[tuple[str, str]] = [
    ("nose", "left_eye_inner"),
    ("left_eye_inner", "left_eye"),
    ("left_eye", "left_eye_outer"),
    ("left_eye_outer", "left_ear"),
    ("nose", "right_eye_inner"),
    ("right_eye_inner", "right_eye"),
    ("right_eye", "right_eye_outer"),
    ("right_eye_outer", "right_ear"),
    ("mouth_left", "mouth_right"),
    ("left_shoulder", "right_shoulder"),
    ("left_shoulder", "left_elbow"),
    ("left_elbow", "left_wrist"),
    ("left_wrist", "left_thumb"),
    ("left_wrist", "left_index"),
    ("left_wrist", "left_pinky"),
    ("left_pinky", "left_index"),
    ("right_shoulder", "right_elbow"),
    ("right_elbow", "right_wrist"),
    ("right_wrist", "right_thumb"),
    ("right_wrist", "right_index"),
    ("right_wrist", "right_pinky"),
    ("right_pinky", "right_index"),
    ("left_shoulder", "left_hip"),
    ("right_shoulder", "right_hip"),
    ("left_hip", "right_hip"),
    ("left_hip", "left_knee"),
    ("left_knee", "left_ankle"),
    ("left_ankle", "left_heel"),
    ("left_ankle", "left_foot_index"),
    ("left_heel", "left_foot_index"),
    ("right_hip", "right_knee"),
    ("right_knee", "right_ankle"),
    ("right_ankle", "right_heel"),
    ("right_ankle", "right_foot_index"),
    ("right_heel", "right_foot_index"),
]


def ensure_project_directories() -> None:
    """Create required runtime directories if missing."""
    for directory in (
        DATA_DIR,
        EXPERT_ANNOTATIONS_DIR,
        REFERENCE_VIDEOS_DIR,
        IMAGES_DIR,
        ICONS_DIR,
        FONTS_DIR,
        MODELS_DIR,
        OUTPUTS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)


def load_json(path: Path) -> Dict[str, Any]:
    """Load a JSON file safely."""
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def save_json(path: Path, data: Dict[str, Any]) -> None:
    """Persist a dictionary to a formatted JSON file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, ensure_ascii=False)


def load_asana_configs() -> Dict[str, Any]:
    """Load all asana reference angle configurations."""
    return load_json(CONFIG_DIR / "asana_reference_angles.json")


def save_asana_configs(data: Dict[str, Any]) -> None:
    """Save updated asana reference angle configurations."""
    save_json(CONFIG_DIR / "asana_reference_angles.json", data)


def load_alignment_rules() -> Dict[str, Any]:
    """Load scoring, smoothing, and safety rules."""
    return load_json(CONFIG_DIR / "alignment_rules.json")


def load_camera_settings() -> Dict[str, Any]:
    """Load camera calibration and Pose Landmarker defaults."""
    return load_json(CONFIG_DIR / "camera_settings.json")


def utc_iso_now() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def format_angle(value: Optional[float], unit: str = "°") -> str:
    """Format an optional angle cleanly."""
    if value is None:
        return "N/A"
    return f"{value:.1f}{unit}"
