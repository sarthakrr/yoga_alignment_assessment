"""Standalone test harness: runs YOGAALIGN pipeline on sample frames and prints scores.

Usage:
    .venv/bin/python scripts/test_harness.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from modules.asana_library import AsanaLibrary
from modules.video_processing import YogaAssessmentPipeline
from utils.helpers import IMAGES_DIR


def main() -> None:
    lib = AsanaLibrary()
    pipe = YogaAssessmentPipeline(running_mode="IMAGE")

    scenarios = [
        ("Correct Pose (Tadasana on Tadasana photo)", "tadasana", IMAGES_DIR / "tadasana.jpg"),
        ("Slightly Wrong / Asymmetric (Vrikshasana on Trikonasana photo)", "vrikshasana", IMAGES_DIR / "trikonasana.jpg"),
        ("Very Wrong Pose (Balasana on Tadasana photo)", "balasana", IMAGES_DIR / "tadasana.jpg"),
    ]

    try:
        for label, asana_id, img_path in scenarios:
            frame = cv2.imread(str(img_path))
            if frame is None:
                print(f"[SKIP] Missing {img_path}")
                continue
            cfg = lib.get_asana(asana_id)
            bundle = pipe.process_frame(frame, cfg)
            ass = bundle.assessment
            print(f"\n=== {label} ===")
            print(f"Detected: {bundle.detection.detected} | Score: {ass.overall_score} | Status: {ass.classification}")
            print(f"Priority Cue: {bundle.guidance.instruction}")
            for c in bundle.comparisons.values():
                if c.current_angle is not None:
                    print(f"  - {c.label}: {c.current_angle:.1f}° (Target {c.target_angle:.0f}°, Dev {c.deviation_deg:.1f}°, {c.status})")
    finally:
        pipe.close()


if __name__ == "__main__":
    main()
