"""Generate 5-6 second loopable AI yoga instructor videos into assets/reference_videos/.

Requires a valid GEMINI_API_KEY (for Google Veo via google-genai).
Usage:
    GEMINI_API_KEY=... .venv/bin/python scripts/generate_reference_videos.py
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Dict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = PROJECT_ROOT / "assets" / "reference_videos"

SHARED_STYLE = (
    "Same female yoga instructor wearing muted sage green athletic wear, barefoot on a cork mat "
    "in a sunlit minimalist studio with warm ivory walls and oak flooring. Full body head-to-feet clearly "
    "visible, static camera, smooth natural controlled movement, loopable, no text or watermarks."
)

ASANA_VIDEO_PROMPTS: Dict[str, str] = {
    "tadasana": f"5-second demonstration of Tadasana (Mountain Pose). {SHARED_STYLE} Front view, standing upright with feet grounded, shoulders relaxed, arms alongside body, subtle mindful breathing.",
    "vrikshasana": f"6-second demonstration of Vrikshasana (Tree Pose). {SHARED_STYLE} Front view, transferring weight smoothly onto standing leg, placing opposite foot on inner calf/thigh, bringing palms together in balance.",
    "trikonasana": f"6-second demonstration of Trikonasana (Triangle Pose). {SHARED_STYLE} Front view, stepping into a wide stance, hinging smoothly sideways with lower hand on shin and top arm reaching straight upward.",
    "virabhadrasana_ii": f"6-second demonstration of Virabhadrasana II (Warrior II). {SHARED_STYLE} Front view, stepping wide, bending front knee to 90 degrees over ankle while extending both arms horizontally at shoulder height.",
    "adho_mukha_svanasana": f"6-second demonstration of Adho Mukha Svanasana (Downward Facing Dog). {SHARED_STYLE} Side profile, transitioning smoothly from tabletop into inverted V posture with long spine and extended arms and legs.",
    "bhujangasana": f"6-second demonstration of Bhujangasana (Cobra Pose). {SHARED_STYLE} Side profile, lying prone and lifting chest smoothly into gentle thoracic backbend with elbows softly bent near ribs.",
    "setu_bandhasana": f"6-second demonstration of Setu Bandhasana (Bridge Pose). {SHARED_STYLE} Side profile, lying supine with knees bent and lifting pelvis smoothly upward into aligned bridge pose.",
    "balasana": f"6-second demonstration of Balasana (Child's Pose). {SHARED_STYLE} Side profile, kneeling and settling hips smoothly back toward heels while extending arms forward along the mat.",
}


def generate_all_videos() -> int:
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        print("Error: GEMINI_API_KEY is not set. Export GEMINI_API_KEY before running this generator.")
        return 1

    from google import genai
    from google.genai import types

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    client = genai.Client(api_key=api_key)
    model = os.environ.get("VEO_MODEL", "veo-2.0-generate-001")

    for asana_id, prompt in ASANA_VIDEO_PROMPTS.items():
        dest = OUT_DIR / f"{asana_id}.mp4"
        if dest.exists() and dest.stat().st_size > 1024:
            print(f"[SKIP] {dest} already exists.")
            continue

        print(f"[GEN] Requesting {asana_id}.mp4 via {model}...")
        operation = client.models.generate_videos(
            model=model,
            prompt=prompt,
            config=types.GenerateVideosConfig(
                aspect_ratio="16:9",
                duration_seconds=6,
                number_of_videos=1,
            ),
        )
        while not operation.done:
            time.sleep(8)
            operation = client.operations.get(operation)

        generated = operation.response.generated_videos[0]
        client.files.download(file=generated.video)
        generated.video.save(str(dest))
        print(f"[OK] Saved {dest}")

    return 0


if __name__ == "__main__":
    sys.exit(generate_all_videos())
