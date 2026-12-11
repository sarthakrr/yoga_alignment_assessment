# YOGAALIGN — Real-Time Yoga Posture Alignment Assessment

**YOGAALIGN** is a real-time yoga posture alignment and biomechanics assessment application built with **Streamlit**, **MediaPipe Pose**, **OpenCV**, and **NumPy**.

## Key Features
- **Live Alignment Assessment:** Real-time browser webcam feed with MediaPipe Pose tracking, red dashed target-posture reference lines, green live limb overlays, joint-angle & rotation guidance, breathing pacer, voice cues, symmetry/stability badges, and snapshot download.
- **Asana Library:** Reference guides, joint targets, and instructions for 8 foundational yoga asanas (*Tadasana, Vrikshasana, Trikonasana, Virabhadrasana II, Adho Mukha Svanasana, Bhujangasana, Setu Bandhasana, Balasana*).
- **Session History:** Therapeutic readiness grade, alignment score & confidence trend charts, per-asana mastery bars, joint accuracy breakdown, goal tracker, and CSV export.
- **Posture Coach:** Interactive guidance and alignment tips.

## Project Structure
- `app.py` — Main Streamlit application and page routing.
- `modules/live_camera_component.py` — Browser-based live webcam + MediaPipe Pose overlay component.
- `modules/pose_estimation.py`, `modules/angle_calculation.py`, `modules/reference_comparison.py` — Pose landmarking, joint angle math, and target comparison.
- `modules/visual_overlay.py`, `modules/corrective_feedback.py`, `modules/history_manager.py` — Target pose diagrams, corrective cues, and session persistence.
- `utils/styling.py` — Custom Warm Sand + Forest Green UI theme.
- `assets/` — Asana reference images and visual assets.

## How to Run
1. Open a terminal in the project folder:
   ```bash
   cd yoga_alignment_assessment
   ```
2. Create and activate a virtual environment (if not already set up):
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
3. Launch the Streamlit app:
   ```bash
   streamlit run app.py
   ```
4. Open the URL shown in the terminal (typically `http://localhost:8501`), go to **Live Assessment**, and click **Start Camera** (allow browser camera access when prompted).
