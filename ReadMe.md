# Basketball Shot and Score Tracker

`MastersApp.py` launches a desktop basketball shot tracker. YOLO detects the
ball, pose estimation locates the shooter at release, and a calibrated rim box
provides fixed hoop coordinates for shot detection and scoring.

## Code layout

- `tracker_config.py` contains court geometry, settings, and shared data types.
- `court_geometry.py` maps camera coordinates to a canonical half-court, so
  shot classification does not depend on which side of the image contains the
  hoop.
- `shot_logic.py` handles ball trajectories, release detection, shot
  classification, and frame-based duplicate filtering.
- `tracker_engine.py` runs the frame-by-frame tracking pipeline.
- `tracker_render.py` draws calibration controls, video overlays, and shot
  charts.
- `tracker_ui.py` contains the Tk desktop interface.
- `MastersApp.py` is the application entry point.

## Requirements

- Python 3.12
- Packages listed in `requirements.txt`
- `hoopAndBallAI.pt` and `yolo11n-pose.pt` in the project directory
- A video file or webcam

Tkinter, used for the desktop controls, is included with the standard Windows
Python distribution. Processing runs on the CPU by default unless PyTorch can
use a supported CUDA GPU.

## Setup

From the project directory, create and activate a virtual environment, then
install dependencies:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Run the app

Start the desktop application from the project directory:

```powershell
python MastersApp.py
```

The controls, processed video, and shot chart appear in one resizable window.
The window opens at its configured size and can be maximized or resized as
needed.

Run the focused logic tests with:

```powershell
python -m unittest discover -s tests -v
```

## Workflow

1. Choose **Video file** or **Webcam**. For a video, browse to an MP4, MOV, AVI,
   or MKV file. For a webcam, select an available camera index.
2. Set the minimum number of frames between registered shots (45 by default).
   Adjust ball-detection confidence and the maximum detections per frame if
   needed.
3. Select **Calibrate / adjust markers**. Drag markers 1–5 onto the matching
   three-point-line landmarks. Move the yellow hoop box over the rim and drag
   its handles to resize it. The court is mapped to a canonical orientation,
   so no left/right hoop selection is needed. Use **Confirm marker locations**,
   **Reset markers**, and **Cancel** in the calibration section.
4. Select **Start tracking**. The processed video appears in the middle panel;
   the live shot chart appears in its own panel on the right.
5. Select **Stop processing** to stop after the current frame. The selected
   source and calibration remain available for another run.

Uploaded videos loop during processing when **Loop video files during
processing** is enabled. The video source and tracking settings are locked while
a run is active.

## Results

The processed video displays the calibrated hoop box, detected ball position
and trail, court markings, score, shot counts, latest make/miss result, and
processing frame rate. A shot is counted only after a validated ball-release
arc and a hoop approach; the configured cooldown prevents duplicate counts
within the selected number of frames. During a detected shot arc, YOLO11n-pose
associates the ball's release with a nearby wrist and uses the player's ankles
as an approximate floor position for shot classification and charting. Pose
inference is limited to the rising arc to reduce processing cost.

The live half-court chart marks makes with **X** and misses with **O**. It
reports separate make and miss totals for 3PT, 2PT, and unclassified attempts.
Attempts without a classifiable location are counted but are not plotted.
`MastersApp.py` saves each live chart PNG directly in the project directory
after a detected shot attempt.

## Limitations

- Keep the camera fixed after calibration.
- Keep the yellow rim box positioned over the rim; the hoop is no longer
  redetected while tracking.
- Detection quality depends on the model and camera angle.
- If the shooter or ankles cannot be detected confidently, an attempt may
  remain unclassified.
- Processing speed depends on hardware, video resolution, and model inference;
  CPU-only processing may be slower.
