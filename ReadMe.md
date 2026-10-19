# Basketball Shot and Score Tracker

`MastersApp.py` is the main desktop application for detecting and tracking a
basketball and hoop in video. It uses YOLO object detection and pose estimation
to identify shot attempts, classify makes as two- or three-point shots, and
record shot locations.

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

## Workflow

1. Choose **Video file** or **Webcam**. For a video, browse to an MP4, MOV, AVI,
   or MKV file. For a webcam, select an available camera index.
2. Set whether the target hoop appears on the left or right side of the camera
   image. Adjust detection confidence and the maximum detections per frame if
   needed.
3. Select **Calibrate / adjust markers**. In the processed-video panel, drag
   markers 1–5 onto the matching three-point-line landmarks and H onto the
   target hoop. Use the full-width **Confirm marker locations**, **Reset
   markers**, and **Cancel** controls in the calibration section.
4. Select **Start tracking**. The processed video appears in the middle panel;
   the live shot chart appears in its own panel on the right.
5. Select **Stop processing** to stop after the current frame. The selected
   source and calibration remain available for another run.

Uploaded videos loop during processing when **Loop video files during
processing** is enabled. The video source and tracking settings are locked while
a run is active.

## Results

The processed video displays the detected hoop, ball position and trail, court
markings, score, shot counts, latest make/miss result, and processing frame
rate. During a detected upward shot arc, YOLO11n-pose associates the ball's
release with a nearby wrist and uses the player's ankles as an approximate
floor position for shot classification and charting. Pose inference is limited
to the rising arc to reduce processing cost.

The live half-court chart marks makes with **X** and misses with **O**. It
reports separate make and miss totals for 3PT, 2PT, and unclassified attempts.
Attempts without a classifiable location are counted but are not plotted.
`MastersApp.py` saves each live chart PNG directly in the project directory
after a detected shot attempt.

## Limitations

- Keep the camera fixed after calibration.
- Detection quality depends on the model and camera angle.
- If the shooter or ankles cannot be detected confidently, an attempt may
  remain unclassified.
- Processing speed depends on hardware, video resolution, and model inference;
  CPU-only processing may be slower.
