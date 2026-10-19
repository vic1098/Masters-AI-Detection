# Basketball Shot and Score Tracker

This project uses a YOLO model and OpenCV to detect a basketball and hoop in
video, track the ball, identify shot attempts, and classify detected makes as
two- or three-point shots. The main application is a Streamlit app in
`MastersApp.py`.

## Requirements

- Python 3.12 (the version used for this project)
- The packages listed in `requirements.txt`
- The trained model at `models/hoopAndBallAI.pt`
- A video file or a webcam

The app uses a CUDA-capable GPU when PyTorch detects one; otherwise it runs on
the CPU. Processing speed will generally be lower on the CPU.

## Setup

From the project directory, create and activate a virtual environment:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install the project dependencies:

```powershell
python -m pip install -r requirements.txt
```

## Run the current tracker

Start the Streamlit app from the project directory:

```powershell
streamlit run MastersApp.py
```

In the app:

1. Choose whether the target basket is on the left or right side of the image.
2. Choose **Video** and upload an MP4, MOV, AVI, or MKV file, or choose
   **Webcam** and select an available camera.
3. Calibrate the court using the five numbered markers. Place each one on its
   corresponding three-point-line landmark shown in the legend.
4. Place the magenta **H** marker on the target hoop. If multiple hoops are
   visible, the app selects the detected hoop whose center is nearest this
   marker.
5. Select **Start tracking**.

Keep the camera fixed after calibration. Ball detection still runs on the full
frame; the H marker is used to select which detected hoop to track. The sidebar
includes detection-confidence and maximum-detections controls.

The output overlays the detected hoop, ball position and trail, court markings,
score, shot counts, latest make/miss result, and processing frame rate. The app
loops uploaded videos during processing. End the Streamlit run to stop a video
that is looping.

## Current limitations and future work

- Detection quality depends on the trained model and the camera angle. The
  target-hoop marker helps select the correct hoop but does not improve the
  model's detections or restrict inference to a region.
- The camera view must remain fixed during calibration and processing.
- Further work could simplify setup, improve ball tracking and shot-result
  accuracy, and evaluate alternative detection models.
