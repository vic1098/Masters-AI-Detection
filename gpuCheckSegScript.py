import torch
import cv2
from ultralytics import YOLO

# Check if GPU is available and select device
device = '0' if torch.cuda.is_available() else 'cpu'
print(f"Using device: {'GPU' if device == '0' else 'CPU'}")

model1 = YOLO("yolo26x-seg.pt") # looks for person and ball
model2 = YOLO("courtlinesAI.pt") # looks for court lines
model3 = YOLO("hoopAndBallAI.pt") # looks forr hoop and ball

video_path = "newClip2.mp4"

cap = cv2.VideoCapture(video_path)

# Open input video
cap = cv2.VideoCapture(video_path)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)

# Define codec and create VideoWriter to save output (avoiding frame-by-frame rendering lag)
output_path = "annotated_output.mp4"
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

# Run optimized inference loop
while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    # Run inference with half-precision (FP16) if on GPU, and specify device
    results = model2(
        frame,
        device=device,
        half=(device == '0'),  # FP16 speedup
        verbose=False           # Suppress logging clutter for speed
    )

    # Plot and write to file
    annotated_frame = results[0].plot()
    out.write(annotated_frame)

cap.release()
out.release()
print(f"Processing complete! Output saved to {output_path}")