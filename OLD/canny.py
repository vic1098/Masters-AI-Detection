import cv2 as cv
from ultralytics import YOLO
#import matplotlib.pyplot as plt


video_path = "videos/StillClarinVideo1.mp4"
cap = cv.VideoCapture(video_path)

if not cap.isOpened():
    raise RuntimeError(f"Could not open video: {video_path}")

model = YOLO("models/segCourtLinesAI.pt")

output_path = "CannyOutput.mp4"
frame_width = int(cap.get(cv.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv.CAP_PROP_FPS)
writer = cv.VideoWriter(
    output_path,
    cv.VideoWriter_fourcc(*"mp4v"),
    fps,
    (frame_width, frame_height),
)
if not writer.isOpened():
    cap.release()
    raise RuntimeError(f"Could not create output video: {output_path}")

window_name = "Canny Edge Detection"
frames_written = 0
try:
    cv.namedWindow(window_name, cv.WINDOW_NORMAL)
    cv.resizeWindow(window_name, 1280, 720)

    while True:
        success, frame = cap.read()
        if not success:
            break

        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        edges = cv.Canny(gray, 100, 200)
        model_input = cv.cvtColor(edges, cv.COLOR_GRAY2BGR)

        result = model(model_input, verbose=False)[0]
        annotated_frame = result.plot()

        writer.write(annotated_frame)
        frames_written += 1
        cv.imshow(window_name, annotated_frame)
        if cv.waitKey(1) & 0xFF == ord("q"):
            print("Stopping early; finalizing the output video.")
            break
finally:
    writer.release()
    cap.release()
    cv.destroyAllWindows()
    if frames_written:
        print(f"Saved {frames_written} frames to {output_path}")
    else:
        print(f"No frames were saved to {output_path}")
