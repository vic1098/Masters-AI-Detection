import cv2 as cv
from ultralytics import YOLO
#import matplotlib.pyplot as plt


video_path = "videos/clarinVideo14.mp4"
cap = cv.VideoCapture(video_path)

if not cap.isOpened():
    raise RuntimeError(f"Could not open video: {video_path}")

model = YOLO("models/segCourtLinesAI.pt")

window_name = "Canny Edge Detection"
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

    cv.imshow(window_name, annotated_frame)
    if cv.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv.destroyAllWindows()
