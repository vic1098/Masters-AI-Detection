from ultralytics import YOLO
import cv2
import torch


model = YOLO("models/poseCourtLines.pt")

video_path = "videos/clarinVideo.mp4"
cap = cv2.VideoCapture(video_path)

window_name = "Selected keypoints"
cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
cv2.resizeWindow(window_name, 1280, 720)

device = 0 if torch.cuda.is_available() else "cpu"
print(f"Using {'GPU 0' if device == 0 else 'CPU'}")

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    result = model(frame, device=device, conf=0.05, verbose=False)[0]
    annotated_frame = result.plot()

    cv2.imshow(window_name, annotated_frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()


"""
from ultralytics import YOLO
import cv2
import torch


model4 = YOLO("models/yolo26x-pose.pt")

video_path = "videos/clarinVideo.mp4"
cap = cv2.VideoCapture(video_path)

window_name = "Selected keypoints"
cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
cv2.resizeWindow(window_name, 1280, 720)

selected = [15, 16] # 13 = Left Knee, 14 = Right Knee, 15 = Left Ankle, 16 = Right Ankle

device = 0 if torch.cuda.is_available() else "cpu"
print(f"Using {'GPU 0' if device == 0 else 'CPU'}")


while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    result = model4(frame, device=device, verbose=False)[0]
    annotated_frame = frame.copy()

    if result.keypoints is not None:        
        xy = result.keypoints.xy.cpu().numpy()
        for person_index, person in enumerate(xy, start=1):
            print(f"Person {person_index} ankle coordinates [left, right]: {person[selected]}")
            for keypoint_index in selected:
                x, y = person[keypoint_index]
                if x > 0 and y > 0:
                    cv2.circle(annotated_frame, (int(x), int(y)), 5, (0, 255, 0), -1)

    cv2.imshow(window_name, annotated_frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
"""