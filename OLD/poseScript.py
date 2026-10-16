from ultralytics import YOLO
import cv2
import torch


model = YOLO("models/yolo26x-pose.pt")# poseCourtLines

video_path = "videos/clarinVideo.mp4"
cap = cv2.VideoCapture(video_path)

window_name = "Selected keypoints"


device = 0 if torch.cuda.is_available() else "cpu"
print(f"Using {'GPU 0' if device == 0 else 'CPU'}")

choice = input("\nChoose AI output type:\n1. Full output\n2. Just ankles/knees output\nEnter 1 or 2: ")

if choice == '1':
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 1280, 720)

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break

        result = model(frame, device=device, conf=0.05, verbose=False)[0]
        annotated_frame = result.plot()

        cv2.imshow(window_name, annotated_frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break


if choice == '2':
    poseChoice = input("\nChose keypoints to display:\n1. Ankles\n2. Ankles and knees\nEnter 1 or 2: ")
    
    if poseChoice == '1':
        selected = [15, 16] # 13 = Left Knee, 14 = Right Knee, 15 = Left Ankle, 16 = Right Ankle
    elif poseChoice == '2':
        selected = [13, 14, 15, 16] # 13 = Left Knee, 14 = Right Knee, 15 = Left Ankle, 16 = Right Ankle

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 1280, 720)

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break

        result = model(frame, device=device, verbose=False)[0]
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
