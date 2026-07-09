from ultralytics import YOLO, SAM #, solutions
#import cv2

# Load a pretrained YOLO26n model
#model = YOLO("Model170626.pt")
#model = SAM("sam_h.pt") # Load a custom model
model = YOLO("best.pt")

source = "USAvCHINAClip1.mp4"
source2 = "Demo Video.mp4"

results = model.track(source=source, show=True) #, stream=True


"""
# Load the video
source = cv2.VideoCapture('Demo Video.mp4')

# Check if video opened successfully
if not source.isOpened():
    print("Error: Could not open video.")
    exit()

# Track with the model
while source.isOpened():
    results = model.track(source=source, show=True)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release resources
source.release()
cv2.destroyAllWindows()
"""


"""
# Define path to video file
cap = "Demo Video"
#assert cap.isOpened(), "Error opening video"

# Get properties
w, h = int(cap.get(3)), int(cap.get(4))
fps = cap.get(5)
analytics_res = (1280, 720)

# Writers for prediction and analytics videos
out_pred = cv2.VideoWriter('output_predictions.avi', cv2.VideoWriter_fourcc(*'MJPG'), fps, (w, h))
out_ana = cv2.VideoWriter('output_analytics.avi', cv2.VideoWriter_fourcc(*'MJPG'), fps, analytics_res)

# Analytics setup
analytics = solutions.Analytics(show=True, analytics_type="area", model=model)

# Process frames
frame_count = 0
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    frame_count += 1
    pred_frame = model.track(frame, persist=True)[0].plot()
    out_pred.write(pred_frame)
    resized = cv2.resize(pred_frame, analytics_res)
    out_ana.write(analytics(resized, frame_count).plot_im)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release(), out_pred.release(), out_ana.release(), cv2.destroyAllWindows()

"""