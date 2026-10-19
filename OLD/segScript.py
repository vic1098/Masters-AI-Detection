"""
To run this script
    python segmentationscript.py
"""

from ultralytics import YOLO
import cv2
import torch

"""
Problems
    DONE - need to combine the outputs of the 3 AI's
            get the best hoop, ball, player and court from one of each ai
                - model 1 for the player and ball
                - model 2 for the court
                - model 3 for the hoop - not the ball

    DONE - Need new video of me shooting
    DONE - Need to get a decent camera to shoot the video
    DONE - Need access to a gym or basketball court to shoot the video


    1: Speed vs Accuracy
    n model is quick but not as accurate
    m model is more accurate but slower
    X model is the most accurate but slowest

    2: Amount of detections
    In the demo video there is only one person 
    - makes it easier to look for a shot make or miss but not realistic for a game
    In USAvChina there are many people
    - makes it harder to look for a shot make or miss but more realistic for a game

    3: Occlusion - could cause difficulties
    Ball is often hidden behing players
    - need to get a way around this

    4: Make/Miss Calculation
    Need to figure out how to combine this code with the original make/miss code

    5: Court lines
    In videos where there is many lines and not just the basketball lines
    the model struggles to find the correct lines and identify the court
    - need to find a fix for this

"""


# Models - n=small, m=medium, x=large
model1 = YOLO("models/yolo26x-seg.pt") # looks for person and ball ##
model2 = YOLO("models/segCourtlinesAI.pt") # looks for court lines
model3 = YOLO("models/hoopAndBallAI.pt") # looks forr hoop and ball


# Videos
video_path = "videos/StillClarinVideo1.mp4"
#video_path = "videos/Demo Video.mp4"
cap = cv2.VideoCapture(video_path)


device = 0 if torch.cuda.is_available() else "cpu"
print(f"Using {'GPU 0' if device == 0 else 'CPU'}")


# Choice for one or all outputs
amountOfAiChoice = input("\nChoose AI output type:\n1. Just one AI output\n2. Combined AI output\nEnter 1 or 2: ")
if amountOfAiChoice == '1':
    aiChoice = input("\nWhich AI do you want to use?\n1. Model 1 (Person and Ball(yolo26x-seg))\n2. Model 2 (Court Lines(myAI))\n3. Model 3 (Hoop and Ball(myOldAI))\nEnter 1, 2, or 3: ")
    if aiChoice == '1':
        aiChoice = model1
    elif aiChoice == '2':
        aiChoice = model2
    elif aiChoice == '3':
        aiChoice = model3


# Choice for bounding boxes
boundingBoxChoice = input("\nDo you want bounding boxes?\n1. Yes\n2. No\nEnter 1 or 2: ")
if boundingBoxChoice == '1':
    boundingBoxChoice = True
else:
    boundingBoxChoice = False

output_path = "SegmentationOutput.mp4"
frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)
writer = cv2.VideoWriter(
    output_path,
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (frame_width, frame_height),
)
if not writer.isOpened():
    cap.release()
    raise RuntimeError(f"Could not create output video: {output_path}")

frames_written = 0
try:
    cv2.namedWindow("YOLO Segmentation", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("YOLO Segmentation", 1280, 720)

    # One output
    if amountOfAiChoice == '1':
        print(f"\nIn choice 1")
        while cap.isOpened():
            success, frame = cap.read()

            if success:
                result = aiChoice(
                    frame,
                    device=device,
                    conf=0.5,
                    classes=[0, 32] # Filter for person and sports ball classes
                )
                annotated_frame = result[0].plot(boxes=boundingBoxChoice)

                writer.write(annotated_frame)
                frames_written += 1
                cv2.imshow("YOLO Segmentation", annotated_frame)

                if cv2.waitKey(1) & 0xFF == ord('q'):
                    print("Stopping early; finalizing the output video.")
                    break
            else:
                break

    # Combined output
    else:
        print(f"\nIn choice 2")
        while cap.isOpened():
            success, frame = cap.read()

            if success:
                result1 = model1(
                    frame,
                    classes=[0, 32], # Filter for person and sports ball classes)
                    conf=0.5
                )
                result2 = model2(frame, conf=0.5)
                result3 = model3(frame, conf=0.5)

                output = result3[0].plot(img=result2[0].plot(img=result1[0].plot(img=frame.copy())))

                writer.write(output)
                frames_written += 1
                cv2.imshow("YOLO Segmentation", output) # annotated_frame

                if cv2.waitKey(1) & 0xFF == ord('q'):
                    print("Stopping early; finalizing the output video.")
                    break
            else:
                break
finally:
    writer.release()
    cap.release()
    cv2.destroyAllWindows()
    if frames_written:
        print(f"Saved {frames_written} frames to {output_path}")
    else:
        print(f"No frames were saved to {output_path}")