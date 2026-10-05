"""
To run this script
    python segmentationscript.py
"""

from ultralytics import YOLO
import cv2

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
model1 = YOLO("yolo26x-seg.pt") # looks for person and ball
model2 = YOLO("courtlinesAI.pt") # looks for court lines
model3 = YOLO("hoopAndBallAI.pt") # looks forr hoop and ball


# Videos
#video_path = "videos/USAvCHINAClip2.mp4"
#video_path = "videos/Demo Video.mp4"
#video_path = "videos/newClip1.mp4"
video_path = "videos/newClip2.mp4"
cap = cv2.VideoCapture(video_path)


#"""
# Just one output
while cap.isOpened():
    success, frame = cap.read()

    if success:

        # Run inference on model
        result = model2(
            frame,
            #conf=0.5,
            #classes=[0, 32] # Filter for person and sports ball classes
        )
        
        # Plot results on frame
        annotated_frame = result[0].plot()#boxes=False) 

        # Display the annotated frame
        cv2.imshow("YOLO Segmentation", annotated_frame)

        # Press 'q' to exit the loop
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    else:
        break
#"""


"""
# Combined outout
while cap.isOpened():
    success, frame = cap.read()

    if success:
        # Run inference
        result1 = model1(
            frame, 
            classes=[0, 32], # Filter for person and sports ball classes)
            conf=0.5
        )  

        result2 = model2(
            frame, 
            conf=0.5
        )

        result3 = model3(
            frame,
            conf=0.5
        )

        output = result3[0].plot(img=result2[0].plot(img=result1[0].plot(img=frame.copy())))

        # Display the annotated frame
        cv2.imshow("YOLO Segmentation", output) # annotated_frame

        # Press 'q' to exit the loop
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    else:
        break
        
"""





cap.release()
cv2.destroyAllWindows()