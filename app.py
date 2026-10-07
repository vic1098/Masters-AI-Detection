"""
To run this script
    streamlit run app.py
"""


import io
import cv2
import math
import cvzone
import streamlit as st
from typing import Union
from ultralytics import YOLO
from utils import score, detect_down, detect_up, in_hoop_region, get_device, load_yaml


class App:
    def __init__(self):

        self.overlay_text = "Waiting..."
        self.ball_pos = []
        self.hoop_pos = []
        
        self.frame_count = 0
        self.frame = None
        
        self.makes = 0
        self.attempts = 0
        
        # Used to detect shots (upper and lower region)
        self.up = False
        self.down = False
        self.up_frame = 0
        self.down_frame = 0

        # Used for green and red colors after make/miss
        self.overlay_color = (0, 0, 0)

        self.model = YOLO('models/hoopAndBallAI.pt')
        self.DEVICE = get_device()
        self.class_names = ['Basketball', 'Basketball Hoop']

        self.user_uploaded_video = None
        self.cap = None
        self.webcam_election = None
        self.main()


    def main(self):
        # Set Streamlit page configuration
        st.set_page_config(
            page_title=" Basketball Shot Detection App",
            page_icon="🏀",
            layout="wide",
            initial_sidebar_state="expanded"
        )

        # Title for the web app
        st.title("Statistical Analysis with AI in Sport")

        # Sidebar for selecting image source
        st.sidebar.title("Model Settings")
        source = st.sidebar.radio("Select source:", ("Video", "Webcam"))

        # Reset button that resets the app state if needed
        st.button("Reset", on_click=self.__init__)

        
        if source == "Video":
            user_uploaded_video = st.sidebar.file_uploader("Choose a video...", type=["mp4", "mp4v"])


        elif source == "Webcam":
            user_uploaded_video = None

            # Check up to 10 webcam indices and stop if no more webcams are detected
            available_webcams = []
            for i in range(10):  
                cap = cv2.VideoCapture(i)
                if cap.isOpened():
                    available_webcams.append(f"{i}")
                    cap.release()
                else:
                    break
            # Check for no webcams detected and if so show a no webcam detected warning
            if not available_webcams:
                st.sidebar.warning("No webcams detected.")
            self.webcam_selection = st.sidebar.selectbox("Select webcam:", available_webcams)


        # Confidence threshold and max detections sliders
        confidence_threshold = st.sidebar.slider("Confidence Threshold", min_value=0.0, max_value=1.0, value=0.2, step=0.1)
        max_detections = st.sidebar.slider("Max Detections", min_value=0, max_value=20, value=5, step=1)

        # Add a multiselect widget
        classChoices = load_yaml('classes.yaml')
        class_names = list(classChoices.values())
        selected_class_names = st.sidebar.multiselect('Select classes:', class_names, placeholder='Choose a class', default=self.class_names)

        # Convert selected names back to corresponding class IDs
        selected_class_ids = [class_id for class_id, class_name in classChoices.items() if class_name in selected_class_names]


        if user_uploaded_video is not None:
            # Object detection for uploaded video
            self.video_detect(source='video', uploaded_video=user_uploaded_video, confidence_threshold=confidence_threshold,
                        max_detections=max_detections, class_ids=selected_class_ids)


        elif source == 'Webcam':
            # Real-time object detection from webcam feed
            self.video_detect(source='webcam', uploaded_video=None, confidence_threshold=confidence_threshold,
                         max_detections=max_detections, class_ids=selected_class_ids)
        

    # Function for real-time object detection in a video stream
    def video_detect(self, source: str, uploaded_video: Union[None, io.BytesIO], confidence_threshold: float,
                        max_detections: int, class_ids: list):
        # Display for video feed
        video_feed = st.empty()

        # Check if a video is uploaded or using webcam
        if source == "video":
            # Create a local file to save the uploaded video
            local_video_path = f"local/local_{uploaded_video.name}"

            # Write uploaded video content to the local file
            with open(local_video_path, "wb") as local_video_file:
                local_video_file.write(uploaded_video.getvalue())
            
            # Open the uploaded video file
            self.cap = cv2.VideoCapture(local_video_path)
            
        elif source == "webcam":
            # Open webcam - need to convert the webcam_selection to an int as it is read in as a string - "0" -> 0
            self.cap = cv2.VideoCapture(int(self.webcam_selection))

        
        # Loop through frames of the video
        while self.cap.isOpened():
            
            # Check if the video has reached the end and restart the feed if it has
            if source != "webcam":
                if self.cap.get(cv2.CAP_PROP_POS_FRAMES) == self.cap.get(cv2.CAP_PROP_FRAME_COUNT):
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, 1)
                    continue

            success, self.frame = self.cap.read()
            
            # if the video is sucessfully running, process the frame
            if success:
                # Perform object detection on the frame
                results = self.model(self.frame, device=self.DEVICE, conf=confidence_threshold, max_det=max_detections, classes=class_ids)

                for r in results:
                    boxes = r.boxes
                    for box in boxes:
                        # Bounding box
                        x1, y1, x2, y2 = box.xyxy[0]
                        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                        w, h = x2 - x1, y2 - y1

                        # Confidence
                        conf = math.ceil((box.conf[0] * 100)) / 100

                        # Class Name
                        cls = int(box.cls[0])
                        current_class = self.class_names[cls]

                        center = (int(x1 + w / 2), int(y1 + h / 2))

                        # Only create ball points if high confidence or near hoop
                        if (conf > .3 or (in_hoop_region(center, self.hoop_pos) and conf > 0.15)) and current_class == "Basketball": 
                            self.ball_pos.append((center, self.frame_count, w, h, conf))
                            cvzone.cornerRect(self.frame, (x1, y1, w, h))

                        # Create hoop points if high confidence
                        if conf > .5 and current_class == "Basketball Hoop":
                            self.hoop_pos.append((center, self.frame_count, w, h, conf))
                            cvzone.cornerRect(self.frame, (x1, y1, w, h))

                        self.shot_detection()
                        self.display_score()
                        self.frame_count += 1

                # Display processed frame with detected objects
                video_feed.image(self.frame, channels="BGR", use_container_width=True, output_format='auto', width=None)
            
            else: 
                break

        # Release video capture
        self.cap.release()


    def shot_detection(self):

        if len(self.hoop_pos) > 0 and len(self.ball_pos) > 0:
            # Detecting when ball is in 'up' and 'down' area - ball can only be in 'down' area after it is in 'up'
            if not self.up:
                self.up = detect_up(self.ball_pos, self.hoop_pos)
                if self.up:
                    self.up_frame = self.ball_pos[-1][1]

        if self.up and not self.down:
            self.down = detect_down(self.ball_pos, self.hoop_pos)
            if self.down:
                self.down_frame = self.ball_pos[-1][1]

        # If ball goes from 'up' area to 'down' area in that order, increase attempt and reset
        if self.frame_count % 10 == 0:
            if self.up and self.down and self.up_frame < self.down_frame:
                self.attempts += 1
                self.up = False
                self.down = False
                

                # If it is a make, put a green overlay and display
                if score(self.ball_pos, self.hoop_pos):
                    self.makes += 1
                    self.overlay_color = (0, 255, 0)  # Green for make
                    self.overlay_text = "Make"

                else:
                    self.overlay_color = (255, 0, 0)  # Red for miss
                    self.overlay_text = "Miss"


    def display_score(self):
        # Add text
        text = str(self.makes) + " / " + str(self.attempts)
        cv2.putText(self.frame, text, (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 3, (255, 255, 255), 6)
        cv2.putText(self.frame, text, (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 3, (0, 0, 0), 3)

        # Add overlay text for shot result if it exists
        if hasattr(self, 'overlay_text'):
            # Calculate text size to position it at the right top corner
            (self.text_width, self.text_height), _ = cv2.getTextSize(self.overlay_text, cv2.FONT_HERSHEY_SIMPLEX, 3, 6)
            text_x = self.frame.shape[1] - self.text_width - 40  # Right alignment with some margin
            text_y = 100  # Top margin

            # Display overlay text with color (overlay_color)
            cv2.putText(self.frame, self.overlay_text, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 3,
                        self.overlay_color, 6)
            

    

# Start the application
if __name__ == "__main__":
    App()