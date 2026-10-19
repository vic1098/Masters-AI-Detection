"""
Streamlit basketball shot and score tracker.

Run with: streamlit run MastersApp.py
"""

# TODO:
# DONE - Remove the send-to-Streamlit, undo, redo and delete controls and add a reset-markers button
# LEAVE FOR NOW - Consider showing the processing video in the calibration video placeholder
# DONE - Have the video being shown repeat rather than stopping
# DONE - Add two point and three point shot counters (make and miss)
# DONE - make it clearer wheather it is a two point or three point shot
# DONE - need to update so my AI detects the shot make/miss and the new AI tracks the ball over time to see 2pt/3pt
# DONE - Might need to address the local folder, see why its there and can it be removed
# DONE - need to trim StillClarinVideo2 - delete up till we start shooting
# DONE - might need to revert to no facial bluring as that takes a lot of processing power
# LEAVE FOR NOW - Need to improve on ball tracking
# DONE - Might predefine basket area to stop extra detections with many hoops in frame
# DONE - Need to update the MODEL_WEIGHTS_PATH so it looks for the model in the repo rather than in a folder called models

# - Need to find a way other than AI facial blur to stop the AI seeing a bald head as a ball
# - Create a shot tracker on a 2D court beside the video to show where the shots are being taken from
#       - X for makes, O for miss
#       - Maybe save this as an image
# - Go through the code and see if i think anything is not needed, line 640

from __future__ import annotations

import copy
import os
import tempfile
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
import streamlit.elements.image as streamlit_image
import torch
from PIL import Image
from streamlit.elements.lib.image_utils import image_to_url
from streamlit_drawable_canvas import st_canvas
from ultralytics import YOLO

# Restore the helper's former import path before the canvas package uses it.
if not hasattr(streamlit_image, "image_to_url"):
    setattr(streamlit_image, "image_to_url", image_to_url)


# Court-plane dimensions and basketball-specific thresholds used by calibration.
COURT_WIDTH = 1000.0
COURT_HEIGHT = 940.0
BASKET_FROM_BASELINE_PX = 105.0
FEET_TO_PX = COURT_WIDTH / 50.0
HOOP_MEMORY_FRAMES = 15
THREE_POINT_RADIUS_FEET = 23.75
THREE_POINT_CORNER_Y_FEET = 22.0
THREE_POINT_ARC_JOIN_X_FEET = float(
    np.sqrt(THREE_POINT_RADIUS_FEET**2 - THREE_POINT_CORNER_Y_FEET**2)
)
THREE_POINT_ARC_JOIN_Y_FEET = THREE_POINT_CORNER_Y_FEET


def _court_point(x_feet: float, y_feet: float) -> tuple[int, int]:
    # Convert court coordinates in feet to pixel coordinates on the court plane.
    return (
        int(BASKET_FROM_BASELINE_PX + x_feet * FEET_TO_PX),
        int(COURT_HEIGHT / 2 + y_feet * FEET_TO_PX),
    )


BASKET_PX = _court_point(0, 0)


def score(ball_pos, hoop_pos):
    # Estimate whether the ball trajectory crosses the hoop's rim area.
    x = []
    y = []
    rim_height = hoop_pos[-1][0][1] - 0.5 * hoop_pos[-1][3]

    # Use the latest sample above the rim and the following sample to estimate path.
    for i in reversed(range(len(ball_pos))):
        if ball_pos[i][0][1] < rim_height:
            x.append(ball_pos[i][0][0])
            y.append(ball_pos[i][0][1])
            if i + 1 < len(ball_pos):
                x.append(ball_pos[i + 1][0][0])
                y.append(ball_pos[i + 1][0][1])
            break

    if len(x) > 1:
        m, b = np.polyfit(x, y, 1)
        predicted_x = (
            (hoop_pos[-1][0][1] - 0.5 * hoop_pos[-1][3]) - b
        ) / m
        rim_x1 = hoop_pos[-1][0][0] - 0.4 * hoop_pos[-1][2]
        rim_x2 = hoop_pos[-1][0][0] + 0.4 * hoop_pos[-1][2]

        if rim_x1 < predicted_x < rim_x2:
            return True
        hoop_rebound_zone = 10
        if rim_x1 - hoop_rebound_zone < predicted_x < rim_x2 + hoop_rebound_zone:
            return True

    return False


def detect_down(ball_pos, hoop_pos):
    # Check whether the latest ball sample has passed below the hoop.
    y = hoop_pos[-1][0][1] + 0.5 * hoop_pos[-1][3]
    return ball_pos[-1][0][1] > y


def detect_up(ball_pos, hoop_pos):
    # Check whether the latest ball sample entered the region above the hoop.
    x1 = hoop_pos[-1][0][0] - 4 * hoop_pos[-1][2]
    x2 = hoop_pos[-1][0][0] + 4 * hoop_pos[-1][2]
    y1 = hoop_pos[-1][0][1] - 2 * hoop_pos[-1][3]
    y2 = hoop_pos[-1][0][1]

    return (
        x1 < ball_pos[-1][0][0] < x2
        and y1 < ball_pos[-1][0][1] < y2 - 0.5 * hoop_pos[-1][3]
    )


def in_hoop_region(center, hoop_pos):
    # Check whether a point is within the app's wider hoop-centered region.
    if not hoop_pos:
        return False
    x = center[0]
    y = center[1]

    x1 = hoop_pos[-1][0][0] - hoop_pos[-1][2]
    x2 = hoop_pos[-1][0][0] + hoop_pos[-1][2]
    y1 = hoop_pos[-1][0][1] - hoop_pos[-1][3]
    y2 = hoop_pos[-1][0][1] + 0.5 * hoop_pos[-1][3]

    return x1 < x < x2 and y1 < y < y2


def _basket_inward_direction(basket_side: str) -> int:
    # Return the sign that points from the selected basket into the court.
    if basket_side == "Left":
        return 1
    if basket_side == "Right":
        return -1
    raise ValueError(f"Unsupported basket side: {basket_side}")


def _three_point_landmarks(basket_side: str) -> np.ndarray:
    # Return court-plane coordinates corresponding to the five calibration markers.
    inward_direction = _basket_inward_direction(basket_side)
    baseline_x = -inward_direction * BASKET_FROM_BASELINE_PX / FEET_TO_PX
    return np.float32(
        [
            _court_point(
                inward_direction * THREE_POINT_ARC_JOIN_X_FEET,
                -THREE_POINT_ARC_JOIN_Y_FEET,
            ),
            _court_point(
                inward_direction * THREE_POINT_ARC_JOIN_X_FEET,
                THREE_POINT_ARC_JOIN_Y_FEET,
            ),
            _court_point(baseline_x, -THREE_POINT_CORNER_Y_FEET),
            _court_point(baseline_x, THREE_POINT_CORNER_Y_FEET),
            _court_point(inward_direction * THREE_POINT_RADIUS_FEET, 0),
        ]
    )


def box_center(box: list[float]) -> tuple[int, int]:
    # Find the pixel center of a bounding box in [x1, y1, x2, y2] format.
    x1, y1, x2, y2 = box
    return int((x1 + x2) / 2), int((y1 + y2) / 2)


def box_to_ints(box: list[float]) -> list[int]:
    # Convert floating-point model coordinates to integer pixel coordinates.
    return [int(value) for value in box]


def _select_hoop_detection(
    candidates: list[tuple[list[int], float]],
    target_center: tuple[int, int],
) -> tuple[list[int], float] | None:
    # Choose the hoop detection nearest to the user-placed target marker.
    if not candidates:
        return None
    return min(
        candidates,
        key=lambda candidate: (
            np.linalg.norm(
                np.asarray(box_center(candidate[0])) - np.asarray(target_center)
            ),
            -candidate[1],
        ),
    )


def _select_ball_detection(
    candidates: list[tuple[tuple[int, int], float]],
    predicted_center: tuple[int, int] | None,
    max_distance: float,
) -> tuple[tuple[int, int] | None, float]:
    # Choose a ball by confidence at startup, then by distance from its prediction.
    if not candidates:
        return None, 0.0
    if predicted_center is None:
        return max(candidates, key=lambda candidate: candidate[1])

    nearby_candidates = [
        candidate
        for candidate in candidates
        if np.linalg.norm(np.asarray(candidate[0]) - predicted_center) < max_distance
    ]
    if not nearby_candidates:
        return None, 0.0
    return min(
        nearby_candidates,
        key=lambda candidate: (
            np.linalg.norm(np.asarray(candidate[0]) - predicted_center),
            -candidate[1],
        ),
    )


class HomographyManager:
    # Maintain perspective mapping between image coordinates and court coordinates.

    def __init__(self) -> None:
        self.H: np.ndarray | None = None
        self.landmarks: np.ndarray | None = None
        self.court_points: np.ndarray | None = None
        self.inward_direction = 1
        self.enabled = False

    def setup(
        self,
        camera_points: np.ndarray,
        basket_side: str,
    ) -> None:
        # Fit the camera-to-court mapping from the selected landmarks.
        self.landmarks = camera_points.copy().reshape(-1, 1, 2)
        self.court_points = _three_point_landmarks(basket_side)
        self.inward_direction = _basket_inward_direction(basket_side)
        self._recompute_H()
        self.enabled = self.H is not None

    def _recompute_H(self) -> None:
        # Estimate the perspective transform, using RANSAC to reject outliers.
        if self.landmarks is None or self.court_points is None:
            return
        camera_points = self.landmarks.reshape(-1, 2)
        homography, _ = cv2.findHomography(
            camera_points,
            self.court_points,
            cv2.RANSAC,
            5.0,
        )
        if homography is not None:
            self.H = homography

    def transform_point(
        self,
        point: tuple[int, int],
    ) -> tuple[int, int] | None:
        # Project an image point onto the calibrated court plane.
        if self.H is None:
            return None
        point_array = np.float32([[point]])
        court_point = cv2.perspectiveTransform(point_array, self.H)
        return tuple(court_point[0][0].astype(int))


class ShotReleaseDetector:
    # Detect a shot from the ball's upward travel followed by its peak.

    def __init__(self, cooldown_frames: int = 45) -> None:
        self.prev_x: int | None = None
        self.prev_y: int | None = None
        self.going_up = False
        self.has_peaked = False
        self.release_point: tuple[int, int] | None = None
        self.start_y: int | None = None
        self.peak_y: int | None = None
        self.up_frames = 0
        self.min_arc_height = 80
        self.min_up_frames = 8
        self.cooldown = 0
        self.cooldown_frames = cooldown_frames

    def compensate_release_point(
        self,
        release_point: tuple[int, int] | None,
        hoop_box: list[int] | None,
    ) -> tuple[int, int] | None:
        # Offset the release point slightly away from the hoop center.
        if hoop_box is None or release_point is None:
            return release_point
        release_x, release_y = release_point
        hoop_x = (hoop_box[0] + hoop_box[2]) // 2
        hoop_y = (hoop_box[1] + hoop_box[3]) // 2
        dx = release_x - hoop_x
        dy = release_y - hoop_y
        distance = (dx**2 + dy**2) ** 0.5
        if distance == 0:
            return release_point
        return (
            int(release_x + dx / distance * 40),
            int(release_y + dy / distance * 40),
        )

    def update(
        self,
        ball_position: tuple[int, int] | None,
        hoop_box: list[int] | None = None,
    ) -> tuple[int, int] | None:
        # Track the ball arc and return its release point when the arc is valid.
        if self.cooldown > 0:
            self.cooldown -= 1
            return None
        if ball_position is None:
            self._reset_attempt()
            return None

        ball_x, ball_y = ball_position
        rim_y = hoop_box[1] if hoop_box is not None else None
        if self.prev_y is None:
            self.prev_x = ball_x
            self.prev_y = ball_y
            return None

        # Image y increases downward, so upward ball movement produces positive delta.
        delta_y = self.prev_y - ball_y
        if delta_y >= 2:
            if not self.going_up:
                self.going_up = True
                self.start_y = self.prev_y
                self.release_point = (int(self.prev_x), int(self.prev_y))
                self.peak_y = ball_y
            self.up_frames += 1
            if self.peak_y is not None and ball_y < self.peak_y:
                self.peak_y = ball_y
        elif delta_y < -2 and self.going_up:
            self.has_peaked = True

        if self.going_up and self.has_peaked:
            arc_height = self.start_y - self.peak_y
            if (
                arc_height < self.min_arc_height
                or self.up_frames < self.min_up_frames
                or (rim_y is not None and self.peak_y > rim_y)
            ):
                self._reset_attempt()
                self.prev_x = ball_x
                self.prev_y = ball_y
                return None

            result = self.release_point
            self._reset_attempt()
            self.prev_x = ball_x
            self.prev_y = ball_y
            self.cooldown = self.cooldown_frames
            return result

        self.prev_x = ball_x
        self.prev_y = ball_y
        return None

    def reset(self) -> None:
        # Clear a pending arc and cooldown after a made basket.
        self._reset_attempt()
        self.cooldown = 0

    def _reset_attempt(self) -> None:
        # Clear arc measurements while leaving the cooldown untouched.
        self.going_up = False
        self.has_peaked = False
        self.release_point = None
        self.start_y = None
        self.peak_y = None
        self.up_frames = 0


class KalmanBallTracker:
    # Smooth measured ball positions and predict through short detection gaps.

    def __init__(self) -> None:
        # State is [x, y, velocity_x, velocity_y]; the model measures x and y.
        self.kalman = cv2.KalmanFilter(4, 2)
        self.kalman.transitionMatrix = np.array(
            [
                [1, 0, 1, 0],
                [0, 1, 0, 1],
                [0, 0, 1, 0],
                [0, 0, 0, 1],
            ],
            dtype=np.float32,
        )
        self.kalman.measurementMatrix = np.array(
            [[1, 0, 0, 0], [0, 1, 0, 0]],
            dtype=np.float32,
        )
        self.kalman.processNoiseCov = np.eye(4, dtype=np.float32) * 0.03
        self.kalman.measurementNoiseCov = np.eye(2, dtype=np.float32)
        self.kalman.errorCovPost = np.eye(4, dtype=np.float32)
        self.initialized = False
        self.lost_for = 0
        self.max_lost = 10
        self.max_jump = 200

    def predicted_center(self) -> tuple[int, int] | None:
        # Return the expected next position for matching a detection.
        if not self.initialized:
            return None
        state = self.kalman.statePost if self.lost_for == 0 else self.kalman.statePre
        return int(state[0][0] + state[2][0]), int(state[1][0] + state[3][0])

    def update(
        self,
        detected_center: tuple[int, int] | None,
    ) -> tuple[int, int] | None:
        # Update from a detection, or predict briefly if the ball is not detected.
        if detected_center is None:
            if not self.initialized:
                return None
            self.lost_for += 1
            if self.lost_for <= self.max_lost:
                prediction = self.kalman.predict()
                return int(prediction[0][0]), int(prediction[1][0])
            self.initialized = False
            return None

        measurement_x, measurement_y = detected_center
        if not self.initialized:
            initial_state = np.array(
                [[measurement_x], [measurement_y], [0], [0]],
                dtype=np.float32,
            )
            self.kalman.statePre = initial_state
            self.kalman.statePost = initial_state.copy()
            self.initialized = True
            self.lost_for = 0
            return detected_center

        prediction = self.kalman.predict()
        predicted_x, predicted_y = int(prediction[0][0]), int(prediction[1][0])
        distance = (
            (measurement_x - predicted_x) ** 2
            + (measurement_y - predicted_y) ** 2
        ) ** 0.5
        if distance < self.max_jump:
            measurement = np.array(
                [[measurement_x], [measurement_y]],
                dtype=np.float32,
            )
            corrected = self.kalman.correct(measurement)
            self.lost_for = 0
            return int(corrected[0][0]), int(corrected[1][0])

        self.lost_for += 1
        return (
            (predicted_x, predicted_y)
            if self.lost_for <= self.max_lost
            else None
        )

# Model location and tuning values used during detection and display.
PROJECT_DIR = Path(__file__).resolve().parent
MODEL_WEIGHTS_PATH = PROJECT_DIR / "hoopAndBallAI.pt"
HISTORY_LENGTH = 120
RESULT_DISPLAY_FRAMES = 45
PLAYBACK_FPS = 60.0  # Target playback rate; set to 0 to disable playback pacing.
INFERENCE_IMAGE_SIZE = 1280
BALL_HISTORY_CONFIDENCE = 0.10
BALL_NEAR_HOOP_HISTORY_CONFIDENCE = 0.05
THREE_POINT_RADIUS_PX = THREE_POINT_RADIUS_FEET * FEET_TO_PX

LANDMARK_LABELS = (
    "Three-point arc join",
    "Three-point arc join",
    "Three-point line meets baseline",
    "Three-point line meets baseline",
    "Top of three-point arc",
)
LANDMARK_COLORS = (
    "#ff9f0a",
    "#30d158",
    "#64d2ff",
    "#ff375f",
    "#a284ff",
)
HOOP_TARGET_COLOR = "#ff00ff"


@st.cache_resource
def load_model(weights_path: str) -> YOLO:
    # Load YOLO weights once and reuse the model across Streamlit reruns.
    return YOLO(weights_path)


def _pace_playback_frame(frame_started: float) -> None:
    # Wait out the remainder of a frame interval to limit playback rate.
    if PLAYBACK_FPS <= 0:
        return
    remaining = (1.0 / PLAYBACK_FPS) - (time.perf_counter() - frame_started)
    if remaining > 0:
        time.sleep(remaining)


def _class_ids(model: YOLO) -> tuple[set[int], set[int]]:
    # Find class IDs representing the basketball and the hoop/rim.
    names = model.names
    named_classes = names.items() if isinstance(names, dict) else enumerate(names)
    ball_ids = set()
    hoop_ids = set()
    for class_id, name in named_classes:
        normalized = str(name).lower()
        if "hoop" in normalized or "rim" in normalized or "net" in normalized:
            hoop_ids.add(int(class_id))
        elif "basketball" in normalized or normalized == "ball":
            ball_ids.add(int(class_id))
    return ball_ids, hoop_ids


@st.cache_data(show_spinner=False)
def _available_webcams(max_index: int = 9) -> list[int]:
    # Probe and cache camera indices that successfully return a video frame.
    webcam_indices = []
    for index in range(max_index + 1):
        capture = cv2.VideoCapture(index)
        try:
            if capture.isOpened():
                ok, _ = capture.read()
                if ok:
                    webcam_indices.append(index)
        finally:
            capture.release()
    return webcam_indices


def _read_first_frame(source: str, video_path: str | None, camera_index: int) -> np.ndarray | None:
    # Read a preview frame at calibration size and release the capture device.
    capture = cv2.VideoCapture(video_path if source == "Video" else camera_index)
    try:
        if not capture.isOpened():
            return None
        ok, frame = capture.read()
        if not ok:
            return None
        height, width = frame.shape[:2]
        scale = min(1.0, 1920 / width, 1080 / height)
        if scale < 1.0:
            frame = cv2.resize(
                frame,
                (int(width * scale), int(height * scale)),
                interpolation=cv2.INTER_AREA,
            )
        return frame
    finally:
        capture.release()


def _draw_calibration_guides(
    background: np.ndarray,
    points: list[tuple[float, float]],
) -> np.ndarray:
    # Draw court sidelines and a quadratic approximation of the three-point arc.
    guide = background.copy()
    points_px = [tuple(np.rint(point).astype(int)) for point in points]

    cv2.line(guide, points_px[2], points_px[0], (0, 255, 0), 2)
    cv2.line(guide, points_px[1], points_px[3], (0, 255, 0), 2)
    left_arc_join = np.asarray(points_px[0], dtype=np.float32)
    right_arc_join = np.asarray(points_px[1], dtype=np.float32)
    arc_top = np.asarray(points_px[4], dtype=np.float32)
    arc_control = 2 * arc_top - 0.5 * (left_arc_join + right_arc_join)
    arc_curve = []
    for parameter in np.linspace(0, 1, 41):
        point = (
            (1 - parameter) ** 2 * left_arc_join
            + 2 * (1 - parameter) * parameter * arc_control
            + parameter**2 * right_arc_join
        )
        arc_curve.append(np.rint(point).astype(np.int32))
    cv2.polylines(guide, [np.asarray(arc_curve)], False, (0, 255, 0), 2)
    return guide


def _marker_zoom_preview(
    frame: np.ndarray,
    point: tuple[float, float],
    marker_color: str,
) -> np.ndarray:
    # Enlarge a small image region around a marker for precise placement.
    height, width = frame.shape[:2]
    radius = 45
    center_x = int(np.clip(round(point[0]), 0, width - 1))
    center_y = int(np.clip(round(point[1]), 0, height - 1))
    padded = cv2.copyMakeBorder(
        frame,
        radius,
        radius,
        radius,
        radius,
        cv2.BORDER_REPLICATE,
    )
    center_x += radius
    center_y += radius
    crop = padded[
        center_y - radius : center_y + radius,
        center_x - radius : center_x + radius,
    ].copy()
    marker_bgr = tuple(reversed(bytes.fromhex(marker_color[1:])))
    cv2.line(crop, (radius, 0), (radius, radius * 2 - 1), (255, 255, 255), 1)
    cv2.line(crop, (0, radius), (radius * 2 - 1, radius), (255, 255, 255), 1)
    cv2.circle(crop, (radius, radius), 8, marker_bgr, 2, cv2.LINE_AA)
    cv2.circle(crop, (radius, radius), 2, marker_bgr, -1, cv2.LINE_AA)
    return cv2.resize(crop, (360, 360), interpolation=cv2.INTER_LINEAR)


def _canvas_marker_center(marker: dict[str, object]) -> tuple[float, float]:
    # Convert a canvas marker object to its center in canvas coordinates.
    scale_x = float(marker.get("scaleX", 1.0))
    scale_y = float(marker.get("scaleY", 1.0))
    if marker.get("type") == "circle":
        radius = float(marker["radius"])
        return (
            float(marker["left"]) + radius * scale_x,
            float(marker["top"]) + radius * scale_y,
        )
    return (
        float(marker["left"]) + float(marker["width"]) * scale_x / 2,
        float(marker["top"]) + float(marker["height"]) * scale_y / 2,
    )


@st.fragment
def _calibration_controls(
    frame: np.ndarray,
    source_id: str,
    basket_side: str,
) -> tuple[np.ndarray, tuple[int, int]]:
    # Render draggable court/hoop markers and return their image coordinates.
    height, width = frame.shape[:2]
    scale = min(1.0, 1100 / width, 760 / height)
    canvas_width = max(1, round(width * scale))
    canvas_height = max(1, round(height * scale))
    orientation = basket_side.lower()
    # Separate Streamlit keys per source and frame size so each calibration is retained.
    point_key = f"calibration_points_v5_{source_id}_{orientation}_{width}_{height}"
    canvas_key = f"court_canvas_numbered_v5_{source_id}_{orientation}_{width}_{height}"
    drawing_key = (
        f"court_canvas_numbered_initial_drawing_v5_{source_id}_{orientation}_{width}_{height}"
    )
    zoom_marker_key = f"court_zoom_marker_v5_{source_id}_{orientation}_{width}_{height}"
    canvas_generation_key = (
        f"court_canvas_generation_v5_{source_id}_{orientation}_{width}_{height}"
    )
    reset_key = f"reset_court_markers_v5_{source_id}_{orientation}_{width}_{height}"
    # Seed the draggable markers near plausible landmarks; the user fine-tunes them.
    if basket_side == "Left":
        baseline_x, arc_join_x, arc_top_x = 0.20, 0.34, 0.70
    else:
        baseline_x, arc_join_x, arc_top_x = 0.80, 0.66, 0.30
    default_positions = (
        (width * arc_join_x, height * 0.35),
        (width * arc_join_x, height * 0.65),
        (width * baseline_x, height * 0.35),
        (width * baseline_x, height * 0.65),
        (width * arc_top_x, height * 0.50),
    )
    rotation_direction = 1 if basket_side == "Left" else -1
    default_positions = tuple(
        (
            width * (0.5 - rotation_direction * (y / height - 0.5)),
            height * (0.5 + rotation_direction * (x / width - 0.5)),
        )
        for x, y in default_positions
    )
    default_marker_positions = (
        *default_positions,
        (width * (0.20 if basket_side == "Left" else 0.80), height * 0.50),
    )

    if point_key not in st.session_state:
        st.session_state[point_key] = [
            (x * scale, y * scale) for x, y in default_marker_positions
        ]
    if zoom_marker_key not in st.session_state:
        st.session_state[zoom_marker_key] = 0
    if canvas_generation_key not in st.session_state:
        st.session_state[canvas_generation_key] = 0

    canvas_key = f"{canvas_key}_{st.session_state[canvas_generation_key]}"
    if drawing_key not in st.session_state:
        # Fabric.js groups let the colored marker and its number move together.
        radius = 12
        st.session_state[drawing_key] = {
            "version": "4.4.0",
            "objects": [
                {
                    "type": "group",
                    "originX": "left",
                    "originY": "top",
                    "left": x - radius,
                    "top": y - radius,
                    "width": radius * 2,
                    "height": radius * 2,
                    "selectable": True,
                    "evented": True,
                    "hasControls": False,
                    "objectCaching": False,
                    "objects": [
                        {
                            "type": "circle",
                            "originX": "left",
                            "originY": "top",
                            "left": -radius,
                            "top": -radius,
                            "radius": radius,
                            "width": radius * 2,
                            "height": radius * 2,
                            "fill": (
                                LANDMARK_COLORS[index]
                                if index < len(LANDMARK_LABELS)
                                else HOOP_TARGET_COLOR
                            ),
                            "stroke": "#ffffff",
                            "strokeWidth": 3,
                            "selectable": False,
                            "evented": False,
                        },
                        {
                            "type": "text",
                            "originX": "center",
                            "originY": "center",
                            "left": 0,
                            "top": 0,
                            "text": (
                                str(index + 1)
                                if index < len(LANDMARK_LABELS)
                                else "H"
                            ),
                            "fontSize": 16,
                            "fontWeight": "bold",
                            "fontFamily": "Arial",
                            "fill": "#000000",
                            "stroke": "#000000",
                            "strokeWidth": 0.5,
                            "textAlign": "center",
                            "selectable": False,
                            "evented": False,
                        },
                    ],
                }
                for index, (x, y) in enumerate(st.session_state[point_key])
            ],
        }
    background = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    if scale < 1.0:
        background = cv2.resize(
            background,
            (canvas_width, canvas_height),
            interpolation=cv2.INTER_AREA,
        )
    background = _draw_calibration_guides(
        background,
        st.session_state[point_key][: len(LANDMARK_LABELS)],
    )

    st.caption(
        "Drag the five numbered markers onto the three-point-line landmarks, "
        "and place H on the target hoop."
    )
    legend = "".join(
        (
            '<div style="display:flex;align-items:center;gap:8px;margin:4px 0;">'
            f'<span style="display:inline-flex;align-items:center;justify-content:center;'
            f'width:22px;height:22px;border-radius:50%;background:{color};'
            f'color:#111;font-weight:700;">{index + 1}</span>'
            f'<span>{label}</span></div>'
        )
        for index, (label, color) in enumerate(zip(LANDMARK_LABELS, LANDMARK_COLORS))
    ) + (
        '<div style="display:flex;align-items:center;gap:8px;margin:4px 0;">'
        f'<span style="display:inline-flex;align-items:center;justify-content:center;'
        f'width:22px;height:22px;border-radius:50%;background:{HOOP_TARGET_COLOR};'
        f'color:#111;font-weight:700;">H</span>'
        '<span>Target hoop</span></div>'
    )
    st.markdown(legend, unsafe_allow_html=True)
    canvas_column, preview_column = st.columns([2, 1])
    with canvas_column:
        if st.button("Reset markers", key=reset_key):
            st.session_state[point_key] = [
                (x * scale, y * scale) for x, y in default_marker_positions
            ]
            st.session_state[zoom_marker_key] = 0
            st.session_state[canvas_generation_key] += 1
            st.session_state.pop(drawing_key, None)
            st.rerun()

        canvas_result = st_canvas(
            background_image=Image.fromarray(background),
            width=canvas_width,
            height=canvas_height,
            drawing_mode="transform",
            initial_drawing=copy.deepcopy(st.session_state[drawing_key]),
            update_streamlit=True,
            stroke_width=2,
            stroke_color="#00ff00",
            fill_color="rgba(0, 255, 0, 0.35)",
            display_toolbar=False,
            key=canvas_key,
        )

    canvas_json = getattr(canvas_result, "json_data", None)
    if canvas_json is not None:
        objects = canvas_json.get("objects", [])
        markers = [
            item for item in objects
            if item.get("type") in ("group", "circle")
        ]
        if len(markers) != len(LANDMARK_LABELS) + 1:
            st.warning(
                "Keep all six markers on the canvas; their original positions "
                "are restored if one is removed."
            )
        else:
            # Convert canvas object positions into image points and remember which moved.
            updated_points = [
                _canvas_marker_center(marker)
                for marker in markers
            ]
            movements = [
                np.linalg.norm(np.asarray(updated) - np.asarray(previous))
                for updated, previous in zip(updated_points, st.session_state[point_key])
            ]
            moved_index = int(np.argmax(movements))
            if movements[moved_index] > 1.0:
                st.session_state[zoom_marker_key] = moved_index
            st.session_state[point_key] = updated_points

    # The canvas can be resized for display; convert its points back to source pixels.
    current_points = np.asarray(st.session_state[point_key], dtype=np.float32) / scale
    zoom_index = st.session_state[zoom_marker_key]
    with preview_column:
        zoom_label = (
            LANDMARK_LABELS[zoom_index]
            if zoom_index < len(LANDMARK_LABELS)
            else "Target hoop"
        )
        zoom_color = (
            LANDMARK_COLORS[zoom_index]
            if zoom_index < len(LANDMARK_COLORS)
            else HOOP_TARGET_COLOR
        )
        st.caption(f"Zoom preview: {zoom_label}")
        zoom_x, zoom_y = current_points[zoom_index]
        zoom_image = _marker_zoom_preview(
            frame,
            (float(zoom_x), float(zoom_y)),
            zoom_color,
        )
        st.image(
            cv2.cvtColor(zoom_image, cv2.COLOR_BGR2RGB),
            caption=f"{zoom_label} close-up at ({zoom_x:.0f}, {zoom_y:.0f})",
            channels="RGB",
            width=360,
        )

    return current_points[: len(LANDMARK_LABELS)], tuple(
        np.rint(current_points[len(LANDMARK_LABELS)]).astype(int)
    )


def _draw_court_markings(frame: np.ndarray, homography: HomographyManager) -> np.ndarray:
    # Project the court's three-point arc and corner lines onto the video frame.
    if homography.H is None or homography.court_points is None:
        raise ValueError("Court markings cannot be projected before court calibration.")

    # The stored transform maps image to court, so invert it to draw court onto image.
    court_to_camera = np.linalg.inv(homography.H)
    bx, by = BASKET_PX
    arc_join_y = abs(float(homography.court_points[0][1]) - by)
    arc_join_angle = np.arcsin(arc_join_y / THREE_POINT_RADIUS_PX)
    angles = np.linspace(-arc_join_angle, arc_join_angle, 81)
    arc_court = np.column_stack(
        (
            bx
            + homography.inward_direction
            * THREE_POINT_RADIUS_PX
            * np.cos(angles),
            by + THREE_POINT_RADIUS_PX * np.sin(angles),
        )
    ).astype(np.float32).reshape(1, -1, 2)
    arc_camera = cv2.perspectiveTransform(arc_court, court_to_camera)[0]
    cv2.polylines(
        frame,
        [np.rint(arc_camera).astype(np.int32)],
        False,
        (0, 255, 0),
        2,
    )
    corner_lines = homography.court_points[[2, 0, 1, 3]].reshape(1, -1, 2)
    corners_camera = cv2.perspectiveTransform(corner_lines, court_to_camera)[0]
    cv2.polylines(
        frame,
        [np.rint(corners_camera[[0, 1]]).astype(np.int32)],
        False,
        (0, 255, 0),
        2,
    )
    cv2.polylines(
        frame,
        [np.rint(corners_camera[[2, 3]]).astype(np.int32)],
        False,
        (0, 255, 0),
        2,
    )
    return frame


def _is_three_pointer(
    homography: HomographyManager, camera_point: tuple[int, int]
) -> bool | None:
    # Classify a release point using its calibrated position versus the 3PT line.
    court_point = homography.transform_point(camera_point)
    if court_point is None:
        return None
    x, y = court_point
    bx, by = BASKET_PX
    inward_x = (x - bx) * homography.inward_direction
    arc_join_x = THREE_POINT_ARC_JOIN_X_FEET * FEET_TO_PX
    if inward_x >= arc_join_x:
        distance = np.linalg.norm(np.asarray(court_point) - np.asarray(BASKET_PX))
        return bool(distance > THREE_POINT_RADIUS_PX)

    corner_line_y = THREE_POINT_CORNER_Y_FEET * FEET_TO_PX
    return bool(abs(y - by) > corner_line_y)


def _draw_status(
    frame: np.ndarray,
    score_total: int,
    two_point_makes: int,
    two_point_attempts: int,
    three_point_makes: int,
    three_point_attempts: int,
    unclassified_makes: int,
    unclassified_attempts: int,
    result_text: str,
    result_points: int | None,
    result_color: tuple[int, int, int],
    fps: float,
) -> np.ndarray:
    # Overlay score totals, attempt counts, the latest result, and frame rate.
    height = frame.shape[0]
    cv2.putText(
        frame,
        f"SCORE: {score_total}",
        (26, 48),
        cv2.FONT_HERSHEY_DUPLEX,
        0.9,
        (255, 255, 255),
        2,
    )
    two_point_text = f"2PT: {two_point_makes}/{two_point_attempts}"
    three_point_text = f"3PT: {three_point_makes}/{three_point_attempts}"
    unclassified_text = (
        f"UNCLASSIFIED: {unclassified_makes}/{unclassified_attempts}"
    )
    stats_font = cv2.FONT_HERSHEY_SIMPLEX
    stats_font_scale = 0.6
    cv2.putText(
        frame,
        two_point_text,
        (26, 76),
        stats_font,
        stats_font_scale,
        (255, 255, 255),
        2,
    )
    cv2.putText(
        frame,
        three_point_text,
        (26, 103),
        stats_font,
        stats_font_scale,
        (255, 255, 255),
        2,
    )
    cv2.putText(
        frame,
        unclassified_text,
        (26, 130),
        stats_font,
        stats_font_scale,
        (255, 255, 255),
        2,
    )
    if result_text:
        if result_points == 2:
            result_row_text, result_y = two_point_text, 76
        elif result_points == 3:
            result_row_text, result_y = three_point_text, 103
        else:
            result_row_text, result_y = unclassified_text, 130
        result_width = cv2.getTextSize(
            result_row_text, stats_font, stats_font_scale, 2
        )[0][0]
        result_x = 26 + result_width + 20
        cv2.putText(
            frame,
            result_text,
            (result_x, result_y),
            stats_font,
            stats_font_scale,
            result_color,
            2,
        )
    cv2.putText(
        frame,
        f"{fps:.1f} FPS",
        (20, height - 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (220, 220, 220),
        2,
    )
    return frame


def process_capture(
    capture: cv2.VideoCapture,
    model: YOLO,
    source_frame_size: tuple[int, int],
    landmarks: np.ndarray,
    hoop_target_center: tuple[int, int],
    confidence: float,
    max_detections: int,
    output,
    basket_side: str,
    loop_video: bool = False,
) -> None:
    # Run detection, tracking, shot classification, and live video display.
    ball_ids, hoop_ids = _class_ids(model)
    if not ball_ids or not hoop_ids:
        raise ValueError(
            "The selected model must contain a basketball class and a hoop/rim class. "
            f"Detected classes: {model.names}"
        )

    ok, first_frame = capture.read()
    if not ok:
        raise ValueError("Could not read a frame from the selected source.")
    if (first_frame.shape[1], first_frame.shape[0]) != source_frame_size:
        first_frame = cv2.resize(first_frame, source_frame_size, interpolation=cv2.INTER_AREA)
    capture.set(cv2.CAP_PROP_POS_FRAMES, 0)

    # Calibration is required to map the release position onto the court.
    homography = HomographyManager()
    homography.setup(landmarks, basket_side)
    if not homography.enabled:
        raise ValueError(
            "Court calibration failed. Check that all five three-point-line "
            "landmarks are distinct and placed in the displayed order."
        )

    # Bounded histories retain recent trajectory points without growing indefinitely.
    ball_history = deque(maxlen=HISTORY_LENGTH)
    hoop_history = deque(maxlen=HISTORY_LENGTH)
    trail = deque(maxlen=30)
    kalman = KalmanBallTracker()
    release_detector = ShotReleaseDetector()

    score_total = 0
    two_point_makes = 0
    two_point_attempts = 0
    three_point_makes = 0
    three_point_attempts = 0
    unclassified_makes = 0
    unclassified_attempts = 0
    attempts = 0
    frame_number = 0
    shot_points: int | None = None
    last_result = ""
    last_result_points: int | None = None
    last_result_color = (255, 255, 255)
    result_remaining = 0
    up = False
    down = False
    up_frame = 0
    down_frame = 0
    last_hoop_box = None
    hoop_lost_for = 0
    start_time = time.perf_counter()
    device = 0 if torch.cuda.is_available() else "cpu"

    # Each loop iteration performs inference, updates shot state, then draws the frame.
    while capture.isOpened():
        frame_started = time.perf_counter()
        success, frame = capture.read()
        if not success:
            if not loop_video or not capture.set(cv2.CAP_PROP_POS_FRAMES, 0):
                break
            success, frame = capture.read()
            if not success:
                break
        frame_number += 1
        if (frame.shape[1], frame.shape[0]) != source_frame_size:
            frame = cv2.resize(frame, source_frame_size, interpolation=cv2.INTER_AREA)

        # Restrict model classes to balls and hoops, but keep inference full-frame.
        result = model(
            frame,
            conf=confidence,
            max_det=max_detections,
            classes=sorted(ball_ids | hoop_ids),
            device=device,
            imgsz=INFERENCE_IMAGE_SIZE,
            verbose=False,
        )[0]
        ball_candidates = []
        hoop_candidates = []

        for box in result.boxes:
            class_id = int(box.cls[0])
            box_confidence = float(box.conf[0])
            coordinates = box.xyxy[0].tolist()
            if class_id in ball_ids:
                ball_candidates.append((box_center(coordinates), box_confidence))
            elif class_id in hoop_ids:
                hoop_candidates.append((box_to_ints(coordinates), box_confidence))

        # The H marker disambiguates the target when multiple hoops are visible.
        selected_hoop = _select_hoop_detection(
            hoop_candidates,
            hoop_target_center,
        )
        hoop_box, hoop_confidence = (
            selected_hoop if selected_hoop is not None else (None, 0.0)
        )

        ball_center, ball_confidence = _select_ball_detection(
            ball_candidates,
            kalman.predicted_center(),
            kalman.max_jump,
        )
        # Reuse the last reliable hoop briefly if the detector misses it this frame.
        if hoop_box is not None and hoop_confidence > 0.5:
            last_hoop_box = hoop_box
            hoop_lost_for = 0
        else:
            hoop_lost_for += 1
            hoop_box = last_hoop_box if hoop_lost_for <= HOOP_MEMORY_FRAMES else None
            if hoop_box is None:
                last_hoop_box = None

        # Smooth ball detections; keep hoop and ball histories for shot-path checks.
        tracked_ball = kalman.update(ball_center)
        if hoop_box is not None and hoop_confidence > 0.5:
            x1, y1, x2, y2 = hoop_box
            hoop_history.append(
                (((x1 + x2) // 2, (y1 + y2) // 2), frame_number, x2 - x1, y2 - y1, hoop_confidence)
            )
        if ball_center is not None and (
            ball_confidence >= BALL_HISTORY_CONFIDENCE
            or (
                ball_confidence >= BALL_NEAR_HOOP_HISTORY_CONFIDENCE
                and in_hoop_region(ball_center, list(hoop_history))
            )
        ):
            ball_history.append((ball_center, frame_number, 0, 0, ball_confidence))

        # Detect release/arc for shot location and 2PT/3PT classification.
        if tracked_ball is not None:
            release_point = release_detector.update(tracked_ball, hoop_box)
            if release_point is not None:
                release_point = release_detector.compensate_release_point(release_point, hoop_box)
                is_three = _is_three_pointer(homography, release_point)
                shot_points = None if is_three is None else 3 if is_three else 2

        if ball_history and hoop_history:
            if not up:
                up = detect_up(list(ball_history), list(hoop_history))
                if up:
                    up_frame = ball_history[-1][1]
            elif not down:
                down = detect_down(list(ball_history), list(hoop_history))
                if down:
                    down_frame = ball_history[-1][1]

        # Evaluate a completed up-then-down path periodically, rather than every frame.
        if frame_number % 10 == 0 and up and down and up_frame < down_frame:
            attempts += 1
            last_result_points = shot_points
            if shot_points == 2:
                two_point_attempts += 1
            elif shot_points == 3:
                three_point_attempts += 1
            else:
                unclassified_attempts += 1
            made = score(list(ball_history), list(hoop_history))
            if made:
                if shot_points in (2, 3):
                    score_total += shot_points
                    if shot_points == 2:
                        two_point_makes += 1
                    else:
                        three_point_makes += 1
                else:
                    unclassified_makes += 1
                last_result = "Make"
                last_result_color = (0, 255, 0)
                release_detector.reset()
            else:
                last_result = "Miss"
                last_result_color = (0, 0, 255)
            result_remaining = RESULT_DISPLAY_FRAMES
            up = False
            down = False
            shot_points = None

        # Draw after inference so synthetic court lines cannot obscure detections.
        frame = _draw_court_markings(frame, homography)
        cv2.circle(frame, hoop_target_center, 10, (255, 0, 255), 2)
        cv2.putText(
            frame,
            "H",
            (hoop_target_center[0] + 10, hoop_target_center[1] - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 0, 255),
            2,
        )
        trail.append(tracked_ball)
        elapsed = time.perf_counter() - start_time
        fps = frame_number / elapsed if elapsed > 0 else 0.0
        if result_remaining > 0:
            result_remaining -= 1
        else:
            last_result = ""

        if hoop_box is not None:
            x1, y1, x2, y2 = hoop_box
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)
        if ball_center is not None:
            cv2.circle(frame, ball_center, 8, (0, 165, 255), 2)
        trail_points = list(trail)
        for previous, current in zip(trail_points, trail_points[1:]):
            if previous is not None and current is not None:
                cv2.line(frame, previous, current, (255, 165, 0), 2)

        frame = _draw_status(
            frame,
            score_total,
            two_point_makes,
            two_point_attempts,
            three_point_makes,
            three_point_attempts,
            unclassified_makes,
            unclassified_attempts,
            last_result,
            last_result_points,
            last_result_color,
            fps,
        )
        output.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), channels="RGB", use_container_width=True)
        _pace_playback_frame(frame_started)

    if attempts == 0:
        st.warning("No shot attempts were detected in the processed frames.")
    if unclassified_makes:
        st.warning(
            f"{unclassified_makes} make(s) were detected but could not be classified "
            "as 2PT or 3PT, so they were not added to the score."
        )


def main() -> None:
    # Build the Streamlit controls and connect selected input to processing.
    st.set_page_config(page_title="Masters Basketball Tracker", page_icon="🏀", layout="wide")
    st.title("Basketball Shot & Score Tracker")
    st.caption(
        "Court geometry and 2PT/3PT classification use the calibrated three-point line; "
        "make/miss detection follows the shot path logic from app.py."
    )

    basket_side = st.sidebar.radio(
        "Which side of the camera image is the target basket on?",
        ("Left", "Right"),
        help="Select the basket being tracked. This orients the three-point-line calibration.",
    )
    source = st.sidebar.radio("Video source", ("Video", "Webcam"))
    confidence = st.sidebar.slider(
        "Detection confidence",
        0.01,
        0.95,
        0.10,
        0.01,
        help="Lower values can recover faint ball detections but may add false positives.",
    )
    max_detections = st.sidebar.slider("Maximum detections per frame", 1, 20, 5)
    camera_index = 0
    video_path = None
    temporary_path = None
    capture = None

    # Videos are temporarily copied to disk because OpenCV reads from a path.
    if source == "Video":
        uploaded_video = st.sidebar.file_uploader(
            "Choose a video", type=("mp4", "mov", "avi", "mkv")
        )
        if uploaded_video is None:
            st.info("Upload a clip to preview, calibrate, and process it.")
            return
        suffix = Path(uploaded_video.name).suffix or ".mp4"
        temporary_file = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
        temporary_path = temporary_file.name
        temporary_file.write(uploaded_video.getvalue())
        temporary_file.close()
        video_path = temporary_path
    else:
        webcam_indices = _available_webcams()
        if not webcam_indices:
            st.sidebar.warning("No webcams are available.")
            return
        camera_index = st.sidebar.selectbox(
            "Choose a webcam",
            webcam_indices,
            format_func=lambda index: f"Webcam {index + 1}",
        )

    # Check required resources and present the source frame for user calibration.
    if not MODEL_WEIGHTS_PATH.is_file():
        st.error(f"Model weights not found: {MODEL_WEIGHTS_PATH}")
        if temporary_path:
            os.unlink(temporary_path)
        return
    try:
        first_frame = _read_first_frame(source, video_path, int(camera_index))
        if first_frame is None:
            st.error("Could not open the selected video source.")
            return

        st.subheader("1. Calibrate the court")
        st.write(
            f"Drag the five numbered markers onto the three-point-line landmarks "
            f"around the basket on the {basket_side.lower()} of the camera image. "
            "Place the H marker on the target hoop. Ball detection still uses the "
            "full frame, and the same camera view must remain fixed while processing."
        )
        source_id = (
            f"video_{uploaded_video.name}"
            if source == "Video"
            else f"webcam_{int(camera_index)}"
        )
        landmarks, hoop_target_center = _calibration_controls(
            first_frame,
            source_id,
            basket_side,
        )
        st.caption(
            f"Coordinates use the displayed frame's pixels: "
            f"{first_frame.shape[1]} x {first_frame.shape[0]}."
        )

        start_column, stop_column = st.columns(2)
        with start_column:
            start_tracking = st.button("Start tracking", type="primary")
        with stop_column:
            stop_tracking = st.button(
                "Stop tracking",
                help="Stop processing and return to calibration.",
            )

        if stop_tracking:
            st.info("Tracking stopped. You can now move or reset the markers.")

        # Start a fresh capture only after calibration and an explicit user action.
        if start_tracking:
            model = load_model(str(MODEL_WEIGHTS_PATH))
            capture = cv2.VideoCapture(video_path if source == "Video" else int(camera_index))
            if not capture.isOpened():
                st.error("Could not open the selected video source for processing.")
                return
            output = st.empty()
            with st.spinner("Running detections and updating the score..."):
                process_capture(
                    capture,
                    model,
                    (first_frame.shape[1], first_frame.shape[0]),
                    landmarks,
                    hoop_target_center,
                    confidence,
                    max_detections,
                    output,
                    basket_side,
                    loop_video=source == "Video",
                )
    except (OSError, RuntimeError, ValueError, cv2.error) as error:
        st.error(f"Tracking failed: {error}")
    finally:
        # Release camera/file handles and remove the temporary upload copy.
        if capture is not None:
            capture.release()
        if temporary_path and os.path.exists(temporary_path):
            os.unlink(temporary_path)


if __name__ == "__main__":
    main()
