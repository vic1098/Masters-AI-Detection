"""
Streamlit basketball shot and score tracker.

Run with: streamlit run MastersApp.py
"""

from __future__ import annotations

# TODO:
# DONE - Remove the send-to-Streamlit, undo, redo and delete controls and add a reset-markers button

# - Ask whether the user is viewing the left or right side of the court, then adjust calibration and marker names
# -currently i believe the markers and the calculation behind that assumes the court being detected is on the left side of the screen

# LEAVE FOR NOW - Consider showing the processing video in the calibration video placeholder
# DONE - Have the video being shown repeat rather than stopping
# DONE - Add two point and three point shot counters (make and miss)
# DONE - make it clearer wheather it is a two point or three point shot
# DONE - need to update so my AI detects the shot make/miss and the new AI tracks the ball over time to see 2pt/3pt
# - Might need to address the local folder, see why its there and can it be removed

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

from utils import detect_down, detect_up, in_hoop_region, score as is_make


# streamlit-drawable-canvas 0.9.x uses this helper from its former module location.
if not hasattr(streamlit_image, "image_to_url"):
    setattr(streamlit_image, "image_to_url", image_to_url)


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
BASELINE_X_FEET = -BASKET_FROM_BASELINE_PX / FEET_TO_PX


def _court_point(x_feet: float, y_feet: float) -> tuple[int, int]:
    return (
        int(BASKET_FROM_BASELINE_PX + x_feet * FEET_TO_PX),
        int(COURT_HEIGHT / 2 + y_feet * FEET_TO_PX),
    )


BASKET_PX = _court_point(0, 0)
COURT_PTS = np.float32(
    [
        _court_point(-BASKET_FROM_BASELINE_PX / FEET_TO_PX, -8),
        _court_point(-BASKET_FROM_BASELINE_PX / FEET_TO_PX, 8),
        _court_point(19, -8),
        _court_point(19, 8),
        _court_point(THREE_POINT_ARC_JOIN_X_FEET, -THREE_POINT_ARC_JOIN_Y_FEET),
        _court_point(THREE_POINT_ARC_JOIN_X_FEET, THREE_POINT_ARC_JOIN_Y_FEET),
        _court_point(BASELINE_X_FEET, -THREE_POINT_CORNER_Y_FEET),
        _court_point(BASELINE_X_FEET, THREE_POINT_CORNER_Y_FEET),
        _court_point(THREE_POINT_RADIUS_FEET, 0),
    ]
)


def box_center(box: list[float]) -> tuple[int, int]:
    x1, y1, x2, y2 = box
    return int((x1 + x2) / 2), int((y1 + y2) / 2)


def box_to_ints(box: list[float]) -> list[int]:
    return [int(value) for value in box]


class HomographyManager:
    def __init__(self) -> None:
        self.H: np.ndarray | None = None
        self.landmarks: np.ndarray | None = None
        self.prev_gray: np.ndarray | None = None
        self.enabled = False

    def setup(self, camera_points: np.ndarray, first_frame: np.ndarray) -> None:
        self.landmarks = camera_points.copy().reshape(-1, 1, 2)
        self.prev_gray = cv2.cvtColor(first_frame, cv2.COLOR_BGR2GRAY)
        self._recompute_H()
        self.enabled = self.H is not None

    def update(self, frame: np.ndarray) -> None:
        if not self.enabled or self.landmarks is None or self.prev_gray is None:
            return

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        new_points, status, _ = cv2.calcOpticalFlowPyrLK(
            self.prev_gray,
            gray,
            self.landmarks,
            None,
            winSize=(21, 21),
            maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
        )
        if new_points is not None and status is not None:
            good = status.flatten() == 1
            if good.sum() >= 4:
                movement = np.linalg.norm(
                    new_points[good] - self.landmarks[good],
                    axis=2,
                ).mean()
                if movement < 30:
                    self.landmarks[good] = new_points[good]
                    self._recompute_H()

        self.prev_gray = gray

    def _recompute_H(self) -> None:
        if self.landmarks is None:
            return
        camera_points = self.landmarks.reshape(-1, 2)
        homography, _ = cv2.findHomography(
            camera_points,
            COURT_PTS,
            cv2.RANSAC,
            5.0,
        )
        if homography is not None:
            self.H = homography

    def transform_point(
        self,
        point: tuple[int, int],
    ) -> tuple[int, int] | None:
        if self.H is None:
            return None
        point_array = np.float32([[point]])
        court_point = cv2.perspectiveTransform(point_array, self.H)
        return tuple(court_point[0][0].astype(int))


class ShotReleaseDetector:
    def __init__(self, cooldown_frames: int = 45) -> None:
        self.prev_x: int | None = None
        self.prev_y: int | None = None
        self.going_up = False
        self.has_peaked = False
        self.release_point: tuple[int, int] | None = None
        self.start_x: int | None = None
        self.start_y: int | None = None
        self.peak_y: int | None = None
        self.up_frames = 0
        self.total_dx = 0
        self.min_arc_height = 80
        self.min_up_frames = 8
        self.cooldown = 0
        self.cooldown_frames = cooldown_frames

    def compensate_release_point(
        self,
        release_point: tuple[int, int] | None,
        hoop_box: list[int] | None,
    ) -> tuple[int, int] | None:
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

        delta_y = self.prev_y - ball_y
        if delta_y >= 2:
            if not self.going_up:
                self.going_up = True
                self.start_x = self.prev_x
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
        self._reset_attempt()
        self.cooldown = 0

    def _reset_attempt(self) -> None:
        self.going_up = False
        self.has_peaked = False
        self.release_point = None
        self.start_x = None
        self.start_y = None
        self.peak_y = None
        self.up_frames = 0
        self.total_dx = 0


class KalmanBallTracker:
    def __init__(self) -> None:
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

    def update(
        self,
        detected_center: tuple[int, int] | None,
    ) -> tuple[int, int] | None:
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

    def reset(self) -> None:
        self.initialized = False
        self.lost_for = 0


PROJECT_DIR = Path(__file__).resolve().parent
MODEL_WEIGHTS_PATH = PROJECT_DIR / "models" / "hoopAndBallAI.pt"
HISTORY_LENGTH = 120
RESULT_DISPLAY_FRAMES = 45
PLAYBACK_FPS = 60.0  # Target playback rate; set to 0 to disable playback pacing.
THREE_POINT_RADIUS_PX = THREE_POINT_RADIUS_FEET * FEET_TO_PX

LANDMARK_LABELS = (
    "Paint baseline - left",
    "Paint baseline - right",
    "Paint free-throw line - left",
    "Paint free-throw line - right",
    "Three-point arc join - left",
    "Three-point arc join - right",
    "Three-point line meets baseline - left",
    "Three-point line meets baseline - right",
    "Top of three-point arc",
)
LANDMARK_COLORS = (
    "#ff3b30",
    "#00c8ff",
    "#ffd60a",
    "#bf5af2",
    "#ff9f0a",
    "#30d158",
    "#64d2ff",
    "#ff375f",
    "#a284ff",
)


@st.cache_resource
def load_model(weights_path: str) -> YOLO:
    return YOLO(weights_path)


def _pace_playback_frame(frame_started: float) -> None:
    if PLAYBACK_FPS <= 0:
        return
    remaining = (1.0 / PLAYBACK_FPS) - (time.perf_counter() - frame_started)
    if remaining > 0:
        time.sleep(remaining)


def _class_ids(model: YOLO) -> tuple[set[int], set[int]]:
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
    guide = background.copy()
    points_px = [tuple(np.rint(point).astype(int)) for point in points]

    for start, end in (
        (points_px[0], points_px[1]),
        (points_px[2], points_px[3]),
        (points_px[0], points_px[2]),
        (points_px[1], points_px[3]),
    ):
        cv2.line(guide, start, end, (0, 255, 0), 2)

    cv2.line(guide, points_px[6], points_px[4], (0, 255, 0), 2)
    cv2.line(guide, points_px[5], points_px[7], (0, 255, 0), 2)
    left_arc_join = np.asarray(points_px[4], dtype=np.float32)
    right_arc_join = np.asarray(points_px[5], dtype=np.float32)
    arc_top = np.asarray(points_px[8], dtype=np.float32)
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

    top, bottom = np.asarray(points_px[2]), np.asarray(points_px[3])
    direction = bottom - top
    length = np.linalg.norm(direction)
    if length > 0:
        unit_direction = direction / length
        extension = max(guide.shape[:2]) * 2
        far_top = tuple(np.rint(top - unit_direction * extension).astype(int))
        far_bottom = tuple(np.rint(bottom + unit_direction * extension).astype(int))
        for start, end in ((tuple(top), far_top), (tuple(bottom), far_bottom)):
            start_point = np.asarray(start)
            end_point = np.asarray(end)
            delta = end_point - start_point
            distance = int(np.linalg.norm(delta))
            line_direction = delta / distance
            for offset in range(0, distance, 24):
                dash_end = min(offset + 12, distance)
                dash_start_point = np.rint(start_point + line_direction * offset).astype(int)
                dash_end_point = np.rint(start_point + line_direction * dash_end).astype(int)
                cv2.line(
                    guide,
                    tuple(dash_start_point),
                    tuple(dash_end_point),
                    (0, 220, 120),
                    3,
                    cv2.LINE_AA,
                )
    return guide


def _marker_zoom_preview(
    frame: np.ndarray,
    point: tuple[float, float],
    marker_index: int,
) -> np.ndarray:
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
    marker_color = tuple(reversed(bytes.fromhex(LANDMARK_COLORS[marker_index][1:])))
    cv2.line(crop, (radius, 0), (radius, radius * 2 - 1), (255, 255, 255), 1)
    cv2.line(crop, (0, radius), (radius * 2 - 1, radius), (255, 255, 255), 1)
    cv2.circle(crop, (radius, radius), 8, marker_color, 2, cv2.LINE_AA)
    cv2.circle(crop, (radius, radius), 2, marker_color, -1, cv2.LINE_AA)
    return cv2.resize(crop, (360, 360), interpolation=cv2.INTER_LINEAR)


def _canvas_marker_center(marker: dict[str, object]) -> tuple[float, float]:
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
def _calibration_controls(frame: np.ndarray, source_id: str) -> np.ndarray:
    height, width = frame.shape[:2]
    scale = min(1.0, 1100 / width, 760 / height)
    canvas_width = max(1, round(width * scale))
    canvas_height = max(1, round(height * scale))
    point_key = f"calibration_points_v2_{source_id}_{width}_{height}"
    canvas_key = f"court_canvas_numbered_v2_{source_id}_{width}_{height}"
    drawing_key = f"court_canvas_numbered_initial_drawing_v2_{source_id}_{width}_{height}"
    zoom_marker_key = f"court_zoom_marker_v2_{source_id}_{width}_{height}"
    canvas_generation_key = f"court_canvas_generation_v2_{source_id}_{width}_{height}"
    reset_key = f"reset_court_markers_v2_{source_id}_{width}_{height}"
    default_positions = (
        (width * 0.60, height * 0.35),
        (width * 0.40, height * 0.35),
        (width * 0.60, height * 0.65),
        (width * 0.40, height * 0.65),
        (width * 0.76, height * 0.52),
        (width * 0.24, height * 0.52),
        (width * 0.82, height * 0.35),
        (width * 0.18, height * 0.35),
        (width * 0.50, height * 0.78),
    )

    if point_key not in st.session_state:
        st.session_state[point_key] = [
            (x * scale, y * scale) for x, y in default_positions
        ]
    if zoom_marker_key not in st.session_state:
        st.session_state[zoom_marker_key] = 0
    if canvas_generation_key not in st.session_state:
        st.session_state[canvas_generation_key] = 0

    canvas_key = f"{canvas_key}_{st.session_state[canvas_generation_key]}"
    if drawing_key not in st.session_state:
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
                            "fill": LANDMARK_COLORS[index],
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
                            "text": str(index + 1),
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
        st.session_state[point_key],
    )

    st.caption("Drag each colored marker to its matching court point:")
    legend = "".join(
        (
            '<div style="display:flex;align-items:center;gap:8px;margin:4px 0;">'
            f'<span style="display:inline-flex;align-items:center;justify-content:center;'
            f'width:22px;height:22px;border-radius:50%;background:{color};'
            f'color:#111;font-weight:700;">{index + 1}</span>'
            f'<span>{label}</span></div>'
        )
        for index, (label, color) in enumerate(zip(LANDMARK_LABELS, LANDMARK_COLORS))
    )
    st.markdown(legend, unsafe_allow_html=True)
    canvas_column, preview_column = st.columns([2, 1])
    with canvas_column:
        if st.button("Reset markers", key=reset_key):
            st.session_state[point_key] = [
                (x * scale, y * scale) for x, y in default_positions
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
        if len(markers) != len(LANDMARK_LABELS):
            st.warning(
                "Keep all nine markers on the canvas; their original positions "
                "are restored if one is removed."
            )
        else:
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

    current_points = np.asarray(st.session_state[point_key], dtype=np.float32) / scale
    zoom_index = st.session_state[zoom_marker_key]
    with preview_column:
        st.caption(f"Zoom preview: marker {zoom_index + 1} — {LANDMARK_LABELS[zoom_index]}")
        zoom_x, zoom_y = current_points[zoom_index]
        zoom_image = _marker_zoom_preview(
            frame,
            (float(zoom_x), float(zoom_y)),
            zoom_index,
        )
        st.image(
            cv2.cvtColor(zoom_image, cv2.COLOR_BGR2RGB),
            caption=f"Marker {zoom_index + 1} close-up at ({zoom_x:.0f}, {zoom_y:.0f})",
            channels="RGB",
            width=360,
        )

    return (
        current_points
    )


def _draw_court_markings(frame: np.ndarray, homography: HomographyManager) -> np.ndarray:
    if homography.H is None:
        raise ValueError("Court markings cannot be projected before court calibration.")

    court_to_camera = np.linalg.inv(homography.H)
    paint_court = COURT_PTS[[0, 2, 3, 1]].reshape(1, -1, 2)
    paint_camera = cv2.perspectiveTransform(paint_court, court_to_camera)[0]
    cv2.polylines(
        frame,
        [np.rint(paint_camera).astype(np.int32)],
        True,
        (255, 255, 255),
        2,
    )

    bx, by = BASKET_PX
    arc_join_y = abs(float(COURT_PTS[4][1]) - by)
    arc_join_angle = np.arcsin(arc_join_y / THREE_POINT_RADIUS_PX)
    angles = np.linspace(-arc_join_angle, arc_join_angle, 81)
    arc_court = np.column_stack(
        (
            bx + THREE_POINT_RADIUS_PX * np.cos(angles),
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
    three_point_corners = COURT_PTS[[6, 4, 5, 7]].reshape(1, -1, 2)
    corners_camera = cv2.perspectiveTransform(
        three_point_corners,
        court_to_camera,
    )[0]
    cv2.polylines(
        frame,
        [
            np.rint(corners_camera[[0, 1]]).astype(np.int32),
            np.rint(corners_camera[[2, 3]]).astype(np.int32),
        ],
        False,
        (0, 255, 0),
        2,
    )
    return frame


def _is_three_pointer(
    homography: HomographyManager, camera_point: tuple[int, int]
) -> bool | None:
    court_point = homography.transform_point(camera_point)
    if court_point is None:
        return None
    x, y = court_point
    if x >= COURT_PTS[4][0]:
        distance = np.linalg.norm(np.asarray(court_point) - np.asarray(BASKET_PX))
        return bool(distance > THREE_POINT_RADIUS_PX)

    baseline_x = float(COURT_PTS[6][0])
    arc_join_x = float(COURT_PTS[4][0])
    baseline_y = abs(float(COURT_PTS[6][1]) - BASKET_PX[1])
    arc_join_y = abs(float(COURT_PTS[4][1]) - BASKET_PX[1])
    corner_line_y = float(
        np.interp(x, (baseline_x, arc_join_x), (baseline_y, arc_join_y))
    )
    return bool(abs(y - BASKET_PX[1]) > corner_line_y)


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
    confidence: float,
    max_detections: int,
    output,
    loop_video: bool = False,
) -> None:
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

    homography = HomographyManager()
    homography.setup(landmarks, first_frame)
    if not homography.enabled:
        raise ValueError(
            "Court calibration failed. Check that all nine points are distinct "
            "and placed in the displayed order."
        )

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

        # The camera is fixed, so keep the clicked landmarks and homography
        # unchanged to prevent optical-flow drift in the court overlay.
        # For a moving camera, uncomment the next line to track landmarks:
        # homography.update(frame)
        frame = _draw_court_markings(frame, homography)

        result = model(
            frame,
            conf=confidence,
            max_det=max_detections,
            classes=sorted(ball_ids | hoop_ids),
            device=device,
            verbose=False,
        )[0]
        ball_center = None
        hoop_box = None
        ball_confidence = 0.0
        hoop_confidence = 0.0

        for box in result.boxes:
            class_id = int(box.cls[0])
            box_confidence = float(box.conf[0])
            coordinates = box.xyxy[0].tolist()
            if class_id in ball_ids and box_confidence > ball_confidence:
                ball_center = box_center(coordinates)
                ball_confidence = box_confidence
            elif class_id in hoop_ids and box_confidence > hoop_confidence:
                hoop_box = box_to_ints(coordinates)
                hoop_confidence = box_confidence

        if hoop_box is not None and hoop_confidence > 0.5:
            last_hoop_box = hoop_box
            hoop_lost_for = 0
        else:
            hoop_lost_for += 1
            hoop_box = last_hoop_box if hoop_lost_for <= HOOP_MEMORY_FRAMES else None
            if hoop_box is None:
                last_hoop_box = None

        tracked_ball = kalman.update(ball_center)
        if hoop_box is not None and hoop_confidence > 0.5:
            x1, y1, x2, y2 = hoop_box
            hoop_history.append(
                (((x1 + x2) // 2, (y1 + y2) // 2), frame_number, x2 - x1, y2 - y1, hoop_confidence)
            )
        if ball_center is not None and (
            ball_confidence > 0.3
            or (
                ball_confidence > 0.15
                and in_hoop_region(ball_center, list(hoop_history))
            )
        ):
            ball_history.append((ball_center, frame_number, 0, 0, ball_confidence))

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

        if frame_number % 10 == 0 and up and down and up_frame < down_frame:
            attempts += 1
            last_result_points = shot_points
            if shot_points == 2:
                two_point_attempts += 1
            elif shot_points == 3:
                three_point_attempts += 1
            else:
                unclassified_attempts += 1
            made = is_make(list(ball_history), list(hoop_history))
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
    st.set_page_config(page_title="Masters Basketball Tracker", page_icon="🏀", layout="wide")
    st.title("Basketball Shot & Score Tracker")
    st.caption(
        "Court geometry and 2PT/3PT classification use the calibrated court mapping; "
        "make/miss detection follows the shot path logic from app.py."
    )

    source = st.sidebar.radio("Video source", ("Video", "Webcam"))
    confidence = st.sidebar.slider("Detection confidence", 0.05, 0.95, 0.25, 0.05)
    max_detections = st.sidebar.slider("Maximum detections per frame", 1, 20, 5)
    camera_index = 0
    video_path = None
    temporary_path = None
    capture = None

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
            "Drag all nine colored markers onto their matching court landmarks. "
            "The same camera view must remain fixed while processing."
        )
        source_id = (
            f"video_{uploaded_video.name}"
            if source == "Video"
            else f"webcam_{int(camera_index)}"
        )
        landmarks = _calibration_controls(first_frame, source_id)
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
                    confidence,
                    max_detections,
                    output,
                    loop_video=source == "Video",
                )
    except (OSError, RuntimeError, ValueError, cv2.error) as error:
        st.error(f"Tracking failed: {error}")
    finally:
        if capture is not None:
            capture.release()
        if temporary_path and os.path.exists(temporary_path):
            os.unlink(temporary_path)


if __name__ == "__main__":
    main()
