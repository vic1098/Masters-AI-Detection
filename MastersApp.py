"""Desktop OpenCV interface for the basketball shot tracker."""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from tkinter import BooleanVar, Event, StringVar, Tk, filedialog, messagebox, ttk

import cv2
import numpy as np
import torch
from PIL import Image, ImageTk
from ultralytics import YOLO


PROJECT_DIR = Path(__file__).resolve().parent
CALIBRATION_MARKER_RADIUS = 12
ZOOM_INSET_SIZE = 164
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
HISTORY_LENGTH = 120
RESULT_DISPLAY_FRAMES = 45
PLAYBACK_FPS = 60.0
INFERENCE_IMAGE_SIZE = 1280
POSE_IMAGE_SIZE = 640
POSE_KEYPOINT_CONFIDENCE = 0.25
POSE_INFERENCE_FRAME_INTERVAL = 2
MAX_SHOOTER_WRIST_DISTANCE_RATIO = 0.75
BALL_HISTORY_CONFIDENCE = 0.10
BALL_NEAR_HOOP_HISTORY_CONFIDENCE = 0.05
THREE_POINT_RADIUS_PX = THREE_POINT_RADIUS_FEET * FEET_TO_PX
LANDMARK_COLORS = (
    "#ff9f0a",
    "#30d158",
    "#64d2ff",
    "#ff375f",
    "#a284ff",
)
HOOP_TARGET_COLOR = "#ff00ff"


def _court_point(x_feet: float, y_feet: float) -> tuple[int, int]:
    return (
        int(BASKET_FROM_BASELINE_PX + x_feet * FEET_TO_PX),
        int(COURT_HEIGHT / 2 + y_feet * FEET_TO_PX),
    )


BASKET_PX = _court_point(0, 0)


@dataclass
class ProcessingRun:
    chart_path: Path
    source_type: str = "Video"
    source_id: str = ""
    camera_index: int = 0
    basket_side: str = "Left"
    confidence: float = 0.10
    max_detections: int = 5
    calibration_frame: np.ndarray | None = None
    landmarks: np.ndarray | None = None
    hoop_target_center: tuple[int, int] = (0, 0)
    stop_event: threading.Event = field(default_factory=threading.Event)
    lock: threading.Lock = field(default_factory=threading.Lock)
    latest_frame: np.ndarray | None = None
    chart_png: bytes | None = None
    status: str = "Starting"
    error: str | None = None
    warnings: list[str] = field(default_factory=list)
    shot_diagnostics: list[str] = field(default_factory=list)


def score(ball_pos, hoop_pos):
    x = []
    y = []
    rim_height = hoop_pos[-1][0][1] - 0.5 * hoop_pos[-1][3]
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
    y = hoop_pos[-1][0][1] + 0.5 * hoop_pos[-1][3]
    return ball_pos[-1][0][1] > y


def detect_up(ball_pos, hoop_pos):
    x1 = hoop_pos[-1][0][0] - 4 * hoop_pos[-1][2]
    x2 = hoop_pos[-1][0][0] + 4 * hoop_pos[-1][2]
    y1 = hoop_pos[-1][0][1] - 2 * hoop_pos[-1][3]
    y2 = hoop_pos[-1][0][1]
    return (
        x1 < ball_pos[-1][0][0] < x2
        and y1 < ball_pos[-1][0][1] < y2 - 0.5 * hoop_pos[-1][3]
    )


def in_hoop_region(center, hoop_pos):
    if not hoop_pos:
        return False
    x, y = center
    x1 = hoop_pos[-1][0][0] - hoop_pos[-1][2]
    x2 = hoop_pos[-1][0][0] + hoop_pos[-1][2]
    y1 = hoop_pos[-1][0][1] - hoop_pos[-1][3]
    y2 = hoop_pos[-1][0][1] + 0.5 * hoop_pos[-1][3]
    return x1 < x < x2 and y1 < y < y2


def _basket_inward_direction(basket_side: str) -> int:
    if basket_side == "Left":
        return 1
    if basket_side == "Right":
        return -1
    raise ValueError(f"Unsupported basket side: {basket_side}")


def _three_point_landmarks(basket_side: str) -> np.ndarray:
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
    x1, y1, x2, y2 = box
    return int((x1 + x2) / 2), int((y1 + y2) / 2)


def box_to_ints(box: list[float]) -> list[int]:
    return [int(value) for value in box]


def _select_hoop_detection(
    candidates: list[tuple[list[int], float]],
    target_center: tuple[int, int],
) -> tuple[list[int], float] | None:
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
    def __init__(self) -> None:
        self.H: np.ndarray | None = None
        self.landmarks: np.ndarray | None = None
        self.court_points: np.ndarray | None = None
        self.inward_direction = 1
        self.enabled = False

    def setup(self, camera_points: np.ndarray, basket_side: str) -> None:
        self.landmarks = camera_points.copy().reshape(-1, 1, 2)
        self.court_points = _three_point_landmarks(basket_side)
        self.inward_direction = _basket_inward_direction(basket_side)
        self._recompute_H()
        self.enabled = self.H is not None

    def _recompute_H(self) -> None:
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

    def transform_point(self, point: tuple[int, int]) -> tuple[int, int] | None:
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
        self.start_y: int | None = None
        self.peak_y: int | None = None
        self.up_frames = 0
        self.min_arc_height = 80
        self.min_up_frames = 8
        self.cooldown = 0
        self.cooldown_frames = cooldown_frames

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
        self.start_y = None
        self.peak_y = None
        self.up_frames = 0


class KalmanBallTracker:
    def __init__(self) -> None:
        self.kalman = cv2.KalmanFilter(4, 2)
        self.kalman.transitionMatrix = np.array(
            [[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]],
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
        if not self.initialized:
            return None
        state = self.kalman.statePost if self.lost_for == 0 else self.kalman.statePre
        return int(state[0][0] + state[2][0]), int(state[1][0] + state[3][0])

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


MODEL_WEIGHTS_PATH = PROJECT_DIR / "hoopAndBallAI.pt"
POSE_MODEL_WEIGHTS_PATH = PROJECT_DIR / "yolo11n-pose.pt"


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


def _read_frame_with_retries(
    capture: cv2.VideoCapture,
    attempts: int = 20,
    retry_delay: float = 0.1,
) -> tuple[bool, np.ndarray | None]:
    for attempt in range(attempts):
        ok, frame = capture.read()
        if ok and frame is not None:
            return True, frame
        if attempt + 1 < attempts:
            time.sleep(retry_delay)
    return False, None


def _draw_calibration_guides(
    background: np.ndarray,
    points: list[tuple[float, float]],
) -> np.ndarray:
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


def _pace_playback_frame(frame_started: float) -> None:
    if PLAYBACK_FPS <= 0:
        return
    remaining = (1.0 / PLAYBACK_FPS) - (time.perf_counter() - frame_started)
    if remaining > 0:
        time.sleep(remaining)


def _draw_court_markings(frame: np.ndarray, homography: HomographyManager) -> np.ndarray:
    if homography.H is None or homography.court_points is None:
        raise ValueError("Court markings cannot be projected before court calibration.")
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
    for start, end in ((0, 1), (2, 3)):
        cv2.polylines(
            frame,
            [np.rint(corners_camera[[start, end]]).astype(np.int32)],
            False,
            (0, 255, 0),
            2,
        )
    return frame


def _is_three_pointer(
    homography: HomographyManager,
    camera_point: tuple[int, int],
) -> bool | None:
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


def _shot_chart_point(
    homography: HomographyManager,
    camera_point: tuple[int, int],
) -> tuple[int, int] | None:
    court_point = homography.transform_point(camera_point)
    if court_point is None:
        return None
    x, y = court_point
    basket_x, _ = BASKET_PX
    canonical_x = basket_x + (x - basket_x) * homography.inward_direction
    return canonical_x, y


def _select_shooter_foot(
    keypoints: np.ndarray,
    person_boxes: np.ndarray,
    release_point: tuple[int, int],
) -> tuple[int, int] | None:
    if keypoints.ndim != 3 or keypoints.shape[1] < 17 or keypoints.shape[2] < 3:
        raise ValueError("Pose keypoints must have shape (people, 17, 3) or larger.")
    if person_boxes.ndim != 2 or person_boxes.shape[1] < 4:
        raise ValueError("Pose person boxes must have shape (people, 4) or larger.")
    if len(keypoints) != len(person_boxes):
        raise ValueError("Pose keypoints and person boxes must have matching counts.")
    best_match: tuple[float, tuple[int, int]] | None = None
    release_coordinates = np.asarray(release_point, dtype=np.float32)
    for person_keypoints, person_box in zip(keypoints, person_boxes):
        person_height = float(person_box[3] - person_box[1])
        if person_height <= 0:
            continue
        wrists = person_keypoints[[9, 10]]
        visible_wrists = wrists[wrists[:, 2] >= POSE_KEYPOINT_CONFIDENCE]
        if len(visible_wrists) == 0:
            continue
        wrist_distances = np.linalg.norm(
            visible_wrists[:, :2] - release_coordinates,
            axis=1,
        )
        normalized_distance = float(np.min(wrist_distances)) / person_height
        if normalized_distance > MAX_SHOOTER_WRIST_DISTANCE_RATIO:
            continue
        ankles = person_keypoints[[15, 16]]
        visible_ankles = ankles[ankles[:, 2] >= POSE_KEYPOINT_CONFIDENCE]
        if len(visible_ankles) == 0:
            continue
        foot_point = tuple(np.mean(visible_ankles[:, :2], axis=0).astype(int))
        if best_match is None or normalized_distance < best_match[0]:
            best_match = (normalized_distance, foot_point)
    return None if best_match is None else best_match[1]


def _shot_chart_point_is_in_bounds(point: tuple[int, int] | None) -> bool:
    return (
        point is not None
        and 0 <= point[0] <= COURT_WIDTH
        and 0 <= point[1] <= COURT_HEIGHT
    )


def _render_shot_chart(
    shots: list[tuple[bool, tuple[int, int]]],
    basket_side: str = "Left",
    shot_counts: dict[str, tuple[int, int]] | None = None,
) -> np.ndarray:
    if basket_side not in ("Left", "Right"):
        raise ValueError(f"Unsupported basket side: {basket_side}")
    image = np.full((1180, 1100, 3), 255, dtype=np.uint8)
    margin = 40
    line_color = (35, 35, 35)
    make_color = (30, 150, 30)
    miss_color = (30, 30, 210)

    def to_image(point: tuple[float, float]) -> tuple[int, int]:
        x, y = point
        if basket_side == "Right":
            x = COURT_WIDTH - x
        return round(margin + x), round(margin + COURT_HEIGHT - y)

    cv2.putText(image, "SHOT CHART", (margin, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, line_color, 2, cv2.LINE_AA)
    boundary = np.asarray(
        [
            to_image((0, 0)),
            to_image((COURT_WIDTH, 0)),
            to_image((COURT_WIDTH, COURT_HEIGHT)),
            to_image((0, COURT_HEIGHT)),
        ],
        dtype=np.int32,
    )
    cv2.polylines(image, [boundary], True, line_color, 2, cv2.LINE_AA)
    basket_x, basket_y = BASKET_PX
    arc_join_y = THREE_POINT_CORNER_Y_FEET * FEET_TO_PX
    arc_join_angle = np.arcsin(arc_join_y / THREE_POINT_RADIUS_PX)
    arc_points = [
        to_image(
            (
                basket_x + THREE_POINT_RADIUS_PX * np.cos(angle),
                basket_y + THREE_POINT_RADIUS_PX * np.sin(angle),
            )
        )
        for angle in np.linspace(-arc_join_angle, arc_join_angle, 81)
    ]
    cv2.polylines(image, [np.asarray(arc_points, dtype=np.int32)], False, line_color, 2, cv2.LINE_AA)
    for y in (basket_y - arc_join_y, basket_y + arc_join_y):
        cv2.line(
            image,
            to_image((0, y)),
            to_image((basket_x + np.sqrt(THREE_POINT_RADIUS_PX**2 - arc_join_y**2), y)),
            line_color,
            2,
            cv2.LINE_AA,
        )
    lane_end_x = basket_x + 15 * FEET_TO_PX
    lane_half_width = 8 * FEET_TO_PX
    lane_top = basket_y + lane_half_width
    lane_bottom = basket_y - lane_half_width
    for y in (lane_top, lane_bottom):
        cv2.line(image, to_image((0, y)), to_image((lane_end_x, y)), line_color, 2)
    cv2.line(image, to_image((lane_end_x, lane_bottom)), to_image((lane_end_x, lane_top)), line_color, 2)
    cv2.circle(image, to_image((lane_end_x, basket_y)), round(6 * FEET_TO_PX), line_color, 2, cv2.LINE_AA)
    cv2.line(image, to_image((basket_x - 30, basket_y - 30)), to_image((basket_x - 30, basket_y + 30)), line_color, 3)
    cv2.circle(image, to_image((basket_x, basket_y)), 9, line_color, 2, cv2.LINE_AA)
    for made, point in shots:
        center = to_image(point)
        color = make_color if made else miss_color
        if made:
            cv2.line(image, (center[0] - 8, center[1] - 8), (center[0] + 8, center[1] + 8), color, 3)
            cv2.line(image, (center[0] - 8, center[1] + 8), (center[0] + 8, center[1] - 8), color, 3)
        else:
            cv2.circle(image, center, 9, color, 3, cv2.LINE_AA)
    counts = shot_counts or {}
    for row, category in enumerate(("3PT", "2PT", "Unclassified")):
        makes, misses = counts.get(category, (0, 0))
        cv2.putText(
            image,
            f"{category} Makes: {makes}    Misses: {misses}",
            (margin, 1090 + row * 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            line_color,
            2,
            cv2.LINE_AA,
        )
    return image


def _persist_shot_chart(
    run: ProcessingRun,
    shots: list[tuple[bool, tuple[int, int]]],
    shot_counts: dict[str, tuple[int, int]] | None = None,
) -> None:
    chart = _render_shot_chart(shots, run.basket_side, shot_counts)
    success, encoded = cv2.imencode(".png", chart)
    if not success:
        raise RuntimeError("Could not encode the shot chart as a PNG.")
    chart_png = encoded.tobytes()
    run.chart_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = run.chart_path.with_name(f"{run.chart_path.name}.tmp")
    temporary_path.write_bytes(chart_png)
    temporary_path.replace(run.chart_path)
    with run.lock:
        run.chart_png = chart_png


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
    cv2.putText(frame, f"SCORE: {score_total}", (26, 48), cv2.FONT_HERSHEY_DUPLEX, 0.9, (255, 255, 255), 2)
    two_point_text = f"2PT: {two_point_makes}/{two_point_attempts}"
    three_point_text = f"3PT: {three_point_makes}/{three_point_attempts}"
    unclassified_text = f"UNCLASSIFIED: {unclassified_makes}/{unclassified_attempts}"
    stats_font = cv2.FONT_HERSHEY_SIMPLEX
    stats_font_scale = 0.6
    for text, y in (
        (two_point_text, 76),
        (three_point_text, 103),
        (unclassified_text, 130),
    ):
        cv2.putText(frame, text, (26, y), stats_font, stats_font_scale, (255, 255, 255), 2)
    if result_text:
        if result_points == 2:
            result_row_text, result_y = two_point_text, 76
        elif result_points == 3:
            result_row_text, result_y = three_point_text, 103
        else:
            result_row_text, result_y = unclassified_text, 130
        result_width = cv2.getTextSize(result_row_text, stats_font, stats_font_scale, 2)[0][0]
        cv2.putText(
            frame,
            result_text,
            (26 + result_width + 20, result_y),
            stats_font,
            stats_font_scale,
            result_color,
            2,
        )
    cv2.putText(frame, f"{fps:.1f} FPS", (20, height - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220, 220, 220), 2)
    return frame


def process_capture(
    capture: cv2.VideoCapture,
    model: YOLO,
    pose_model: YOLO,
    source_frame_size: tuple[int, int],
    landmarks: np.ndarray,
    hoop_target_center: tuple[int, int],
    run: ProcessingRun,
    confidence: float,
    max_detections: int,
    basket_side: str,
    loop_video: bool = False,
    live_source: bool = False,
) -> None:
    ball_ids, hoop_ids = _class_ids(model)
    if not ball_ids or not hoop_ids:
        raise ValueError(
            "The selected model must contain a basketball class and a hoop/rim class. "
            f"Detected classes: {model.names}"
        )
    ok, first_frame = (
        _read_frame_with_retries(capture) if live_source else capture.read()
    )
    if not ok or first_frame is None:
        raise ValueError("Could not read a frame from the selected source.")
    if (first_frame.shape[1], first_frame.shape[0]) != source_frame_size:
        first_frame = cv2.resize(first_frame, source_frame_size, interpolation=cv2.INTER_AREA)
    if not live_source:
        capture.set(cv2.CAP_PROP_POS_FRAMES, 0)

    homography = HomographyManager()
    homography.setup(landmarks, basket_side)
    if not homography.enabled:
        raise ValueError(
            "Court calibration failed. Check that all five three-point-line "
            "landmarks are distinct and placed in the displayed order."
        )

    ball_history = deque(maxlen=HISTORY_LENGTH)
    hoop_history = deque(maxlen=HISTORY_LENGTH)
    trail = deque(maxlen=30)
    shot_chart: list[tuple[bool, tuple[int, int]]] = []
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
    shooter_foot_point: tuple[int, int] | None = None
    last_result = ""
    last_result_points: int | None = None
    last_result_color = (255, 255, 255)
    result_remaining = 0
    up = False
    down = False
    up_frame = 0
    down_frame = 0
    shot_location: tuple[int, int] | None = None
    last_hoop_box = None
    hoop_lost_for = 0
    start_time = time.perf_counter()
    device = 0 if torch.cuda.is_available() else "cpu"

    while capture.isOpened() and not run.stop_event.is_set():
        frame_started = time.perf_counter()
        success, frame = capture.read()
        if not success:
            if live_source:
                success, frame = _read_frame_with_retries(
                    capture,
                    attempts=5,
                    retry_delay=0.05,
                )
                if not success:
                    raise RuntimeError(
                        "The webcam stopped returning frames after repeated retries."
                    )
            elif loop_video and capture.set(cv2.CAP_PROP_POS_FRAMES, 0):
                success, frame = capture.read()
                if not success:
                    break
            else:
                break
            if frame is None:
                continue
        frame_number += 1
        if (frame.shape[1], frame.shape[0]) != source_frame_size:
            frame = cv2.resize(frame, source_frame_size, interpolation=cv2.INTER_AREA)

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
        selected_hoop = _select_hoop_detection(hoop_candidates, hoop_target_center)
        hoop_box, hoop_confidence = (
            selected_hoop if selected_hoop is not None else (None, 0.0)
        )
        ball_center, ball_confidence = _select_ball_detection(
            ball_candidates,
            kalman.predicted_center(),
            kalman.max_jump,
        )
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
                (
                    ((x1 + x2) // 2, (y1 + y2) // 2),
                    frame_number,
                    x2 - x1,
                    y2 - y1,
                    hoop_confidence,
                )
            )
        if ball_center is not None and (
            ball_confidence >= BALL_HISTORY_CONFIDENCE
            or (
                ball_confidence >= BALL_NEAR_HOOP_HISTORY_CONFIDENCE
                and in_hoop_region(ball_center, list(hoop_history))
            )
        ):
            ball_history.append((ball_center, frame_number, 0, 0, ball_confidence))

        if tracked_ball is not None:
            upward_motion = (
                release_detector.prev_y is not None
                and release_detector.prev_y - tracked_ball[1] >= 2
            )
            pose_result = None
            starting_upward_arc = not release_detector.going_up and upward_motion
            continuing_upward_arc = (
                release_detector.going_up
                and not release_detector.has_peaked
                and frame_number % POSE_INFERENCE_FRAME_INTERVAL == 0
            )
            if (
                release_detector.cooldown == 0
                and shooter_foot_point is None
                and (starting_upward_arc or continuing_upward_arc)
            ):
                pose_result = pose_model(
                    frame,
                    conf=POSE_KEYPOINT_CONFIDENCE,
                    imgsz=POSE_IMAGE_SIZE,
                    device=device,
                    verbose=False,
                )[0]
            was_tracking_arc = release_detector.going_up
            release_point = release_detector.update(tracked_ball, hoop_box)
            if was_tracking_arc and not release_detector.going_up and release_point is None:
                shooter_foot_point = None
            if (
                release_detector.release_point is not None
                and shooter_foot_point is None
                and pose_result is not None
                and pose_result.keypoints is not None
                and pose_result.boxes is not None
            ):
                shooter_foot_point = _select_shooter_foot(
                    pose_result.keypoints.data.cpu().numpy(),
                    pose_result.boxes.xyxy.cpu().numpy(),
                    release_detector.release_point,
                )
            if release_point is not None:
                if shooter_foot_point is not None:
                    shot_location = _shot_chart_point(homography, shooter_foot_point)
                    is_three = _is_three_pointer(homography, shooter_foot_point)
                    shot_points = None if is_three is None else 3 if is_three else 2
                else:
                    shot_location = None
                    shot_points = None
        else:
            release_detector.update(None, hoop_box)
            shooter_foot_point = None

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
            made = score(list(ball_history), list(hoop_history))
            point_is_in_bounds = _shot_chart_point_is_in_bounds(shot_location)
            foot_text = (
                "unavailable"
                if shooter_foot_point is None
                else f"image px ({shooter_foot_point[0]}, {shooter_foot_point[1]})"
            )
            point_text = (
                "unavailable"
                if shot_location is None
                else f"({shot_location[0]}, {shot_location[1]})"
            )
            if shooter_foot_point is None:
                chart_decision = "not charted: shooter foot unavailable"
            elif shot_points not in (2, 3):
                chart_decision = "not charted: unclassified"
            elif shot_location is None:
                chart_decision = "not charted: court transform unavailable"
            elif not point_is_in_bounds:
                chart_decision = "not charted: outside court bounds"
            else:
                chart_decision = "charted"
            shot_type = f"{shot_points}PT" if shot_points in (2, 3) else "unclassified"
            with run.lock:
                run.shot_diagnostics.append(
                    f"Attempt {attempts}: {shot_type} | shooter foot {foot_text} | "
                    f"court px {point_text} | "
                    f"within bounds: {'yes' if point_is_in_bounds else 'no'} | "
                    f"{chart_decision}"
                )
            if (
                shot_points in (2, 3)
                and shot_location is not None
                and point_is_in_bounds
            ):
                shot_chart.append((made, shot_location))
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
            _persist_shot_chart(
                run,
                shot_chart,
                {
                    "3PT": (
                        three_point_makes,
                        three_point_attempts - three_point_makes,
                    ),
                    "2PT": (
                        two_point_makes,
                        two_point_attempts - two_point_makes,
                    ),
                    "Unclassified": (
                        unclassified_makes,
                        unclassified_attempts - unclassified_makes,
                    ),
                },
            )
            result_remaining = RESULT_DISPLAY_FRAMES
            up = down = False
            shot_points = None
            shot_location = None
            shooter_foot_point = None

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
        if shooter_foot_point is not None:
            cv2.circle(frame, shooter_foot_point, 7, (0, 255, 0), -1)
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
        with run.lock:
            run.latest_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        _pace_playback_frame(frame_started)

    warnings = []
    if attempts == 0:
        warnings.append("No shot attempts were detected in the processed frames.")
    if unclassified_makes:
        warnings.append(
            f"{unclassified_makes} make(s) were detected but could not be classified "
            "as 2PT or 3PT, so they were not added to the score."
        )
    with run.lock:
        run.warnings = warnings


class BasketballTrackerDesktop:
    def __init__(self, root: Tk) -> None:
        self.root = root
        self.root.title("Basketball Shot & Score Tracker")
        self.root.geometry("1900x1000")
        self.root.minsize(1450, 760)

        self.source_type = StringVar(value="Video")
        self.video_path = StringVar(value="")
        self.camera_index = StringVar(value="0")
        self.basket_side = StringVar(value="Left")
        self.confidence = 0.10
        self.max_detections = 5
        self.status = StringVar(value="Choose a video or webcam to begin.")
        self.loop_video = BooleanVar(value=True)

        self.frame: np.ndarray | None = None
        self.frame_size: tuple[int, int] | None = None
        self.landmarks: np.ndarray | None = None
        self.hoop_target_center: tuple[int, int] | None = None
        self.zoom_marker_index = 0
        self.calibration_source_key: tuple[str, str, str] | None = None
        self.run: ProcessingRun | None = None
        self.worker: threading.Thread | None = None
        self.model: YOLO | None = None
        self.pose_model: YOLO | None = None
        self.closing = False
        self.marker_drag_index: int | None = None
        self.display_scale = 1.0
        self.calibrating = False
        self.calibration_display_offset = (0, 0)
        self.calibration_backup: tuple[
            np.ndarray | None,
            tuple[int, int] | None,
            tuple[str, str, str] | None,
        ] | None = None
        self.calibration_render_size = (0, 0)
        self.video_photo: ImageTk.PhotoImage | None = None
        self.chart_photo: ImageTk.PhotoImage | None = None
        self.displayed_frame: np.ndarray | None = None
        self.displayed_chart: bytes | None = None
        self.chart_render_size = (0, 0)

        self._build_controls()
        self._refresh_source_controls()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.after(30, self._poll_processing)

    def _build_controls(self) -> None:
        workspace = ttk.Panedwindow(self.root, orient="horizontal")
        workspace.pack(fill="both", expand=True, padx=10, pady=10)
        container = ttk.Frame(workspace, padding=10, width=500)
        video_section = ttk.LabelFrame(
            workspace,
            text="Processed video",
            padding=8,
        )
        chart_section = ttk.LabelFrame(
            workspace,
            text="Shot chart",
            padding=8,
        )
        workspace.add(container, weight=0)
        workspace.add(video_section, weight=3)
        workspace.add(chart_section, weight=2)
        container.pack_propagate(False)
        video_section.rowconfigure(0, weight=1)
        video_section.columnconfigure(0, weight=1)
        chart_section.rowconfigure(0, weight=1)
        chart_section.columnconfigure(0, weight=1)
        self.preview_label = ttk.Label(
            video_section,
            text="Processed video will appear here when tracking starts.",
            anchor="center",
            justify="center",
        )
        self.preview_label.grid(row=0, column=0, sticky="nsew")
        self.chart_label = ttk.Label(
            chart_section,
            text="Shot chart will appear here when tracking starts.",
            anchor="center",
            justify="center",
        )
        self.chart_label.grid(row=0, column=0, sticky="nsew")
        self.preview_label.bind("<ButtonPress-1>", self._calibration_mouse_down)
        self.preview_label.bind("<B1-Motion>", self._calibration_mouse_move)
        self.preview_label.bind("<ButtonRelease-1>", self._calibration_mouse_up)
        self.preview_label.bind("<Configure>", self._calibration_preview_resized)
        self.chart_label.bind("<Configure>", self._chart_preview_resized)

        ttk.Label(
            container,
            text="Basketball Shot & Score Tracker",
            font=("Segoe UI", 16, "bold"),
        ).pack(anchor="w", pady=(0, 12))
        ttk.Label(
            container,
            text=(
                "Choose a source, calibrate the court, then start tracking. "
                "Live video and the shot chart appear beside these controls."
            ),
            wraplength=460,
        ).pack(anchor="w", pady=(0, 14))

        source_frame = ttk.LabelFrame(container, text="Video source", padding=10)
        source_frame.pack(fill="x", pady=5)
        self.source_video_radio = ttk.Radiobutton(
            source_frame,
            text="Video file",
            variable=self.source_type,
            value="Video",
            command=self._refresh_source_controls,
        )
        self.source_video_radio.grid(row=0, column=0, sticky="w")
        self.source_webcam_radio = ttk.Radiobutton(
            source_frame,
            text="Webcam",
            variable=self.source_type,
            value="Webcam",
            command=self._refresh_source_controls,
        )
        self.source_webcam_radio.grid(row=0, column=1, sticky="w", padx=(18, 0))

        self.video_row = ttk.Frame(source_frame)
        self.video_row.grid(row=1, column=0, columnspan=3, sticky="ew", pady=(8, 0))
        self.video_row.columnconfigure(0, weight=1)
        self.video_entry = ttk.Entry(self.video_row, textvariable=self.video_path)
        self.video_entry.grid(row=0, column=0, sticky="ew")
        self.browse_button = ttk.Button(
            self.video_row,
            text="Browse...",
            command=self._browse_video,
        )
        self.browse_button.grid(row=0, column=1, padx=(8, 0))

        self.camera_row = ttk.Frame(source_frame)
        self.camera_row.grid(row=2, column=0, columnspan=3, sticky="ew", pady=(8, 0))
        ttk.Label(self.camera_row, text="Camera index:").pack(side="left")
        self.camera_combo = ttk.Combobox(
            self.camera_row,
            textvariable=self.camera_index,
            values=self._available_cameras(),
            state="readonly",
            width=8,
        )
        self.camera_combo.pack(side="left", padx=(8, 0))

        options = ttk.LabelFrame(container, text="Tracking options", padding=10)
        options.pack(fill="x", pady=5)
        ttk.Label(options, text="Target hoop side in the camera image:").grid(
            row=0, column=0, sticky="w"
        )
        side_frame = ttk.Frame(options)
        side_frame.grid(row=0, column=1, sticky="w", padx=8)
        self.basket_left_radio = ttk.Radiobutton(
            side_frame,
            text="Left",
            variable=self.basket_side,
            value="Left",
            command=self._invalidate_calibration,
        )
        self.basket_left_radio.pack(side="left")
        self.basket_right_radio = ttk.Radiobutton(
            side_frame,
            text="Right",
            variable=self.basket_side,
            value="Right",
            command=self._invalidate_calibration,
        )
        self.basket_right_radio.pack(side="left", padx=(8, 0))
        self.side_radios = (self.basket_left_radio, self.basket_right_radio)

        self.confidence_scale = ttk.Scale(
            options,
            from_=0.01,
            to=0.95,
            command=self._set_confidence,
        )
        self.confidence_scale.set(self.confidence)
        self.confidence_scale.grid(row=1, column=1, sticky="ew", padx=8)
        ttk.Label(options, text="Detection confidence:").grid(row=1, column=0, sticky="w")
        self.confidence_value = ttk.Label(options, text="0.10")
        self.confidence_value.grid(row=1, column=2, sticky="e")

        self.max_detections_scale = ttk.Scale(
            options,
            from_=1,
            to=20,
            command=self._set_max_detections,
        )
        self.max_detections_scale.set(self.max_detections)
        self.max_detections_scale.grid(row=2, column=1, sticky="ew", padx=8)
        ttk.Label(options, text="Maximum detections per frame:").grid(
            row=2, column=0, sticky="w"
        )
        self.max_detections_value = ttk.Label(options, text="5")
        self.max_detections_value.grid(row=2, column=2, sticky="e")
        options.columnconfigure(1, weight=1)

        calibration = ttk.LabelFrame(container, text="1. Calibrate the court", padding=10)
        calibration.pack(fill="x", pady=5)
        ttk.Label(
            calibration,
            text=(
                "Adjust markers 1–5 on the court landmarks and H on the target hoop "
                "in the preview, then confirm."
            ),
            wraplength=490,
        ).pack(anchor="w", pady=(0, 6))
        calibration_buttons = ttk.Frame(calibration)
        calibration_buttons.pack(fill="x")
        self.calibrate_button = ttk.Button(
            calibration_buttons,
            text="Calibrate / adjust markers",
            command=self._calibrate,
        )
        self.calibrate_button.pack(fill="x", pady=(0, 4))
        self.reset_markers_button = ttk.Button(
            calibration_buttons,
            text="Reset markers",
            command=self._reset_markers,
            state="disabled",
        )
        self.reset_markers_button.pack(fill="x", pady=(0, 4))
        self.cancel_calibration_button = ttk.Button(
            calibration_buttons,
            text="Cancel",
            command=self._cancel_calibration,
        )
        self.calibration_status = ttk.Label(calibration, text="Not calibrated")
        self.calibration_status.pack(anchor="w", pady=(6, 0))

        self.start_button = ttk.Button(
            container,
            text="Start tracking",
            command=self._start_tracking,
            state="disabled",
        )
        self.start_button.pack(fill="x", pady=(8, 4))
        self.stop_button = ttk.Button(
            container,
            text="Stop processing",
            command=self._stop_tracking,
            state="disabled",
        )
        self.stop_button.pack(fill="x", pady=4)
        self.loop_checkbox = ttk.Checkbutton(
            container,
            text="Loop video files during processing",
            variable=self.loop_video,
        )
        self.loop_checkbox.pack(anchor="w", pady=(4, 8))

        ttk.Label(container, textvariable=self.status, wraplength=500).pack(
            anchor="w", pady=(4, 6)
        )
        ttk.Label(container, text="Shot location diagnostics").pack(anchor="w")
        self.diagnostics = ttk.Treeview(
            container,
            columns=("attempt", "details"),
            show="headings",
            height=8,
        )
        self.diagnostics.heading("attempt", text="Attempt")
        self.diagnostics.heading("details", text="Location / chart result")
        self.diagnostics.column("attempt", width=75, stretch=False)
        self.diagnostics.column("details", width=430)
        self.diagnostics.pack(fill="both", expand=True, pady=(4, 0))

    @staticmethod
    def _available_cameras() -> list[str]:
        try:
            indices = _available_webcams()
        except cv2.error as error:
            print(f"Could not enumerate webcams: {error}")
            indices = []
        return [str(index) for index in indices]

    def _refresh_source_controls(self) -> None:
        is_video = self.source_type.get() == "Video"
        if is_video:
            self.camera_row.grid_remove()
            self.video_row.grid()
        else:
            self.video_row.grid_remove()
            self.camera_row.grid()
            if not self.camera_combo["values"]:
                self.camera_combo["values"] = self._available_cameras()
        self._invalidate_calibration()

    def _set_confidence(self, value: str) -> None:
        self.confidence = float(value)
        self.confidence_value.configure(text=f"{self.confidence:.2f}")

    def _set_max_detections(self, value: str) -> None:
        self.max_detections = max(1, round(float(value)))
        self.max_detections_value.configure(text=str(self.max_detections))

    def _browse_video(self) -> None:
        path = filedialog.askopenfilename(
            title="Choose a video",
            filetypes=[
                ("Video files", "*.mp4 *.mov *.avi *.mkv"),
                ("All files", "*.*"),
            ],
        )
        if path:
            self.video_path.set(path)
            self._invalidate_calibration()

    def _source_key(self) -> tuple[str, str, str]:
        if self.source_type.get() == "Video":
            source_value = str(Path(self.video_path.get()).resolve())
        else:
            source_value = self.camera_index.get()
        return self.source_type.get(), source_value, self.basket_side.get()

    def _invalidate_calibration(self) -> None:
        self.calibrating = False
        self.frame = None
        self.frame_size = None
        self.landmarks = None
        self.hoop_target_center = None
        self.calibration_source_key = None
        if hasattr(self, "calibration_status"):
            self.calibration_status.configure(text="Not calibrated")
        if hasattr(self, "start_button"):
            self.start_button.configure(state="disabled")
        if hasattr(self, "reset_markers_button"):
            self.reset_markers_button.configure(state="disabled")
        if hasattr(self, "cancel_calibration_button"):
            self.cancel_calibration_button.pack_forget()
        if hasattr(self, "calibrate_button"):
            self.calibrate_button.configure(
                text="Calibrate / adjust markers",
                state="normal",
            )
        if hasattr(self, "preview_label"):
            self._clear_preview("Choose a source and calibrate the court.")

    def _read_preview(self) -> tuple[np.ndarray, tuple[int, int]] | None:
        if self.source_type.get() == "Video":
            video = Path(self.video_path.get())
            if not video.is_file():
                messagebox.showerror("Video not selected", "Choose a valid video file first.")
                return None
            capture = cv2.VideoCapture(str(video))
        else:
            try:
                camera_index = int(self.camera_index.get())
            except ValueError:
                messagebox.showerror("Invalid camera", "Choose a valid camera index.")
                return None
            capture = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)

        try:
            if not capture.isOpened():
                messagebox.showerror(
                    "Source unavailable",
                    "Could not open the selected video source.",
                )
                return None
            ok, frame = (
                _read_frame_with_retries(capture)
                if self.source_type.get() == "Webcam"
                else capture.read()
            )
            if not ok or frame is None:
                messagebox.showerror(
                    "No video frame",
                    "Could not read a frame from the selected source.",
                )
                return None
        finally:
            capture.release()

        height, width = frame.shape[:2]
        scale = min(1.0, 1920 / width, 1080 / height)
        if scale < 1.0:
            frame = cv2.resize(
                frame,
                (round(width * scale), round(height * scale)),
                interpolation=cv2.INTER_AREA,
            )
        return frame, (frame.shape[1], frame.shape[0])

    def _default_markers(self, width: int, height: int) -> list[tuple[float, float]]:
        if self.basket_side.get() == "Left":
            baseline_x, arc_join_x, arc_top_x = 0.20, 0.34, 0.70
            rotation_direction = 1
            hoop_x = 0.20
        else:
            baseline_x, arc_join_x, arc_top_x = 0.80, 0.66, 0.30
            rotation_direction = -1
            hoop_x = 0.80
        positions = (
            (width * arc_join_x, height * 0.35),
            (width * arc_join_x, height * 0.65),
            (width * baseline_x, height * 0.35),
            (width * baseline_x, height * 0.65),
            (width * arc_top_x, height * 0.50),
        )
        rotated = [
            (
                width * (0.5 - rotation_direction * (y / height - 0.5)),
                height * (0.5 + rotation_direction * (x / width - 0.5)),
            )
            for x, y in positions
        ]
        return [*rotated, (width * hoop_x, height * 0.5)]

    def _calibration_frame(self) -> np.ndarray:
        assert self.frame is not None
        assert self.landmarks is not None
        assert self.hoop_target_center is not None
        height, width = self.frame.shape[:2]
        available_width = max(1, self.preview_label.winfo_width() - 20)
        available_height = max(1, self.preview_label.winfo_height() - 20)
        self.display_scale = min(1.0, available_width / width, available_height / height)
        display_width = max(1, round(width * self.display_scale))
        display_height = round(height * self.display_scale)
        self.calibration_display_offset = (
            (self.preview_label.winfo_width() - display_width) // 2,
            (self.preview_label.winfo_height() - display_height) // 2,
        )
        self.calibration_render_size = (
            self.preview_label.winfo_width(),
            self.preview_label.winfo_height(),
        )
        points = [
            tuple(np.asarray(point, dtype=np.float32) * self.display_scale)
            for point in self.landmarks
        ]
        points.append(
            tuple(
                np.asarray(self.hoop_target_center, dtype=np.float32)
                * self.display_scale
            )
        )
        background = cv2.resize(
            self.frame,
            (display_width, display_height),
            interpolation=cv2.INTER_AREA if self.display_scale < 1 else cv2.INTER_LINEAR,
        )
        background = _draw_calibration_guides(background, points[:5])
        colors = [
            tuple(reversed(bytes.fromhex(color[1:])))
            for color in LANDMARK_COLORS
        ]
        colors.append(
            tuple(reversed(bytes.fromhex(HOOP_TARGET_COLOR[1:])))
        )
        for index, (x, y) in enumerate(points):
            center = tuple(np.rint((x, y)).astype(int))
            cv2.circle(background, center, CALIBRATION_MARKER_RADIUS, colors[index], -1)
            cv2.circle(
                background,
                center,
                CALIBRATION_MARKER_RADIUS,
                (255, 255, 255),
                2,
            )
            label = str(index + 1) if index < 5 else "H"
            cv2.putText(
                background,
                label,
                (center[0] - 5, center[1] + 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 0),
                2,
                cv2.LINE_AA,
            )
        cv2.putText(
            background,
            "Drag markers; use Confirm, Reset, or Cancel in the control panel",
            (12, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        zoom_points = np.vstack(
            (
                self.landmarks,
                np.asarray(self.hoop_target_center, dtype=np.float32),
            )
        )
        zoom_index = min(self.zoom_marker_index, len(zoom_points) - 1)
        zoom_color = (
            LANDMARK_COLORS[zoom_index]
            if zoom_index < len(LANDMARK_COLORS)
            else HOOP_TARGET_COLOR
        )
        zoom = _marker_zoom_preview(
            self.frame,
            tuple(zoom_points[zoom_index]),
            zoom_color,
        )
        inset = cv2.resize(
            zoom,
            (ZOOM_INSET_SIZE, ZOOM_INSET_SIZE),
            interpolation=cv2.INTER_AREA,
        )
        panel_width = ZOOM_INSET_SIZE + 16
        panel_height = ZOOM_INSET_SIZE + 42
        panel_x = max(0, background.shape[1] - panel_width - 8)
        panel_y = 8
        cv2.rectangle(
            background,
            (panel_x, panel_y),
            (panel_x + panel_width, panel_y + panel_height),
            (20, 20, 20),
            -1,
        )
        marker_label = str(zoom_index + 1) if zoom_index < 5 else "H"
        cv2.putText(
            background,
            f"Marker zoom: {marker_label}",
            (panel_x + 8, panel_y + 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        inset_y = panel_y + 26
        background[
            inset_y : inset_y + ZOOM_INSET_SIZE,
            panel_x + 8 : panel_x + 8 + ZOOM_INSET_SIZE,
        ] = inset
        cv2.rectangle(
            background,
            (panel_x + 7, inset_y - 1),
            (panel_x + 9 + ZOOM_INSET_SIZE, inset_y + ZOOM_INSET_SIZE),
            (220, 220, 220),
            1,
        )
        return background

    def _show_calibration_preview(self) -> None:
        if not self.calibrating:
            return
        calibration_frame = self._calibration_frame()
        self.video_photo = ImageTk.PhotoImage(
            Image.fromarray(cv2.cvtColor(calibration_frame, cv2.COLOR_BGR2RGB))
        )
        self.preview_label.configure(image=self.video_photo, text="")

    @staticmethod
    def _set_panel_image(
        label: ttk.Label,
        frame: np.ndarray,
    ) -> ImageTk.PhotoImage:
        height, width = frame.shape[:2]
        available_width = max(1, label.winfo_width() - 16)
        available_height = max(1, label.winfo_height() - 16)
        scale = min(available_width / width, available_height / height)
        display_size = (
            max(1, round(width * scale)),
            max(1, round(height * scale)),
        )
        if display_size != (width, height):
            frame = cv2.resize(
                frame,
                display_size,
                interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR,
            )
        return ImageTk.PhotoImage(
            Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        )

    def _calibration_preview_resized(self, _event: Event) -> None:
        if (
            self.calibrating
            and self.preview_label.winfo_width() > 1
            and self.preview_label.winfo_height() > 1
            and self.calibration_render_size
            != (
                self.preview_label.winfo_width(),
                self.preview_label.winfo_height(),
            )
        ):
            self._show_calibration_preview()

    def _chart_preview_resized(self, event: Event) -> None:
        render_size = (event.width, event.height)
        if (
            self.run is None
            or min(render_size) <= 1
            or render_size == self.chart_render_size
        ):
            return
        with self.run.lock:
            chart_png = self.run.chart_png
        if chart_png is None:
            return
        chart = cv2.imdecode(np.frombuffer(chart_png, dtype=np.uint8), cv2.IMREAD_COLOR)
        if chart is not None:
            self.chart_photo = self._set_panel_image(self.chart_label, chart)
            self.chart_label.configure(image=self.chart_photo, text="")
            self.displayed_chart = chart_png
            self.chart_render_size = render_size

    def _calibration_mouse_down(self, event: Event) -> None:
        if (
            not self.calibrating
            or self.frame is None
            or self.landmarks is None
            or self.hoop_target_center is None
        ):
            return
        x = event.x - self.calibration_display_offset[0]
        y = event.y - self.calibration_display_offset[1]
        display_points = np.vstack(
            (
                self.landmarks,
                np.asarray(self.hoop_target_center, dtype=np.float32),
            )
        ) * self.display_scale
        distances = np.linalg.norm(display_points - np.asarray((x, y)), axis=1)
        index = int(np.argmin(distances))
        if distances[index] <= 2 * CALIBRATION_MARKER_RADIUS:
            self.marker_drag_index = index
            self.zoom_marker_index = index
            self._calibration_mouse_move(event)

    def _calibration_mouse_move(self, event: Event) -> None:
        if (
            not self.calibrating
            or self.marker_drag_index is None
            or self.frame is None
            or self.landmarks is None
        ):
            return
        height, width = self.frame.shape[:2]
        x = event.x - self.calibration_display_offset[0]
        y = event.y - self.calibration_display_offset[1]
        point = (
            np.clip(x / self.display_scale, 0, width - 1),
            np.clip(y / self.display_scale, 0, height - 1),
        )
        if self.marker_drag_index < 5:
            self.landmarks[self.marker_drag_index] = point
        else:
            self.hoop_target_center = tuple(np.rint(point).astype(int))
        self._show_calibration_preview()

    def _calibration_mouse_up(self, _event: Event) -> None:
        self.marker_drag_index = None

    def _calibrate(self) -> None:
        if self.calibrating:
            self._confirm_calibration()
            return

        source_key = self._source_key()
        previous_landmarks = self.landmarks
        previous_hoop = self.hoop_target_center
        previous_frame_size = self.frame_size
        previous_source_key = self.calibration_source_key
        preserve_markers = (
            self.calibration_source_key == source_key
            and previous_landmarks is not None
            and previous_hoop is not None
        )
        preview = self._read_preview()
        if preview is None:
            return
        self.calibration_backup = (
            previous_landmarks.copy() if previous_landmarks is not None else None,
            previous_hoop,
            previous_source_key,
        )
        self.frame, self.frame_size = preview
        if preserve_markers and previous_frame_size == self.frame_size:
            self.landmarks = previous_landmarks.copy()
            self.hoop_target_center = previous_hoop
        else:
            defaults = self._default_markers(*self.frame_size)
            self.landmarks = np.asarray(defaults[:5], dtype=np.float32)
            self.hoop_target_center = tuple(np.rint(defaults[5]).astype(int))
        self.marker_drag_index = None
        self.zoom_marker_index = 0
        self.calibrating = True
        self._set_controls_enabled(False)
        self.calibrate_button.configure(
            text="Confirm marker locations",
            state="normal",
        )
        self.reset_markers_button.configure(state="normal")
        self.cancel_calibration_button.pack(fill="x", pady=(0, 4))
        self.calibration_status.configure(text="Adjust markers in the preview")
        self.start_button.configure(state="disabled")
        self.status.set(
            "Drag markers 1–5 to the court landmarks and H to the hoop, then confirm."
        )
        self.root.update_idletasks()
        self._show_calibration_preview()

    def _confirm_calibration(self) -> None:
        self.calibration_source_key = self._source_key()
        self.calibrating = False
        self.marker_drag_index = None
        self.calibration_status.configure(text="Markers saved")
        self.calibrate_button.configure(
            text="Calibrate / adjust markers",
            state="normal",
        )
        self.reset_markers_button.configure(state="disabled")
        self.cancel_calibration_button.pack_forget()
        self._set_controls_enabled(True)
        self.start_button.configure(state="normal")
        self.status.set("Court calibration saved. Start tracking when ready.")
        self.calibration_backup = None
        self._clear_preview("Calibration complete. Start tracking when ready.")

    def _reset_markers(self) -> None:
        if not self.calibrating or self.frame_size is None:
            return
        defaults = self._default_markers(*self.frame_size)
        self.landmarks = np.asarray(defaults[:5], dtype=np.float32)
        self.hoop_target_center = tuple(np.rint(defaults[5]).astype(int))
        self.zoom_marker_index = 0
        self.marker_drag_index = None
        self._show_calibration_preview()

    def _cancel_calibration(self) -> None:
        if not self.calibrating:
            return
        if self.calibration_backup is not None:
            landmarks, hoop_center, source_key = self.calibration_backup
            self.landmarks = landmarks
            self.hoop_target_center = hoop_center
            self.calibration_source_key = source_key
        else:
            self.landmarks = None
            self.hoop_target_center = None
            self.calibration_source_key = None
        self.calibration_backup = None
        self.calibrating = False
        self.marker_drag_index = None
        self.calibration_status.configure(
            text="Markers saved" if self.calibration_source_key else "Not calibrated"
        )
        self.calibrate_button.configure(
            text="Calibrate / adjust markers",
            state="normal",
        )
        self.reset_markers_button.configure(state="disabled")
        self.cancel_calibration_button.pack_forget()
        self._set_controls_enabled(True)
        self.start_button.configure(
            state="normal" if self.calibration_source_key else "disabled"
        )
        self.status.set("Calibration cancelled.")
        self._clear_preview("Calibration cancelled.")

    def _start_tracking(self) -> None:
        if self.worker is not None and self.worker.is_alive():
            return
        if self.frame is None or self.landmarks is None or self.hoop_target_center is None:
            messagebox.showwarning("Calibrate first", "Calibrate the court before tracking.")
            return
        if self.calibration_source_key != self._source_key():
            messagebox.showwarning(
                "Calibration needs updating",
                "The source or basket side changed. Recalibrate before tracking.",
            )
            self._invalidate_calibration()
            return

        video_source = self.source_type.get() == "Video"
        source: str | int = (
            str(Path(self.video_path.get()).resolve())
            if video_source
            else int(self.camera_index.get())
        )
        if not MODEL_WEIGHTS_PATH.is_file():
            messagebox.showerror("Missing model", f"Model not found: {MODEL_WEIGHTS_PATH}")
            return
        if not POSE_MODEL_WEIGHTS_PATH.is_file():
            messagebox.showerror(
                "Missing model",
                f"Pose model not found: {POSE_MODEL_WEIGHTS_PATH}",
            )
            return

        self.start_button.configure(state="disabled")
        self.stop_button.configure(state="normal")
        self._set_controls_enabled(False)
        self.status.set("Loading YOLO models...")
        self.root.update_idletasks()
        try:
            if self.model is None:
                self.model = YOLO(str(MODEL_WEIGHTS_PATH))
            if self.pose_model is None:
                self.pose_model = YOLO(str(POSE_MODEL_WEIGHTS_PATH))
            if self.pose_model.task != "pose":
                raise ValueError(
                    f"Expected a pose model, got task {self.pose_model.task!r}."
                )
        except Exception as error:
            self._reset_controls_after_run()
            messagebox.showerror("Could not load models", f"{type(error).__name__}: {error}")
            return
        if self.model is None or self.pose_model is None:
            raise RuntimeError("Model loading completed without initialized models.")
        model = self.model
        pose_model = self.pose_model

        chart_path = PROJECT_DIR / (
            f"cv_shot_chart_{time.strftime('%Y%m%d_%H%M%S')}_"
            f"{time.time_ns() % 1_000_000:06d}.png"
        )
        run = ProcessingRun(
            chart_path=chart_path,
            source_type=self.source_type.get(),
            source_id=self.calibration_source_key[1],
            camera_index=int(self.camera_index.get()),
            basket_side=self.basket_side.get(),
            confidence=self.confidence,
            max_detections=self.max_detections,
            calibration_frame=self.frame.copy(),
            landmarks=self.landmarks.copy(),
            hoop_target_center=self.hoop_target_center,
        )
        self.run = run
        for item in self.diagnostics.get_children():
            self.diagnostics.delete(item)
        _persist_shot_chart(run, [])
        self.status.set("Starting...")
        self.worker = threading.Thread(
            target=self._processing_worker,
            args=(
                run,
                model,
                pose_model,
                source,
                video_source,
                self.frame_size,
                self.landmarks.copy(),
                self.hoop_target_center,
                self.confidence,
                self.max_detections,
                self.basket_side.get(),
                bool(self.loop_video.get()),
            ),
            daemon=True,
        )
        self.worker.start()

    def _processing_worker(
        self,
        run: ProcessingRun,
        model: YOLO,
        pose_model: YOLO,
        source: str | int,
        video_source: bool,
        source_frame_size: tuple[int, int],
        landmarks: np.ndarray,
        hoop_target_center: tuple[int, int],
        confidence: float,
        max_detections: int,
        basket_side: str,
        loop_video: bool,
    ) -> None:
        capture = None
        try:
            if video_source:
                capture = cv2.VideoCapture(source)
            else:
                capture = cv2.VideoCapture(source, cv2.CAP_DSHOW)
            if not capture.isOpened():
                raise RuntimeError("Could not open the selected video source.")
            with run.lock:
                run.status = "Running"
            process_capture(
                capture,
                model,
                pose_model,
                source_frame_size,
                landmarks,
                hoop_target_center,
                run,
                confidence,
                max_detections,
                basket_side,
                loop_video=loop_video and video_source,
                live_source=not video_source,
            )
            with run.lock:
                run.status = "Stopped" if run.stop_event.is_set() else "Completed"
        except Exception as error:
            with run.lock:
                run.status = "Failed"
                run.error = f"{type(error).__name__}: {error}"
        finally:
            if capture is not None:
                capture.release()

    def _set_controls_enabled(self, enabled: bool) -> None:
        state = "normal" if enabled else "disabled"
        for widget in (
            self.source_video_radio,
            self.source_webcam_radio,
            *self.side_radios,
            self.video_entry,
            self.browse_button,
            self.camera_combo,
            self.confidence_scale,
            self.max_detections_scale,
            self.calibrate_button,
            self.loop_checkbox,
        ):
            widget.configure(state=state)

    def _reset_controls_after_run(self) -> None:
        self.start_button.configure(state="normal" if self.landmarks is not None else "disabled")
        self.stop_button.configure(state="disabled")
        self._set_controls_enabled(True)

    def _stop_tracking(self) -> None:
        if self.run is not None:
            self.run.stop_event.set()
            self._clear_preview("Processing stopped.")
            self.stop_button.configure(state="disabled")
            self.status.set("Stopping after the current frame...")

    def _poll_processing(self) -> None:
        if self.run is not None:
            with self.run.lock:
                latest_frame = (
                    self.run.latest_frame
                    if self.run.latest_frame is not None
                    else None
                )
                chart_png = self.run.chart_png
                status = self.run.status
                stop_requested = self.run.stop_event.is_set()
                error = self.run.error
                warnings = list(self.run.warnings)
                diagnostics = list(self.run.shot_diagnostics)

            if stop_requested:
                self._clear_preview("Processing stopped.")
            elif status in ("Stopped", "Completed", "Failed"):
                self._clear_preview(f"Processing {status.lower()}.")
            elif (
                latest_frame is not None
                and latest_frame is not self.displayed_frame
            ):
                video = cv2.cvtColor(latest_frame, cv2.COLOR_RGB2BGR)
                self.video_photo = self._set_panel_image(
                    self.preview_label,
                    video,
                )
                self.preview_label.configure(image=self.video_photo, text="")
                self.displayed_frame = latest_frame

            if (
                chart_png is not None
                and chart_png != self.displayed_chart
                and not stop_requested
                and status not in ("Stopped", "Completed", "Failed")
            ):
                chart = cv2.imdecode(
                    np.frombuffer(chart_png, dtype=np.uint8),
                    cv2.IMREAD_COLOR,
                )
                if chart is not None:
                    self.chart_photo = self._set_panel_image(self.chart_label, chart)
                    self.chart_label.configure(image=self.chart_photo, text="")
                    self.displayed_chart = chart_png
                    self.chart_render_size = (
                        self.chart_label.winfo_width(),
                        self.chart_label.winfo_height(),
                    )

            current_count = len(self.diagnostics.get_children())
            for diagnostic in diagnostics[current_count:]:
                attempt, _, details = diagnostic.partition(": ")
                self.diagnostics.insert("", "end", values=(attempt, details))

            self.status.set(f"Processing status: {status}")
            if error:
                self.status.set(f"Processing failed: {error}")
                messagebox.showerror("Processing failed", error)
                self._finish_run()
            elif status in ("Stopped", "Completed", "Failed"):
                if warnings:
                    self.status.set(f"{status}. " + " ".join(warnings))
                else:
                    self.status.set(f"{status}. Chart saved to {self.run.chart_path}")
                self._finish_run()

        if self.closing and (self.worker is None or not self.worker.is_alive()):
            self._destroy()
            return
        self.root.after(30, self._poll_processing)

    def _finish_run(self) -> None:
        self._clear_preview(
            "Processing stopped."
            if self.run is not None and self.run.stop_event.is_set()
            else "Processing finished."
        )
        self.stop_button.configure(state="disabled")
        self._set_controls_enabled(True)
        self.start_button.configure(state="normal" if self.landmarks is not None else "disabled")
        self.run = None
        self.worker = None

    def _clear_preview(self, message: str) -> None:
        self.preview_label.configure(image="", text=message)
        self.chart_label.configure(image="", text=message)
        self.video_photo = None
        self.chart_photo = None
        self.displayed_frame = None
        self.displayed_chart = None
        self.chart_render_size = (0, 0)

    def _on_close(self) -> None:
        if self.worker is not None and self.worker.is_alive():
            self.closing = True
            if self.run is not None:
                self.run.stop_event.set()
            self.status.set("Waiting for the current frame to finish before closing...")
            return
        self._destroy()

    def _destroy(self) -> None:
        self.root.destroy()


def main() -> None:
    root = Tk()
    BasketballTrackerDesktop(root)
    root.mainloop()


if __name__ == "__main__":
    main()
