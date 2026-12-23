"""Shared court geometry, application settings, and runtime data types."""
from __future__ import annotations

import math
import sys
import threading
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np

# --------------------------------------------------------------------------- #
# 1. Constants and court geometry
# --------------------------------------------------------------------------- #

PROJECT_DIR = Path(__file__).resolve().parent
MODEL_WEIGHTS_PATH = PROJECT_DIR / "hoopAndBallAI.pt"
POSE_MODEL_WEIGHTS_PATH = PROJECT_DIR / "yolo11n-pose.pt"

# DirectShow opens webcams quickly on Windows but does not exist elsewhere.
CAMERA_BACKEND = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY

# Processing
HISTORY_LENGTH = 120
TRAIL_LENGTH = 30
RESULT_DISPLAY_FRAMES = 45
PLAYBACK_FPS = 60.0
INFERENCE_IMAGE_SIZE = 1280
POSE_IMAGE_SIZE = 640
POSE_KEYPOINT_CONFIDENCE = 0.25
POSE_INFERENCE_FRAME_INTERVAL = 2
MAX_SHOOTER_WRIST_DISTANCE_RATIO = 0.75
BALL_HISTORY_CONFIDENCE = 0.10
BALL_NEAR_HOOP_HISTORY_CONFIDENCE = 0.05
MAX_BALL_JUMP_PX = 200
MAX_BALL_LOST_FRAMES = 10
SHOT_CHECK_INTERVAL = 10
SHOT_COOLDOWN_DEFAULT_FRAMES = 45
# If the ball goes "up" past the rim but is never seen coming down, forget the
# attempt after this many frames so detection does not stay stuck.
SHOT_TIMEOUT_FRAMES = 90
RIM_REBOUND_ZONE_PX = 10

# Calibration UI
CALIBRATION_MARKER_RADIUS = 12
HOOP_BOX_HANDLE_RADIUS = 8
MIN_HOOP_BOX_SIZE = 8
ZOOM_INSET_SIZE = 164
ZOOM_CROP_RADIUS = 45
MAX_PREVIEW_SIZE = (1920, 1080)

# Court geometry, in court pixels. Calibrated image points map to this canonical
# orientation, regardless of which side of the camera image contains the hoop.
COURT_WIDTH = 1000.0
COURT_HEIGHT = 940.0
FEET_TO_PX = COURT_WIDTH / 50.0
BASKET_X = 105.0
BASKET_Y = COURT_HEIGHT / 2
BASKET_PX = (BASKET_X, BASKET_Y)
THREE_POINT_RADIUS_PX = 23.75 * FEET_TO_PX
THREE_POINT_CORNER_Y_PX = 22.0 * FEET_TO_PX
THREE_POINT_ARC_JOIN_X_PX = math.sqrt(
    THREE_POINT_RADIUS_PX**2 - THREE_POINT_CORNER_Y_PX**2
)

# Court positions of calibration markers 1-5, in the order the user places them:
#   1     top of the three-point arc
#   2, 3  where the arc meets the corner-three lines
#   4, 5  where the corner-three lines meet the baseline (4 below 2, 5 below 3)
COURT_LANDMARKS = np.float32(
    [
        (BASKET_X + THREE_POINT_RADIUS_PX, BASKET_Y),
        (BASKET_X + THREE_POINT_ARC_JOIN_X_PX, BASKET_Y - THREE_POINT_CORNER_Y_PX),
        (BASKET_X + THREE_POINT_ARC_JOIN_X_PX, BASKET_Y + THREE_POINT_CORNER_Y_PX),
        (0.0, BASKET_Y - THREE_POINT_CORNER_Y_PX),
        (0.0, BASKET_Y + THREE_POINT_CORNER_Y_PX),
    ]
)
# Marker indices to join, in order, to trace the line baseline -> arc -> baseline.
LANDMARK_PATH = [3, 1, 0, 2, 4]


def _three_point_line(samples: int = 81) -> tuple[np.ndarray, ...]:
    """The three-point line in court pixels: the arc plus the two corner lines."""
    join_angle = math.asin(THREE_POINT_CORNER_Y_PX / THREE_POINT_RADIUS_PX)
    angles = np.linspace(-join_angle, join_angle, samples)
    arc = np.column_stack(
        (
            BASKET_X + THREE_POINT_RADIUS_PX * np.cos(angles),
            BASKET_Y + THREE_POINT_RADIUS_PX * np.sin(angles),
        )
    ).astype(np.float32)
    corners = tuple(
        np.float32(
            [
                (0.0, BASKET_Y + side * THREE_POINT_CORNER_Y_PX),
                (BASKET_X + THREE_POINT_ARC_JOIN_X_PX, BASKET_Y + side * THREE_POINT_CORNER_Y_PX),
            ]
        )
        for side in (-1, 1)
    )
    return (arc, *corners)


THREE_POINT_LINE = _three_point_line()

# Colours (BGR)
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
GREEN = (0, 255, 0)
RED = (0, 0, 255)
ORANGE = (0, 165, 255)
YELLOW = (0, 255, 255)
TRAIL_BLUE = (255, 165, 0)
PERSON_GREEN = (80, 220, 80)
SKELETON_BLUE = (255, 180, 40)
KEYPOINT_YELLOW = (40, 220, 255)
CHART_LINE = (35, 35, 35)
CHART_MAKE = (30, 150, 30)
CHART_MISS = (30, 30, 210)
MARKER_COLORS = (
    (10, 159, 255),
    (88, 209, 48),
    (255, 210, 100),
    (95, 55, 255),
    (255, 132, 162),
)
MARKER_LABELS = ("1", "2", "3", "4", "5")

POSE_SKELETON = (
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16), (0, 1), (0, 2), (1, 3), (2, 4),
)
LEFT_WRIST, RIGHT_WRIST, LEFT_ANKLE, RIGHT_ANKLE = 9, 10, 15, 16

SHOT_CATEGORIES = ("2PT", "3PT", "Unclassified")
FINISHED_STATUSES = ("Stopped", "Completed", "Failed")


# --------------------------------------------------------------------------- #
# 2. Data types
# --------------------------------------------------------------------------- #


class Candidate(NamedTuple):
    """A single YOLO detection for this frame."""

    center: tuple[int, int]
    conf: float
    box: list[int]


class Detection(NamedTuple):
    """A detection kept in the ball or hoop history."""

    center: tuple[int, int]
    frame: int
    w: int
    h: int
    conf: float


@dataclass(frozen=True)
class Pose:
    """Pose model output as NumPy arrays, converted and validated once per frame."""

    keypoints: np.ndarray  # (people, 17, 3): x, y, confidence
    boxes: np.ndarray  # (people, 4): x1, y1, x2, y2
    scores: np.ndarray  # (people,)

    @classmethod
    def from_result(cls, result) -> Pose:
        if result is None or result.boxes is None or len(result.boxes) == 0 or result.keypoints is None:
            return cls(np.zeros((0, 17, 3), np.float32), np.zeros((0, 4), np.float32), np.zeros(0, np.float32))
        keypoints = result.keypoints.data.cpu().numpy()
        boxes = result.boxes.xyxy.cpu().numpy()
        if keypoints.ndim != 3 or keypoints.shape[1] < 17 or keypoints.shape[2] < 3:
            raise ValueError("Pose keypoints must have shape (people, 17, 3) or larger.")
        if boxes.ndim != 2 or boxes.shape[1] < 4:
            raise ValueError("Pose person boxes must have shape (people, 4) or larger.")
        if len(keypoints) != len(boxes):
            raise ValueError("Pose keypoints and person boxes must have matching counts.")
        return cls(keypoints, boxes, result.boxes.conf.cpu().numpy())


@dataclass
class ShotStats:
    makes: Counter = field(default_factory=Counter)
    attempts: Counter = field(default_factory=Counter)

    @staticmethod
    def category_for(points: int | None) -> str:
        return f"{points}PT" if points in (2, 3) else "Unclassified"

    def record(self, category: str, made: bool) -> None:
        self.attempts[category] += 1
        self.makes[category] += int(made)

    @property
    def total_attempts(self) -> int:
        return sum(self.attempts.values())

    @property
    def score(self) -> int:
        return 2 * self.makes["2PT"] + 3 * self.makes["3PT"]

    def chart_counts(self) -> dict[str, tuple[int, int]]:
        """Makes and misses per category."""
        return {c: (self.makes[c], self.attempts[c] - self.makes[c]) for c in SHOT_CATEGORIES}


@dataclass
class ProcessingRun:
    """Everything the worker thread needs, plus the results it shares with the UI."""

    chart_path: Path
    source: str | int
    video_source: bool
    loop_video: bool
    frame_size: tuple[int, int]
    confidence: float
    max_detections: int
    shot_cooldown_frames: int
    blur_faces: bool
    show_bounding_boxes: bool
    show_keypoints: bool
    show_confidence: bool
    landmarks: np.ndarray
    hoop_box: tuple[int, int, int, int]
    stop_event: threading.Event = field(default_factory=threading.Event)
    lock: threading.Lock = field(default_factory=threading.Lock)
    # Shared with the UI (guarded by lock)
    latest_frame: np.ndarray | None = None  # BGR
    chart_image: np.ndarray | None = None  # BGR
    chart_version: int = 0
    status: str = "Starting"
    error: str | None = None
    warnings: list[str] = field(default_factory=list)
    shot_diagnostics: list[tuple[str, str]] = field(default_factory=list)


