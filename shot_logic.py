"""Ball trajectory, shot-release, and attempt-classification logic."""
from __future__ import annotations

import math
from typing import Sequence

import cv2
import numpy as np

from tracker_config import (
    BASKET_PX,
    BASKET_X,
    BASKET_Y,
    COURT_HEIGHT,
    COURT_WIDTH,
    LEFT_ANKLE,
    LEFT_WRIST,
    MAX_BALL_LOST_FRAMES,
    MAX_SHOOTER_WRIST_DISTANCE_RATIO,
    POSE_INFERENCE_FRAME_INTERVAL,
    POSE_KEYPOINT_CONFIDENCE,
    RIGHT_ANKLE,
    RIGHT_WRIST,
    RIM_REBOUND_ZONE_PX,
    SHOT_COOLDOWN_DEFAULT_FRAMES,
    THREE_POINT_ARC_JOIN_X_PX,
    THREE_POINT_CORNER_Y_PX,
    THREE_POINT_RADIUS_PX,
    Candidate,
    Detection,
    Pose,
)

def score(ball_history: Sequence[Detection], hoop: Detection) -> bool:
    """Was the shot a make? Interpolates the ball's path where it crosses rim height."""
    rim_y = hoop.center[1] - 0.5 * hoop.h
    balls = list(ball_history)
    # Latest ball position above the rim, and the position after it (at or below the rim).
    for i in range(len(balls) - 1, -1, -1):
        if balls[i].center[1] < rim_y:
            break
    else:
        return False
    if i + 1 >= len(balls):
        return False
    (x1, y1), (x2, y2) = balls[i].center, balls[i + 1].center
    # y2 >= rim_y > y1, so y2 != y1. Unlike a polyfit of y on x, this also
    # handles a ball dropping straight down (x1 == x2).
    predicted_x = x1 + (rim_y - y1) * (x2 - x1) / (y2 - y1)
    half_rim = 0.4 * hoop.w + RIM_REBOUND_ZONE_PX
    return hoop.center[0] - half_rim < predicted_x < hoop.center[0] + half_rim


def detect_down(ball: Detection, hoop: Detection) -> bool:
    return ball.center[1] > hoop.center[1] + 0.5 * hoop.h


def detect_up(ball: Detection, hoop: Detection) -> bool:
    (bx, by), (hx, hy) = ball.center, hoop.center
    return (
        hx - 4 * hoop.w < bx < hx + 4 * hoop.w
        and hy - 2 * hoop.h < by < hy - 0.5 * hoop.h
    )


def in_hoop_region(center: tuple[int, int], hoop: Detection | None) -> bool:
    if hoop is None:
        return False
    (x, y), (hx, hy) = center, hoop.center
    return hx - hoop.w < x < hx + hoop.w and hy - hoop.h < y < hy + 0.5 * hoop.h


def _is_three_pointer(court_point: tuple[float, float]) -> bool:
    """court_point is in canonical court pixels (basket on the left)."""
    x, y = court_point
    if x - BASKET_X >= THREE_POINT_ARC_JOIN_X_PX:
        return math.dist(court_point, BASKET_PX) > THREE_POINT_RADIUS_PX
    return abs(y - BASKET_Y) > THREE_POINT_CORNER_Y_PX


def _in_chart_bounds(point: tuple[int, int] | None) -> bool:
    return point is not None and 0 <= point[0] <= COURT_WIDTH and 0 <= point[1] <= COURT_HEIGHT


def box_center(box: Sequence[float]) -> tuple[int, int]:
    x1, y1, x2, y2 = box
    return int((x1 + x2) / 2), int((y1 + y2) / 2)


def _select_ball_detection(
    candidates: list[Candidate],
    predicted_center: tuple[int, int] | None,
    max_distance: float,
) -> Candidate | None:
    """Nearest ball to the Kalman prediction, or the most confident ball if not tracking."""
    if not candidates:
        return None
    if predicted_center is None:
        return max(candidates, key=lambda c: c.conf)
    best = min(candidates, key=lambda c: (math.dist(c.center, predicted_center), -c.conf))
    return best if math.dist(best.center, predicted_center) < max_distance else None


def _select_shooter_foot(pose: Pose, release_point: tuple[int, int]) -> tuple[int, int] | None:
    """Ankle midpoint of the person whose wrist is closest to the release point."""
    release = np.asarray(release_point, dtype=np.float32)
    best: tuple[float, tuple[int, int]] | None = None
    for keypoints, box in zip(pose.keypoints, pose.boxes):
        person_height = float(box[3] - box[1])
        if person_height <= 0:
            continue
        wrists = keypoints[[LEFT_WRIST, RIGHT_WRIST]]
        wrists = wrists[wrists[:, 2] >= POSE_KEYPOINT_CONFIDENCE]
        if len(wrists) == 0:
            continue
        distance = float(np.min(np.linalg.norm(wrists[:, :2] - release, axis=1))) / person_height
        if distance > MAX_SHOOTER_WRIST_DISTANCE_RATIO:
            continue
        ankles = keypoints[[LEFT_ANKLE, RIGHT_ANKLE]]
        ankles = ankles[ankles[:, 2] >= POSE_KEYPOINT_CONFIDENCE]
        if len(ankles) == 0:
            continue
        if best is None or distance < best[0]:
            foot = ankles[:, :2].mean(axis=0)
            best = (distance, (int(foot[0]), int(foot[1])))
    return None if best is None else best[1]


class ShotReleaseDetector:
    """Finds the point where the ball left the shooter's hands, once its arc peaks."""

    MIN_ARC_HEIGHT = 80
    MIN_UP_FRAMES = 8
    MOTION_THRESHOLD = 2

    def __init__(self, cooldown_frames: int = SHOT_COOLDOWN_DEFAULT_FRAMES) -> None:
        if cooldown_frames < 1:
            raise ValueError("Shot cooldown must be at least one frame.")
        self.cooldown_frames = cooldown_frames
        self.cooldown = 0
        self.prev: tuple[int, int] | None = None
        self._reset_attempt()

    def wants_pose(self, ball_y: int, frame_number: int) -> bool:
        """Should pose run this frame, to find who is shooting?"""
        if self.cooldown > 0:
            return False
        if not self.going_up:
            return self.prev is not None and self.prev[1] - ball_y >= self.MOTION_THRESHOLD
        return not self.has_peaked and frame_number % POSE_INFERENCE_FRAME_INTERVAL == 0

    def update(
        self,
        ball: tuple[int, int] | None,
        hoop_box: list[int] | None = None,
    ) -> tuple[int, int] | None:
        """Returns the release point on the frame a valid shot arc is confirmed."""
        if self.cooldown > 0:
            self.cooldown -= 1
            self.prev = ball
            self._reset_attempt()
            return None
        if ball is None:
            self._reset_attempt()
            return None
        prev, self.prev = self.prev, ball
        if prev is None:
            return None

        ball_y = ball[1]
        delta_y = prev[1] - ball_y
        if delta_y >= self.MOTION_THRESHOLD:
            if not self.going_up:
                self.going_up = True
                self.start_y = prev[1]
                self.release_point = (int(prev[0]), int(prev[1]))
                self.peak_y = ball_y
            self.up_frames += 1
            self.peak_y = min(self.peak_y, ball_y)
        elif delta_y < -self.MOTION_THRESHOLD and self.going_up:
            self.has_peaked = True

        if not (self.going_up and self.has_peaked):
            return None
        rim_y = hoop_box[1] if hoop_box is not None else None
        valid = (
            self.start_y - self.peak_y >= self.MIN_ARC_HEIGHT
            and self.up_frames >= self.MIN_UP_FRAMES
            and (rim_y is None or self.peak_y <= rim_y)
        )
        release = self.release_point if valid else None
        self._reset_attempt()
        if valid:
            self.cooldown = self.cooldown_frames
        return release

    def reset(self) -> None:
        self._reset_attempt()
        self.cooldown = 0

    def _reset_attempt(self) -> None:
        self.going_up = False
        self.has_peaked = False
        self.release_point: tuple[int, int] | None = None
        self.start_y: int | None = None
        self.peak_y: int | None = None
        self.up_frames = 0


class ShotAttemptGate:
    """Allow at most one registered shot in each configured frame interval."""

    def __init__(self, cooldown_frames: int) -> None:
        if cooldown_frames < 1:
            raise ValueError("Shot cooldown must be at least one frame.")
        self.cooldown_frames = cooldown_frames
        self.last_accepted_frame: int | None = None

    def accept(self, frame_number: int) -> bool:
        if (
            self.last_accepted_frame is not None
            and frame_number - self.last_accepted_frame < self.cooldown_frames
        ):
            return False
        self.last_accepted_frame = frame_number
        return True


class KalmanBallTracker:
    """Constant-velocity Kalman filter that coasts through short detection gaps."""

    def __init__(self) -> None:
        self.kalman = cv2.KalmanFilter(4, 2)
        self.kalman.transitionMatrix = np.float32(
            [[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]]
        )
        self.kalman.measurementMatrix = np.float32([[1, 0, 0, 0], [0, 1, 0, 0]])
        self.kalman.processNoiseCov = np.eye(4, dtype=np.float32) * 0.03
        self.kalman.measurementNoiseCov = np.eye(2, dtype=np.float32)
        self.kalman.errorCovPost = np.eye(4, dtype=np.float32)
        self.initialized = False
        self.lost_for = 0

    def predicted_center(self) -> tuple[int, int] | None:
        if not self.initialized:
            return None
        state = self.kalman.statePost if self.lost_for == 0 else self.kalman.statePre
        return int(state[0, 0] + state[2, 0]), int(state[1, 0] + state[3, 0])

    def update(self, detected: tuple[int, int] | None) -> tuple[int, int] | None:
        # Detections further than MAX_BALL_JUMP_PX from the prediction were
        # already rejected by _select_ball_detection, so no gating is needed here.
        if detected is None:
            if not self.initialized:
                return None
            self.lost_for += 1
            if self.lost_for > MAX_BALL_LOST_FRAMES:
                self.initialized = False
                return None
            prediction = self.kalman.predict()
            return int(prediction[0, 0]), int(prediction[1, 0])
        if not self.initialized:
            state = np.float32([[detected[0]], [detected[1]], [0], [0]])
            self.kalman.statePre = state
            self.kalman.statePost = state.copy()
            self.initialized = True
            self.lost_for = 0
            return detected
        self.kalman.predict()
        corrected = self.kalman.correct(np.float32([[detected[0]], [detected[1]]]))
        self.lost_for = 0
        return int(corrected[0, 0]), int(corrected[1, 0])


