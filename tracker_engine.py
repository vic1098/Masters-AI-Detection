"""Per-frame YOLO, ball tracking, and shot-event processing pipeline."""
from __future__ import annotations

import time
from collections import deque

import cv2
import numpy as np
from ultralytics import YOLO

from court_geometry import CourtHomography
from shot_logic import (
    KalmanBallTracker,
    ShotAttemptGate,
    ShotReleaseDetector,
    _in_chart_bounds,
    _is_three_pointer,
    _select_ball_detection,
    _select_shooter_foot,
    box_center,
    detect_down,
    detect_up,
    in_hoop_region,
    score,
)
from tracker_config import (
    BALL_HISTORY_CONFIDENCE,
    BALL_NEAR_HOOP_HISTORY_CONFIDENCE,
    CAMERA_BACKEND,
    GREEN,
    HISTORY_LENGTH,
    INFERENCE_IMAGE_SIZE,
    MAX_BALL_JUMP_PX,
    ORANGE,
    PLAYBACK_FPS,
    POSE_IMAGE_SIZE,
    POSE_INFERENCE_FRAME_INTERVAL,
    POSE_KEYPOINT_CONFIDENCE,
    RED,
    RESULT_DISPLAY_FRAMES,
    SHOT_CHECK_INTERVAL,
    SHOT_TIMEOUT_FRAMES,
    TRAIL_BLUE,
    TRAIL_LENGTH,
    WHITE,
    YELLOW,
    Candidate,
    Detection,
    Pose,
    ProcessingRun,
    ShotStats,
)
from tracker_render import (
    _blur_faces,
    _draw_pose_detections,
    _draw_status,
    _label_above,
    _persist_shot_chart,
)

def _ball_class_ids(model: YOLO) -> set[int]:
    names = model.names
    named_classes = names.items() if isinstance(names, dict) else enumerate(names)
    ball_ids = set()
    for class_id, name in named_classes:
        normalized = str(name).strip().lower()
        if normalized in {"basketball", "ball"}:
            ball_ids.add(int(class_id))
    return ball_ids


class ShotTracker:
    """Detects shots, classifies them as 2PT/3PT and annotates each frame.

    Has no GUI dependencies: feed it frames with process_frame().
    """

    def __init__(self, run: ProcessingRun, model: YOLO, pose_model: YOLO) -> None:
        self.ball_ids = _ball_class_ids(model)
        if not self.ball_ids:
            raise ValueError(
                "The selected model must contain a basketball class. "
                f"Detected classes: {model.names}"
            )
        self.run = run
        self.model = model
        self.pose_model = pose_model
        self.detector_classes = sorted(self.ball_ids)
        self.court = CourtHomography(run.landmarks)
        self.kalman = KalmanBallTracker()
        self.release_detector = ShotReleaseDetector(run.shot_cooldown_frames)
        self.attempt_gate = ShotAttemptGate(run.shot_cooldown_frames)
        self.stats = ShotStats()

        self.ball_history: deque[Detection] = deque(maxlen=HISTORY_LENGTH)
        self.hoop_history: deque[Detection] = deque(maxlen=HISTORY_LENGTH)
        self.trail: deque[tuple[int, int] | None] = deque(maxlen=TRAIL_LENGTH)
        self.shot_chart: list[tuple[bool, tuple[int, int]]] = []
        self.frame_number = 0
        self.start_time = time.perf_counter()

        self.hoop_box = list(run.hoop_box)
        x1, y1, x2, y2 = self.hoop_box
        self.hoop = Detection(((x1 + x2) // 2, (y1 + y2) // 2), 0, x2 - x1, y2 - y1, 1.0)
        self.last_pose: Pose | None = None

        # Current attempt
        self.up = self.down = False
        self.up_frame = self.down_frame = 0
        self.shooter_foot: tuple[int, int] | None = None
        self.shot_points: int | None = None
        self.shot_location: tuple[int, int] | None = None
        self.shot_release_frame: int | None = None

        # On-screen Make/Miss message
        self.result_text = ""
        self.result_category: str | None = None
        self.result_color = WHITE
        self.result_remaining = 0

    def process_frame(self, frame: np.ndarray) -> np.ndarray:
        """Run detection and shot logic on one BGR frame; returns it annotated."""
        run = self.run
        self.frame_number += 1

        pose = None
        overlays = run.show_bounding_boxes or run.show_keypoints or run.show_confidence
        if run.blur_faces or (overlays and self.frame_number % POSE_INFERENCE_FRAME_INTERVAL == 0):
            pose = self._run_pose(frame)
        if run.blur_faces:
            _blur_faces(frame, pose)  # the detector and the display both see blurred faces

        ball = self._detect(frame)
        hoop_box = self._update_hoop()
        tracked_ball = self.kalman.update(ball.center if ball else None)
        self._record_ball(ball)
        self._track_release(frame, tracked_ball, hoop_box, pose)
        self._update_up_down()
        if (
            self.frame_number % SHOT_CHECK_INTERVAL == 0
            and self.up
            and self.down
            and self.up_frame < self.down_frame
        ):
            self._count_attempt()

        self._annotate(frame, hoop_box, ball, tracked_ball)
        return frame

    def warnings(self) -> list[str]:
        warnings = []
        if self.stats.total_attempts == 0:
            warnings.append("No shot attempts were detected in the processed frames.")
        unclassified_makes = self.stats.makes["Unclassified"]
        if unclassified_makes:
            warnings.append(
                f"{unclassified_makes} make(s) were detected but could not be classified "
                "as 2PT or 3PT, so they were not added to the score."
            )
        return warnings

    # -- detection --------------------------------------------------------- #

    def _run_pose(self, frame: np.ndarray) -> Pose:
        result = self.pose_model(
            frame, conf=POSE_KEYPOINT_CONFIDENCE, imgsz=POSE_IMAGE_SIZE, verbose=False
        )[0]
        self.last_pose = Pose.from_result(result)
        return self.last_pose

    def _detect(self, frame: np.ndarray) -> Candidate | None:
        result = self.model(
            frame,
            conf=self.run.confidence,
            max_det=self.run.max_detections,
            classes=self.detector_classes,
            imgsz=INFERENCE_IMAGE_SIZE,
            verbose=False,
        )[0]
        balls = []
        boxes = result.boxes
        for coords, conf, class_id in zip(boxes.xyxy.tolist(), boxes.conf.tolist(), boxes.cls.tolist()):
            candidate = Candidate(box_center(coords), float(conf), [int(v) for v in coords])
            if int(class_id) in self.ball_ids:
                balls.append(candidate)
        ball = _select_ball_detection(balls, self.kalman.predicted_center(), MAX_BALL_JUMP_PX)
        return ball

    def _update_hoop(self) -> list[int]:
        """Use the hoop box calibrated for this fixed camera."""
        self.hoop_history.append(self.hoop._replace(frame=self.frame_number))
        return self.hoop_box

    def _record_ball(self, ball: Candidate | None) -> None:
        if ball is None:
            return
        latest_hoop = self.hoop_history[-1] if self.hoop_history else None
        if ball.conf >= BALL_HISTORY_CONFIDENCE or (
            ball.conf >= BALL_NEAR_HOOP_HISTORY_CONFIDENCE and in_hoop_region(ball.center, latest_hoop)
        ):
            self.ball_history.append(Detection(ball.center, self.frame_number, 0, 0, ball.conf))

    # -- shot logic -------------------------------------------------------- #

    def _track_release(
        self,
        frame: np.ndarray,
        tracked_ball: tuple[int, int] | None,
        hoop_box: list[int],
        pose: Pose | None,
    ) -> None:
        """Find the shooter's feet at release, and classify the shot when the arc is confirmed."""
        detector = self.release_detector
        if tracked_ball is None:
            detector.update(None, hoop_box)
            self.shooter_foot = None
            return

        if (
            pose is None
            and self.shooter_foot is None
            and detector.wants_pose(tracked_ball[1], self.frame_number)
        ):
            pose = self._run_pose(frame)

        was_tracking_arc = detector.going_up
        release_point = detector.update(tracked_ball, hoop_box)
        if was_tracking_arc and not detector.going_up and release_point is None:
            self.shooter_foot = None  # arc rejected
        release_target = release_point if release_point is not None else detector.release_point
        if release_target is not None and self.shooter_foot is None and pose is not None:
            self.shooter_foot = _select_shooter_foot(pose, release_target)

        if release_point is not None:
            self.shot_release_frame = self.frame_number
            if self.shooter_foot is not None:
                self.shot_location = self.court.to_court(self.shooter_foot)
                self.shot_points = 3 if _is_three_pointer(self.shot_location) else 2
            else:
                self.shot_location = None
                self.shot_points = None

    def _update_up_down(self) -> None:
        if not (self.ball_history and self.hoop_history):
            return
        if (
            self.shot_release_frame is not None
            and self.frame_number - self.shot_release_frame > SHOT_TIMEOUT_FRAMES
        ):
            self._clear_attempt_state()
            return
        ball, hoop = self.ball_history[-1], self.hoop_history[-1]
        if not self.up:
            self.up = detect_up(ball, hoop)
            if self.up:
                self.up_frame = ball.frame
        elif not self.down:
            self.down = detect_down(ball, hoop)
            if self.down:
                self.down_frame = ball.frame
            elif self.frame_number - self.up_frame > SHOT_TIMEOUT_FRAMES:
                self._clear_attempt_state()

    def _count_attempt(self) -> None:
        if self.shot_release_frame is None or not self.attempt_gate.accept(self.frame_number):
            self._clear_attempt_state()
            return

        category = ShotStats.category_for(self.shot_points)
        made = score(self.ball_history, self.hoop_history[-1])
        self.stats.record(category, made)

        in_bounds = _in_chart_bounds(self.shot_location)
        if self.shooter_foot is None:
            decision = "not charted: shooter foot unavailable"
        elif self.shot_points is None:
            decision = "not charted: unclassified"
        elif not in_bounds:
            decision = "not charted: outside court bounds"
        else:
            decision = "charted"
            self.shot_chart.append((made, self.shot_location))

        foot = self.shooter_foot
        foot_text = "unavailable" if foot is None else f"image px ({foot[0]}, {foot[1]})"
        location = self.shot_location
        location_text = "unavailable" if location is None else f"({location[0]}, {location[1]})"
        details = (
            f"{category} | shooter foot {foot_text} | court px {location_text} | "
            f"within bounds: {'yes' if in_bounds else 'no'} | {decision}"
        )
        with self.run.lock:
            self.run.shot_diagnostics.append((f"Attempt {self.stats.total_attempts}", details))

        if made:
            self.result_text, self.result_color = "Make", GREEN
        else:
            self.result_text, self.result_color = "Miss", RED
        self.result_category = category
        self.result_remaining = RESULT_DISPLAY_FRAMES
        _persist_shot_chart(self.run, self.shot_chart, self.stats.chart_counts())

        self._clear_attempt_state()

    def _clear_attempt_state(self) -> None:
        self.up = self.down = False
        self.up_frame = self.down_frame = 0
        self.shot_points = None
        self.shot_location = None
        self.shooter_foot = None
        self.shot_release_frame = None

    # -- drawing ----------------------------------------------------------- #

    def _annotate(
        self,
        frame: np.ndarray,
        hoop_box: list[int],
        ball: Candidate | None,
        tracked_ball: tuple[int, int] | None,
    ) -> None:
        run = self.run
        cv2.polylines(frame, self.court.camera_lines, False, GREEN, 2)
        cv2.rectangle(frame, tuple(hoop_box[:2]), tuple(hoop_box[2:]), YELLOW, 2)

        self.trail.append(tracked_ball)
        elapsed = time.perf_counter() - self.start_time
        fps = self.frame_number / elapsed if elapsed > 0 else 0.0
        if self.result_remaining > 0:
            self.result_remaining -= 1
        else:
            self.result_text = ""

        if run.show_bounding_boxes:
            if ball is not None:
                cv2.rectangle(frame, tuple(ball.box[:2]), tuple(ball.box[2:]), ORANGE, 2)
        if run.show_confidence:
            if ball is not None:
                _label_above(frame, f"Ball {ball.conf:.2f}", ball.box, ORANGE)
        _draw_pose_detections(
            frame, self.last_pose, run.show_bounding_boxes, run.show_keypoints, run.show_confidence
        )

        if ball is not None:
            cv2.circle(frame, ball.center, 8, ORANGE, 2)
        if self.shooter_foot is not None:
            cv2.circle(frame, self.shooter_foot, 7, GREEN, -1)
        trail = list(self.trail)
        for previous, current in zip(trail, trail[1:]):
            if previous is not None and current is not None:
                cv2.line(frame, previous, current, TRAIL_BLUE, 2)
        _draw_status(frame, self.stats, self.result_text, self.result_category, self.result_color, fps)


# --------------------------------------------------------------------------- #
# Video sources
# --------------------------------------------------------------------------- #


def _open_camera(index: int) -> cv2.VideoCapture:
    return cv2.VideoCapture(index, CAMERA_BACKEND)


def _available_webcams(max_index: int = 9) -> list[int]:
    found = []
    for index in range(max_index + 1):
        capture = _open_camera(index)
        try:
            if capture.isOpened() and capture.read()[0]:
                found.append(index)
        finally:
            capture.release()
    return found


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


def _next_frame(capture: cv2.VideoCapture, loop_video: bool, live_source: bool) -> np.ndarray | None:
    """Next frame, retrying webcams and rewinding looped videos. None means stop."""
    ok, frame = capture.read()
    if ok and frame is not None:
        return frame
    if live_source:
        ok, frame = _read_frame_with_retries(capture, attempts=5, retry_delay=0.05)
        if not ok:
            raise RuntimeError("The webcam stopped returning frames after repeated retries.")
        return frame
    if loop_video and capture.set(cv2.CAP_PROP_POS_FRAMES, 0):
        ok, frame = capture.read()
        if ok and frame is not None:
            return frame
    return None


def _pace_playback_frame(frame_started: float) -> None:
    if PLAYBACK_FPS <= 0:
        return
    remaining = 1.0 / PLAYBACK_FPS - (time.perf_counter() - frame_started)
    if remaining > 0:
        time.sleep(remaining)


def run_capture(capture: cv2.VideoCapture, tracker: ShotTracker, run: ProcessingRun) -> None:
    live_source = not run.video_source
    loop_video = run.loop_video and run.video_source
    ok, first_frame = _read_frame_with_retries(capture) if live_source else capture.read()
    if not ok or first_frame is None:
        raise ValueError("Could not read a frame from the selected source.")
    if not live_source:
        capture.set(cv2.CAP_PROP_POS_FRAMES, 0)

    while capture.isOpened() and not run.stop_event.is_set():
        frame_started = time.perf_counter()
        frame = _next_frame(capture, loop_video, live_source)
        if frame is None:
            break
        if (frame.shape[1], frame.shape[0]) != run.frame_size:
            frame = cv2.resize(frame, run.frame_size, interpolation=cv2.INTER_AREA)
        annotated = tracker.process_frame(frame)
        with run.lock:
            run.latest_frame = annotated
        _pace_playback_frame(frame_started)

    with run.lock:
        run.warnings = tracker.warnings()


