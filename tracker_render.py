"""Video overlays, calibration previews, and shot-chart rendering."""
from __future__ import annotations

from functools import lru_cache
from typing import Sequence

import cv2
import numpy as np

from court_geometry import _fit_homography, _project_lines
from tracker_config import (
    BASKET_PX,
    BASKET_X,
    BASKET_Y,
    BLACK,
    CALIBRATION_MARKER_RADIUS,
    CHART_LINE,
    CHART_MAKE,
    CHART_MISS,
    COURT_HEIGHT,
    COURT_WIDTH,
    FEET_TO_PX,
    GREEN,
    HOOP_BOX_HANDLE_RADIUS,
    KEYPOINT_YELLOW,
    LANDMARK_PATH,
    MARKER_COLORS,
    MARKER_LABELS,
    MIN_HOOP_BOX_SIZE,
    PERSON_GREEN,
    POSE_KEYPOINT_CONFIDENCE,
    POSE_SKELETON,
    SKELETON_BLUE,
    THREE_POINT_LINE,
    WHITE,
    YELLOW,
    ZOOM_CROP_RADIUS,
    ZOOM_INSET_SIZE,
    Pose,
    ProcessingRun,
    ShotStats,
)

def put_text(
    image: np.ndarray,
    text: str,
    origin: tuple[float, float],
    scale: float = 0.5,
    color: tuple[int, int, int] = WHITE,
    thickness: int = 1,
    font: int = cv2.FONT_HERSHEY_SIMPLEX,
) -> None:
    cv2.putText(
        image, text, (int(origin[0]), int(origin[1])), font, scale, color, thickness, cv2.LINE_AA
    )


def _label_above(image: np.ndarray, text: str, box: Sequence[int], color: tuple[int, int, int]) -> None:
    put_text(image, text, (box[0], max(18, box[1] - 6)), 0.5, color)


def _face_box_from_keypoints(
    keypoints: np.ndarray,
    person_box: np.ndarray,
    frame_shape: tuple[int, ...],
) -> tuple[int, int, int, int] | None:
    face = keypoints[:5]  # nose, eyes, ears
    visible = (face[:, 2] >= POSE_KEYPOINT_CONFIDENCE) & np.isfinite(face[:, :2]).all(axis=1)
    if not visible.any():
        return None

    x1, y1, x2, y2 = person_box[:4]
    person_width = max(1.0, float(x2 - x1))
    person_height = max(1.0, float(y2 - y1))

    if visible[1] and visible[2]:  # both eyes
        center = (face[1, :2] + face[2, :2]) / 2
        y_offset = 0.05
        face_width = float(np.linalg.norm(face[1, :2] - face[2, :2])) * 2.5
    elif visible[3] and visible[4]:  # both ears
        center = (face[3, :2] + face[4, :2]) / 2
        y_offset = 0.0
        face_width = float(np.linalg.norm(face[3, :2] - face[4, :2])) * 1.2
    elif visible[0]:  # nose
        center = face[0, :2]
        y_offset = -0.05
        face_width = person_width * 0.42
    else:
        center = face[visible, :2].mean(axis=0)
        y_offset = 0.0
        face_width = person_width * 0.42

    face_width = min(max(face_width, person_width * 0.25), person_width * 0.8)
    face_height = min(max(face_width * 0.9, person_height * 0.17), person_height * 0.35)
    cx = float(center[0])
    cy = float(center[1]) + face_height * y_offset
    left = max(0, int(cx - face_width / 2))
    top = max(0, int(cy - face_height / 2))
    right = min(frame_shape[1], int(cx + face_width / 2))
    bottom = min(frame_shape[0], int(cy + face_height / 2))
    return (left, top, right, bottom) if left < right and top < bottom else None


def _blur_faces(frame: np.ndarray, pose: Pose | None) -> None:
    """Blur every detected face in place."""
    if pose is None:
        return
    for keypoints, box in zip(pose.keypoints, pose.boxes):
        face_box = _face_box_from_keypoints(keypoints, box, frame.shape)
        if face_box is None:
            continue
        x1, y1, x2, y2 = face_box
        kernel = max(15, (min(x2 - x1, y2 - y1) // 2) * 2 + 1)
        frame[y1:y2, x1:x2] = cv2.GaussianBlur(frame[y1:y2, x1:x2], (kernel, kernel), 0)


def _draw_pose_detections(
    frame: np.ndarray,
    pose: Pose | None,
    show_bounding_boxes: bool,
    show_keypoints: bool,
    show_confidence: bool,
) -> None:
    if pose is None:
        return
    if show_bounding_boxes or show_confidence:
        for box, confidence in zip(pose.boxes, pose.scores):
            x1, y1, x2, y2 = (int(v) for v in box[:4])
            if show_bounding_boxes:
                cv2.rectangle(frame, (x1, y1), (x2, y2), PERSON_GREEN, 2)
            if show_confidence:
                _label_above(frame, f"Person {confidence:.2f}", (x1, y1), PERSON_GREEN)
    if not show_keypoints:
        return
    for keypoints in pose.keypoints:
        visible = keypoints[:, 2] >= POSE_KEYPOINT_CONFIDENCE
        points = [(int(x), int(y)) for x, y in keypoints[:, :2]]
        for start, end in POSE_SKELETON:
            if visible[start] and visible[end]:
                cv2.line(frame, points[start], points[end], SKELETON_BLUE, 2)
        for point, confidence, is_visible in zip(points, keypoints[:, 2], visible):
            if not is_visible:
                continue
            cv2.circle(frame, point, 4, KEYPOINT_YELLOW, -1)
            if show_confidence:
                put_text(frame, f"{confidence:.2f}", (point[0] + 4, point[1] - 4), 0.35)


def _draw_status(
    frame: np.ndarray,
    stats: ShotStats,
    result_text: str,
    result_category: str | None,
    result_color: tuple[int, int, int],
    fps: float,
) -> None:
    put_text(frame, f"SCORE: {stats.score}", (26, 48), 0.9, WHITE, 2, cv2.FONT_HERSHEY_DUPLEX)
    rows = (("2PT", "2PT", 76), ("3PT", "3PT", 103), ("Unclassified", "UNCLASSIFIED", 130))
    for category, label, y in rows:
        text = f"{label}: {stats.makes[category]}/{stats.attempts[category]}"
        put_text(frame, text, (26, y), 0.6, WHITE, 2)
        if result_text and category == result_category:
            width = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0][0]
            put_text(frame, result_text, (26 + width + 20, y), 0.6, result_color, 2)
    put_text(frame, f"{fps:.1f} FPS", (20, frame.shape[0] - 20), 0.6, (220, 220, 220), 2)


def _draw_calibration_guides(image: np.ndarray, markers: np.ndarray, scale: float) -> None:
    """Draw the three-point line implied by the current markers.

    This uses the same homography as tracking, so a bad calibration is
    visible straight away instead of being hidden by a smooth approximation.
    """
    fitted = _fit_homography(markers[:5])
    if fitted is not None:
        cv2.polylines(image, _project_lines(THREE_POINT_LINE, fitted[1], scale), False, GREEN, 2, cv2.LINE_AA)
    else:  # Degenerate markers: just join them up so the user can see the order.
        path = np.rint(markers[LANDMARK_PATH] * scale).astype(np.int32)
        cv2.polylines(image, [path], False, GREEN, 1, cv2.LINE_AA)


def _draw_markers(image: np.ndarray, points: np.ndarray) -> None:
    for (x, y), color, label in zip(points, MARKER_COLORS, MARKER_LABELS):
        center = (int(round(x)), int(round(y)))
        cv2.circle(image, center, CALIBRATION_MARKER_RADIUS, color, -1)
        cv2.circle(image, center, CALIBRATION_MARKER_RADIUS, WHITE, 2)
        put_text(image, label, (center[0] - 5, center[1] + 5), 0.5, BLACK, 2)


def _hoop_box_handles(box: Sequence[int]) -> dict[str, tuple[float, float]]:
    x1, y1, x2, y2 = box
    mx, my = (x1 + x2) / 2, (y1 + y2) / 2
    return {
        "nw": (x1, y1),
        "n": (mx, y1),
        "ne": (x2, y1),
        "e": (x2, my),
        "se": (x2, y2),
        "s": (mx, y2),
        "sw": (x1, y2),
        "w": (x1, my),
    }


def _draw_hoop_box(image: np.ndarray, box: Sequence[int], scale: float = 1.0) -> None:
    x1, y1, x2, y2 = (int(round(value * scale)) for value in box)
    cv2.rectangle(image, (x1, y1), (x2, y2), YELLOW, 2, cv2.LINE_AA)
    radius = max(3, round(HOOP_BOX_HANDLE_RADIUS * scale))
    for hx, hy in _hoop_box_handles(box).values():
        center = (int(round(hx * scale)), int(round(hy * scale)))
        cv2.circle(image, center, radius, YELLOW, -1, cv2.LINE_AA)
    put_text(image, "Hoop Region", (x1, max(16, y1 - 8)), 0.5, YELLOW, 2)


def _drag_hoop_box(
    box: tuple[int, int, int, int],
    mode: str,
    delta: tuple[float, float],
    width: int,
    height: int,
) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = box
    dx, dy = round(delta[0]), round(delta[1])
    if mode == "move":
        dx = int(np.clip(dx, -x1, width - 1 - x2))
        dy = int(np.clip(dy, -y1, height - 1 - y2))
        return x1 + dx, y1 + dy, x2 + dx, y2 + dy

    min_width = min(MIN_HOOP_BOX_SIZE, width)
    min_height = min(MIN_HOOP_BOX_SIZE, height)
    if "w" in mode:
        x1 = int(np.clip(x1 + dx, 0, x2 - min_width))
    if "e" in mode:
        x2 = int(np.clip(x2 + dx, x1 + min_width, width - 1))
    if "n" in mode:
        y1 = int(np.clip(y1 + dy, 0, y2 - min_height))
    if "s" in mode:
        y2 = int(np.clip(y2 + dy, y1 + min_height, height - 1))
    return x1, y1, x2, y2


def _marker_zoom(frame: np.ndarray, point: Sequence[float], color: tuple[int, int, int]) -> np.ndarray:
    """Magnified view around a marker, ZOOM_INSET_SIZE pixels square."""
    height, width = frame.shape[:2]
    center = (
        float(np.clip(round(point[0]), 0, width - 1)),
        float(np.clip(round(point[1]), 0, height - 1)),
    )
    side = 2 * ZOOM_CROP_RADIUS
    crop = cv2.getRectSubPix(frame, (side, side), center)  # replicates edges
    zoom = cv2.resize(crop, (ZOOM_INSET_SIZE, ZOOM_INSET_SIZE), interpolation=cv2.INTER_LINEAR)
    mid = ZOOM_INSET_SIZE // 2
    cv2.line(zoom, (mid, 0), (mid, ZOOM_INSET_SIZE - 1), WHITE, 1)
    cv2.line(zoom, (0, mid), (ZOOM_INSET_SIZE - 1, mid), WHITE, 1)
    ring = round(8 * ZOOM_INSET_SIZE / side)
    cv2.circle(zoom, (mid, mid), ring, color, 2, cv2.LINE_AA)
    cv2.circle(zoom, (mid, mid), 3, color, -1, cv2.LINE_AA)
    return zoom


def _draw_zoom_inset(image: np.ndarray, frame: np.ndarray, markers: np.ndarray, index: int) -> None:
    panel_w, panel_h = ZOOM_INSET_SIZE + 16, ZOOM_INSET_SIZE + 42
    px, py = max(0, image.shape[1] - panel_w - 8), 8
    inset_x, inset_y = px + 8, py + 26
    if inset_y + ZOOM_INSET_SIZE > image.shape[0] or inset_x + ZOOM_INSET_SIZE > image.shape[1]:
        return  # preview too small to fit the inset
    cv2.rectangle(image, (px, py), (px + panel_w, py + panel_h), (20, 20, 20), -1)
    put_text(image, f"Marker zoom: {MARKER_LABELS[index]}", (px + 8, py + 18), 0.45)
    image[inset_y : inset_y + ZOOM_INSET_SIZE, inset_x : inset_x + ZOOM_INSET_SIZE] = _marker_zoom(
        frame, markers[index], MARKER_COLORS[index]
    )
    cv2.rectangle(
        image,
        (inset_x - 1, inset_y - 1),
        (inset_x + ZOOM_INSET_SIZE, inset_y + ZOOM_INSET_SIZE),
        (220, 220, 220),
        1,
    )


CHART_MARGIN = 40
CHART_SIZE = (1100, 1180)  # width, height


def _chart_mapper():
    """Map canonical court pixels to the chart with the hoop on the left."""
    def to_image(point: Sequence[float]) -> tuple[int, int]:
        x, y = point
        return round(CHART_MARGIN + x), round(CHART_MARGIN + COURT_HEIGHT - y)

    return to_image


@lru_cache(maxsize=1)
def _chart_background() -> np.ndarray:
    """The canonical empty court, drawn once and reused read-only."""
    to_image = _chart_mapper()
    image = np.full((CHART_SIZE[1], CHART_SIZE[0], 3), 255, dtype=np.uint8)

    def line(a, b, thickness=2):
        cv2.line(image, to_image(a), to_image(b), CHART_LINE, thickness, cv2.LINE_AA)

    put_text(image, "SHOT CHART", (CHART_MARGIN, 32), 0.8, CHART_LINE, 2)
    corners = [(0, 0), (COURT_WIDTH, 0), (COURT_WIDTH, COURT_HEIGHT), (0, COURT_HEIGHT)]
    cv2.polylines(image, [np.int32([to_image(c) for c in corners])], True, CHART_LINE, 2, cv2.LINE_AA)
    for polyline in THREE_POINT_LINE:
        cv2.polylines(image, [np.int32([to_image(p) for p in polyline])], False, CHART_LINE, 2, cv2.LINE_AA)

    lane_end_x = BASKET_X + 15 * FEET_TO_PX
    lane_half_width = 8 * FEET_TO_PX
    for y in (BASKET_Y - lane_half_width, BASKET_Y + lane_half_width):
        line((0, y), (lane_end_x, y))
    line((lane_end_x, BASKET_Y - lane_half_width), (lane_end_x, BASKET_Y + lane_half_width))
    cv2.circle(image, to_image((lane_end_x, BASKET_Y)), round(6 * FEET_TO_PX), CHART_LINE, 2, cv2.LINE_AA)
    line((BASKET_X - 30, BASKET_Y - 30), (BASKET_X - 30, BASKET_Y + 30), 3)  # backboard
    cv2.circle(image, to_image(BASKET_PX), 9, CHART_LINE, 2, cv2.LINE_AA)  # rim
    image.flags.writeable = False
    return image


def _render_shot_chart(
    shots: list[tuple[bool, tuple[int, int]]],
    shot_counts: dict[str, tuple[int, int]] | None = None,
) -> np.ndarray:
    image = _chart_background().copy()
    to_image = _chart_mapper()
    for made, point in shots:
        cx, cy = to_image(point)
        if made:
            cv2.line(image, (cx - 8, cy - 8), (cx + 8, cy + 8), CHART_MAKE, 3)
            cv2.line(image, (cx - 8, cy + 8), (cx + 8, cy - 8), CHART_MAKE, 3)
        else:
            cv2.circle(image, (cx, cy), 9, CHART_MISS, 3, cv2.LINE_AA)
    counts = shot_counts or {}
    for row, category in enumerate(("3PT", "2PT", "Unclassified")):
        makes, misses = counts.get(category, (0, 0))
        text = f"{category} Makes: {makes}    Misses: {misses}"
        put_text(image, text, (CHART_MARGIN, 1090 + row * 30), 0.65, CHART_LINE, 2)
    return image


def _persist_shot_chart(
    run: ProcessingRun,
    shots: list[tuple[bool, tuple[int, int]]],
    shot_counts: dict[str, tuple[int, int]] | None = None,
) -> None:
    """Render the chart, save it atomically to disk and hand it to the UI."""
    chart = _render_shot_chart(shots, shot_counts)
    success, encoded = cv2.imencode(".png", chart)
    if not success:
        raise RuntimeError("Could not encode the shot chart as a PNG.")
    run.chart_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = run.chart_path.with_name(f"{run.chart_path.name}.tmp")
    temporary_path.write_bytes(encoded.tobytes())
    temporary_path.replace(run.chart_path)
    with run.lock:
        run.chart_image = chart
        run.chart_version += 1


