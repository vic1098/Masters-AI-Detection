"""Camera-to-court calibration and court-coordinate transforms."""
from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np

from tracker_config import COURT_LANDMARKS, THREE_POINT_LINE

def _fit_homography(camera_points: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Fit all five landmarks so no calibration marker is silently rejected."""
    try:
        homography, _ = cv2.findHomography(
            np.asarray(camera_points, dtype=np.float32).reshape(-1, 2),
            COURT_LANDMARKS,
            method=0,
        )
        if homography is None or homography.shape != (3, 3):
            return None
        return homography, np.linalg.inv(homography)
    except (cv2.error, np.linalg.LinAlgError):
        return None


def _project_lines(
    lines: Sequence[np.ndarray],
    matrix: np.ndarray,
    scale: float = 1.0,
) -> list[np.ndarray]:
    """Project polylines through a homography, ready for cv2.polylines."""
    projected = []
    for line in lines:
        points = cv2.perspectiveTransform(line.reshape(1, -1, 2), matrix)[0] * scale
        points = points[np.isfinite(points).all(axis=1)]
        if len(points) >= 2:
            projected.append(np.rint(np.clip(points, -1e5, 1e5)).astype(np.int32))
    return projected


class CourtHomography:
    """Maps camera pixels to canonical court pixels.

    Markers 1-5 map to the same canonical court landmarks with the basket on
    the left. The fitted transform handles mirrored camera views automatically.
    """

    def __init__(self, camera_points: np.ndarray) -> None:
        fitted = _fit_homography(camera_points)
        if fitted is None:
            raise ValueError(
                "Court calibration failed. Check that all five three-point-line "
                "landmarks are distinct and placed in order: 1 arc top, 2/3 arc–corner "
                "joins, 4/5 baseline ends."
            )
        self.H, court_to_camera = fitted
        # The camera is fixed, so the court lines in the image never change.
        self.camera_lines = _project_lines(THREE_POINT_LINE, court_to_camera)

    def to_court(self, point: tuple[int, int]) -> tuple[int, int]:
        x, y = cv2.perspectiveTransform(np.float32([[point]]), self.H)[0, 0]
        return int(round(float(x))), int(round(float(y)))


