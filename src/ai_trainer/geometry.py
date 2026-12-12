"""Geometry helpers with explicit zero-division guards."""

from __future__ import annotations

import math
from collections.abc import Sequence

import cv2
import numpy as np


def calculate_angle(
    point1: Sequence[float],
    point2: Sequence[float],
    point3: Sequence[float],
) -> float:
    """Return the smaller angle at ``point2`` in degrees (0-180)."""
    p1 = np.asarray(point1, dtype=float)
    p2 = np.asarray(point2, dtype=float)
    p3 = np.asarray(point3, dtype=float)
    angle_rad = np.arctan2(p3[1] - p2[1], p3[0] - p2[0]) - np.arctan2(
        p1[1] - p2[1], p1[0] - p2[0]
    )
    angle_deg = abs(float(angle_rad) * 180.0 / math.pi)
    return angle_deg if angle_deg <= 180.0 else 360.0 - angle_deg


def calculate_distance(point1: Sequence[float], point2: Sequence[float]) -> float:
    """Euclidean distance between two 2-D points."""
    return float(math.hypot(point2[0] - point1[0], point2[1] - point1[1]))


def calculate_vector_angle(
    vector1: Sequence[float],
    vector2: Sequence[float],
) -> float:
    """Angle between two vectors in degrees.

    A zero-length vector has no direction, so the function returns ``0.0``
    instead of dividing by zero. Callers treat that as "no deviation".
    """
    v1 = np.asarray(vector1, dtype=float)
    v2 = np.asarray(vector2, dtype=float)
    norm1 = float(np.linalg.norm(v1))
    norm2 = float(np.linalg.norm(v2))
    if norm1 < 1e-9 or norm2 < 1e-9:
        return 0.0
    cosine = float(np.dot(v1, v2) / (norm1 * norm2))
    cosine = float(np.clip(cosine, -1.0, 1.0))
    return float(np.degrees(np.arccos(cosine)))


def transform_frame(
    frame: np.ndarray,
    rotate: int = 0,
    mirror: bool = False,
) -> np.ndarray:
    """Apply the user-facing orientation options to a BGR frame.

    Rotation is applied first, then a horizontal mirror of the final view.
    """
    if rotate == 90:
        frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    elif rotate == 180:
        frame = cv2.rotate(frame, cv2.ROTATE_180)
    elif rotate == 270:
        frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
    elif rotate != 0:
        raise ValueError(f"rotate must be one of 0, 90, 180, 270; got {rotate}")
    if mirror:
        frame = cv2.flip(frame, 1)
    return frame
