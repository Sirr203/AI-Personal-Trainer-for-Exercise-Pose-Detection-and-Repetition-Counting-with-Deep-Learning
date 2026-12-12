"""Unit tests for geometry and frame-orientation helpers."""

from __future__ import annotations

import numpy as np
import pytest

from ai_trainer.geometry import (
    calculate_angle,
    calculate_distance,
    calculate_vector_angle,
    transform_frame,
)


def test_calculate_angle_right_angle() -> None:
    assert calculate_angle([0, 1], [0, 0], [1, 0]) == pytest.approx(90.0)


def test_calculate_angle_straight_line() -> None:
    assert calculate_angle([-1, 0], [0, 0], [1, 0]) == pytest.approx(180.0)


def test_calculate_angle_zero_length_vectors() -> None:
    assert calculate_angle([0, 0], [0, 0], [0, 0]) == pytest.approx(0.0)


def test_calculate_distance_3_4_5() -> None:
    assert calculate_distance([0, 0], [3, 4]) == pytest.approx(5.0)


def test_calculate_vector_angle_quadrants() -> None:
    assert calculate_vector_angle([1, 0], [1, 0]) == pytest.approx(0.0)
    assert calculate_vector_angle([1, 0], [0, 1]) == pytest.approx(90.0)
    assert calculate_vector_angle([1, 0], [-1, 0]) == pytest.approx(180.0)


def test_calculate_vector_angle_zero_vector() -> None:
    assert calculate_vector_angle([0, 0], [0, 0]) == 0.0
    assert calculate_vector_angle([0, 0], [1, 0]) == 0.0


@pytest.mark.parametrize(
    ("rotate", "expected_shape", "corner", "corner_value"),
    [
        (90, (20, 10, 3), (0, -1), (1, 2, 3)),
        (180, (10, 20, 3), (-1, -1), (1, 2, 3)),
        (270, (20, 10, 3), (-1, 0), (1, 2, 3)),
    ],
)
def test_transform_frame_rotations(
    rotate: int,
    expected_shape: tuple[int, int, int],
    corner: tuple[int, int],
    corner_value: tuple[int, int, int],
) -> None:
    frame = np.zeros((10, 20, 3), dtype=np.uint8)
    frame[0, 0] = corner_value
    rotated = transform_frame(frame, rotate=rotate)
    assert rotated.shape == expected_shape
    assert tuple(int(channel) for channel in rotated[corner]) == corner_value


def test_transform_frame_mirrors_horizontally() -> None:
    frame = np.zeros((10, 20, 3), dtype=np.uint8)
    frame[:, 0] = 255
    mirrored = transform_frame(frame, mirror=True)
    assert mirrored[0, -1, 0] == 255
    assert mirrored[0, 0, 0] == 0


def test_transform_frame_rotation_then_mirror() -> None:
    frame = np.zeros((10, 20, 3), dtype=np.uint8)
    frame[0, 0] = (1, 2, 3)
    transformed = transform_frame(frame, rotate=90, mirror=True)
    # 90 degrees clockwise puts the input top-left at the output top-right;
    # mirroring then moves it to the top-left.
    assert transformed.shape == (20, 10, 3)
    assert tuple(int(channel) for channel in transformed[0, 0]) == (1, 2, 3)


def test_transform_frame_rejects_bad_rotation() -> None:
    with pytest.raises(ValueError, match="rotate must be"):
        transform_frame(np.zeros((4, 4, 3), dtype=np.uint8), rotate=45)
