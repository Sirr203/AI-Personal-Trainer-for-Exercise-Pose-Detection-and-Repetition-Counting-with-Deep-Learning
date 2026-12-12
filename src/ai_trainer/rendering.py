"""OpenCV overlay rendering."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

if TYPE_CHECKING:
    from .detector import ExerciseDetector


def draw_overlay(
    frame: np.ndarray,
    detector: ExerciseDetector,
    action_label: str,
    action_confidence: float,
    analysis: Mapping[str, Any] | None,
    processing_fps: float,
    pose_detected: bool,
) -> None:
    panel_height = 170
    cv2.rectangle(frame, (0, 0), (760, panel_height), (32, 32, 32), -1)
    cv2.putText(
        frame,
        f"MODE: {detector.display_name}",
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    action_text = action_label.upper() if pose_detected else "NO POSE"
    cv2.putText(
        frame,
        f"ACTION: {action_text} ({action_confidence:.2f})",
        (10, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )

    if not pose_detected:
        cv2.putText(
            frame,
            "UNKNOWN - waiting for a full-body pose",
            (10, 85),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )
    elif detector.current_exercise == "bicep_curl" and analysis:
        left = analysis.get("left")
        right = analysis.get("right")
        if left and right:
            _bicep_panel(frame, left, right)
    elif detector.current_exercise == "plank" and analysis:
        _plank_panel(frame, analysis)
    elif detector.current_exercise == "squat" and analysis:
        _squat_panel(frame, analysis)
    elif detector.current_exercise == "lunge" and analysis:
        _lunge_panel(frame, analysis)
    elif detector.current_exercise == "situp" and analysis:
        _situp_panel(frame, analysis)
    else:
        cv2.putText(
            frame,
            "Waiting for an exercise prediction...",
            (10, 85),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 215, 255),
            1,
            cv2.LINE_AA,
        )

    cv2.putText(
        frame,
        f"FPS: {processing_fps:.1f}",
        (frame.shape[1] - 110, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )


def _bicep_panel(frame: np.ndarray, left: Any, right: Any) -> None:
    cv2.putText(
        frame,
        f"LEFT REPS: {left.counter}",
        (10, 85),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"RIGHT REPS: {right.counter}",
        (300, 85),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    left_color = (0, 255, 0) if left.feedback == "GOOD" else (0, 0, 255)
    right_color = (0, 255, 0) if right.feedback == "GOOD" else (0, 0, 255)
    cv2.putText(
        frame,
        f"L: {left.stage} / {left.feedback}",
        (10, 120),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        left_color,
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"R: {right.stage} / {right.feedback}",
        (300, 120),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        right_color,
        2,
        cv2.LINE_AA,
    )


def _plank_panel(frame: np.ndarray, analysis: Mapping[str, Any]) -> None:
    form = str(analysis.get("form", "unknown"))
    confidence = float(analysis.get("confidence", 0.0))
    total_time = float(analysis.get("total_correct_time", 0.0))
    elapsed = float(analysis.get("elapsed_time", 0.0))
    color = (0, 255, 0) if form == "correct" else (0, 0, 255)
    cv2.putText(
        frame,
        f"FORM: {form} ({confidence:.2f})",
        (10, 85),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        color,
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"TOTAL: {total_time:.1f}s  STREAK: {elapsed:.1f}s",
        (360, 85),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )


def _squat_panel(frame: np.ndarray, analysis: Mapping[str, Any]) -> None:
    cv2.putText(
        frame,
        f"COUNT: {analysis.get('counter', 0)}",
        (10, 85),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"STAGE: {analysis.get('stage', 'unknown')}",
        (220, 85),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    foot = str(analysis.get("foot_placement", "unknown"))
    knee = str(analysis.get("knee_placement", "unknown"))
    foot_color = (0, 255, 0) if foot == "correct" else (0, 0, 255)
    knee_color = (0, 255, 0) if knee == "correct" else (0, 0, 255)
    cv2.putText(
        frame,
        f"FOOT: {foot}",
        (10, 120),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        foot_color,
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"KNEE: {knee}",
        (250, 120),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        knee_color,
        2,
        cv2.LINE_AA,
    )


def _lunge_panel(frame: np.ndarray, analysis: Mapping[str, Any]) -> None:
    cv2.putText(
        frame,
        f"COUNT: {analysis.get('counter', 0)}",
        (10, 85),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"STAGE: {analysis.get('stage', 'unknown')} "
        f"({float(analysis.get('stage_confidence', 0.0)):.2f})",
        (220, 85),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    knee_ok = not bool(analysis.get("knee_angle_error", False))
    back_ok = not bool(analysis.get("back_posture_error", False))
    cv2.putText(
        frame,
        f"KNEE: {'GOOD' if knee_ok else 'ERROR'}",
        (10, 120),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 0) if knee_ok else (0, 0, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"BACK: {'GOOD' if back_ok else 'ERROR'}",
        (220, 120),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 0) if back_ok else (0, 0, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        "KNEE-OVER-TOE: DISABLED (experimental)",
        (390, 120),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 215, 255),
        1,
        cv2.LINE_AA,
    )


def _situp_panel(frame: np.ndarray, analysis: Mapping[str, Any]) -> None:
    cv2.putText(
        frame,
        f"COUNT: {analysis.get('counter', 0)}",
        (10, 85),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"STAGE: {str(analysis.get('stage', 'unknown')).upper()}",
        (220, 85),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"ANGLE: {analysis.get('body_angle', 0.0)}",
        (430, 85),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    feedback = str(analysis.get("feedback", ""))
    color = (0, 255, 0) if feedback == "Good form" else (0, 215, 255)
    cv2.putText(
        frame,
        f"FEEDBACK: {feedback}",
        (10, 120),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        color,
        2,
        cv2.LINE_AA,
    )
