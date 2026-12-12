"""Video/webcam pipeline: pose -> action -> exercise analyzer -> annotated output."""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp

from .classifier import ActionClassifier, load_action_model
from .detector import ExerciseDetector
from .geometry import transform_frame
from .labels import (
    ACTION_MODEL_FILE,
    ACTION_TO_EXERCISE,
    MODE_SWITCH_VOTES,
    LabelConfig,
    load_label_config,
)
from .rendering import draw_overlay

mp_drawing = mp.solutions.drawing_utils
mp_pose = mp.solutions.pose


def parse_source(value: str) -> str | int:
    """Interpret a numeric string as a camera index, otherwise as a path."""
    if value.isdigit():
        return int(value)
    return value


def process_video(
    source: str | int,
    model_dir: Path,
    output: str | None = None,
    display: bool = True,
    rotate: int = 0,
    mirror: bool = False,
    forced_exercise: str | None = None,
    max_frames: int | None = None,
    label_config: LabelConfig | None = None,
) -> dict[str, Any]:
    """Process a video file or camera index and return a run summary."""
    config = label_config or load_label_config()
    action_model_path = model_dir / ACTION_MODEL_FILE
    # Forced-exercise runs do not need the action model at all. Skipping the
    # load keeps --exercise runs fast and avoids TensorFlow on CPU-only hosts.
    action_model = (
        None if forced_exercise is not None else load_action_model(action_model_path)
    )
    if action_model is None and forced_exercise is None:
        raise FileNotFoundError(
            f"action model not found: {action_model_path}. "
            "Use --model-dir or pass --exercise to force a mode."
        )

    detector = ExerciseDetector.from_model_dir(model_dir, label_config=config)
    classifier = ActionClassifier(action_model, labels=config.action_labels)

    if forced_exercise is not None:
        detector.set_exercise_type(forced_exercise)

    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        raise RuntimeError(f"could not open video source: {source!r}")

    source_fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
    if not math.isfinite(source_fps) or source_fps <= 1e-6:
        source_fps = 30.0
    is_camera = isinstance(source, int)
    writer: cv2.VideoWriter | None = None
    output_path = Path(output).expanduser().resolve() if output else None
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)

    last_action_label = "unknown"
    last_confidence = 0.0
    pending_exercise: str | None = None
    pending_votes = 0
    processing_fps = 0.0
    previous_frame_time = time.monotonic()
    frame_index = 0
    start_time = time.monotonic()

    pose = mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5)
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frame = transform_frame(frame, rotate=rotate, mirror=mirror)
            if is_camera:
                timestamp_s = time.monotonic() - start_time
            else:
                position_ms = float(capture.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
                timestamp_s = (
                    position_ms / 1000.0
                    if math.isfinite(position_ms) and position_ms > 0.0
                    else frame_index / source_fps
                )

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            results = pose.process(rgb)
            rgb.flags.writeable = True
            pose_detected = results.pose_landmarks is not None

            if pose_detected:
                mp_drawing.draw_landmarks(
                    frame,
                    results.pose_landmarks,
                    mp_pose.POSE_CONNECTIONS,
                    mp_drawing.DrawingSpec(
                        color=(244, 117, 66), thickness=2, circle_radius=2
                    ),
                    mp_drawing.DrawingSpec(
                        color=(245, 66, 230), thickness=2, circle_radius=1
                    ),
                )
                prediction = classifier.update(results)
                if prediction is not None:
                    last_confidence = prediction.confidence
                    if prediction.label == "unknown":
                        last_action_label = "unknown"
                        pending_votes = 0
                        pending_exercise = None
                    else:
                        last_action_label = prediction.label
                        exercise = ACTION_TO_EXERCISE.get(prediction.label)
                        if (
                            forced_exercise is None
                            and exercise is not None
                            and exercise != detector.current_exercise
                        ):
                            if exercise == pending_exercise:
                                pending_votes += 1
                            else:
                                pending_exercise = exercise
                                pending_votes = 1
                            if pending_votes >= MODE_SWITCH_VOTES:
                                detector.set_exercise_type(exercise)
                                pending_votes = 0
                                pending_exercise = None
                        elif exercise == detector.current_exercise:
                            pending_votes = 0
                            pending_exercise = None
                analysis = detector.analyze_exercise(results, timestamp_s)
            else:
                last_action_label = "unknown"
                last_confidence = 0.0
                pending_votes = 0
                pending_exercise = None
                analysis = {"status": "unknown", "reason": "no pose"}

            now = time.monotonic()
            delta = now - previous_frame_time
            previous_frame_time = now
            if delta > 1e-6:
                instantaneous = 1.0 / delta
                processing_fps = (
                    instantaneous
                    if processing_fps <= 0
                    else 0.9 * processing_fps + 0.1 * instantaneous
                )

            if display or writer is not None:
                draw_overlay(
                    frame,
                    detector,
                    last_action_label,
                    last_confidence,
                    analysis,
                    processing_fps,
                    pose_detected,
                )

            if output_path is not None:
                if writer is None:
                    height, width = frame.shape[:2]
                    writer = cv2.VideoWriter(
                        str(output_path),
                        cv2.VideoWriter_fourcc(*"mp4v"),
                        source_fps,
                        (width, height),
                    )
                    if not writer.isOpened():
                        raise RuntimeError(
                            f"could not open video writer for {output_path}"
                        )
                writer.write(frame)

            if display:
                cv2.imshow("AI Exercise Coach", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            frame_index += 1
            if max_frames is not None and frame_index >= max_frames:
                break
    finally:
        pose.close()
        capture.release()
        if writer is not None:
            writer.release()
        if display:
            cv2.destroyAllWindows()

    summary = detector.summary()
    summary.update(
        {
            "source": str(source),
            "frames": frame_index,
            "source_fps": round(source_fps, 3),
            "output": str(output_path) if output_path is not None else None,
            "forced_exercise": forced_exercise,
            "labels_source": config.source,
        }
    )
    return summary
