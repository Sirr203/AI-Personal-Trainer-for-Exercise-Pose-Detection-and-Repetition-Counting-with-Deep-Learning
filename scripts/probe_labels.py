"""Probe detail-model class mappings on a clip with known form.

The plank form, squat stage, and lunge error mappings are legacy assumptions.
Run this script on a clip whose correct/incorrect segments you know, then update
``labels.json`` with the observed classes and evidence. Do not guess.

Examples
--------
Probe every 10th frame of a known-good plank clip::

    python scripts/probe_labels.py --video clips/plank_good.mp4 --exercise plank

Probe an upside-down squat clip and export a CSV::

    python scripts/probe_labels.py --video clips/squat.mp4 --exercise squat \
        --rotate 180 --output outputs/squat_probe.csv
"""

from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp
import numpy as np

from ai_trainer.detector import load_pickle, resolve_model_dir
from ai_trainer.geometry import transform_frame
from ai_trainer.labels import MODEL_FILES
from ai_trainer.landmarks import (
    LUNGE_IMPORTANT_LMS,
    PLANK_IMPORTANT_LMS,
    SQUAT_IMPORTANT_LMS,
    extract_landmark_row,
    scale_features,
)

mp_pose = mp.solutions.pose

EXERCISES = ("plank", "squat", "lunge")

LANDMARKS = {
    "plank": PLANK_IMPORTANT_LMS,
    "squat": SQUAT_IMPORTANT_LMS,
    "lunge": LUNGE_IMPORTANT_LMS,
}


@dataclass
class ProbeRow:
    frame: int
    timestamp_s: float
    predicted: str
    confidence: float
    probabilities: dict[str, float]


def _load_models(model_dir: Path, exercise: str) -> tuple[Any, Any]:
    if exercise == "plank":
        model = load_pickle(model_dir / MODEL_FILES["plank_model"])
        scaler = load_pickle(model_dir / MODEL_FILES["plank_scaler"])
    elif exercise == "lunge":
        model = load_pickle(model_dir / MODEL_FILES["lunge_stage_model"])
        scaler = load_pickle(model_dir / MODEL_FILES["lunge_scaler"])
    else:
        model = load_pickle(model_dir / MODEL_FILES["squat_model"])
        scaler = None
    return model, scaler


def _features(row: list[float], scaler: Any) -> np.ndarray:
    if scaler is not None:
        return scale_features(scaler, row)
    return np.asarray(row, dtype=float).reshape(1, -1)


def _runs(rows: list[ProbeRow]) -> list[tuple[float, float, str]]:
    """Collapse consecutive predictions into (start, end, label) runs."""
    runs: list[tuple[float, float, str]] = []
    for row in rows:
        if runs and runs[-1][2] == row.predicted:
            runs[-1] = (runs[-1][0], row.timestamp_s, row.predicted)
        else:
            runs.append((row.timestamp_s, row.timestamp_s, row.predicted))
    return runs


def _write_csv(path: Path, rows: list[ProbeRow], classes: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["frame", "timestamp_s", "predicted", "confidence"]
            + [f"prob_{name}" for name in classes]
        )
        for row in rows:
            writer.writerow(
                [row.frame, f"{row.timestamp_s:.3f}", row.predicted,
                 f"{row.confidence:.4f}"]
                + [f"{row.probabilities[name]:.4f}" for name in classes]
            )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Print raw detail-model classes on a clip with known form. "
            "Use the output to confirm or correct labels.json."
        )
    )
    parser.add_argument("--video", required=True, help="Path to the probe clip.")
    parser.add_argument(
        "--exercise",
        required=True,
        choices=EXERCISES,
        help="Detail model to probe.",
    )
    parser.add_argument(
        "--model-dir",
        default=None,
        help="Directory containing the model artifacts (default: models/).",
    )
    parser.add_argument(
        "--every",
        type=int,
        default=15,
        help="Process every Nth frame (default: 15).",
    )
    parser.add_argument(
        "--rotate",
        type=int,
        choices=(0, 90, 180, 270),
        default=0,
        help="Rotate the source clockwise before inference (default: 0).",
    )
    parser.add_argument(
        "--mirror",
        action="store_true",
        help="Mirror the frame horizontally (default: off).",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Stop after this many source frames (debugging aid).",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional CSV path for per-frame probabilities.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.every < 1:
        print("error: --every must be at least 1", file=sys.stderr)
        return 2

    model_dir = resolve_model_dir(args.model_dir)
    model, scaler = _load_models(model_dir, args.exercise)
    if model is None:
        print(
            f"error: {args.exercise} model not found in {model_dir}",
            file=sys.stderr,
        )
        return 1

    capture = cv2.VideoCapture(args.video)
    if not capture.isOpened():
        print(f"error: could not open video: {args.video}", file=sys.stderr)
        return 1

    source_fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
    if not np.isfinite(source_fps) or source_fps <= 1e-6:
        source_fps = 30.0

    classes = [str(value) for value in getattr(model, "classes_", [])]
    if not classes:
        print("error: model does not expose classes_", file=sys.stderr)
        capture.release()
        return 1

    rows: list[ProbeRow] = []
    missing_pose = 0
    frame_index = 0
    pose = mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5)
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if frame_index % args.every == 0:
                frame = transform_frame(frame, rotate=args.rotate, mirror=args.mirror)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                rgb.flags.writeable = False
                results = pose.process(rgb)
                rgb.flags.writeable = True
                if results.pose_landmarks is None:
                    missing_pose += 1
                else:
                    feature_row = extract_landmark_row(
                        results, LANDMARKS[args.exercise]
                    )
                    features = _features(feature_row, scaler)
                    predicted = str(np.asarray(model.predict(features)).reshape(-1)[0])
                    probabilities = np.asarray(
                        model.predict_proba(features), dtype=float
                    ).reshape(-1)
                    rows.append(
                        ProbeRow(
                            frame=frame_index,
                            timestamp_s=frame_index / source_fps,
                            predicted=predicted,
                            confidence=float(np.max(probabilities)),
                            probabilities={
                                name: float(value)
                                for name, value in zip(
                                    classes, probabilities, strict=False
                                )
                            },
                        )
                    )
            frame_index += 1
            if args.max_frames is not None and frame_index >= args.max_frames:
                break
    finally:
        pose.close()
        capture.release()

    print(
        f"video={args.video} exercise={args.exercise} "
        f"sampled_frames={len(rows) + missing_pose} "
        f"with_pose={len(rows)} no_pose={missing_pose}"
    )
    if not rows:
        print("error: no pose was detected in the sampled frames", file=sys.stderr)
        return 1

    counts: dict[str, int] = {}
    for row in rows:
        counts[row.predicted] = counts.get(row.predicted, 0) + 1
    print("class counts:")
    for name in classes:
        print(f"  {name}: {counts.get(name, 0)}")

    print("prediction runs (start_s -> end_s, class):")
    for start, end, label in _runs(rows):
        print(f"  {start:7.2f} -> {end:7.2f}  {label}")

    if args.output:
        output_path = Path(args.output).expanduser().resolve()
        _write_csv(output_path, rows, classes)
        print(f"wrote {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
