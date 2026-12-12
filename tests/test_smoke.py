"""Headless end-to-end smoke test on a generated short clip.

The test skips when the detail model artifacts are absent, so CI never needs to
download weights. Forced-exercise mode does not require the Keras action model.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest

from ai_trainer.labels import MODEL_FILES, load_label_config
from ai_trainer.pipeline import process_video

REPO_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = REPO_ROOT / "models"
LABELS_PATH = REPO_ROOT / "labels.json"

pytestmark = pytest.mark.smoke


def _write_clip(path: Path, frames: int = 6, fps: float = 24.0) -> None:
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (160, 120),
    )
    assert writer.isOpened(), "could not open the test video writer"
    try:
        for _ in range(frames):
            writer.write(np.full((120, 160, 3), 64, dtype=np.uint8))
    finally:
        writer.release()


def test_headless_forced_squat_on_short_clip(tmp_path: Path) -> None:
    missing = [
        filename
        for filename in MODEL_FILES.values()
        if not (MODELS_DIR / filename).is_file()
    ]
    if missing:
        pytest.skip(f"detail model weights not present: {', '.join(missing)}")

    # Copy only the detail models: forced mode must not need the action model.
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    for filename in MODEL_FILES.values():
        shutil.copy2(MODELS_DIR / filename, model_dir / filename)
    assert not (model_dir / "best_model_2307.keras").exists()

    clip = tmp_path / "clip.mp4"
    _write_clip(clip)
    output = tmp_path / "annotated.mp4"

    summary = process_video(
        source=str(clip),
        model_dir=model_dir,
        output=str(output),
        display=False,
        forced_exercise="squat",
        max_frames=3,
        label_config=load_label_config(LABELS_PATH),
    )

    assert summary["frames"] == 3
    assert summary["mode"] == "squat"
    assert summary["forced_exercise"] == "squat"
    assert summary["source_fps"] == pytest.approx(24.0)
    assert summary["labels_source"].endswith("labels.json")
    assert output.is_file()

    capture = cv2.VideoCapture(str(output))
    try:
        assert int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) == 3
    finally:
        capture.release()
