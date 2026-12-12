"""Sliding-window action classification over MediaPipe landmarks."""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .labels import (
    ACTION_INFERENCE_INTERVAL,
    ACTION_LABELS,
    ACTION_SEQUENCE_LENGTH,
    ACTION_THRESHOLD,
)
from .landmarks import extract_pose_sequence


def load_action_model(path: Path) -> Any:
    """Load the Keras action model, or return ``None`` when weights are absent."""
    if not path.exists():
        return None
    # Imported lazily so unit tests that do not touch the model run without TF.
    import tensorflow as tf

    return tf.keras.models.load_model(str(path))


@dataclass(frozen=True)
class ActionPrediction:
    label: str
    confidence: float
    probabilities: np.ndarray | None = None


class ActionClassifier:
    """Collect 30 landmark frames, then classify every few frames."""

    def __init__(
        self,
        model: Any,
        labels: Sequence[str] = ACTION_LABELS,
        threshold: float = ACTION_THRESHOLD,
        sequence_length: int = ACTION_SEQUENCE_LENGTH,
        inference_interval: int = ACTION_INFERENCE_INTERVAL,
    ) -> None:
        self.model = model
        self.labels = tuple(labels)
        self.threshold = threshold
        self.sequence_length = sequence_length
        self.inference_interval = max(1, int(inference_interval))
        self.sequence: deque[np.ndarray] = deque(maxlen=sequence_length)
        self.frame_counter = 0

    def reset(self) -> None:
        self.sequence.clear()
        self.frame_counter = 0

    def update(self, results: Any) -> ActionPrediction | None:
        if self.model is None or results is None or results.pose_landmarks is None:
            return None
        self.sequence.append(extract_pose_sequence(results))
        self.frame_counter += 1
        if len(self.sequence) < self.sequence_length:
            return None
        if self.frame_counter % self.inference_interval != 0:
            return None
        batch = np.expand_dims(np.asarray(self.sequence), axis=0)
        probabilities = np.asarray(self.model.predict(batch, verbose=0)).reshape(-1)
        index = int(np.argmax(probabilities))
        confidence = float(np.max(probabilities))
        if confidence < self.threshold:
            return ActionPrediction("unknown", confidence, probabilities)
        label = self.labels[index] if index < len(self.labels) else "unknown"
        return ActionPrediction(label, confidence, probabilities)
