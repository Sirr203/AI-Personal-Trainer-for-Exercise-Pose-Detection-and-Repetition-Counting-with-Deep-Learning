"""Shared label mappings and model file names.

Status of each mapping is documented in ``labels.json``. The values here are
the defaults used when that file is missing.
"""

from __future__ import annotations

# Confirmed empirically from the project demo overlays in ``test3 LSTM.mp4``:
# curl=0, lunge=1, plank=2, situp=3, squat=4.
ACTION_LABELS = ("curl", "lunge", "plank", "situp", "squat")

ACTION_TO_EXERCISE = {
    "curl": "bicep_curl",
    "lunge": "lunge",
    "plank": "plank",
    "situp": "situp",
    "squat": "squat",
}

EXERCISE_DISPLAY = {
    "bicep_curl": "Bicep Curl",
    "plank": "Plank",
    "squat": "Squat",
    "lunge": "Lunge",
    "situp": "Situp",
}

EXERCISE_CHOICES = ("auto", *EXERCISE_DISPLAY.keys())

# Legacy assumptions; marked unverified in labels.json on purpose.
PLANK_STATUS = {0: "correct", 1: "high_back", 2: "low_back"}
SQUAT_STAGE = {0: "down", 1: "up"}
LUNGE_STAGE = {"I": "init", "M": "mid", "D": "down"}

MODEL_FILES = {
    "plank_model": "plank_LR_model.pkl",
    "plank_scaler": "plank_input_scaler.pkl",
    "squat_model": "squat_LR_model.pkl",
    "lunge_stage_model": "lunge_stage_SVC_model.pkl",
    "lunge_scaler": "lunge_input_scaler.pkl",
}
ACTION_MODEL_FILE = "best_model_2307.keras"

VISIBILITY_THRESHOLD = 0.6
FOOT_SHOULDER_RATIO_THRESHOLDS = (1.2, 2.8)
KNEE_FOOT_RATIO_THRESHOLDS = {"up": (0.5, 1.0), "down": (0.7, 1.1)}

ACTION_THRESHOLD = 0.4
ACTION_SEQUENCE_LENGTH = 30
ACTION_INFERENCE_INTERVAL = 5
MODE_SWITCH_VOTES = 3
