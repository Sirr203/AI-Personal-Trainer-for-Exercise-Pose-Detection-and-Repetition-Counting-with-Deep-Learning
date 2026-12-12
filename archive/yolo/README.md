# Archived YOLO variant

This folder preserves the YOLO-based prototype (`run_model2.py` + `best.pt`) for
provenance only. It is **not** part of the main installation.

- The main pipeline uses MediaPipe + the Keras action model.
- `run_model2.py` needs `ultralytics` and `torch`; neither is listed in the
  root `requirements.txt`.
- `best.pt` metadata declares **AGPL-3.0**. It is kept out of the MIT-licensed
  main source tree; see `LICENSE` in this folder before redistributing it.
- The original script uses paths such as `model/best.pt` and `model/*.pkl`.
  Those paths are historical. Adapt them if you run this archive locally.
- The stored YOLO validation numbers (precision/recall/mAP) are object-detection
  metrics, not repetition-count accuracy. They are not used in the README.

The canonical entry point is `python -m ai_trainer` from the repository root.
