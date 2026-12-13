# Archived YOLO variant

This folder preserves the YOLO-based prototype script (`run_model2.py`) for
provenance only. It is **not** part of the main installation.

- The main pipeline uses MediaPipe + the Keras action model.
- `run_model2.py` needs `ultralytics` and `torch`; neither is listed in the
  root `requirements.txt`.
- `best.pt` is **not** in this folder. It is distributed as a separate
  AGPL-3.0 release asset; its metadata declares **AGPL-3.0**. See `LICENSE` in
  this folder before redistributing it.
- The original script uses paths such as `model/best.pt` and `model/*.pkl`.
  Those paths are historical. Adapt them if you run this archive locally.
- Comments and console messages in `run_model2.py` were translated from
  Vietnamese to English; the code paths are unchanged.
- The stored YOLO validation numbers (precision/recall/mAP) are object-detection
  metrics, not repetition-count accuracy. They are not used in the README.

The canonical entry point is `python -m ai_trainer` from the repository root.
