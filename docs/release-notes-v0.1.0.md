# AI Personal Trainer v0.1.0

First prototype release of a completed university capstone project. This is a
research/portfolio snapshot, **not a validated fitness product**, and it is not
actively developed.

> **No accuracy claims.** Rep-count accuracy, form-classification accuracy, and
> frame rate have not been measured against ground truth. The plank form and
> squat stage mappings are unverified, and the lunge knee-over-toe check is
> disabled. Treat every count as a prototype output.

## What is included

- Canonical **MediaPipe Pose + Keras** pipeline with a five-class action model
  and per-exercise analyzers for bicep curl, squat, lunge, plank, and situp.
- `python -m ai_trainer` CLI with `--source`, `--model-dir`, `--output`,
  `--no-display`, `--rotate`, `--mirror`, `--exercise`, and `--labels`.
- Forced-exercise mode that runs without the 104 MB action model.
- `labels.json` mapping provenance: confirmed, unverified, and disabled
  mappings are explicit, and unknown states are reported as `unknown` instead
  of being counted.
- P0 reliability fixes: timestamp-based plank timing, state reset on mode
  changes, situp feedback hold window, zero-division guards, and no global
  warning suppression.
- 59 collected tests (56 pass; 3 weight-dependent tests skip when `models/` is
  empty) and a GitHub Actions lint/test workflow that does not download weights.
- Rep-count evaluation harness (`scripts/evaluate_reps.py`) reporting MAE and
  exact-match per exercise from a ground-truth CSV. It has only been
  smoke-tested on a synthetic clip; no real evaluation has been run.
- Archived YOLO experiment under `archive/yolo/` (AGPL-3.0, not installed).
  `best.pt` is a separate AGPL-3.0 asset; see below.

## Model assets

Weights are release assets, not Git blobs. Download all seven:

```bash
mkdir -p models
gh release download v0.1.0 \
  --pattern "*.keras" --pattern "*.pkl" \
  --dir models
```

Prefer the browser? Download the seven files from this release into `models/`.

Verify them from the repository root:

```bash
(cd models && sha256sum -c ../docs/model-checksums.txt)
```

On Windows PowerShell:

```powershell
Get-ChildItem models -File | Sort-Object Name |
    ForEach-Object {
        "{0}  {1}" -f (Get-FileHash $_.FullName -Algorithm SHA256).Hash.ToLower(),
            $_.Name
    }
# Compare against docs\model-checksums.txt with Compare-Object.
```

### Checksums

```text
6e9be4b50257c94b7dab68522a216f2abe98b9b4bde948e7cb478a040b406a53  best_model_2307.keras
1dc70bcce708f2e8473b6a5c5162653ab0253a8634632055637c70d03dd5174e  lunge_err_LR_model.pkl
d457c53018c4dc91702e4da9b5dcb5d9a06100e2a631666645c356b7efaf87f3  lunge_input_scaler.pkl
d81a1fb1d60f1f6a2ffb855861e2864e3cb38450c5dc84a7198e68bbabcdf71e  lunge_stage_SVC_model.pkl
3d45d71b2c452254952c397813d7f656d45751f6233acd7eef1c2a1a7646d399  plank_input_scaler.pkl
fa8c7f04a52748972fd6e630c0e9bbdb6d324068e9ec246cdc021f183b7128df  plank_LR_model.pkl
9e2484843da20e7874d5ff15c92cab46fa4f4bf6d6fbc873d5c1501a5569347b  squat_LR_model.pkl
```

`archive/yolo/best.pt` is a **separate** AGPL-3.0 release asset. It is not part
of the MIT source tree and is not needed for the main pipeline. Its checksum is:

```text
30a3904ef8bc420299329edc5c9751eaabadd6850c30ae310242c7a9c2caa448  best.pt
```

## Install and run

Requires **Python 3.10**.

```bash
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps

# Webcam, automatic exercise detection
python -m ai_trainer --source 0

# Video file, headless, annotated output
python -m ai_trainer --source clip.mp4 --output outputs/annotated.mp4 --no-display

# Force one exercise (no action model needed)
python -m ai_trainer --source clip.mp4 --exercise squat
```

See the repository README for architecture, CLI flags, the exercise support
table, limitations, and the evaluation caveats in
[`docs/prototype-results.md`](https://github.com/Sirr203/AI-Personal-Trainer-for-Exercise-Pose-Detection-and-Repetition-Counting-with-Deep-Learning/blob/main/docs/prototype-results.md).

## Known limitations

- No ground-truth rep-count evaluation; no accuracy, precision, or recall numbers.
- Plank form (`0=correct, 1=high_back, 2=low_back`) and squat stage
  (`0=down, 1=up`) mappings are legacy assumptions; either may be reversed.
  Use `scripts/probe_labels.py` on known clips before trusting them.
- The lunge knee-over-toe check is disabled because the legacy label comparison
  never matched.
- Single-person tracking only; full-body visibility is required.
- Angle thresholds and the 0.4 action-confidence threshold are inherited from
  the prototype and untuned.
- Bicep curl counts each arm separately.
- Webcam frame rate is not benchmarked.
- The archived YOLO variant is AGPL-3.0; the main source tree is MIT.

## License

Main source tree: MIT. Archived YOLO variant (`archive/yolo/`): AGPL-3.0. See
`LICENSE`, `NOTICE`, and `archive/yolo/LICENSE`.
