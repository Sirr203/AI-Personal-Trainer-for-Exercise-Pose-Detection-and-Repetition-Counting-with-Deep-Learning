# Prototype results and archive provenance

**Status: no rep-count evaluation.** This page records what the archived
capstone experiments contain and why none of their numbers are reported as
benchmarks for the current `ai_trainer` package.

The short version: the archive has classification experiments on frame-level or
very small sequence-level holdouts, but no manually counted repetitions, no
clip-level test split, and no metrics for the canonical five-class model that
ships in `models/`. Do not quote any archived number as rep-count accuracy,
form accuracy, FPS, or plank duration.

## Provenance

- The experiments were run in the original capstone workspace between 2022 and
  2023. The archived notebooks, videos, and datasets are **not** part of this
  repository and are not redistributed.
- This repository contains the refactored `ai_trainer` package, the archived
  YOLO experiment under `archive/yolo/`, and the model files listed in
  [`model-checksums.txt`](model-checksums.txt).
- The archived material was inspected read-only for this document. No archived
  notebook, video, or evaluation manifest was modified, copied, or regenerated.
- The archive is incomplete. Several scikit-learn model bundles referenced by
  the notebooks are missing, the training data is not present, and no clip
  inventory with ground-truth repetition counts was found. Some saved notebook
  outputs therefore cannot be reproduced from the archive alone.
- The archived notebooks reused their test set as the validation set during
  hyperparameter search, early stopping, and training. That makes every
  reported holdout score a tuned-on-test score, not an independent estimate.

## Canonical model: no located metrics

`models/best_model_2307.keras` is a five-class sequence model with input
`(30, 132)` and roughly 8.66M parameters. No training log, validation split,
classification report, confusion matrix, or test score for this specific model
was located in the archive.

The class order used by the package is documented in
[`../labels.json`](../labels.json) and was established empirically from demo
overlays, not from a metrics report. The plank form and squat stage mappings
remain unverified, and the lunge knee-over-toe check is disabled.

## Archived experiments and why they are excluded

| Archived experiment | What exists | Why it is not a result |
| --- | --- | --- |
| Three-class sequence experiment (curl, plank, squat) | A sequence classifier evaluated on 11 held-out sequences | Only 11 sequences; not the five-class canonical model; inference used an action order that differed from training, so displayed class names could be wrong; the test set was also used during tuning; no rep counts |
| Two-class bicep frame models (Keras and scikit-learn) | Frame-level classifiers and confusion matrices from a random frame split | Adjacent frames from the same clip appear in both train and test, so near-duplicate leakage is likely; the test set doubled as the validation set; these are two-class models, not the shipped five-class model; several saved model bundles are missing |
| Plank form classifiers | Three-class frame-level evaluation of form labels | Frame-level random split with likely leakage; test set used during tuning; predicts form labels, not hold duration; no ground-truth form labels outside the archive |
| Squat stage classifiers | Frame-level stage evaluation | Same leakage and tuning concerns; the stage order used by the package is unverified; no rep-level scoring |
| Plank and squat sequence check | Ten held-out sequences, five per class, two classes only | Too few sequences to support a claim; only two classes; no rep or duration ground truth; not comparable to the five-class model |
| Archived YOLO experiment | Object-detection script under `archive/yolo/`; weights are a separate AGPL-3.0 asset | Detection metrics are not repetition counts; the experiment is not used by the canonical pipeline and is licensed separately under AGPL-3.0 |

The archived numbers are intentionally not repeated here as rows or headline
figures. They describe classifiers on small, leaky, or mismatched splits, and
presenting them next to the current package would invite a comparison the
evidence cannot support.

## Measurement gaps

- **No `true_reps` labels.** No clip was manually annotated with a repetition
  count, so MAE and exact-match cannot be computed.
- **No clip-level or actor-level holdout.** All archived splits are frame-level
  or tiny sequence-level samples.
- **No timing benchmark.** FPS, latency, and memory use were not measured on
  defined hardware.
- **No plank-duration ground truth.** Plank timing is exercised by unit tests,
  but no recorded hold was compared against a stopwatch or annotated duration.
- **No form-label ground truth.** Correct/incorrect form segments were not
  independently labeled, so form feedback has no confusion matrix.
- **No training record for the canonical model.** The data, split, random
  seeds, and training configuration that produced `best_model_2307.keras` were
  not found.

## What would count as evidence

A defensible evaluation would record clips for each exercise with varied
lighting, distance, clothing, body side, speed, and form; split by clip and by
participant; annotate every clip with a manual repetition count; and report MAE
and exact-match per exercise with the number of clips. Plank would need a
duration error separately because it is a hold, not a repetition count. Form
feedback would need independently labeled segments and a confusion matrix.

The harness in [`../scripts/evaluate_reps.py`](../scripts/evaluate_reps.py)
implements manifest validation and MAE/exact-match reporting. It has only been
smoke-tested on a synthetic zero-rep clip. No real manifest or evaluation run
exists, and this repository makes no accuracy claim.
