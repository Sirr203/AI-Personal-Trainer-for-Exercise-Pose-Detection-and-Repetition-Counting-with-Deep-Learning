# AI Personal Trainer

Exercise pose detection and repetition counting with **MediaPipe Pose** and a
**Keras action classifier**. A video or webcam feed is turned into an annotated
overlay with per-exercise rep counts, stage feedback, and a JSON run summary.

> **Project status: completed university capstone prototype.**
> This repository is a finished capstone snapshot, not an actively developed
> product. No rep-count accuracy has been measured yet. The plank and squat
> class mappings are still unverified, and the lunge knee-over-toe check is
> disabled. See
> [Results: rep counting not evaluated](#results-rep-counting-not-evaluated).

The canonical pipeline is the Keras + MediaPipe variant. The older YOLO
experiment is preserved under [`archive/yolo/`](archive/yolo/) for provenance
and is **not** part of the main installation.

## Architecture

```mermaid
flowchart LR
    A["Video file or webcam"] --> B["Orientation<br/>--rotate / --mirror"]
    B --> C["MediaPipe Pose<br/>33 landmarks"]
    C --> D{"--exercise forced?"}
    D -- no --> E["Keras action model<br/>30 x 132 input, 5 classes"]
    E --> F["3-vote mode switch"]
    D -- yes --> G["Exercise analyzer"]
    F --> G
    C --> G
    L["labels.json"] --> G
    G --> H["Rep counts, plank timer,<br/>form checks"]
    H --> I["Overlay + JSON summary"]
    I --> J["Optional annotated MP4"]
```

- **Action model:** `models/best_model_2307.keras`, input `(30, 132)`
  (30 frames x 33 landmarks x 4 values), 5 outputs, ~8.66M parameters.
- **Detail models:** scikit-learn logistic regression / SVC models for plank
  form, squat stage, and lunge stage.
- **Heuristics:** bicep curl and situp counting use joint angles, not ML models.
- **Mappings:** `labels.json` records every class mapping and whether it is
  confirmed or experimental. Unknown states are reported as `unknown`, never
  silently counted.

## Exercise support

| Exercise | Counting / measurement | Form feedback | Maturity |
| --- | --- | --- | --- |
| Bicep curl | Elbow-angle state machine, left and right arms | Elbow drift, peak contraction | Prototype; thresholds untuned |
| Squat | LR stage classifier (36 features) | Foot and knee placement ratios | **Experimental**; stage order unverified |
| Lunge | SVC stage classifier (52 features) | Knee/back angles; knee-over-toe **disabled** | **Experimental**; stage classes from model metadata |
| Plank | LR form classifier (68 scaled features) + timestamp timer | 3-class form label | **Experimental**; form order unverified, timer logic tested |
| Situp | Hip-angle state machine | Back-angle and leg-stability feedback with a hold window | Prototype; thresholds untuned |

### Mapping status

| Mapping | Values | Status | Evidence |
| --- | --- | --- | --- |
| Action classes | `0=curl, 1=lunge, 2=plank, 3=situp, 4=squat` | Confirmed empirically | Overlays in the project demo show LUNGE, SQUAT, SITUP, and CURL; plank is index 2 by elimination |
| Plank form | `0=correct, 1=high_back, 2=low_back` | **Unverified** | Legacy prototype order; only used to run the timer |
| Squat stage | `0=down, 1=up` | **Unverified** | Legacy fallback; a reversed mapping would flip the rep direction |
| Lunge stage | `D=down, I=init, M=mid` | Confirmed from model metadata | The SVC exposes `classes_ == ['D', 'I', 'M']` |
| Lunge knee-over-toe | numeric `0/1`, meaning unknown | **Disabled** | The legacy code compared predictions to `"Error"`, which never matched |

`labels.json` is authoritative. The CLI prints a warning for each unverified or
disabled mapping. To promote a mapping, run
[`scripts/probe_labels.py`](scripts/probe_labels.py) on clips with known form,
then update the status and evidence in `labels.json` — do not guess.

## Quickstart

Requires **Python 3.10** (the project is pinned to 3.10 because of the model
artifacts).

```bash
git clone https://github.com/Sirr203/AI-Personal-Trainer-for-Exercise-Pose-Detection-and-Repetition-Counting-with-Deep-Learning.git
cd AI-Personal-Trainer-for-Exercise-Pose-Detection-and-Repetition-Counting-with-Deep-Learning
python -m venv .venv
```

Activate the environment:

```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
```

```bash
# macOS / Linux
source .venv/bin/activate
```

Install and run:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps

# Webcam (index 0)
python -m ai_trainer --source 0

# Video file, annotated output, no GUI window
python -m ai_trainer --source clip.mp4 --output outputs/annotated.mp4 --no-display

# Force one exercise (skips the action model and its 104 MB weights)
python -m ai_trainer --source clip.mp4 --exercise squat

# Upside-down phone clip
python -m ai_trainer --source clip.mp4 --rotate 180
```

The app prints a JSON summary when it finishes and writes an `mp4v` video when
`--output` is given. A demo clip is not bundled; point `--source` at your own
footage. Full-body visibility is required for every exercise.

### CLI flags

| Flag | Meaning |
| --- | --- |
| `--source <path\|0>` | Video file path or camera index (`0` = default webcam) |
| `--model-dir <dir>` | Directory containing the model artifacts (default: `models/`) |
| `--output <path>` | Write the annotated video |
| `--no-display` | Do not open a GUI window (headless/server use) |
| `--rotate {0,90,180,270}` | Rotate the source clockwise before inference (default `0`) |
| `--mirror` | Mirror the final view horizontally (default off) |
| `--exercise <name>` | Force `bicep_curl`, `plank`, `squat`, `lunge`, or `situp` |
| `--labels <path>` | Alternate `labels.json` |
| `--version` | Print the package version |

Auto mode requires `best_model_2307.keras`; forced mode does not. Mode switches
require three consecutive action votes, and every switch resets the analyzer
state so counts never leak across exercises.

## Model artifacts

The seven model artifacts are distributed as assets on the
[`v0.1.0` GitHub Release](https://github.com/Sirr203/AI-Personal-Trainer-for-Exercise-Pose-Detection-and-Repetition-Counting-with-Deep-Learning/releases/tag/v0.1.0);
they are not tracked in Git. From a clone of this repository:

```bash
mkdir -p models
gh release download v0.1.0 --pattern "*.keras" --pattern "*.pkl" --dir models
(cd models && sha256sum -c ../docs/model-checksums.txt)
```

If `gh` is unavailable, download the same seven files from the release page
into `models/`. The files are:

```text
models/best_model_2307.keras      # action model (Keras 3)
models/plank_LR_model.pkl         # plank form (68 features)
models/plank_input_scaler.pkl
models/squat_LR_model.pkl         # squat stage (36 features)
models/lunge_stage_SVC_model.pkl  # lunge stage (52 features)
models/lunge_err_LR_model.pkl     # reserved for the disabled error check
models/lunge_input_scaler.pkl
```

The action model is ~104 MB, above GitHub's 100 MB per-file limit. Keeping the
weights out of Git also keeps clones small, and the model-contract and smoke
tests skip when `models/` is empty. See
[`docs/model-checksums.txt`](docs/model-checksums.txt) for the SHA256 values and
[`docs/release-checklist.md`](docs/release-checklist.md) for the verification
procedure.

`archive/yolo/best.pt` is a **separate** AGPL-3.0 release asset. It is not part
of the MIT source tree and is not required by `python -m ai_trainer`.

## Results: rep counting not evaluated

**No accuracy, precision, recall, F1, latency, FPS, or plank-duration numbers
are claimed for the current `ai_trainer` package.** The project has no
ground-truth rep-count dataset, and the archived prototype measurements are not
benchmarks. See [`docs/prototype-results.md`](docs/prototype-results.md) for the
archive provenance, leakage caveats, and the measurements that were deliberately
excluded.

The harness in [`scripts/evaluate_reps.py`](scripts/evaluate_reps.py) has only
been smoke-tested on a synthetic zero-rep clip. That verifies plumbing, not
accuracy. Until real clips are manually annotated and scored, treat every count
as a prototype output and prefer `--exercise` for deterministic demos.

## Reliability fixes in P0

- Plank time now accumulates from real frame timestamps (file position or
  monotonic clock), not a hardcoded 0.033 s; unit-tested at 24, 30, and 60 FPS.
- No pose, missing models, and unmapped classes produce `unknown` instead of
  false counts.
- Mode changes reset both the outgoing and incoming exercise state.
- Situp feedback is held for a short window instead of flickering every frame.
- Zero-length vectors and zero shoulder/foot widths are guarded.
- Global warning suppression was removed; only the benign sklearn feature-name
  warning is scoped away.
- Mutable default arguments were removed from analyzer signatures.

## Testing and CI

```bash
ruff check src scripts tests
python -m pytest -q
```

The suite covers angle math, frame orientation, synthetic state-machine
sequences for all five exercises, plank timing at multiple FPS values, the
`labels.json` schema, model shape/feature/class contracts, and a headless smoke
run on a generated clip. Model-contract and smoke tests **skip when weights are
absent**, so CI never downloads them. The GitHub Actions workflow in
[`.github/workflows/ci.yml`](.github/workflows/ci.yml) installs the pinned
dependencies, lints, and runs the tests.

Local verification was performed on Windows with Python 3.10.11. Install from
`requirements.txt` to match the scikit-learn version used to fit the pickles;
with a newer scikit-learn you will see `InconsistentVersionWarning` at load
time.

## Limitations

- **No ground-truth evaluation.** Counts and feedback are unvalidated.
- **Experimental mappings.** Plank form and squat stage may be wrong or
  reversed; lunge knee-over-toe is disabled.
- **Single person only.** MediaPipe Pose tracks one body; extra people in frame
  can confuse landmark assignment.
- **Full-body visibility required.** Occlusion, loose clothing, extreme camera
  angles, and poor lighting lead to `unknown` or dropped counts.
- **Action switching is heuristic.** The action model can misclassify
  transitions; three-vote debouncing reduces flicker but does not eliminate it.
- **Thresholds are inherited.** Angle cutoffs, visibility cutoffs, the 0.4
  action-confidence threshold, and the vote count were carried from the
  prototype and not tuned on a validation set.
- **Bicep curl counts per arm.** There is no combined "both arms" rep metric.
- **No performance claims.** The pipeline decodes and runs inference on every
  frame; webcam frame rate depends on the CPU and is not benchmarked.
- **Pinned environment.** Python 3.10, TensorFlow 2.16.1, Keras 3.10.0,
  MediaPipe 0.10.21, and scikit-learn 1.1.2 are the supported versions.
- **Archived YOLO code is AGPL-3.0.** It is not installed by the main
  requirements and may not be relicensed under MIT.

## Future work

- Rep-count evaluation with a manually annotated, clip-level holdout set.
- A web demo that does not depend on a local webcam.
- Retraining with clip-level train/validation/test splits and actor separation.
- Replacing the archived YOLO detector with a permissively licensed detector.

## Project layout

```text
src/ai_trainer/
  cli.py          command-line flags
  pipeline.py     video loop, orientation, mode switching, output
  detector.py     model loading, exercise routing, state reset
  analyzers.py    five exercise state machines
  geometry.py     angle/distance helpers and frame transforms
  landmarks.py    MediaPipe feature orders and extraction
  classifier.py   sliding-window action classifier
  labels.py       labels.json loader and experimental warnings
  evaluation.py   manifest validation, rep metrics, result CSV
  rendering.py    overlay panels
scripts/
  probe_labels.py empirical label mapping on known clips
  evaluate_reps.py rep-count evaluation harness
tests/            unit, contract, and headless smoke tests
labels.json       mapping provenance and feature contracts
archive/yolo/     archived YOLO experiment (AGPL-3.0; weights are a separate asset)
```

## Contributors and acknowledgements

<!-- TODO: fill in contributor names, roles, supervisor, institution, and any data/tooling acknowledgements. -->
[Contributors and acknowledgements to be completed.]

## License

The main source tree is licensed under the [MIT License](LICENSE). The archived
YOLO variant in `archive/yolo/` is a separate work under AGPL-3.0, and its
`best.pt` weights are distributed as a separate AGPL-3.0 release asset; see
[`NOTICE`](NOTICE) and [`archive/yolo/LICENSE`](archive/yolo/LICENSE).
Third-party libraries retain their own licenses.
