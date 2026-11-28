# EyeGaze — gaze selection on Android

Look at a cell on the phone screen to select it, close your eyes briefly to confirm — a Vietnamese
communication board (AAC) that speaks phrases and typed messages, entirely offline.
A research project covering the full loop: dataset preparation, model training, rigorous evaluation,
on-device deployment (LiteRT) and a user study — all on-device, no network permission.

> **Status:** v2 rewrite in progress. Milestones M0–M7 (repo and CI, domain layer, dataset pipeline,
> model/training/evaluation, LiteRT export and golden fixtures, Android core domain, Android app) are done; results will be added once trained on the full dataset; see [Roadmap](#roadmap). The legacy v1 code is preserved at commit `db82694`.

## Repository layout

```text
contracts/   Language-neutral specs binding Python and Kotlin (preprocessing, model I/O, golden fixtures)
research/    Python: GazeCapture → dataset → training → evaluation → LiteRT export
android/     Kotlin app: camera → landmarks → gaze → calibration → cell selection + blink confirm
docs/        Architecture, ADRs, evaluation protocol, model card
```

## Quick start (research)

Requires [uv](https://docs.astral.sh/uv/) and Python 3.11.

```bash
make setup
```

```bash
make check
```

```bash
uv --directory research run eyegaze spec
```

## Preparing the dataset

GazeCapture (zip or extracted, flat or `<id>/<id>/` layout) → per-subject landmark files → manifest:

```bash
make models
```

```bash
uv --directory research run eyegaze data landmarks --data /path/to/gazecapture --out runs/landmarks --workers 8
```

```bash
uv --directory research run eyegaze data manifest --landmarks runs/landmarks --out runs/manifest.parquet
```

On Colab use [`research/notebooks/01_prepare_dataset.ipynb`](research/notebooks/01_prepare_dataset.ipynb)
(outputs go to Drive; re-running resumes where it stopped). MediaPipe needs `libgles2 libegl1` on Linux.

## Training and evaluation

```bash
make setup-ml
```

```bash
uv --directory research run eyegaze train --config configs/base.yaml --set data.manifest=runs/manifest.parquet --set data.frames_root=data/gazecapture
```

```bash
uv --directory research run eyegaze evaluate --run runs/base --manifest runs/manifest.parquet --frames-root data/gazecapture --svr
```

```bash
uv --directory research run eyegaze ablation-table runs/* --baseline base
```

Export a trained run to the bundle the app ships (fails if LiteRT and PyTorch disagree):

```bash
make setup-export
```

```bash
uv --directory research run eyegaze export --run runs/base --out models/base --manifest runs/manifest.parquet --frames-root data/gazecapture
```

Experiment configs live in [`research/configs/`](research/configs/) (`base` = E1, `e0_*` = legacy crops,
`e3_*` = ablations). On Colab use
[`research/notebooks/02_train_evaluate.ipynb`](research/notebooks/02_train_evaluate.ipynb) (GPU, resumes from
`last.pt`).

## Android core (JVM, no SDK needed)

```bash
make android-check
```

Runs ktlint plus the `:core:domain` tests, including the golden parity tests that replay
`contracts/golden` through the Kotlin preprocessing and calibration code.

## Android app

Requires the Android SDK (`ANDROID_HOME`) and a model bundle from `eyegaze export`:

```bash
make android-app BUNDLE=models/base
```

```bash
adb install -r android/app/build/outputs/apk/debug/app-debug.apk
```

Without a bundle the app still builds and explains how to add one. The face landmarker model is downloaded at
build time and pinned by SHA-256. The APK requests only the camera permission; network access is stripped from
the merged manifest. Long-press the board for diagnostics (FPS, per-stage latency, accelerator, head pose).

## Key design points

* **Train/serve parity by construction** — the same MediaPipe Face Landmarker and the same crop
  specification ([`contracts/preprocess_spec.v1.json`](contracts/preprocess_spec.v1.json)) are used for
  training data and on the phone; Kotlin is tested against golden tensors produced by the Python reference.
* **Errors in centimetres, per subject** — comparable with published work, and honest about the worst users.
* **Per-user calibration on device** — ridge regression on network embeddings, λ chosen by
  leave-one-target-out cross-validation.
* **Deliberate-blink confirmation** — long blink (400–1500 ms) via blendshapes, cell locked at blink onset.
* **The model knows when it is unsure** — a predicted σ per frame gates selection, adapts smoothing and weights
  calibration (ADR-0011).

Details: [docs/architecture.md](docs/architecture.md) · [ADRs](docs/adr/) ·
[evaluation protocol](docs/evaluation-protocol.md).

## Roadmap

| Milestone | Scope | Status |
|---|---|---|
| M0 | Repo restructure, tooling, CI, ADRs | done |
| M1 | Domain: preprocessing spec + reference sampler, features, geometry, calibration, metrics | done |
| M2 | Dataset pipeline: GazeCapture reader, resumable parallel landmarking, manifest + drop report | done |
| M3 | Model v2, training (on-the-fly crops, resumable), evaluation (E1 accuracy, E2 calibration simulation, E0/E3 ablations), Colab notebook | done |
| M4 | LiteRT export (verified bundle + model card), parity tests, golden fixtures for Android | done |
| M5 | Android `:core:domain`: preprocessing + calibration ports (golden parity), One Euro filter, cell selector, blink FSM, selection engine | done |
| M6 | Android app: CameraX, MediaPipe + LiteRT adapters, verified model bundle, Board screen with diagnostics | done |
| A1 | Predicted gaze uncertainty (`gaze_log_var`, model_io v2): σ-gated selection, σ-adaptive smoothing, σ-weighted calibration, uncertainty metrics | done |
| AAC | Vietnamese communication boards (3×2): offline speech, phrases, two-step keyboard with tone marks, validated board data | done |
| M7 | On-device calibration (3×3×3, σ-weighted, screen cm, 5-point validation) and user profiles bound to model + screen | done |
| M8 | Evaluation mode + session export, laptop demo | next |
| M9 | Hardening, model card, results | |

## Data and license

GazeCapture is licensed for **non-commercial research only**; it is not redistributed here.
