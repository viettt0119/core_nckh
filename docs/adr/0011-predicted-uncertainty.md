# ADR-0011: Predict gaze uncertainty alongside the gaze

- **Status:** Accepted
- **Date:** 2026-11-28

## Context

A gaze estimate is not equally trustworthy on every frame: head turned, eyes half closed, poor light or
motion blur all make it worse. With only a point estimate, the app cannot tell a good frame from a bad one,
so bad frames move the hover cell and can end in a wrong selection. Alternatives considered: predicting
screen coordinates directly (ties the model to one device), or per-cell probabilities (ties it to one grid).

## Decision

* The network gets a third output `gaze_log_var` (per-axis log-variance of the gaze error, cm²), bounded to
  ±6 with a scaled `tanh` so `exp()` stays finite in FP16 on the GPU delegate. `contracts/model_io.v2.json`.
* Training adds a Gaussian NLL term weighted by `optim.uncertainty_weight` (0.1). The NLL uses the **detached**
  mean, and by default (`model.uncertainty_detach`) the variance head reads detached features: learning σ can
  never trade away gaze accuracy, which stays the primary objective and the model-selection metric.
* Scalar σ = RMS of the per-axis standard deviations, identical in Python (`sigma_from_log_var`) and Kotlin
  (`GazePrediction.sigmaCm`).
* Uses on device: (1) frames with σ > `maxSigmaCm` (4 cm, tune after E1) do not move the hover, and a
  second of unreliable tracking clears it, so a blink cannot select a stale cell; (2) the One Euro cutoff is
  scaled by `referenceSigmaCm / σ` (≥ 0.25), smoothing noisy frames more; (3) calibration can weight frames by
  1/σ² (clipped to 10× around the median); (4) the cursor is drawn with a 1σ radius at physical size.
* Evaluation reports Spearman(σ, error), 68 %/95 % ellipse coverage, the sparsification curve (error after
  keeping the most confident x % of frames) with its oracle, and AUSE; E2 compares weighted vs plain ridge.
* Checkpoint format becomes `eyegaze-v3`; v2 checkpoints are refused with an explanation.

## Consequences

The app can refuse to act on frames it should not trust — the main lever for fewer false selections — and
the report gains a measurable, novel-for-this-project result (how well σ predicts error). Cost: one more
output through every layer (model, export, contract, golden fixtures, Kotlin), all covered by tests; models
trained before this change must be retrained.
