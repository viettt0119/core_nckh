# ADR-0007: On-device ridge-regression calibration

- **Status:** Accepted
- **Date:** 2026-11-19

## Context

Legacy calibration fitted an affine map on 5 direction targets. EyeMU fits SVR on CNN embeddings plus eye-corner and face geometry from a multi-round 3×3 grid.

## Decision

Closed-form ridge regression from standardized `[embedding, gaze_cm, pose]` to normalized screen coordinates, bias unpenalized, λ chosen by leave-one-*target*-out CV. 3×3 grid × 3 rounds plus a 5-point validation. SVR is evaluated offline (E2) and adopted only if clearly better.

## Implementation notes (M7)

* Targets are expressed in **screen-plane cm** (top-left origin), so CV and validation errors are physical and
  isotropic; `CalibratedMapper` converts back to normalized coordinates.
* Each target: 0.5 s settle (saccade) + 1.0 s collection of frames with a visible face and open eyes; targets
  with fewer than 6 frames are repeated (up to 2×); all 9 positions must end with enough frames.
* The fit is σ-weighted (ADR-0011). Validation uses 5 points **off** the calibration grid and also reports the
  uncalibrated error on the same frames, so the user sees what calibration bought. Accepted at ≤ 3 cm.
* A stored calibration is bound to the model SHA-256 and the screen signature; a retrained model or another
  screen makes it stale and the app falls back to the uncalibrated mapping until recalibrated.

## Consequences

Tens of milliseconds in plain Kotlin, no native ML library. Leave-one-target-out CV gives an honest error estimate shown to the user.
