"""Gaze error metrics.

Two aggregate means are reported because the literature uses both:

* ``frame_mean`` — mean over all frames (iTracker-style, comparable to papers).
* ``subject_mean`` — mean of per-subject means; every person counts once, which
  is what matters for a product that must work for *each* user.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class ErrorSummary:
    n: int
    mean: float
    median: float
    p90: float
    std: float

    def as_dict(self) -> dict[str, float | int]:
        return {"n": self.n, "mean": self.mean, "median": self.median, "p90": self.p90, "std": self.std}


@dataclass(frozen=True, slots=True)
class GazeReport:
    frame: ErrorSummary
    subject_mean: float
    subject_median: float
    per_subject: dict[str, ErrorSummary]

    def as_dict(self) -> dict[str, object]:
        return {
            "frame": self.frame.as_dict(),
            "subject_mean": self.subject_mean,
            "subject_median": self.subject_median,
            "n_subjects": len(self.per_subject),
            "per_subject": {k: v.as_dict() for k, v in sorted(self.per_subject.items())},
        }


def euclidean_errors(pred: FloatArray, target: FloatArray) -> FloatArray:
    p = np.asarray(pred, dtype=np.float64)
    t = np.asarray(target, dtype=np.float64)
    if p.shape != t.shape or p.ndim != 2 or p.shape[1] != 2:
        raise ValueError(f"Expected matching (N, 2) arrays, got {p.shape} and {t.shape}")
    errors: FloatArray = np.linalg.norm(p - t, axis=1)
    return errors


def summarize(errors: FloatArray) -> ErrorSummary:
    e = np.asarray(errors, dtype=np.float64)
    if e.ndim != 1 or e.size == 0:
        raise ValueError("errors must be a non-empty 1-D array")
    return ErrorSummary(
        n=int(e.size),
        mean=float(e.mean()),
        median=float(np.median(e)),
        p90=float(np.percentile(e, 90)),
        std=float(e.std()),
    )


def gaze_report(errors: FloatArray, subject_ids: Sequence[str]) -> GazeReport:
    e = np.asarray(errors, dtype=np.float64)
    ids = np.asarray(subject_ids)
    if len(ids) != len(e):
        raise ValueError(f"Length mismatch: errors={len(e)}, subject_ids={len(ids)}")
    per_subject = {str(sid): summarize(e[ids == sid]) for sid in np.unique(ids)}
    means = np.array([s.mean for s in per_subject.values()], dtype=np.float64)
    return GazeReport(
        frame=summarize(e),
        subject_mean=float(means.mean()),
        subject_median=float(np.median(means)),
        per_subject=per_subject,
    )


# --------------------------------------------------------------------------- uncertainty (ADR-0011)

# For a 2-D Gaussian, the squared Mahalanobis distance is chi-square with 2 dof: P(d² ≤ x) = 1 - exp(-x / 2).
CHI2_2DOF_68 = -2.0 * math.log(1.0 - 0.68)
CHI2_2DOF_95 = -2.0 * math.log(1.0 - 0.95)
DEFAULT_FRACTIONS: tuple[float, ...] = (1.0, 0.9, 0.75, 0.5, 0.25)


def sigma_from_log_var(log_var: FloatArray) -> FloatArray:
    """Scalar uncertainty per sample: RMS of the per-axis standard deviations (cm)."""
    lv = np.asarray(log_var, dtype=np.float64)
    sigma: FloatArray = np.sqrt(np.exp(lv).mean(axis=-1))
    return sigma


def rankdata(values: FloatArray) -> FloatArray:
    """Ranks starting at 1, ties receive their average rank (as scipy's ``rankdata``)."""
    x = np.asarray(values, dtype=np.float64)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=np.float64)
    sorted_x = x[order]
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and sorted_x[j + 1] == sorted_x[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return ranks


def spearman(a: FloatArray, b: FloatArray) -> float:
    """Spearman rank correlation; NaN when either input is constant."""
    ra, rb = rankdata(a), rankdata(b)
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


@dataclass(frozen=True, slots=True)
class UncertaintyReport:
    """How useful the predicted σ is.

    * ``spearman`` — rank correlation between σ and the actual error (higher = σ ranks bad frames correctly).
    * ``coverage_68/95`` — share of errors inside the predicted 68 % / 95 % ellipse (ideal: 0.68 / 0.95).
    * ``sparsification`` — mean error after keeping only the most confident fraction of frames, i.e. what
      gating on σ buys; ``oracle`` keeps the frames with the lowest *true* error (best possible ordering).
    * ``ause`` — mean gap between the two curves (0 = σ orders frames perfectly).
    """

    n: int
    mean_sigma: float
    spearman: float
    coverage_68: float
    coverage_95: float
    sparsification: dict[str, float]
    oracle: dict[str, float]
    ause: float

    def as_dict(self) -> dict[str, object]:
        return {
            "n": self.n,
            "mean_sigma": self.mean_sigma,
            "spearman": self.spearman,
            "coverage_68": self.coverage_68,
            "coverage_95": self.coverage_95,
            "sparsification": self.sparsification,
            "oracle": self.oracle,
            "ause": self.ause,
        }


def uncertainty_report(
    pred: FloatArray,
    target: FloatArray,
    log_var: FloatArray,
    fractions: Sequence[float] = DEFAULT_FRACTIONS,
) -> UncertaintyReport:
    p = np.asarray(pred, dtype=np.float64)
    t = np.asarray(target, dtype=np.float64)
    lv = np.asarray(log_var, dtype=np.float64)
    if not (p.shape == t.shape == lv.shape) or p.ndim != 2 or p.shape[1] != 2 or len(p) == 0:
        raise ValueError(f"Expected matching non-empty (N, 2) arrays, got {p.shape}, {t.shape}, {lv.shape}")
    if not all(0.0 < f <= 1.0 for f in fractions):
        raise ValueError("fractions must be in (0, 1]")
    errors = np.linalg.norm(p - t, axis=1)
    sigma = sigma_from_log_var(lv)
    mahalanobis_sq = ((t - p) ** 2 / np.exp(lv)).sum(axis=1)

    def keep_best(score: FloatArray, fraction: float) -> float:
        k = max(1, round(fraction * len(errors)))
        return float(errors[np.argsort(score, kind="mergesort")[:k]].mean())

    sparsification = {f"{f:.2f}": keep_best(sigma, f) for f in fractions}
    oracle = {f"{f:.2f}": keep_best(errors, f) for f in fractions}
    ause = float(np.mean([sparsification[k] - oracle[k] for k in sparsification]))
    return UncertaintyReport(
        n=len(errors),
        mean_sigma=float(sigma.mean()),
        spearman=spearman(sigma, errors),
        coverage_68=float((mahalanobis_sq <= CHI2_2DOF_68).mean()),
        coverage_95=float((mahalanobis_sq <= CHI2_2DOF_95).mean()),
        sparsification=sparsification,
        oracle=oracle,
        ause=ause,
    )
