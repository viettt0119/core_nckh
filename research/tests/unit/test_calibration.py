from __future__ import annotations

import numpy as np
import pytest

from eyegaze.domain.calibration import fit_ridge


def _calibration_set(
    n_targets: int = 9, per_target: int = 20, dim: int = 6, noise: float = 0.0, seed: int = 0
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    true_w = rng.normal(size=(dim, 2))
    true_b = np.array([0.5, 0.5])
    centres = rng.normal(size=(n_targets, dim))
    x = np.repeat(centres, per_target, axis=0) + rng.normal(scale=0.05, size=(n_targets * per_target, dim))
    y = x @ true_w + true_b + rng.normal(scale=noise, size=(len(x), 2))
    groups = np.repeat(np.arange(n_targets), per_target)
    return x, y, groups, true_w


def test_recovers_noise_free_linear_map() -> None:
    x, y, groups, _ = _calibration_set()
    model = fit_ridge(x, y, groups, lambdas=(1e-6, 1.0, 100.0))
    assert model.lam == pytest.approx(1e-6)
    np.testing.assert_allclose(model.predict(x), y, atol=1e-3)
    assert model.cv_error < 1e-2


def test_noisy_data_selects_regularization_and_generalizes() -> None:
    x, y, groups, _ = _calibration_set(noise=0.05, seed=1)
    model = fit_ridge(x, y, groups)
    x_test, y_test, _, _ = _calibration_set(noise=0.0, seed=1)
    err = np.linalg.norm(model.predict(x_test) - y_test, axis=1).mean()
    assert err < 0.1
    assert model.cv_error > 0.0


def test_predict_single_vector_and_batch_agree() -> None:
    x, y, groups, _ = _calibration_set()
    model = fit_ridge(x, y, groups)
    np.testing.assert_allclose(model.predict(x[3]), model.predict(x)[3])


def test_constant_feature_column_does_not_break_fit() -> None:
    x, y, groups, _ = _calibration_set()
    x = np.concatenate([x, np.full((len(x), 1), 7.0)], axis=1)
    model = fit_ridge(x, y, groups)
    assert np.all(np.isfinite(model.weights))


def test_requires_at_least_three_targets() -> None:
    x, y, groups, _ = _calibration_set(n_targets=2)
    with pytest.raises(ValueError, match="at least 3"):
        fit_ridge(x, y, groups)


def test_rejects_length_mismatch_and_non_finite() -> None:
    x, y, groups, _ = _calibration_set()
    with pytest.raises(ValueError, match="mismatch"):
        fit_ridge(x[:-1], y, groups)
    y_bad = y.copy()
    y_bad[0, 0] = np.inf
    with pytest.raises(ValueError, match="finite"):
        fit_ridge(x, y_bad, groups)


def test_predict_rejects_wrong_dimension() -> None:
    x, y, groups, _ = _calibration_set()
    model = fit_ridge(x, y, groups)
    with pytest.raises(ValueError, match="features"):
        model.predict(np.zeros((2, x.shape[1] + 1)))


def test_unit_weights_reproduce_the_unweighted_fit() -> None:
    x, y, groups, _ = _calibration_set(noise=0.05, seed=2)
    plain = fit_ridge(x, y, groups)
    weighted = fit_ridge(x, y, groups, sample_weights=np.full(len(x), 3.0))
    np.testing.assert_allclose(weighted.weights, plain.weights, atol=1e-10)
    assert weighted.lam == plain.lam


def test_down_weighted_outliers_are_ignored() -> None:
    from eyegaze.domain.calibration import inverse_variance_weights

    x, y, groups, _ = _calibration_set(noise=0.0, seed=3)
    corrupted = y.copy()
    bad = np.arange(0, len(y), 5)
    corrupted[bad] += 5.0
    log_var = np.zeros((len(y), 2))
    log_var[bad] = 4.0  # the model says: these frames are unreliable
    plain = fit_ridge(x, corrupted, groups)
    weighted = fit_ridge(x, corrupted, groups, sample_weights=inverse_variance_weights(log_var))
    clean = np.setdiff1d(np.arange(len(y)), bad)

    def err(m: object) -> float:
        return float(np.linalg.norm(m.predict(x[clean]) - y[clean], axis=1).mean())  # type: ignore[attr-defined]

    assert err(weighted) < 0.5 * err(plain)


def test_inverse_variance_weights_are_clipped_and_normalized() -> None:
    from eyegaze.domain.calibration import inverse_variance_weights

    w = inverse_variance_weights(np.log(np.array([[1.0, 1.0], [1.0, 1.0], [1e-6, 1e-6], [1e6, 1e6]])), max_ratio=10.0)
    assert w.mean() == pytest.approx(1.0)
    assert w.max() / np.median(w) == pytest.approx(10.0)
    assert np.median(w) / w.min() == pytest.approx(10.0)
    with pytest.raises(ValueError, match="max_ratio"):
        inverse_variance_weights(np.zeros((2, 2)), max_ratio=0.5)


def test_invalid_sample_weights_are_rejected() -> None:
    x, y, groups, _ = _calibration_set()
    with pytest.raises(ValueError, match="shape"):
        fit_ridge(x, y, groups, sample_weights=np.ones(3))
    with pytest.raises(ValueError, match="positive"):
        fit_ridge(x, y, groups, sample_weights=np.zeros(len(x)))
