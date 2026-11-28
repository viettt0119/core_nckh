from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from eyegaze.domain.geometry import Box, ScreenGeometry
from eyegaze.domain.metrics import euclidean_errors, gaze_report, summarize

PHONE = ScreenGeometry.from_dpi(width_px=1080, height_px=2340, xdpi=400.0, ydpi=400.0)


def test_box_validation() -> None:
    assert Box(1, 2, 4, 6).cx == pytest.approx(3.0)
    with pytest.raises(ValueError, match="positive"):
        Box(0, 0, 0, 1)
    with pytest.raises(ValueError, match="finite"):
        Box(float("nan"), 0, 1, 1)


def test_screen_points_below_camera_have_negative_y() -> None:
    centre = PHONE.screen_norm_to_camera_cm(np.array([0.5, 0.5]))
    assert centre[0] == pytest.approx(0.0, abs=1e-9)  # default camera is top-centre
    assert centre[1] < 0.0


@given(sx=st.floats(-0.5, 1.5), sy=st.floats(-0.5, 1.5))
def test_camera_screen_roundtrip(sx: float, sy: float) -> None:
    s = np.array([sx, sy])
    np.testing.assert_allclose(PHONE.camera_cm_to_screen_norm(PHONE.screen_norm_to_camera_cm(s)), s, atol=1e-9)


def test_screen_delta_to_cm_uses_physical_size() -> None:
    d = PHONE.screen_norm_delta_to_cm(np.array([1.0, 1.0]))
    assert d[0] == pytest.approx(1080 / 400 * 2.54)
    assert d[1] == pytest.approx(2340 / 400 * 2.54)


def test_euclidean_errors_and_summary() -> None:
    e = euclidean_errors(np.array([[0.0, 0.0], [3.0, 4.0]]), np.zeros((2, 2)))
    np.testing.assert_allclose(e, [0.0, 5.0])
    s = summarize(e)
    assert s.mean == pytest.approx(2.5)
    assert s.n == 2


def test_subject_mean_weights_each_person_equally() -> None:
    errors = np.array([1.0] * 9 + [5.0])
    subjects = ["a"] * 9 + ["b"]
    report = gaze_report(errors, subjects)
    assert report.frame.mean == pytest.approx(1.4)
    assert report.subject_mean == pytest.approx(3.0)
    assert set(report.as_dict()["per_subject"]) == {"a", "b"}  # type: ignore[arg-type]


def test_metric_input_validation() -> None:
    with pytest.raises(ValueError, match="matching"):
        euclidean_errors(np.zeros((2, 2)), np.zeros((3, 2)))
    with pytest.raises(ValueError, match="non-empty"):
        summarize(np.array([]))
    with pytest.raises(ValueError, match="mismatch"):
        gaze_report(np.zeros(2), ["a"])


# --------------------------------------------------------------------------- uncertainty metrics

from eyegaze.domain.metrics import rankdata, sigma_from_log_var, spearman, uncertainty_report  # noqa: E402


def test_rankdata_averages_ties_and_spearman_edge_cases() -> None:
    np.testing.assert_allclose(rankdata(np.array([10.0, 20.0, 10.0, 30.0])), [1.5, 3.0, 1.5, 4.0])
    assert spearman(np.array([1.0, 2.0, 3.0]), np.array([10.0, 20.0, 30.0])) == pytest.approx(1.0)
    assert spearman(np.array([1.0, 2.0, 3.0]), np.array([3.0, 2.0, 1.0])) == pytest.approx(-1.0)
    assert np.isnan(spearman(np.array([1.0, 1.0]), np.array([1.0, 2.0])))


def test_sigma_from_log_var() -> None:
    np.testing.assert_allclose(sigma_from_log_var(np.log(np.array([[4.0, 4.0], [1.0, 9.0]]))), [2.0, np.sqrt(5.0)])


def test_calibrated_gaussian_errors_give_nominal_coverage_and_useful_ranking() -> None:
    rng = np.random.default_rng(0)
    n = 20_000
    sigma = rng.uniform(0.5, 4.0, size=n)
    target = rng.normal(size=(n, 2))
    pred = target + rng.normal(size=(n, 2)) * sigma[:, None]
    log_var = np.log(np.repeat(sigma[:, None] ** 2, 2, axis=1))
    report = uncertainty_report(pred, target, log_var)
    assert report.coverage_68 == pytest.approx(0.68, abs=0.015)
    assert report.coverage_95 == pytest.approx(0.95, abs=0.01)
    assert report.spearman > 0.5
    assert report.sparsification["0.50"] < report.sparsification["1.00"]  # gating on σ lowers error
    assert report.oracle["0.50"] <= report.sparsification["0.50"]
    assert report.ause > 0


def test_overconfident_sigma_is_detected_by_low_coverage() -> None:
    rng = np.random.default_rng(1)
    target = rng.normal(size=(5000, 2))
    pred = target + rng.normal(size=(5000, 2)) * 2.0
    report = uncertainty_report(pred, target, np.full((5000, 2), np.log(0.25)))  # claims σ = 0.5
    assert report.coverage_68 < 0.2
    assert np.isnan(report.spearman)  # constant σ cannot rank anything


def test_uncertainty_report_validation() -> None:
    with pytest.raises(ValueError, match="matching"):
        uncertainty_report(np.zeros((2, 2)), np.zeros((2, 2)), np.zeros((3, 2)))
    with pytest.raises(ValueError, match="fractions"):
        uncertainty_report(np.zeros((2, 2)), np.zeros((2, 2)), np.zeros((2, 2)), fractions=(0.0,))
