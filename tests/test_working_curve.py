import math

import numpy as np
import pytest
from scipy import stats

from resin_predictor.working_curve import fit_working_curve, predict_cure_depth, predict_exposure


def test_exact_jacobs_curve_recovers_dp_and_ec():
    exposures = np.array([20.0, 40.0, 80.0, 160.0, 320.0])
    cure_depths = 100.0 * np.log(exposures / 10.0)
    fit = fit_working_curve(exposures, cure_depths)

    assert fit.dp_um == pytest.approx(100.0)
    assert fit.ec_mJ_per_cm2 == pytest.approx(10.0)
    assert fit.lack_of_fit_warning is None
    assert fit.linear.r_squared == pytest.approx(1.0)

    predicted = predict_cure_depth(fit, 40.0)
    assert predicted.cure_depth_um == pytest.approx(100.0 * math.log(4.0))
    assert predicted.interval_low_um == pytest.approx(predicted.cure_depth_um)
    assert predicted.interval_high_um == pytest.approx(predicted.cure_depth_um)
    assert predicted.outside_measured_range is False

    exposure = predict_exposure(fit, predicted.cure_depth_um)
    assert exposure.exposure_mJ_per_cm2 == pytest.approx(40.0)
    assert exposure.interval_unbounded is False
    assert exposure.outside_measured_range is False


def test_range_flags_follow_the_requested_exposure_and_cure_depth():
    exposures = np.array([20.0, 40.0, 80.0, 160.0])
    cure_depths = 80.0 * np.log(exposures / 8.0)
    fit = fit_working_curve(exposures, cure_depths)

    assert predict_cure_depth(fit, 10.0).outside_measured_range is True
    assert predict_cure_depth(fit, 400.0).outside_measured_range is True
    assert predict_cure_depth(fit, 20.0).outside_measured_range is False

    below = predict_exposure(fit, fit.cure_depth_min_um / 2.0)
    assert below.outside_measured_range is True
    above = predict_exposure(fit, fit.cure_depth_max_um * 2.0)
    assert above.outside_measured_range is True


def test_prediction_interval_matches_the_textbook_formula():
    exposures = np.array([10.0, 20.0, 40.0, 80.0])
    cure_depths = np.array([12.0, 28.0, 45.0, 61.0])
    fit = fit_working_curve(exposures, cure_depths)
    log_exposure = np.log(exposures)
    design = np.column_stack([np.ones(4), log_exposure])
    beta = np.linalg.solve(design.T @ design, design.T @ cure_depths)
    residual = cure_depths - design @ beta
    scale = float(residual @ residual) / 2.0
    x0 = math.log(30.0)
    x_bar = float(log_exposure.mean())
    sxx = float(np.sum((log_exposure - x_bar) ** 2))
    standard_error = math.sqrt(scale * (1.0 + 0.25 + (x0 - x_bar) ** 2 / sxx))
    t_critical = float(stats.t.ppf(0.975, 2))
    mean = float(beta[0] + beta[1] * x0)

    predicted = predict_cure_depth(fit, 30.0)
    assert predicted.cure_depth_um == pytest.approx(mean)
    assert predicted.interval_high_um - predicted.cure_depth_um == pytest.approx(t_critical * standard_error)
    assert predicted.outside_measured_range is False


def test_scaled_interval_matches_a_finite_difference_gradient():
    exposures = np.array([10.0, 20.0, 40.0, 80.0, 160.0])
    cure_depths = np.array([20.0, 55.0, 95.0, 130.0, 150.0])
    fit = fit_working_curve(exposures, cure_depths)
    delta = 0.001
    exposure = 30.0
    log_exposure = math.log(exposure)

    def mean_cure_depth(intercept, dp_um):
        return (intercept + dp_um * log_exposure) / (1.0 + delta * dp_um)

    step = 1e-6
    intercept = fit.intercept_um
    dp_um = fit.dp_um
    gradient_intercept = (
        mean_cure_depth(intercept + step, dp_um) - mean_cure_depth(intercept - step, dp_um)
    ) / (2.0 * step)
    gradient_dp = (
        mean_cure_depth(intercept, dp_um + step) - mean_cure_depth(intercept, dp_um - step)
    ) / (2.0 * step)
    gradient = np.array([gradient_intercept, gradient_dp])
    variance = float(gradient @ fit.linear.covariance @ gradient) + fit.linear.scale_variance
    half = fit.linear.t_critical(0.95) * math.sqrt(variance)

    predicted = predict_cure_depth(fit, exposure, delta_per_um=delta)
    assert predicted.cure_depth_um == pytest.approx(mean_cure_depth(intercept, dp_um))
    assert predicted.interval_high_um - predicted.cure_depth_um == pytest.approx(half, rel=1e-5)


def test_inverse_interval_sits_on_the_cure_depth_band():
    exposures = np.array([10.0, 20.0, 40.0, 80.0, 160.0])
    cure_depths = np.array([20.0, 55.0, 95.0, 130.0, 150.0])
    fit = fit_working_curve(exposures, cure_depths)
    delta = 0.001
    target = 80.0
    exposure = predict_exposure(fit, target, delta_per_um=delta)

    assert exposure.interval_unbounded is False
    low = predict_cure_depth(fit, exposure.interval_low_mJ_per_cm2, delta_per_um=delta)
    high = predict_cure_depth(fit, exposure.interval_high_mJ_per_cm2, delta_per_um=delta)
    assert low.interval_high_um == pytest.approx(target, rel=1e-4, abs=1e-4)
    assert high.interval_low_um == pytest.approx(target, rel=1e-4, abs=1e-4)
    assert exposure.interval_low_mJ_per_cm2 <= exposure.exposure_mJ_per_cm2 <= exposure.interval_high_mJ_per_cm2


def test_weighted_fit_ignores_an_imprecise_point():
    exposures = np.exp(np.array([1.0, 2.0, 3.0]))
    cure_depths = np.array([10.0, 100.0, 40.0])
    ordinary = fit_working_curve(exposures, cure_depths)
    weighted = fit_working_curve(exposures, cure_depths, np.array([1.0, 1e8, 1.0]))

    assert ordinary.dp_um == pytest.approx(15.0)
    assert ordinary.intercept_um == pytest.approx(20.0)
    assert weighted.dp_um == pytest.approx(15.0, rel=1e-6)
    assert weighted.intercept_um == pytest.approx(-5.0, abs=1e-4)


def test_curved_residuals_keep_the_two_parameter_jacobs_fit():
    exposures = np.array([20.0, 40.0, 80.0, 160.0, 320.0])
    log_exposure = np.log(exposures)
    cure_depths = 100.0 * np.log(exposures / 10.0) + 8.0 * (log_exposure - log_exposure.mean()) ** 2
    fit = fit_working_curve(exposures, cure_depths)
    design = np.column_stack([np.ones(5), log_exposure])
    beta = np.linalg.lstsq(design, cure_depths, rcond=None)[0]

    assert fit.lack_of_fit_warning is not None
    assert "two-parameter" in fit.lack_of_fit_warning
    assert fit.dp_um == pytest.approx(beta[1])
    assert fit.intercept_um == pytest.approx(beta[0])


def test_too_few_points_and_a_falling_curve_are_rejected():
    with pytest.raises(ValueError, match="at least 3"):
        fit_working_curve(np.array([10.0, 20.0]), np.array([10.0, 20.0]))
    with pytest.raises(ValueError, match="penetration depth"):
        fit_working_curve(np.array([10.0, 20.0, 40.0]), np.array([50.0, 40.0, 10.0]))
