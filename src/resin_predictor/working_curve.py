"""Jacobs working-curve fit and cure-depth / exposure predictions."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

from resin_predictor.regression import LinearFit, fit_linear, residuals_curve

_SEARCH_SPAN = 12.0


@dataclass(frozen=True)
class WorkingCurveFit:
    linear: LinearFit
    ec_mJ_per_cm2: float
    exposure_min_mJ_per_cm2: float
    exposure_max_mJ_per_cm2: float
    cure_depth_min_um: float
    cure_depth_max_um: float
    lack_of_fit_warning: str | None

    @property
    def intercept_um(self) -> float:
        return float(self.linear.coefficients[0])

    @property
    def dp_um(self) -> float:
        return float(self.linear.coefficients[1])


@dataclass(frozen=True)
class CureDepthPrediction:
    exposure_mJ_per_cm2: float
    cure_depth_um: float
    interval_low_um: float
    interval_high_um: float
    outside_measured_range: bool
    dp_um: float
    ec_mJ_per_cm2: float


@dataclass(frozen=True)
class ExposurePrediction:
    cure_depth_um: float
    exposure_mJ_per_cm2: float
    interval_low_mJ_per_cm2: float | None
    interval_high_mJ_per_cm2: float | None
    interval_unbounded: bool
    outside_measured_range: bool
    dp_um: float
    ec_mJ_per_cm2: float


def fit_working_curve(
    exposures_mJ_per_cm2: np.ndarray,
    cure_depths_um: np.ndarray,
    uncertainties_um: np.ndarray | None = None,
) -> WorkingCurveFit:
    """Fit Cd = Dp * ln(E / Ec) by regression of cure depth on ln(exposure)."""
    exposures = np.asarray(exposures_mJ_per_cm2, dtype=float)
    cure_depths = np.asarray(cure_depths_um, dtype=float)
    if exposures.ndim != 1 or cure_depths.ndim != 1 or exposures.shape != cure_depths.shape:
        raise ValueError("Exposures and cure depths must be one-dimensional and the same length.")
    if exposures.size < 3:
        raise ValueError("The working curve needs at least 3 points.")
    if np.any(exposures <= 0.0) or not np.all(np.isfinite(exposures)):
        raise ValueError("Exposures must be finite and positive.")
    if not np.all(np.isfinite(cure_depths)):
        raise ValueError("Cure depths must be finite.")
    _require_distinct(exposures, "Exposures")
    weights = _weights_from_uncertainties(uncertainties_um, exposures.shape)
    log_exposure = np.log(exposures)
    linear = fit_linear(np.column_stack([np.ones(exposures.size), log_exposure]), cure_depths, weights)
    dp_um = float(linear.coefficients[1])
    intercept = float(linear.coefficients[0])
    if not math.isfinite(dp_um) or dp_um <= 0.0:
        raise ValueError(
            "The fitted penetration depth is not positive, so this series does not follow a rising Jacobs curve."
        )
    log_ec = -intercept / dp_um
    if not math.isfinite(log_ec) or abs(log_ec) > 700.0:
        raise ValueError("The fitted critical energy is outside a usable range.")
    curves, p_value = residuals_curve(log_exposure, cure_depths, weights)
    return WorkingCurveFit(
        linear=linear,
        ec_mJ_per_cm2=math.exp(log_ec),
        exposure_min_mJ_per_cm2=float(np.min(exposures)),
        exposure_max_mJ_per_cm2=float(np.max(exposures)),
        cure_depth_min_um=float(np.min(cure_depths)),
        cure_depth_max_um=float(np.max(cure_depths)),
        lack_of_fit_warning=_lack_of_fit_warning(p_value) if curves else None,
    )


def predict_cure_depth(
    fit: WorkingCurveFit,
    exposure_mJ_per_cm2: float,
    delta_per_um: float = 0.0,
    confidence: float = 0.95,
) -> CureDepthPrediction:
    """Predict cure depth at one exposure.

    ``delta_per_um`` is the Beer–Lambert change in 1/Dp relative to the fitted resin.
    Zero keeps the measured curve.
    """
    if exposure_mJ_per_cm2 <= 0.0 or not math.isfinite(exposure_mJ_per_cm2):
        raise ValueError("Exposure must be finite and positive.")
    log_exposure = math.log(exposure_mJ_per_cm2)
    mean, half, _ = _mean_and_half(fit, log_exposure, delta_per_um, confidence)
    return CureDepthPrediction(
        exposure_mJ_per_cm2=float(exposure_mJ_per_cm2),
        cure_depth_um=mean,
        interval_low_um=mean - half,
        interval_high_um=mean + half,
        outside_measured_range=outside_range(
            exposure_mJ_per_cm2, fit.exposure_min_mJ_per_cm2, fit.exposure_max_mJ_per_cm2
        ),
        dp_um=scaled_dp_um(fit, delta_per_um),
        ec_mJ_per_cm2=fit.ec_mJ_per_cm2,
    )


def predict_exposure(
    fit: WorkingCurveFit,
    cure_depth_um: float,
    delta_per_um: float = 0.0,
    confidence: float = 0.95,
) -> ExposurePrediction:
    """Exposure whose predicted cure depth equals the target, with a prediction interval.

    The interval is the set of exposures at which the cure-depth prediction band covers
    the target. It includes measurement scatter. A side that never crosses the target
    inside a factor of about e^12 in exposure is left unbounded.
    """
    if not math.isfinite(cure_depth_um) or cure_depth_um <= 0.0:
        raise ValueError("Target cure depth must be positive.")
    denominator = _denominator(fit, delta_per_um)
    log_exposure = (cure_depth_um * denominator - fit.intercept_um) / fit.dp_um
    if not math.isfinite(log_exposure) or log_exposure > 700.0:
        raise ValueError("The exposure required for that cure depth is too large to represent.")
    exposure = math.exp(log_exposure)
    _, half, _ = _mean_and_half(fit, log_exposure, delta_per_um, confidence)
    collapsed = half <= 1e-9 * max(1.0, abs(cure_depth_um))
    if collapsed:
        low_log: float | None = log_exposure
        high_log: float | None = log_exposure
    else:
        low_log = _cross(
            lambda value: _band(fit, value, delta_per_um, confidence)[1] - cure_depth_um,
            log_exposure - _SEARCH_SPAN,
            log_exposure,
        )
        high_log = _cross(
            lambda value: _band(fit, value, delta_per_um, confidence)[0] - cure_depth_um,
            log_exposure,
            log_exposure + _SEARCH_SPAN,
        )
    low = _exposure_from_log(low_log)
    high = _exposure_from_log(high_log)
    if low is not None and high is not None:
        low, high = min(low, high, exposure), max(low, high, exposure)
    elif low is not None:
        low = min(low, exposure)
    elif high is not None:
        high = max(high, exposure)
    outside = outside_range(
        cure_depth_um, fit.cure_depth_min_um, fit.cure_depth_max_um
    ) or outside_range(exposure, fit.exposure_min_mJ_per_cm2, fit.exposure_max_mJ_per_cm2)
    return ExposurePrediction(
        cure_depth_um=float(cure_depth_um),
        exposure_mJ_per_cm2=exposure,
        interval_low_mJ_per_cm2=low,
        interval_high_mJ_per_cm2=high,
        interval_unbounded=low is None or high is None,
        outside_measured_range=outside,
        dp_um=scaled_dp_um(fit, delta_per_um),
        ec_mJ_per_cm2=fit.ec_mJ_per_cm2,
    )


def scaled_dp_um(fit: WorkingCurveFit, delta_per_um: float) -> float:
    return fit.dp_um / _denominator(fit, delta_per_um)


def outside_range(value: float, low: float, high: float) -> bool:
    pad = 1e-9 * max(1.0, abs(low), abs(high))
    return value < low - pad or value > high + pad


def _denominator(fit: WorkingCurveFit, delta_per_um: float) -> float:
    if not math.isfinite(delta_per_um):
        raise ValueError("The absorption change must be finite.")
    denominator = 1.0 + delta_per_um * fit.dp_um
    if fit.dp_um <= 0.0 or denominator <= 0.0:
        raise ValueError("Scaled penetration depth is not positive.")
    return denominator


def _mean_and_half(
    fit: WorkingCurveFit,
    log_exposure: float,
    delta_per_um: float,
    confidence: float,
) -> tuple[float, float, float]:
    """Return mean cure depth, prediction half-width, and the Beer–Lambert denominator.

    Cd = (a + b ln E) / (1 + delta * b), with the gradient taken through a and b.
    """
    intercept = fit.intercept_um
    dp_um = fit.dp_um
    denominator = _denominator(fit, delta_per_um)
    mean = (intercept + dp_um * log_exposure) / denominator
    gradient = np.array(
        [
            1.0 / denominator,
            (log_exposure - delta_per_um * intercept) / denominator**2,
        ]
    )
    variance = float(gradient @ fit.linear.covariance @ gradient)
    if variance < 0.0 and abs(variance) < 1e-18:
        variance = 0.0
    variance += fit.linear.scale_variance / fit.linear.default_observation_weight
    if variance < 0.0:
        variance = 0.0
    half = 0.0 if variance == 0.0 else fit.linear.t_critical(confidence) * math.sqrt(variance)
    return mean, half, denominator


def _band(
    fit: WorkingCurveFit,
    log_exposure: float,
    delta_per_um: float,
    confidence: float,
) -> tuple[float, float]:
    mean, half, _ = _mean_and_half(fit, log_exposure, delta_per_um, confidence)
    return mean - half, mean + half


def _exposure_from_log(log_exposure: float | None) -> float | None:
    if log_exposure is None or abs(log_exposure) > 700.0:
        return None
    return math.exp(log_exposure)


def _cross(function, left: float, right: float) -> float | None:
    left_value = function(left)
    right_value = function(right)
    if not math.isfinite(left_value) or not math.isfinite(right_value):
        return None
    if left_value == 0.0:
        return left
    if right_value == 0.0:
        return right
    if left_value * right_value > 0.0:
        return None
    return float(brentq(function, left, right, xtol=1e-12))


def _weights_from_uncertainties(uncertainties: np.ndarray | None, shape: tuple[int, ...]) -> np.ndarray | None:
    if uncertainties is None:
        return None
    uncertainty = np.asarray(uncertainties, dtype=float)
    if uncertainty.shape != shape:
        raise ValueError("Uncertainties must match the working-curve points.")
    if np.any(uncertainty <= 0.0) or not np.all(np.isfinite(uncertainty)):
        raise ValueError("Uncertainties must be finite and positive.")
    return 1.0 / uncertainty**2


def _require_distinct(values: np.ndarray, label: str) -> None:
    ordered = np.sort(values)
    span = float(ordered[-1] - ordered[0])
    if span <= 1e-9 * max(1.0, abs(float(ordered[-1]))):
        raise ValueError(f"{label} must include at least two distinct values.")


def _lack_of_fit_warning(p_value: float | None) -> str:
    detail = "a squared term in ln(exposure) is significant"
    if p_value is not None:
        detail += f" (p={p_value:.3g})"
    return (
        f"Residuals curve with exposure; {detail}. "
        "The Jacobs line is missing dose-dependent behavior such as oxygen inhibition or photobleaching. "
        "Predictions use the two-parameter Jacobs fit."
    )
