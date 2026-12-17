"""Weighted linear regression shared by the cure and viscosity fits."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass(frozen=True)
class LinearFit:
    """Ordinary or weighted least squares with residual scale included in the covariance."""

    coefficients: np.ndarray
    covariance: np.ndarray
    scale_variance: float
    residual_std: float
    n: int
    df: int
    r_squared: float
    default_observation_weight: float

    def t_critical(self, confidence: float) -> float:
        if self.df < 1:
            raise ValueError("At least one residual degree of freedom is required for an interval.")
        if not 0.0 < confidence < 1.0:
            raise ValueError("confidence must be between 0 and 1.")
        return float(stats.t.ppf((1.0 + confidence) / 2.0, self.df))

    @property
    def residual_sum_of_squares(self) -> float:
        return float(self.scale_variance * self.df)


def fit_linear(
    design: np.ndarray,
    response: np.ndarray,
    weights: np.ndarray | None = None,
) -> LinearFit:
    """Fit response = design @ beta. Weights are 1/variance when the caller has them."""
    design = np.asarray(design, dtype=float)
    response = np.asarray(response, dtype=float)
    if design.ndim != 2:
        raise ValueError("The design matrix must be two-dimensional.")
    n_rows, n_params = design.shape
    if response.shape != (n_rows,):
        raise ValueError("The response length must match the design rows.")
    if n_rows <= n_params:
        raise ValueError(
            f"Need more than {n_params} points to estimate residual variance; got {n_rows}."
        )
    if weights is None:
        weights = np.ones(n_rows, dtype=float)
    else:
        weights = np.asarray(weights, dtype=float)
        if weights.shape != (n_rows,):
            raise ValueError("The weights length must match the design rows.")
        if np.any(weights <= 0) or not np.all(np.isfinite(weights)):
            raise ValueError("Weights must be finite and positive.")

    weighted_rows = weights[:, None] * design
    normal_matrix = design.T @ weighted_rows
    try:
        normal_inverse = np.linalg.inv(normal_matrix)
    except np.linalg.LinAlgError as exc:
        raise ValueError("The points do not identify the fit.") from exc
    coefficients = normal_inverse @ (design.T @ (weights * response))
    fitted = design @ coefficients
    residual = response - fitted
    weighted_rss = float(residual @ (weights * residual))
    df = n_rows - n_params
    scale_variance = weighted_rss / df
    if scale_variance < 0.0 and abs(scale_variance) < 1e-18:
        scale_variance = 0.0
    covariance = scale_variance * normal_inverse
    weight_total = float(np.sum(weights))
    y_bar = float(np.sum(weights * response) / weight_total)
    weighted_tss = float(np.sum(weights * (response - y_bar) ** 2))
    if weighted_tss <= 0.0:
        r_squared = 1.0 if weighted_rss <= 1e-18 else 0.0
    else:
        r_squared = 1.0 - weighted_rss / weighted_tss
    if r_squared < 0.0 and abs(r_squared) < 1e-12:
        r_squared = 0.0
    if r_squared > 1.0 and r_squared - 1.0 < 1e-9:
        r_squared = 1.0
    mean_variance = float(np.mean(1.0 / weights))
    return LinearFit(
        coefficients=coefficients,
        covariance=covariance,
        scale_variance=float(scale_variance),
        residual_std=float(math.sqrt(max(0.0, scale_variance))),
        n=n_rows,
        df=df,
        r_squared=float(r_squared),
        default_observation_weight=float(1.0 / mean_variance),
    )


def mean_variance(fit: LinearFit, row: np.ndarray) -> float:
    row = np.asarray(row, dtype=float)
    variance = float(row @ fit.covariance @ row)
    return 0.0 if variance < 0.0 and abs(variance) < 1e-18 else variance


def prediction_variance(
    fit: LinearFit,
    row: np.ndarray,
    observation_weight: float | None = None,
) -> float:
    weight = fit.default_observation_weight if observation_weight is None else observation_weight
    if weight <= 0.0:
        raise ValueError("The observation weight must be positive.")
    variance = mean_variance(fit, row) + fit.scale_variance / weight
    return 0.0 if variance < 0.0 else variance


def residuals_curve(
    predictor: np.ndarray,
    response: np.ndarray,
    weights: np.ndarray | None = None,
    *,
    alpha: float = 0.05,
    minimum_relative_residual: float = 0.005,
) -> tuple[bool, float | None]:
    """Return whether a squared predictor term is both statistically and materially present.

    Curvature is reported when the squared term is significant at ``alpha`` and the
    straight-line residual is at least ``minimum_relative_residual`` times the
    response span. Fewer than four points skips the test.
    """
    x_values = np.asarray(predictor, dtype=float)
    y_values = np.asarray(response, dtype=float)
    n_rows = int(x_values.shape[0])
    if n_rows < 4:
        return False, None
    span = float(np.max(y_values) - np.min(y_values))
    if span <= 0.0:
        return False, None
    linear_design = np.column_stack([np.ones(n_rows), x_values])
    linear = fit_linear(linear_design, y_values, weights)
    if linear.residual_std < minimum_relative_residual * span:
        return False, None
    quadratic_design = np.column_stack([np.ones(n_rows), x_values, x_values**2])
    try:
        quadratic = fit_linear(quadratic_design, y_values, weights)
    except ValueError:
        return False, None
    coefficient = float(quadratic.coefficients[2])
    coefficient_variance = float(quadratic.covariance[2, 2])
    if coefficient_variance < 0.0 and abs(coefficient_variance) < 1e-18:
        coefficient_variance = 0.0
    response_scale = max(1.0, float(np.max(np.abs(y_values))))
    if coefficient_variance == 0.0 or quadratic.residual_std == 0.0:
        curves = abs(coefficient) > 1e-8 * response_scale
        return curves, (0.0 if curves else None)
    t_statistic = abs(coefficient / math.sqrt(coefficient_variance))
    p_value = float(2.0 * (1.0 - stats.t.cdf(t_statistic, quadratic.df)))
    return p_value < alpha, p_value
