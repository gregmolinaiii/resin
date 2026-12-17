"""Viscosity versus temperature at the measured oligomer and diluent shares."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import stats
from scipy.optimize import minimize_scalar

from resin_predictor.concentration import WT_TOLERANCE
from resin_predictor.regression import LinearFit, fit_linear, prediction_variance, residuals_curve
from resin_predictor.schema import MATRIX_ROLES, SMALL_MOLECULE_ROLES, Component, normalize_components
from resin_predictor.working_curve import outside_range

R_GAS_J_PER_MOL_K = 8.314462618
SHARE_TOLERANCE = 1e-4
LOADING_ASSUMPTION = (
    "Photoinitiator, absorber, and inhibitor loadings are assumed to leave viscosity unchanged. "
    "The value is for the measured oligomer and diluent shares."
)
VFT_FAILED = (
    "Arrhenius residuals curve with temperature, and a Vogel-Fulcher-Tammann fit was not identified. "
    "The Arrhenius model was kept."
)


@dataclass(frozen=True)
class ViscosityScope:
    allowed: bool
    reason: str | None
    assumptions: tuple[str, ...]


@dataclass(frozen=True)
class ViscosityPrediction:
    temperature_C: float
    status: str
    reason: str | None
    viscosity_mPa_s: float | None
    interval_low_mPa_s: float | None
    interval_high_mPa_s: float | None
    outside_measured_range: bool


@dataclass(frozen=True)
class ArrheniusFit:
    linear: LinearFit
    temperature_min_C: float
    temperature_max_C: float
    parameters: dict[str, object]
    warning: str | None = None
    model: str = "arrhenius"

    def predict(self, temperature_C: float, confidence: float = 0.95) -> ViscosityPrediction:
        temperature_K = _kelvin(temperature_C)
        row = np.array([1.0, 1.0 / temperature_K])
        mean = float(row @ self.linear.coefficients)
        variance = prediction_variance(self.linear, row)
        half = 0.0 if variance == 0.0 else self.linear.t_critical(confidence) * math.sqrt(variance)
        return _prediction(temperature_C, mean, half, self.temperature_min_C, self.temperature_max_C)


@dataclass(frozen=True)
class VogelFit:
    ln_eta0: float
    breadth_K: float
    vogel_K: float
    covariance: np.ndarray
    scale_variance: float
    df: int
    temperature_min_C: float
    temperature_max_C: float
    parameters: dict[str, object]
    warning: str | None = None
    model: str = "vft"

    def predict(self, temperature_C: float, confidence: float = 0.95) -> ViscosityPrediction:
        temperature_K = _kelvin(temperature_C)
        outside = outside_range(temperature_C, self.temperature_min_C, self.temperature_max_C)
        if temperature_K <= self.vogel_K:
            vogel_C = self.vogel_K - 273.15
            return ViscosityPrediction(
                temperature_C=float(temperature_C),
                status="undefined",
                reason=f"Temperature is at or below the Vogel temperature ({vogel_C:.6g} °C).",
                viscosity_mPa_s=None,
                interval_low_mPa_s=None,
                interval_high_mPa_s=None,
                outside_measured_range=outside,
            )
        gap = temperature_K - self.vogel_K
        mean = self.ln_eta0 + self.breadth_K / gap
        gradient = np.array([1.0, 1.0 / gap, self.breadth_K / gap**2])
        variance = float(gradient @ self.covariance @ gradient)
        if variance < 0.0 and abs(variance) < 1e-18:
            variance = 0.0
        variance += self.scale_variance
        if variance < 0.0:
            variance = 0.0
        if not 0.0 < confidence < 1.0:
            raise ValueError("confidence must be between 0 and 1.")
        half = 0.0 if variance == 0.0 else float(stats.t.ppf((1.0 + confidence) / 2.0, self.df)) * math.sqrt(variance)
        return _prediction(
            temperature_C,
            mean,
            half,
            self.temperature_min_C,
            self.temperature_max_C,
            outside=outside,
        )


ViscosityModel = ArrheniusFit | VogelFit


def viscosity_scope(
    measured: tuple[Component, ...],
    query: tuple[Component, ...] | None,
) -> ViscosityScope:
    """Allow a viscosity number only when oligomer and diluent keep their matrix shares."""
    if query is None:
        return ViscosityScope(True, None, ())
    measured_components = normalize_components(measured)
    query_components = normalize_components(query)
    measured_shares = _matrix_shares(measured_components)
    query_shares = _matrix_shares(query_components)
    if measured_shares is None or query_shares is None:
        return ViscosityScope(
            False,
            (
                "Viscosity stays on the measured oligomer and diluent. "
                "This recipe has none, so there is no viscosity number for the query."
            ),
            (),
        )
    names = sorted(set(measured_shares) | set(query_shares))
    changed = [
        name for name in names if abs(measured_shares.get(name, 0.0) - query_shares.get(name, 0.0)) > SHARE_TOLERANCE
    ]
    if changed:
        listed = ", ".join(changed)
        return ViscosityScope(
            False,
            (
                "Viscosity stays on the measured oligomer and diluent shares. "
                f"The share of that reactive matrix changed for: {listed}. "
                "A viscosity number for the new mix needs a temperature series at the new shares, "
                "or pure-component viscosities."
            ),
            (),
        )
    assumptions = (LOADING_ASSUMPTION,) if _small_molecule_changed(measured_components, query_components) else ()
    return ViscosityScope(True, None, assumptions)


def fit_viscosity(temperatures_C: np.ndarray, viscosities_mPa_s: np.ndarray) -> ViscosityModel:
    """Fit ln(viscosity) versus 1/T, and use VFT when those residuals curve and VFT fits better."""
    temperatures = np.asarray(temperatures_C, dtype=float)
    viscosities = np.asarray(viscosities_mPa_s, dtype=float)
    if temperatures.ndim != 1 or viscosities.ndim != 1 or temperatures.shape != viscosities.shape:
        raise ValueError("Temperatures and viscosities must be one-dimensional and the same length.")
    if temperatures.size < 3:
        raise ValueError("The viscosity series needs at least 3 points.")
    if np.any(temperatures <= -273.15) or not np.all(np.isfinite(temperatures)):
        raise ValueError("Temperatures must be finite and above absolute zero.")
    if np.any(viscosities <= 0.0) or not np.all(np.isfinite(viscosities)):
        raise ValueError("Viscosities must be finite and positive.")
    _require_distinct(temperatures, "Temperatures")
    temperature_K = temperatures + 273.15
    ln_viscosity = np.log(viscosities)
    inverse_temperature = 1.0 / temperature_K
    linear = fit_linear(np.column_stack([np.ones(temperatures.size), inverse_temperature]), ln_viscosity)
    curves, _p_value = residuals_curve(inverse_temperature, ln_viscosity)
    arrhenius = _arrhenius_fit(linear, temperatures, vft_considered=curves, warning=None)
    if not curves:
        return arrhenius
    vogel = _fit_vogel(temperature_K, ln_viscosity, temperatures, arrhenius.parameters["aic"])
    if vogel is None:
        return _arrhenius_fit(linear, temperatures, vft_considered=True, warning=VFT_FAILED)
    if _lower_aic(vogel.parameters["aic"], arrhenius.parameters["aic"]):
        return vogel
    return arrhenius


def _arrhenius_fit(
    linear: LinearFit,
    temperatures_C: np.ndarray,
    *,
    vft_considered: bool,
    warning: str | None,
) -> ArrheniusFit:
    intercept = float(linear.coefficients[0])
    slope = float(linear.coefficients[1])
    if abs(intercept) > 700.0:
        raise ValueError("The Arrhenius prefactor is outside a usable range.")
    rss = linear.residual_sum_of_squares
    parameters: dict[str, object] = {
        "A_mPa_s": float(math.exp(intercept)),
        "activation_energy_J_per_mol": float(slope * R_GAS_J_PER_MOL_K),
        "r_squared": float(linear.r_squared),
        "residual_std_ln": float(linear.residual_std),
        "aic": _aic(rss, linear.n, 2),
        "n": int(linear.n),
        "vft_considered": bool(vft_considered),
    }
    return ArrheniusFit(
        linear=linear,
        temperature_min_C=float(np.min(temperatures_C)),
        temperature_max_C=float(np.max(temperatures_C)),
        parameters=parameters,
        warning=warning,
    )


def _fit_vogel(
    temperatures_K: np.ndarray,
    ln_viscosity: np.ndarray,
    temperatures_C: np.ndarray,
    arrhenius_aic: object,
) -> VogelFit | None:
    n_rows = int(temperatures_K.size)
    upper = float(np.min(temperatures_K) - 0.5)
    if upper <= 1.0:
        return None

    def profile(vogel_K: float) -> tuple[float, float, float]:
        if np.any(temperatures_K <= vogel_K):
            return math.inf, 0.0, 0.0
        slope_x = 1.0 / (temperatures_K - vogel_K)
        design = np.column_stack([np.ones(n_rows), slope_x])
        try:
            beta = np.linalg.solve(design.T @ design, design.T @ ln_viscosity)
        except np.linalg.LinAlgError:
            return math.inf, 0.0, 0.0
        if float(beta[1]) <= 0.0:
            return math.inf, 0.0, 0.0
        residual = ln_viscosity - design @ beta
        return float(residual @ residual), float(beta[0]), float(beta[1])

    grid = np.linspace(1.0, upper, 500)
    grid_rss = [profile(float(vogel_K))[0] for vogel_K in grid]
    index = int(np.argmin(grid_rss))
    if not math.isfinite(grid_rss[index]):
        return None
    left = float(grid[max(0, index - 1)])
    right = float(grid[min(len(grid) - 1, index + 1)])
    vogel_K = float(grid[index])
    best_rss = float(grid_rss[index])
    if right > left:
        polished = minimize_scalar(
            lambda value: profile(float(value))[0],
            bounds=(left, right),
            method="bounded",
            options={"xatol": 1e-8},
        )
        if polished.success and math.isfinite(polished.fun) and float(polished.fun) <= best_rss + 1e-9:
            vogel_K = float(polished.x)
    rss, ln_eta0, breadth = profile(vogel_K)
    if not math.isfinite(rss) or abs(ln_eta0) > 700.0:
        return None
    gap = temperatures_K - vogel_K
    jacobian = np.column_stack([np.ones(n_rows), 1.0 / gap, breadth / gap**2])
    df = n_rows - 3
    scale = rss / df
    try:
        covariance = scale * np.linalg.inv(jacobian.T @ jacobian)
    except np.linalg.LinAlgError:
        return None
    total_sum_of_squares = float(np.sum((ln_viscosity - np.mean(ln_viscosity)) ** 2))
    r_squared = 1.0 if total_sum_of_squares == 0.0 else 1.0 - rss / total_sum_of_squares
    parameters: dict[str, object] = {
        "eta0_mPa_s": float(math.exp(ln_eta0)),
        "B_K": float(breadth),
        "T0_K": float(vogel_K),
        "T0_C": float(vogel_K - 273.15),
        "r_squared": float(r_squared),
        "residual_std_ln": float(math.sqrt(max(0.0, scale))),
        "aic": _aic(rss, n_rows, 3),
        "arrhenius_aic": arrhenius_aic,
        "n": n_rows,
        "vft_considered": True,
    }
    return VogelFit(
        ln_eta0=ln_eta0,
        breadth_K=breadth,
        vogel_K=vogel_K,
        covariance=covariance,
        scale_variance=float(scale),
        df=df,
        temperature_min_C=float(np.min(temperatures_C)),
        temperature_max_C=float(np.max(temperatures_C)),
        parameters=parameters,
    )


def _prediction(
    temperature_C: float,
    mean_ln: float,
    half_ln: float,
    temperature_min_C: float,
    temperature_max_C: float,
    outside: bool | None = None,
) -> ViscosityPrediction:
    if abs(mean_ln) + half_ln > 700.0:
        raise ValueError("The predicted viscosity is outside a usable range.")
    if outside is None:
        outside = outside_range(temperature_C, temperature_min_C, temperature_max_C)
    return ViscosityPrediction(
        temperature_C=float(temperature_C),
        status="predicted",
        reason=None,
        viscosity_mPa_s=float(math.exp(mean_ln)),
        interval_low_mPa_s=float(math.exp(mean_ln - half_ln)),
        interval_high_mPa_s=float(math.exp(mean_ln + half_ln)),
        outside_measured_range=outside,
    )


def _matrix_shares(components: tuple[Component, ...]) -> dict[str, float] | None:
    weights = {component.name: component.wt_percent for component in components if component.role in MATRIX_ROLES}
    total = sum(weights.values())
    if total <= 0.0:
        return None
    return {name: weight / total for name, weight in weights.items()}


def _small_molecule_changed(measured: tuple[Component, ...], query: tuple[Component, ...]) -> bool:
    query_by_name = {component.name: component for component in query}
    for component in measured:
        if component.role not in SMALL_MOLECULE_ROLES:
            continue
        other = query_by_name[component.name]
        if abs(component.wt_percent - other.wt_percent) > WT_TOLERANCE:
            return True
    return False


def _aic(rss: float, n_rows: int, n_params: int) -> float | None:
    if rss <= 0.0:
        return None
    return float(n_rows * math.log(rss / n_rows) + 2.0 * n_params)


def _lower_aic(candidate: object, reference: object) -> bool:
    """True when candidate is a better (lower) AIC. None means a perfect fit."""
    if candidate is None and reference is None:
        return False
    if candidate is None:
        return True
    if reference is None:
        return False
    return float(candidate) < float(reference)


def _kelvin(temperature_C: float) -> float:
    if not math.isfinite(temperature_C) or temperature_C <= -273.15:
        raise ValueError("Temperature must be finite and above absolute zero.")
    return temperature_C + 273.15


def _require_distinct(values: np.ndarray, label: str) -> None:
    ordered = np.sort(values)
    span = float(ordered[-1] - ordered[0])
    if span <= 1e-9 * max(1.0, abs(float(ordered[-1]))):
        raise ValueError(f"{label} must include at least two distinct values.")
