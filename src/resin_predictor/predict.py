"""Assemble cure and viscosity predictions for one measured resin and a query."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from resin_predictor.concentration import ScalingResult, scale_penetration_depth
from resin_predictor.schema import (
    Query,
    Recipe,
    load_query,
    load_recipe,
    load_viscosity,
    load_working_curve,
)
from resin_predictor.viscosity import fit_viscosity, viscosity_scope
from resin_predictor.working_curve import (
    fit_working_curve,
    predict_cure_depth,
    predict_exposure,
)


def run_from_paths(
    recipe_path: str | Path,
    curve_path: str | Path,
    viscosity_path: str | Path,
    query_path: str | Path,
    confidence: float = 0.95,
) -> dict:
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be between 0 and 1.")
    recipe = load_recipe(recipe_path)
    exposures, cure_depths, uncertainties = load_working_curve(curve_path)
    temperatures, viscosities = load_viscosity(viscosity_path)
    query = load_query(query_path)
    return run_prediction(
        recipe,
        exposures,
        cure_depths,
        uncertainties,
        temperatures,
        viscosities,
        query,
        confidence,
    )


def run_prediction(
    recipe: Recipe,
    exposures_mJ_per_cm2: np.ndarray,
    cure_depths_um: np.ndarray,
    uncertainties_um: np.ndarray | None,
    temperatures_C: np.ndarray,
    viscosities_mPa_s: np.ndarray,
    query: Query,
    confidence: float = 0.95,
) -> dict:
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be between 0 and 1.")
    curve = fit_working_curve(exposures_mJ_per_cm2, cure_depths_um, uncertainties_um)
    scaling = scale_penetration_depth(
        recipe,
        query.components,
        curve.dp_um,
        curve.ec_mJ_per_cm2,
    )
    delta = scaling.delta_per_um if scaling.status == "applied" else 0.0
    composition = "scaled" if scaling.status == "applied" else "measured"
    thicknesses = query.layer_thicknesses_um or (recipe.layer_thickness_um,)
    cure_predictions = [
        _cure_prediction(curve, scaling, composition, exposure, thickness, delta, confidence)
        for exposure in query.exposures_mJ_per_cm2
        for thickness in thicknesses
    ]
    exposure_predictions = [
        _exposure_prediction(curve, scaling, composition, thickness, overcure, delta, confidence)
        for overcure in query.overcure_targets_um
        for thickness in thicknesses
    ]
    viscosity_model = fit_viscosity(temperatures_C, viscosities_mPa_s)
    notes = [note for note in (recipe.note, query.note) if note]
    return _jsonable(
        {
            "synthetic": bool(recipe.synthetic or query.synthetic),
            "notes": notes,
            "wavelength_nm": recipe.wavelength_nm,
            "confidence": confidence,
            "working_curve": {
                "dp_um": curve.dp_um,
                "ec_mJ_per_cm2": curve.ec_mJ_per_cm2,
                "r_squared": curve.linear.r_squared,
                "residual_std_um": curve.linear.residual_std,
                "n": curve.linear.n,
                "lack_of_fit_warning": curve.lack_of_fit_warning,
                "exposure_range_mJ_per_cm2": [
                    curve.exposure_min_mJ_per_cm2,
                    curve.exposure_max_mJ_per_cm2,
                ],
                "cure_depth_range_um": [curve.cure_depth_min_um, curve.cure_depth_max_um],
            },
            "concentration": _concentration_dict(scaling),
            "cure_predictions": cure_predictions,
            "exposure_predictions": exposure_predictions,
            "viscosity": _viscosity_dict(recipe, query, viscosity_model, confidence),
        }
    )


def _cure_prediction(curve, scaling, composition, exposure, thickness, delta, confidence) -> dict:
    predicted = predict_cure_depth(curve, exposure, delta, confidence)
    return {
        "exposure_mJ_per_cm2": predicted.exposure_mJ_per_cm2,
        "layer_thickness_um": thickness,
        "composition": composition,
        "cure_depth_um": predicted.cure_depth_um,
        "prediction_interval_um": [predicted.interval_low_um, predicted.interval_high_um],
        "overcure_um": predicted.cure_depth_um - thickness,
        "overcure_prediction_interval_um": [
            predicted.interval_low_um - thickness,
            predicted.interval_high_um - thickness,
        ],
        "outside_measured_range": predicted.outside_measured_range,
        "dp_um": predicted.dp_um,
        "ec_mJ_per_cm2": predicted.ec_mJ_per_cm2,
        "ec_held_fixed": True,
        "assumption": scaling.assumption,
    }


def _exposure_prediction(curve, scaling, composition, thickness, overcure, delta, confidence) -> dict:
    target = thickness + overcure
    if not math.isfinite(target) or target <= 0.0:
        raise ValueError(
            "Target cure depth must be positive. "
            f"Layer thickness plus overcure was {target:.6g} µm."
        )
    predicted = predict_exposure(curve, target, delta, confidence)
    return {
        "layer_thickness_um": thickness,
        "overcure_target_um": overcure,
        "target_cure_depth_um": target,
        "composition": composition,
        "exposure_mJ_per_cm2": predicted.exposure_mJ_per_cm2,
        "prediction_interval_mJ_per_cm2": [
            predicted.interval_low_mJ_per_cm2,
            predicted.interval_high_mJ_per_cm2,
        ],
        "interval_unbounded": predicted.interval_unbounded,
        "outside_measured_range": predicted.outside_measured_range,
        "dp_um": predicted.dp_um,
        "ec_mJ_per_cm2": predicted.ec_mJ_per_cm2,
        "ec_held_fixed": True,
        "assumption": scaling.assumption,
    }


def _concentration_dict(scaling: ScalingResult) -> dict:
    return {
        "status": scaling.status,
        "reason": scaling.reason,
        "model_note": scaling.model_note,
        "dp_um": scaling.dp_um,
        "ec_mJ_per_cm2": scaling.ec_mJ_per_cm2,
        "ec_held_fixed": True,
        "assumption": scaling.assumption,
        "a0_per_um": scaling.a0_per_um,
        "delta_per_um": scaling.delta_per_um,
        "interval_note": scaling.interval_note,
        "normalized_measured_wt_percent": list(scaling.measured_components),
        "normalized_query_wt_percent": list(scaling.query_components),
    }


def _viscosity_dict(recipe: Recipe, query: Query, model, confidence: float) -> dict:
    scope = viscosity_scope(recipe.components, query.components)
    temperature_range = [model.temperature_min_C, model.temperature_max_C]
    if query.temperatures_C and not scope.allowed:
        return {
            "status": "withheld",
            "reason": scope.reason,
            "assumptions": [],
            "model": None,
            "warning": None,
            "parameters": None,
            "temperature_range_C": None,
            "predictions": [],
        }
    predictions = []
    if scope.allowed:
        for temperature in query.temperatures_C:
            point = model.predict(temperature, confidence)
            predictions.append(
                {
                    "temperature_C": point.temperature_C,
                    "status": point.status,
                    "reason": point.reason,
                    "viscosity_mPa_s": point.viscosity_mPa_s,
                    "prediction_interval_mPa_s": (
                        None
                        if point.interval_low_mPa_s is None
                        else [point.interval_low_mPa_s, point.interval_high_mPa_s]
                    ),
                    "outside_measured_range": point.outside_measured_range,
                }
            )
    requested = bool(query.temperatures_C) and scope.allowed
    return {
        "status": "predicted" if requested else "not_requested",
        "reason": None,
        "assumptions": list(scope.assumptions) if scope.allowed else [],
        "model": model.model if scope.allowed else None,
        "warning": model.warning if scope.allowed else None,
        "parameters": model.parameters if scope.allowed else None,
        "temperature_range_C": temperature_range if scope.allowed else None,
        "predictions": predictions,
    }


def _jsonable(value):
    if value is None or isinstance(value, str):
        return value
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("A result was not finite.")
        return number
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    raise TypeError(f"Cannot serialize {type(value).__name__}.")
