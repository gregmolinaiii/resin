"""Command-line report for the resin cure and viscosity predictor."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from resin_predictor.predict import run_from_paths


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="resin-predictor",
        description="Predict cure depth, exposure, overcure, and viscosity from one measured resin.",
    )
    parser.add_argument("--recipe", required=True, help="Measured recipe YAML.")
    parser.add_argument("--curve", required=True, help="Working-curve CSV.")
    parser.add_argument("--viscosity", required=True, help="Viscosity-temperature CSV.")
    parser.add_argument("--query", required=True, help="Query YAML.")
    parser.add_argument("--json-out", help="Write the JSON result to this path.")
    parser.add_argument("--report-out", help="Write the text report to this path.")
    parser.add_argument("--confidence", type=float, default=0.95, help="Interval confidence, default 0.95.")
    args = parser.parse_args(argv)
    try:
        result = run_from_paths(
            args.recipe,
            args.curve,
            args.viscosity,
            args.query,
            args.confidence,
        )
    except (OSError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    report = format_report(result)
    if args.report_out:
        Path(args.report_out).write_text(report, encoding="utf-8")
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(report, end="")
    return 0


def format_report(result: dict) -> str:
    lines = ["Resin cure and viscosity predictor"]
    if result["synthetic"]:
        lines.append("Synthetic inputs. These files are marked synthetic.")
    for note in result["notes"]:
        lines.append(note)
    lines.append(f"Wavelength: {fmt(result['wavelength_nm'])} nm")
    percent = _percent(result["confidence"])
    lines.append(f"Confidence: {percent}%")
    lines.append("")
    curve = result["working_curve"]
    lines.append("Working curve")
    lines.append(f"  Dp: {fmt(curve['dp_um'])} µm")
    lines.append(f"  Ec: {fmt(curve['ec_mJ_per_cm2'])} mJ/cm²")
    lines.append(f"  R²: {fmt(curve['r_squared'])}")
    lines.append(f"  Residual standard deviation: {fmt(curve['residual_std_um'])} µm")
    lines.append(f"  Points: {curve['n']}")
    exposure_range = curve["exposure_range_mJ_per_cm2"]
    depth_range = curve["cure_depth_range_um"]
    lines.append(
        f"  Measured exposure range: {fmt(exposure_range[0])} to {fmt(exposure_range[1])} mJ/cm²"
    )
    lines.append(f"  Measured cure depth range: {fmt(depth_range[0])} to {fmt(depth_range[1])} µm")
    if curve["lack_of_fit_warning"]:
        lines.append(f"  Lack of fit: {curve['lack_of_fit_warning']}")
    lines.append("")
    concentration = result["concentration"]
    lines.append("Concentration")
    lines.append(f"  Status: {concentration['status']}")
    if concentration["model_note"]:
        lines.append(f"  {concentration['model_note']}")
    if concentration["reason"]:
        lines.append(f"  {concentration['reason']}")
    lines.append(f"  Dp used: {fmt(concentration['dp_um'])} µm")
    lines.append(f"  Ec used: {fmt(concentration['ec_mJ_per_cm2'])} mJ/cm²")
    if concentration["a0_per_um"] is not None:
        lines.append(f"  Residual absorption a0: {fmt(concentration['a0_per_um'])} 1/µm")
    lines.append(f"  {concentration['interval_note']}")
    lines.append("  Normalized measured weight percent:")
    lines.extend(_component_lines(concentration["normalized_measured_wt_percent"]))
    lines.append("  Normalized query weight percent:")
    lines.extend(_component_lines(concentration["normalized_query_wt_percent"]))
    lines.append(f"  Assumption: {concentration['assumption']}")
    if result["cure_predictions"]:
        lines.append("")
        lines.append("Cure depth")
        for prediction in result["cure_predictions"]:
            lines.extend(_cure_lines(prediction, percent))
    if result["exposure_predictions"]:
        lines.append("")
        lines.append("Exposure for overcure")
        for prediction in result["exposure_predictions"]:
            lines.extend(_exposure_lines(prediction, percent))
    lines.append("")
    lines.extend(_viscosity_lines(result["viscosity"], percent))
    lines.append("")
    return "\n".join(lines)


def _cure_lines(prediction: dict, percent: str) -> list[str]:
    return [
        "",
        "  Result",
        f"  Exposure: {fmt(prediction['exposure_mJ_per_cm2'])} mJ/cm²",
        f"  Layer thickness: {fmt(prediction['layer_thickness_um'])} µm",
        f"  Composition: {_composition(prediction['composition'])}",
        f"  Cure depth: {fmt(prediction['cure_depth_um'])} µm",
        f"  {percent}% prediction interval: {_interval(prediction['prediction_interval_um'], 'µm')}",
        f"  Overcure: {fmt(prediction['overcure_um'])} µm",
        (
            f"  {percent}% overcure prediction interval: "
            f"{_interval(prediction['overcure_prediction_interval_um'], 'µm')}"
        ),
        f"  Outside measured range: {_yes_no(prediction['outside_measured_range'])}",
        f"  Assumption: {prediction['assumption']}",
    ]


def _exposure_lines(prediction: dict, percent: str) -> list[str]:
    lines = [
        "",
        "  Result",
        f"  Layer thickness: {fmt(prediction['layer_thickness_um'])} µm",
        f"  Overcure target: {fmt(prediction['overcure_target_um'])} µm",
        f"  Target cure depth: {fmt(prediction['target_cure_depth_um'])} µm",
        f"  Composition: {_composition(prediction['composition'])}",
        f"  Exposure: {fmt(prediction['exposure_mJ_per_cm2'])} mJ/cm²",
    ]
    if prediction["interval_unbounded"]:
        lines.append(f"  {percent}% prediction interval: unbounded")
    else:
        lines.append(
            f"  {percent}% prediction interval: {_interval(prediction['prediction_interval_mJ_per_cm2'], 'mJ/cm²')}"
        )
    lines.append(f"  Outside measured range: {_yes_no(prediction['outside_measured_range'])}")
    lines.append(f"  Assumption: {prediction['assumption']}")
    return lines


def _viscosity_lines(viscosity: dict, percent: str) -> list[str]:
    lines = ["Viscosity", f"  Status: {viscosity['status']}"]
    if viscosity["reason"]:
        lines.append(f"  {viscosity['reason']}")
    if viscosity["model"]:
        lines.append(f"  Model: {viscosity['model']}")
    if viscosity["warning"]:
        lines.append(f"  Warning: {viscosity['warning']}")
    parameters = viscosity["parameters"] or {}
    if "A_mPa_s" in parameters:
        lines.append(f"  A: {fmt(parameters['A_mPa_s'])} mPa·s")
        lines.append(f"  Activation energy: {fmt(parameters['activation_energy_J_per_mol'])} J/mol")
    if "eta0_mPa_s" in parameters:
        lines.append(f"  eta0: {fmt(parameters['eta0_mPa_s'])} mPa·s")
        lines.append(f"  B: {fmt(parameters['B_K'])} K")
        lines.append(f"  T0: {fmt(parameters['T0_C'])} °C")
    if parameters:
        lines.append(f"  R²: {fmt(parameters['r_squared'])}")
        lines.append(f"  AIC: {_aic(parameters.get('aic'))}")
        if viscosity["temperature_range_C"] is not None:
            low, high = viscosity["temperature_range_C"]
            lines.append(f"  Measured temperature range: {fmt(low)} to {fmt(high)} °C")
    for assumption in viscosity["assumptions"]:
        lines.append(f"  Assumption: {assumption}")
    for prediction in viscosity["predictions"]:
        lines.append("")
        lines.append("  Result")
        lines.append(f"  Temperature: {fmt(prediction['temperature_C'])} °C")
        if prediction["status"] != "predicted":
            lines.append(f"  Status: {prediction['status']}")
            if prediction["reason"]:
                lines.append(f"  {prediction['reason']}")
            continue
        lines.append(f"  Viscosity: {fmt(prediction['viscosity_mPa_s'])} mPa·s")
        lines.append(
            f"  {percent}% prediction interval: {_interval(prediction['prediction_interval_mPa_s'], 'mPa·s')}"
        )
        lines.append(f"  Outside measured range: {_yes_no(prediction['outside_measured_range'])}")
    return lines


def _component_lines(rows: list[dict]) -> list[str]:
    return [
        f"    {row['name']} ({row['role']}): {fmt(row['wt_percent'])} wt%"
        for row in rows
    ]


def _composition(label: str) -> str:
    return "scaled recipe" if label == "scaled" else "measured recipe"


def _interval(bounds: list | None, unit: str) -> str:
    if not bounds or bounds[0] is None or bounds[1] is None:
        return "unbounded"
    return f"{fmt(bounds[0])} to {fmt(bounds[1])} {unit}"


def _aic(value: float | None) -> str:
    if value is None:
        return "perfect fit"
    return fmt(value)


def _yes_no(flag: bool) -> str:
    return "yes" if flag else "no"


def _percent(confidence: float) -> str:
    percent = confidence * 100.0
    if abs(percent - round(percent)) < 1e-9:
        return str(int(round(percent)))
    return f"{percent:.4g}"


def fmt(value: float) -> str:
    return f"{value:.6g}"
