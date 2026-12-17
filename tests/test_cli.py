import json
import math

import pytest

from resin_predictor.cli import main
from resin_predictor.concentration import EC_HELD_FIXED_ASSUMPTION, SCALED_INTERVAL_NOTE
from resin_predictor.predict import run_from_paths


def test_example_query_scales_cure_and_withholds_viscosity(examples):
    result = run_from_paths(
        examples / "recipe.yaml",
        examples / "working_curve.csv",
        examples / "viscosity.csv",
        examples / "query.yaml",
    )

    assert result["synthetic"] is True
    assert result["working_curve"]["dp_um"] == pytest.approx(100.0, rel=1e-6)
    assert result["working_curve"]["ec_mJ_per_cm2"] == pytest.approx(10.0, rel=1e-6)
    assert result["working_curve"]["lack_of_fit_warning"] is None
    assert result["concentration"]["status"] == "applied"
    assert result["concentration"]["dp_um"] == pytest.approx(1.0 / 0.014, rel=1e-6)
    assert result["concentration"]["ec_mJ_per_cm2"] == pytest.approx(10.0, rel=1e-6)
    assert result["concentration"]["interval_note"] == SCALED_INTERVAL_NOTE
    assert result["concentration"]["assumption"] == EC_HELD_FIXED_ASSUMPTION

    scaled_dp = 1.0 / 0.014
    at_measured_exposure = result["cure_predictions"][0]
    assert at_measured_exposure["exposure_mJ_per_cm2"] == pytest.approx(40.0)
    assert at_measured_exposure["cure_depth_um"] == pytest.approx(scaled_dp * math.log(4.0), rel=1e-6)
    assert at_measured_exposure["overcure_um"] == pytest.approx(
        at_measured_exposure["cure_depth_um"] - 50.0
    )
    assert at_measured_exposure["outside_measured_range"] is False
    assert at_measured_exposure["composition"] == "scaled"
    outside = result["cure_predictions"][1]
    assert outside["outside_measured_range"] is True

    exposure = result["exposure_predictions"][0]
    assert exposure["target_cure_depth_um"] == pytest.approx(70.0)
    assert exposure["exposure_mJ_per_cm2"] == pytest.approx(10.0 * math.exp(0.98), rel=1e-6)
    assert exposure["outside_measured_range"] is False
    assert exposure["assumption"] == EC_HELD_FIXED_ASSUMPTION

    assert result["viscosity"]["status"] == "withheld"
    assert result["viscosity"]["predictions"] == []


def test_same_matrix_example_predicts_viscosity(examples):
    result = run_from_paths(
        examples / "recipe.yaml",
        examples / "working_curve.csv",
        examples / "viscosity.csv",
        examples / "query_same_matrix.yaml",
    )

    assert result["concentration"]["status"] == "not_needed"
    assert result["viscosity"]["status"] == "predicted"
    assert result["viscosity"]["model"] == "arrhenius"
    assert result["viscosity"]["parameters"]["activation_energy_J_per_mol"] == pytest.approx(45000.0, rel=1e-4)
    inside, outside = result["viscosity"]["predictions"]
    assert inside["temperature_C"] == pytest.approx(30.0)
    assert inside["viscosity_mPa_s"] == pytest.approx(593.0085791, rel=1e-4)
    assert inside["outside_measured_range"] is False
    assert outside["temperature_C"] == pytest.approx(80.0)
    assert outside["outside_measured_range"] is True
    assert outside["viscosity_mPa_s"] == pytest.approx(47.34559665, rel=1e-4)


def test_cli_writes_the_report_and_repeats_the_ec_assumption(examples, tmp_path, capsys):
    json_path = tmp_path / "result.json"
    report_path = tmp_path / "result.txt"
    code = main(
        [
            "--recipe",
            str(examples / "recipe.yaml"),
            "--curve",
            str(examples / "working_curve.csv"),
            "--viscosity",
            str(examples / "viscosity.csv"),
            "--query",
            str(examples / "query.yaml"),
            "--json-out",
            str(json_path),
            "--report-out",
            str(report_path),
        ]
    )

    assert code == 0
    report = capsys.readouterr().out
    assert report == report_path.read_text(encoding="utf-8")
    assert report.count(EC_HELD_FIXED_ASSUMPTION) == 4
    assert "Status: applied" in report
    assert "Status: withheld" in report
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["concentration"]["dp_um"] == pytest.approx(1.0 / 0.014, rel=1e-6)


def test_cli_returns_an_error_for_too_few_curve_points(examples, tmp_path, capsys):
    curve = tmp_path / "curve.csv"
    curve.write_text("exposure_mJ_per_cm2,cure_depth_um\n10,10\n20,20\n", encoding="utf-8")
    code = main(
        [
            "--recipe",
            str(examples / "recipe.yaml"),
            "--curve",
            str(curve),
            "--viscosity",
            str(examples / "viscosity.csv"),
            "--query",
            str(examples / "query_same_matrix.yaml"),
        ]
    )
    assert code == 1
    assert "at least 3" in capsys.readouterr().err
