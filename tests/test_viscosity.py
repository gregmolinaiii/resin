import math

import numpy as np
import pytest

from resin_predictor.predict import run_prediction
from resin_predictor.schema import Query
from resin_predictor.viscosity import LOADING_ASSUMPTION, R_GAS_J_PER_MOL_K, fit_viscosity, viscosity_scope
from tests.conftest import component, make_recipe


def _arrhenius_series():
    temperatures = np.array([25.0, 35.0, 45.0, 55.0, 65.0])
    gas_over_r = 45000.0 / R_GAS_J_PER_MOL_K
    prefactor = 800.0 * math.exp(-gas_over_r / (25.0 + 273.15))
    viscosities = prefactor * np.exp(gas_over_r / (temperatures + 273.15))
    return temperatures, viscosities, prefactor


def _components(pi_wt=2.0, absorber_wt=0.2, diluent=37.75, inhibitor=0.05, oligomer=60.0):
    return (
        component("oligomer", "oligomer", oligomer),
        component("diluent", "diluent", diluent),
        component("photoinitiator", "photoinitiator", pi_wt, specific=0.002),
        component("absorber", "absorber", absorber_wt, specific=0.02),
        component("inhibitor", "inhibitor", inhibitor),
    )


def test_arrhenius_fit_recovers_activation_energy_and_flags_extrapolation():
    temperatures, viscosities, prefactor = _arrhenius_series()
    fit = fit_viscosity(temperatures, viscosities)

    assert fit.model == "arrhenius"
    assert fit.parameters["vft_considered"] is False
    assert fit.parameters["activation_energy_J_per_mol"] == pytest.approx(45000.0, rel=1e-8)
    assert fit.parameters["A_mPa_s"] == pytest.approx(prefactor, rel=1e-8)

    inside = fit.predict(30.0)
    expected = prefactor * math.exp(45000.0 / (R_GAS_J_PER_MOL_K * 303.15))
    assert inside.viscosity_mPa_s == pytest.approx(expected, rel=1e-8)
    assert inside.outside_measured_range is False
    assert inside.interval_low_mPa_s == pytest.approx(inside.viscosity_mPa_s)

    outside = fit.predict(80.0)
    assert outside.outside_measured_range is True
    assert outside.viscosity_mPa_s == pytest.approx(
        prefactor * math.exp(45000.0 / (R_GAS_J_PER_MOL_K * 353.15)),
        rel=1e-8,
    )


def test_curved_series_selects_vogel_fulcher_tammann():
    temperatures = np.array([15.0, 25.0, 35.0, 45.0, 55.0, 65.0, 75.0])
    vogel_K = 250.0
    breadth = 1500.0
    ln_eta0 = 0.5
    viscosities = np.exp(ln_eta0 + breadth / (temperatures + 273.15 - vogel_K))
    fit = fit_viscosity(temperatures, viscosities)

    assert fit.model == "vft"
    assert fit.parameters["T0_K"] == pytest.approx(vogel_K, abs=0.05)
    assert fit.parameters["B_K"] == pytest.approx(breadth, rel=1e-3)
    predicted = fit.predict(45.0)
    expected = math.exp(ln_eta0 + breadth / (45.0 + 273.15 - vogel_K))
    assert predicted.viscosity_mPa_s == pytest.approx(expected, rel=1e-4)
    assert predicted.outside_measured_range is False
    assert fit.predict(0.0).outside_measured_range is True


def test_diluent_share_change_withholds_viscosity_and_photoinitiator_swap_keeps_it():
    temperatures, viscosities, _prefactor = _arrhenius_series()
    exposures = np.array([20.0, 40.0, 80.0, 160.0])
    cure_depths = 100.0 * np.log(exposures / 10.0)
    recipe = make_recipe(_components())

    diluted = run_prediction(
        recipe,
        exposures,
        cure_depths,
        None,
        temperatures,
        viscosities,
        Query(
            components=_components(absorber_wt=0.4, diluent=37.55),
            temperatures_C=(30.0,),
            exposures_mJ_per_cm2=(40.0,),
        ),
    )
    assert diluted["viscosity"]["status"] == "withheld"
    assert diluted["viscosity"]["predictions"] == []
    assert diluted["viscosity"]["parameters"] is None
    assert "diluent" in diluted["viscosity"]["reason"]

    swapped = run_prediction(
        recipe,
        exposures,
        cure_depths,
        None,
        temperatures,
        viscosities,
        Query(
            components=_components(pi_wt=1.97, inhibitor=0.08),
            temperatures_C=(25.0, 80.0),
            exposures_mJ_per_cm2=(40.0,),
        ),
    )
    assert swapped["viscosity"]["status"] == "predicted"
    assert swapped["viscosity"]["assumptions"] == [LOADING_ASSUMPTION]
    assert swapped["viscosity"]["predictions"][0]["viscosity_mPa_s"] == pytest.approx(800.0, rel=1e-6)
    assert swapped["viscosity"]["predictions"][1]["outside_measured_range"] is True
    assert swapped["concentration"]["status"] == "applied"
    assert swapped["concentration"]["dp_um"] == pytest.approx(1.0 / 0.00994)
    assert swapped["cure_predictions"][0]["ec_mJ_per_cm2"] == pytest.approx(10.0)


def test_scope_helper_rejects_a_matrix_change():
    measured = _components()
    query = _components(diluent=30.0, oligomer=67.75)
    scope = viscosity_scope(measured, query)
    assert scope.allowed is False
    assert "oligomer" in scope.reason
