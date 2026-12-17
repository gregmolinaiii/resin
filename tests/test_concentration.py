import math

import numpy as np
import pytest

from resin_predictor.concentration import (
    BASE_INTERVAL_NOTE,
    EC_HELD_FIXED_ASSUMPTION,
    SCALED_INTERVAL_NOTE,
    scale_penetration_depth,
    specific_absorbance_per_wt_percent_per_um,
)
from resin_predictor.predict import run_prediction
from resin_predictor.schema import Query
from tests.conftest import component, make_recipe


def _base(**overrides):
    values = {
        "pi_wt": 2.0,
        "pi_specific": 0.002,
        "absorber_wt": 0.2,
        "absorber_specific": 0.02,
        "diluent": 37.75,
        "inhibitor": 0.05,
        "oligomer": 60.0,
    }
    values.update(overrides)
    return (
        component("oligomer", "oligomer", values["oligomer"]),
        component("diluent", "diluent", values["diluent"]),
        component("photoinitiator", "photoinitiator", values["pi_wt"], specific=values["pi_specific"]),
        component("absorber", "absorber", values["absorber_wt"], specific=values["absorber_specific"]),
        component("inhibitor", "inhibitor", values["inhibitor"]),
    )


def test_specific_absorbance_converts_molar_absorptivity():
    converted = specific_absorbance_per_wt_percent_per_um(1000.0, 100.0, 1.0)
    assert converted == pytest.approx(math.log(10.0) * 1000.0 * 1.0 / (100.0 * 1000.0))


def test_beer_lambert_scales_dp_and_holds_ec():
    recipe = make_recipe(_base())
    query = _base(absorber_wt=0.4, diluent=37.55)
    result = scale_penetration_depth(recipe, query, 100.0, 10.0)

    assert result.status == "applied"
    assert result.dp_um == pytest.approx(1.0 / 0.014)
    assert result.ec_mJ_per_cm2 == pytest.approx(10.0)
    assert result.a0_per_um == pytest.approx(0.002)
    assert result.ec_held_fixed is True
    assert result.assumption == EC_HELD_FIXED_ASSUMPTION
    assert result.interval_note == SCALED_INTERVAL_NOTE


def test_unchanged_absorbing_recipe_keeps_measured_dp():
    recipe = make_recipe(_base())
    result = scale_penetration_depth(recipe, None, 100.0, 10.0)

    assert result.status == "not_needed"
    assert result.dp_um == pytest.approx(100.0)
    assert result.a0_per_um == pytest.approx(0.002)
    assert result.delta_per_um == 0.0
    assert result.interval_note == BASE_INTERVAL_NOTE


def test_weight_percents_are_normalized_before_absorption_is_split():
    doubled = tuple(
        component(item.name, item.role, item.wt_percent * 2.0, specific=item.specific_absorbance_per_wt_percent_per_um)
        for item in _base()
    )
    result = scale_penetration_depth(make_recipe(doubled), None, 100.0, 10.0)

    assert result.status == "not_needed"
    assert result.a0_per_um == pytest.approx(0.002)


def test_negative_residual_refuses_and_cure_depth_stays_on_the_measured_curve():
    recipe = make_recipe(_base(pi_specific=0.01))
    exposures = np.array([20.0, 40.0, 80.0, 160.0])
    cure_depths = 100.0 * np.log(exposures / 10.0)
    temperatures = np.array([25.0, 35.0, 45.0])
    viscosities = np.array([800.0, 400.0, 200.0])
    result = run_prediction(
        recipe,
        exposures,
        cure_depths,
        None,
        temperatures,
        viscosities,
        Query(exposures_mJ_per_cm2=(40.0,)),
    )

    assert result["concentration"]["status"] == "refused"
    assert result["concentration"]["a0_per_um"] < 0.0
    assert result["cure_predictions"][0]["composition"] == "measured"
    assert result["cure_predictions"][0]["cure_depth_um"] == pytest.approx(100.0 * math.log(4.0))
    assert result["cure_predictions"][0]["dp_um"] == pytest.approx(100.0)
    assert result["cure_predictions"][0]["ec_held_fixed"] is True
    assert result["cure_predictions"][0]["assumption"] == EC_HELD_FIXED_ASSUMPTION


def test_missing_absorptivity_refuses_a_changed_component():
    recipe = make_recipe(_base(pi_specific=None))
    query = _base(pi_specific=None, pi_wt=4.0, diluent=35.75)
    result = scale_penetration_depth(recipe, query, 100.0, 10.0)

    assert result.status == "refused"
    assert "photoinitiator" in result.reason
    assert result.dp_um == pytest.approx(100.0)
    assert result.delta_per_um == 0.0


def test_unchanged_absorber_without_a_coefficient_stays_in_the_residual():
    recipe = make_recipe(_base(absorber_specific=None))
    query = _base(absorber_specific=None, pi_wt=3.0, diluent=36.75)
    result = scale_penetration_depth(recipe, query, 100.0, 10.0)

    assert result.status == "applied"
    assert result.a0_per_um == pytest.approx(0.006)
    assert result.dp_um == pytest.approx(1.0 / 0.012)


def test_inhibitor_change_does_not_move_dp_when_absorbers_stay_put():
    recipe = make_recipe(_base())
    query = _base(inhibitor=0.5, diluent=37.3)
    result = scale_penetration_depth(recipe, query, 100.0, 10.0)

    assert result.status == "not_needed"
    assert result.dp_um == pytest.approx(100.0)


def test_molar_and_specific_forms_scale_to_the_same_dp():
    specific = specific_absorbance_per_wt_percent_per_um(1000.0, 100.0, 1.0)
    specific_recipe = make_recipe(
        (
            component("oligomer", "oligomer", 70.0),
            component("diluent", "diluent", 28.0),
            component("photoinitiator", "photoinitiator", 2.0, specific=specific),
        ),
        density=1.0,
    )
    molar_recipe = make_recipe(
        (
            component("oligomer", "oligomer", 70.0),
            component("diluent", "diluent", 28.0),
            component("photoinitiator", "photoinitiator", 2.0, molar=1000.0, molecular_weight=100.0),
        ),
        density=1.0,
    )
    query = (
        component("oligomer", "oligomer", 70.0),
        component("diluent", "diluent", 26.0),
        component("photoinitiator", "photoinitiator", 4.0),
    )
    from_specific = scale_penetration_depth(specific_recipe, query, 10.0, 5.0)
    from_molar = scale_penetration_depth(molar_recipe, query, 10.0, 5.0)

    assert from_specific.status == "applied"
    assert from_molar.dp_um == pytest.approx(from_specific.dp_um)
    assert from_molar.ec_mJ_per_cm2 == pytest.approx(5.0)


def test_query_names_and_roles_must_match_the_measured_recipe():
    recipe = make_recipe(_base())
    renamed = tuple(component("other" if item.name == "diluent" else item.name, item.role, item.wt_percent) for item in _base())
    with pytest.raises(ValueError, match="same component names"):
        scale_penetration_depth(recipe, renamed, 100.0, 10.0)

    reassigned = tuple(
        component(item.name, "diluent" if item.role == "oligomer" else item.role, item.wt_percent) for item in _base()
    )
    with pytest.raises(ValueError, match="Role for oligomer"):
        scale_penetration_depth(recipe, reassigned, 100.0, 10.0)


def test_inhibitor_cannot_carry_an_absorptivity():
    recipe = make_recipe(
        (
            component("oligomer", "oligomer", 90.0),
            component("inhibitor", "inhibitor", 10.0, specific=0.1),
        )
    )
    with pytest.raises(ValueError, match="photoinitiator or absorber"):
        scale_penetration_depth(recipe, None, 100.0, 10.0)


def test_removing_all_absorption_is_refused():
    recipe = make_recipe(
        (
            component("oligomer", "oligomer", 60.0),
            component("diluent", "diluent", 38.0),
            component("photoinitiator", "photoinitiator", 2.0, specific=0.005),
        )
    )
    query = (
        component("oligomer", "oligomer", 60.0),
        component("diluent", "diluent", 40.0),
        component("photoinitiator", "photoinitiator", 0.0, specific=0.005),
    )
    result = scale_penetration_depth(recipe, query, 100.0, 10.0)

    assert result.status == "refused"
    assert result.dp_um == pytest.approx(100.0)
    assert "positive absorption" in result.reason
