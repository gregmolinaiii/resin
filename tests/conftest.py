from pathlib import Path

import pytest

from resin_predictor.schema import Component, Recipe

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"


@pytest.fixture
def examples() -> Path:
    return EXAMPLES


def component(name, role, wt_percent, specific=None, molar=None, molecular_weight=None) -> Component:
    return Component(
        name=name,
        role=role,
        wt_percent=wt_percent,
        specific_absorbance_per_wt_percent_per_um=specific,
        molar_absorptivity_l_per_mol_cm=molar,
        molecular_weight_g_per_mol=molecular_weight,
    )


def make_recipe(components, density=1.12, wavelength_nm=405, layer_thickness_um=50) -> Recipe:
    return Recipe(
        name="test-resin",
        wavelength_nm=wavelength_nm,
        layer_thickness_um=layer_thickness_um,
        components=tuple(components),
        density_g_per_cm3=density,
    )
