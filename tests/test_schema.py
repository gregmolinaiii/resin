import pytest

from resin_predictor.schema import load_recipe, load_working_curve


def test_unknown_recipe_field_is_rejected(tmp_path):
    path = tmp_path / "recipe.yaml"
    path.write_text(
        "\n".join(
            [
                "name: resin",
                "wavelength_nm: 405",
                "layer_thickness_um: 50",
                "surprise: 1",
                "components:",
                "  - name: oligomer",
                "    role: oligomer",
                "    wt_percent: 100",
            ]
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Unknown"):
        load_recipe(path)


def test_both_absorptivity_forms_are_rejected(tmp_path):
    path = tmp_path / "recipe.yaml"
    path.write_text(
        "\n".join(
            [
                "name: resin",
                "wavelength_nm: 405",
                "layer_thickness_um: 50",
                "density_g_per_cm3: 1.1",
                "components:",
                "  - name: photoinitiator",
                "    role: photoinitiator",
                "    wt_percent: 2",
                "    specific_absorbance_per_wt_percent_per_um: 0.01",
                "    molar_absorptivity_l_per_mol_cm: 100",
                "    molecular_weight_g_per_mol: 200",
                "  - name: oligomer",
                "    role: oligomer",
                "    wt_percent: 98",
            ]
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Supply one"):
        load_recipe(path)


def test_working_curve_rejects_an_unknown_column(tmp_path):
    path = tmp_path / "curve.csv"
    path.write_text("exposure_mJ_per_cm2,cure_depth_um,notes\n10,20,x\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unknown columns"):
        load_working_curve(path)
