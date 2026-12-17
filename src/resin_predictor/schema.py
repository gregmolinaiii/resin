"""Loaders for the recipe, working curve, viscosity series, and query files."""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import yaml

ABSORBING_ROLES = frozenset({"photoinitiator", "absorber"})
MATRIX_ROLES = frozenset({"oligomer", "diluent"})
SMALL_MOLECULE_ROLES = frozenset({"photoinitiator", "absorber", "inhibitor"})
ALLOWED_ROLES = MATRIX_ROLES | SMALL_MOLECULE_ROLES

RECIPE_KEYS = {
    "synthetic",
    "note",
    "name",
    "wavelength_nm",
    "layer_thickness_um",
    "density_g_per_cm3",
    "components",
}
COMPONENT_KEYS = {
    "name",
    "role",
    "wt_percent",
    "specific_absorbance_per_wt_percent_per_um",
    "molar_absorptivity_l_per_mol_cm",
    "molecular_weight_g_per_mol",
}
QUERY_KEYS = {
    "synthetic",
    "note",
    "recipe",
    "exposures_mJ_per_cm2",
    "layer_thicknesses_um",
    "overcure_targets_um",
    "temperatures_C",
}
WORKING_CURVE_REQUIRED = {"exposure_mJ_per_cm2", "cure_depth_um"}
WORKING_CURVE_OPTIONAL = {"uncertainty_um"}
VISCOSITY_REQUIRED = {"temperature_C", "viscosity_mPa_s"}


@dataclass(frozen=True)
class Component:
    name: str
    role: str
    wt_percent: float
    specific_absorbance_per_wt_percent_per_um: float | None = None
    molar_absorptivity_l_per_mol_cm: float | None = None
    molecular_weight_g_per_mol: float | None = None


@dataclass(frozen=True)
class Recipe:
    name: str
    wavelength_nm: float
    layer_thickness_um: float
    components: tuple[Component, ...]
    density_g_per_cm3: float | None = None
    synthetic: bool = False
    note: str = ""

    def normalized(self) -> Recipe:
        return replace(self, components=normalize_components(self.components))


@dataclass(frozen=True)
class Query:
    exposures_mJ_per_cm2: tuple[float, ...] = ()
    overcure_targets_um: tuple[float, ...] = ()
    temperatures_C: tuple[float, ...] = ()
    layer_thicknesses_um: tuple[float, ...] | None = None
    components: tuple[Component, ...] | None = None
    synthetic: bool = False
    note: str = ""


def normalize_components(components: tuple[Component, ...] | list[Component]) -> tuple[Component, ...]:
    """Return components whose weight percents sum to 100, with optics checked."""
    items = tuple(components)
    if not items:
        raise ValueError("The recipe needs at least one component.")
    names = [component.name for component in items]
    if len(set(names)) != len(names):
        raise ValueError("Component names must be unique.")
    for component in items:
        if component.role not in ALLOWED_ROLES:
            allowed = ", ".join(sorted(ALLOWED_ROLES))
            raise ValueError(f"Role for {component.name} must be one of: {allowed}.")
        if not math.isfinite(component.wt_percent) or component.wt_percent < 0.0:
            raise ValueError(f"Weight percent for {component.name} must be zero or positive.")
        validate_component_optics(component)
    total = sum(component.wt_percent for component in items)
    if total <= 0.0:
        raise ValueError("Weight percents must sum to a positive value.")
    scale = 100.0 / total
    return tuple(replace(component, wt_percent=component.wt_percent * scale) for component in items)


def validate_component_optics(component: Component) -> None:
    specific = component.specific_absorbance_per_wt_percent_per_um
    molar = component.molar_absorptivity_l_per_mol_cm
    molecular_weight = component.molecular_weight_g_per_mol
    if specific is not None and molar is not None:
        raise ValueError(
            f"{component.name} has both a specific absorbance and a molar absorptivity. Supply one."
        )
    if component.role not in ABSORBING_ROLES and (
        specific is not None or molar is not None or molecular_weight is not None
    ):
        raise ValueError(
            f"{component.name} has optical fields and its role is {component.role}. "
            "Put absorbing species on the photoinitiator or absorber role."
        )
    if specific is not None and specific < 0.0:
        raise ValueError(f"Specific absorbance for {component.name} must be zero or positive.")
    if molar is not None and molar < 0.0:
        raise ValueError(f"Molar absorptivity for {component.name} must be zero or positive.")
    if molar is not None and (molecular_weight is None or molecular_weight <= 0.0):
        raise ValueError(
            f"{component.name} needs a positive molecular weight to convert molar absorptivity."
        )
    if molecular_weight is not None and molar is None:
        raise ValueError(f"{component.name} has a molecular weight and no molar absorptivity.")


def load_recipe(path: str | Path) -> Recipe:
    data = _load_mapping(path)
    _reject_unknown(data, RECIPE_KEYS, f"{path}")
    _require(data, {"name", "wavelength_nm", "layer_thickness_um", "components"}, f"{path}")
    density = _optional_float(data, "density_g_per_cm3", f"{path} density_g_per_cm3")
    if density is not None and density <= 0.0:
        raise ValueError(f"{path} density_g_per_cm3 must be positive.")
    wavelength = _required_float(data, "wavelength_nm", f"{path} wavelength_nm")
    if wavelength <= 0.0:
        raise ValueError(f"{path} wavelength_nm must be positive.")
    layer_thickness = _required_float(data, "layer_thickness_um", f"{path} layer_thickness_um")
    if layer_thickness <= 0.0:
        raise ValueError(f"{path} layer_thickness_um must be positive.")
    components = _load_components(data["components"], f"{path} components")
    recipe = Recipe(
        name=_required_string(data, "name", f"{path} name"),
        wavelength_nm=wavelength,
        layer_thickness_um=layer_thickness,
        components=components,
        density_g_per_cm3=density,
        synthetic=_optional_bool(data, "synthetic", f"{path} synthetic"),
        note=_optional_string(data, "note", f"{path} note"),
    )
    if any(component.molar_absorptivity_l_per_mol_cm is not None for component in components):
        if density is None:
            raise ValueError(f"{path} needs density_g_per_cm3 to convert molar absorptivity.")
    return recipe.normalized()


def load_query(path: str | Path) -> Query:
    data = _load_mapping(path)
    _reject_unknown(data, QUERY_KEYS, f"{path}")
    components = None
    if "recipe" in data and data["recipe"] is not None:
        recipe = data["recipe"]
        if not isinstance(recipe, dict):
            raise ValueError(f"{path} recipe must be a mapping with a components list.")
        _reject_unknown(recipe, {"components"}, f"{path} recipe")
        _require(recipe, {"components"}, f"{path} recipe")
        components = _load_components(recipe["components"], f"{path} recipe.components")
    exposures = _float_tuple(data.get("exposures_mJ_per_cm2"), f"{path} exposures_mJ_per_cm2")
    if any(exposure <= 0.0 for exposure in exposures):
        raise ValueError(f"{path} exposures_mJ_per_cm2 must be positive.")
    thicknesses = data.get("layer_thicknesses_um")
    layer_thicknesses = None
    if thicknesses is not None:
        layer_thicknesses = _float_tuple(thicknesses, f"{path} layer_thicknesses_um")
        if any(thickness <= 0.0 for thickness in layer_thicknesses):
            raise ValueError(f"{path} layer_thicknesses_um must be positive.")
    overcure_targets = _float_tuple(data.get("overcure_targets_um"), f"{path} overcure_targets_um")
    temperatures = _float_tuple(data.get("temperatures_C"), f"{path} temperatures_C")
    if any(temperature <= -273.15 for temperature in temperatures):
        raise ValueError(f"{path} temperatures_C must be above absolute zero.")
    return Query(
        exposures_mJ_per_cm2=exposures,
        overcure_targets_um=overcure_targets,
        temperatures_C=temperatures,
        layer_thicknesses_um=layer_thicknesses,
        components=components,
        synthetic=_optional_bool(data, "synthetic", f"{path} synthetic"),
        note=_optional_string(data, "note", f"{path} note"),
    )


def load_working_curve(path: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    rows = _load_table(Path(path), WORKING_CURVE_REQUIRED, WORKING_CURVE_OPTIONAL)
    exposures = _column(rows, "exposure_mJ_per_cm2", path)
    cure_depths = _column(rows, "cure_depth_um", path)
    uncertainties = None
    if "uncertainty_um" in rows[0]:
        uncertainties = _column(rows, "uncertainty_um", path)
    return exposures, cure_depths, uncertainties


def load_viscosity(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    rows = _load_table(Path(path), VISCOSITY_REQUIRED, set())
    return _column(rows, "temperature_C", path), _column(rows, "viscosity_mPa_s", path)


def _load_components(value: object, label: str) -> tuple[Component, ...]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{label} must be a non-empty list.")
    components = []
    for index, item in enumerate(value, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"{label} entry {index} must be a mapping.")
        _reject_unknown(item, COMPONENT_KEYS, f"{label} entry {index}")
        _require(item, {"name", "role", "wt_percent"}, f"{label} entry {index}")
        role = _required_string(item, "role", f"{label} entry {index} role").lower()
        component = Component(
            name=_required_string(item, "name", f"{label} entry {index} name"),
            role=role,
            wt_percent=_required_float(item, "wt_percent", f"{label} entry {index} wt_percent"),
            specific_absorbance_per_wt_percent_per_um=_optional_float(
                item,
                "specific_absorbance_per_wt_percent_per_um",
                f"{label} entry {index} specific_absorbance_per_wt_percent_per_um",
            ),
            molar_absorptivity_l_per_mol_cm=_optional_float(
                item,
                "molar_absorptivity_l_per_mol_cm",
                f"{label} entry {index} molar_absorptivity_l_per_mol_cm",
            ),
            molecular_weight_g_per_mol=_optional_float(
                item,
                "molecular_weight_g_per_mol",
                f"{label} entry {index} molecular_weight_g_per_mol",
            ),
        )
        components.append(component)
    return tuple(components)


def _load_mapping(path: str | Path) -> dict:
    file_path = Path(path)
    if not file_path.is_file():
        raise ValueError(f"File not found: {file_path}")
    with file_path.open(encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"{file_path} must contain a mapping.")
    return data


def _load_table(path: Path, required: set[str], optional: set[str]) -> list[dict[str, str]]:
    if not path.is_file():
        raise ValueError(f"File not found: {path}")
    kept: list[tuple[int, str]] = []
    with path.open(newline="", encoding="utf-8-sig") as handle:
        for lineno, line in enumerate(handle, start=1):
            stripped = line.strip()
            if stripped == "" or stripped.startswith("#"):
                continue
            kept.append((lineno, line))
    if not kept:
        raise ValueError(f"{path} has no rows.")
    header = [cell.strip() for cell in next(csv.reader([kept[0][1]]))]
    if len(header) != len(set(header)):
        raise ValueError(f"{path} has a repeated column name.")
    missing = required - set(header)
    extra = set(header) - required - optional
    if missing:
        raise ValueError(f"{path} is missing columns: {', '.join(sorted(missing))}.")
    if extra:
        raise ValueError(f"{path} has unknown columns: {', '.join(sorted(extra))}.")
    rows: list[dict[str, str]] = []
    for lineno, line in kept[1:]:
        cells = next(csv.reader([line]))
        if len(cells) != len(header):
            raise ValueError(
                f"{path}:{lineno} has {len(cells)} columns; expected {len(header)}."
            )
        rows.append({key: value.strip() for key, value in zip(header, cells)})
    if not rows:
        raise ValueError(f"{path} has a header and no data rows.")
    return rows


def _column(rows: list[dict[str, str]], name: str, path: str | Path) -> np.ndarray:
    values = []
    for index, row in enumerate(rows, start=1):
        text = row.get(name, "")
        if text == "":
            raise ValueError(f"{path} row {index} is missing {name}.")
        try:
            values.append(float(text))
        except ValueError as exc:
            raise ValueError(f"{path} row {index} has a non-numeric {name}.") from exc
    return np.asarray(values, dtype=float)


def _reject_unknown(data: dict, allowed: set[str], label: str) -> None:
    extra = set(data) - allowed
    if extra:
        raise ValueError(f"Unknown {label} fields: {', '.join(sorted(extra))}.")


def _require(data: dict, keys: set[str], label: str) -> None:
    missing = [key for key in sorted(keys) if key not in data]
    if missing:
        raise ValueError(f"{label} is missing: {', '.join(missing)}.")


def _required_string(data: dict, key: str, label: str) -> str:
    value = data[key]
    if not isinstance(value, str) or value.strip() == "":
        raise ValueError(f"{label} must be a non-empty string.")
    return value.strip()


def _optional_string(data: dict, key: str, label: str) -> str:
    if key not in data or data[key] is None:
        return ""
    if not isinstance(data[key], str):
        raise ValueError(f"{label} must be a string.")
    return data[key].strip()


def _optional_bool(data: dict, key: str, label: str) -> bool:
    if key not in data or data[key] is None:
        return False
    if not isinstance(data[key], bool):
        raise ValueError(f"{label} must be true or false.")
    return data[key]


def _required_float(data: dict, key: str, label: str) -> float:
    return _as_float(data[key], label)


def _optional_float(data: dict, key: str, label: str) -> float | None:
    if key not in data or data[key] is None:
        return None
    return _as_float(data[key], label)


def _float_tuple(value: object, label: str) -> tuple[float, ...]:
    if value is None:
        return ()
    if not isinstance(value, list):
        raise ValueError(f"{label} must be a list.")
    return tuple(_as_float(item, label) for item in value)


def _as_float(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a number.")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{label} must be finite.")
    return number
