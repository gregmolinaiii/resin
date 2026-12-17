"""Beer–Lambert scaling of penetration depth. Critical energy stays at the measured value."""

from __future__ import annotations

import math
from dataclasses import dataclass

from resin_predictor.schema import (
    ABSORBING_ROLES,
    Component,
    Recipe,
    normalize_components,
)

EC_HELD_FIXED_ASSUMPTION = (
    "Ec is the measured critical energy and is held fixed for every concentration. "
    "One working curve does not separate quantum yield, inhibitor, oxygen, and functionality."
)
SCALED_INTERVAL_NOTE = (
    "Prediction intervals carry the measured curve's scatter through the scaled penetration depth. "
    "Supplied absorptivities are taken as exact."
)
BASE_INTERVAL_NOTE = (
    "Prediction intervals are the scatter of a new cure-depth measurement about the fitted Jacobs curve."
)
APPLIED_NOTE = (
    "Dp follows Beer-Lambert from the supplied absorptivities. "
    "A diluent change moves Dp only by changing the weight percent of the photoinitiator and absorber. "
    "Inhibitor weight percent leaves Dp and Ec unchanged."
)
WT_TOLERANCE = 1e-4


@dataclass(frozen=True)
class ScalingResult:
    status: str
    reason: str | None
    model_note: str | None
    dp_um: float
    ec_mJ_per_cm2: float
    delta_per_um: float
    a0_per_um: float | None
    assumption: str
    interval_note: str
    measured_components: tuple[dict[str, float | str], ...]
    query_components: tuple[dict[str, float | str], ...]

    @property
    def ec_held_fixed(self) -> bool:
        return True


def specific_absorbance_per_wt_percent_per_um(
    molar_absorptivity_l_per_mol_cm: float,
    molecular_weight_g_per_mol: float,
    density_g_per_cm3: float,
) -> float:
    """Convert base-10 molar absorptivity to the 1/e coefficient used by Dp.

    Jacobs Dp is the depth at which irradiance falls by 1/e, so the absorption
    coefficient is alpha = ln(10) * epsilon * c with c in mol/L and path in cm.
    Per weight percent of a mix with density rho (g/cm^3) and molecular weight M:

        a = ln(10) * epsilon * rho / (M * 1000)   in 1/(wt%·µm)
    """
    if molar_absorptivity_l_per_mol_cm < 0.0 or molecular_weight_g_per_mol <= 0.0 or density_g_per_cm3 <= 0.0:
        raise ValueError("Molar absorptivity, molecular weight, and density must be positive.")
    return (
        math.log(10.0)
        * molar_absorptivity_l_per_mol_cm
        * density_g_per_cm3
        / (molecular_weight_g_per_mol * 1000.0)
    )


def scale_penetration_depth(
    recipe: Recipe,
    query_components: tuple[Component, ...] | None,
    dp_um: float,
    ec_mJ_per_cm2: float,
) -> ScalingResult:
    """Scale Dp from the measured resin to a new composition.

    Missing absorptivities or a negative residual absorption refuse the shift and
    keep the measured Dp. Ec is always the measured critical energy.
    """
    if dp_um <= 0.0 or not math.isfinite(dp_um):
        raise ValueError("Measured penetration depth must be positive.")
    if ec_mJ_per_cm2 <= 0.0 or not math.isfinite(ec_mJ_per_cm2):
        raise ValueError("Measured critical energy must be positive.")
    measured = recipe.normalized().components
    query = measured if query_components is None else normalize_components(query_components)
    _same_components(measured, query)
    measured_rows = _rows(measured)
    query_rows = _rows(query)
    coefficients = [
        _resolved_specific(base, other, recipe.density_g_per_cm3) for base, other in zip(measured, _aligned(measured, query))
    ]
    alpha_base = 1.0 / dp_um
    known_base = 0.0
    known_query = 0.0
    any_coefficient = False
    missing: list[str] = []
    absorbing_changed = False
    for base, other, coefficient in zip(measured, _aligned(measured, query), coefficients):
        if base.role not in ABSORBING_ROLES:
            continue
        changed = abs(base.wt_percent - other.wt_percent) > WT_TOLERANCE
        absorbing_changed = absorbing_changed or changed
        if coefficient is None:
            if changed:
                missing.append(
                    f"{base.role} '{base.name}' changes from {base.wt_percent:.6g} to "
                    f"{other.wt_percent:.6g} normalized wt%"
                )
            continue
        any_coefficient = True
        known_base += coefficient * base.wt_percent
        known_query += coefficient * other.wt_percent

    a0 = alpha_base - known_base if any_coefficient else None
    negative_limit = -1e-9 * max(1.0, abs(alpha_base))
    if a0 is not None and a0 < negative_limit:
        return _refused(
            dp_um,
            ec_mJ_per_cm2,
            a0,
            (
                f"Residual absorption a0 is {a0:.6g} 1/µm. The supplied absorptivities already "
                "exceed 1/Dp of the measured resin. Cure predictions use the measured Dp and Ec."
            ),
            measured_rows,
            query_rows,
        )
    if a0 is not None and a0 < 0.0:
        a0 = 0.0
    if missing:
        listed = "; ".join(missing)
        return _refused(
            dp_um,
            ec_mJ_per_cm2,
            a0,
            (
                f"Absorptivity is missing for {listed}. "
                "Cure predictions use the measured Dp and Ec."
            ),
            measured_rows,
            query_rows,
        )
    if not absorbing_changed:
        if any(component.role in ABSORBING_ROLES for component in measured):
            note = "Photoinitiator and absorber weight percents match the measured recipe, so Dp stays at the measured value."
        else:
            note = "The recipe has no photoinitiator or absorber entry, so Dp stays at the measured value."
        return ScalingResult(
            status="not_needed",
            reason=None,
            model_note=note,
            dp_um=dp_um,
            ec_mJ_per_cm2=ec_mJ_per_cm2,
            delta_per_um=0.0,
            a0_per_um=a0,
            assumption=EC_HELD_FIXED_ASSUMPTION,
            interval_note=BASE_INTERVAL_NOTE,
            measured_components=measured_rows,
            query_components=query_rows,
        )
    assert a0 is not None
    alpha_new = a0 + known_query
    if alpha_new <= 1e-15:
        return _refused(
            dp_um,
            ec_mJ_per_cm2,
            a0,
            (
                "The scaled recipe has no positive absorption, so penetration depth is undefined. "
                "Cure predictions use the measured Dp and Ec."
            ),
            measured_rows,
            query_rows,
        )
    delta = alpha_new - alpha_base
    return ScalingResult(
        status="applied",
        reason=None,
        model_note=APPLIED_NOTE,
        dp_um=1.0 / alpha_new,
        ec_mJ_per_cm2=ec_mJ_per_cm2,
        delta_per_um=delta,
        a0_per_um=a0,
        assumption=EC_HELD_FIXED_ASSUMPTION,
        interval_note=SCALED_INTERVAL_NOTE,
        measured_components=measured_rows,
        query_components=query_rows,
    )


def component_specific_absorbance(component: Component, density_g_per_cm3: float | None) -> float | None:
    specific = component.specific_absorbance_per_wt_percent_per_um
    molar = component.molar_absorptivity_l_per_mol_cm
    if specific is not None:
        return specific
    if molar is None:
        return None
    if component.molecular_weight_g_per_mol is None or density_g_per_cm3 is None:
        raise ValueError(
            f"{component.name} uses molar absorptivity, so the measured recipe needs a positive "
            "molecular weight and density_g_per_cm3."
        )
    return specific_absorbance_per_wt_percent_per_um(
        molar, component.molecular_weight_g_per_mol, density_g_per_cm3
    )


def _resolved_specific(
    base: Component,
    query: Component,
    density_g_per_cm3: float | None,
) -> float | None:
    base_value = component_specific_absorbance(base, density_g_per_cm3)
    query_value = component_specific_absorbance(query, density_g_per_cm3)
    if base_value is not None and query_value is not None:
        scale = max(1.0, abs(base_value))
        if abs(base_value - query_value) > 1e-6 * scale:
            raise ValueError(
                f"Absorptivity for {base.name} in the query does not match the measured recipe."
            )
    if base_value is not None:
        return base_value
    return query_value


def _same_components(measured: tuple[Component, ...], query: tuple[Component, ...]) -> None:
    measured_names = [component.name for component in measured]
    query_names = [component.name for component in query]
    if set(measured_names) != set(query_names):
        raise ValueError(
            "The query recipe must list the same component names as the measured recipe. "
            f"Measured: {', '.join(measured_names)}. Query: {', '.join(query_names)}."
        )
    query_by_name = {component.name: component for component in query}
    for component in measured:
        other = query_by_name[component.name]
        if component.role != other.role:
            raise ValueError(
                f"Role for {component.name} is {component.role} in the measured recipe "
                f"and {other.role} in the query."
            )


def _aligned(measured: tuple[Component, ...], query: tuple[Component, ...]) -> tuple[Component, ...]:
    query_by_name = {component.name: component for component in query}
    return tuple(query_by_name[component.name] for component in measured)


def _rows(components: tuple[Component, ...]) -> tuple[dict[str, float | str], ...]:
    return tuple(
        {"name": component.name, "role": component.role, "wt_percent": component.wt_percent}
        for component in components
    )


def _refused(
    dp_um: float,
    ec_mJ_per_cm2: float,
    a0_per_um: float | None,
    reason: str,
    measured_rows: tuple[dict[str, float | str], ...],
    query_rows: tuple[dict[str, float | str], ...],
) -> ScalingResult:
    return ScalingResult(
        status="refused",
        reason=reason,
        model_note=None,
        dp_um=dp_um,
        ec_mJ_per_cm2=ec_mJ_per_cm2,
        delta_per_um=0.0,
        a0_per_um=a0_per_um,
        assumption=EC_HELD_FIXED_ASSUMPTION,
        interval_note=BASE_INTERVAL_NOTE,
        measured_components=measured_rows,
        query_components=query_rows,
    )
