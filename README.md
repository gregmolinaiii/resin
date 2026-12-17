# Resin cure and viscosity predictor

Predict cure depth, the exposure that produces a requested overcure, and viscosity for one measured vat-photopolymer recipe. A new photoinitiator or absorber level can move penetration depth when you supply absorptivities at the printer wavelength. Critical energy stays at the measured value.

The shipped examples are synthetic. Put real measurements in `data/`, which is gitignored.

## What a result is allowed to say

The working curve is the Jacobs relation, fit by linear regression of cure depth on the natural log of exposure:

```text
Cd = Dp * ln(E / Ec)
```

`Cd` is cure depth in µm, `E` is exposure in mJ/cm², `Dp` is penetration depth in µm, and `Ec` is critical energy in mJ/cm². From that fit, at the measured composition:

- cure depth at a new exposure
- exposure for a target cure depth
- overcure, `Cd - h`, for a layer thickness `h`, and the exposure that yields a requested overcure
- a prediction interval from the residual variance

The interval is the scatter of a new cure-depth measurement about the fitted line. For a requested exposure, the range flag is set when that exposure is outside the measured exposures. For a requested cure depth, the flag is set when that cure depth or the solved exposure is outside the measured window. Endpoints of the measured window are inside it.

A squared term in `ln(E)` is tested when there are at least four points. When that term is significant and the straight-line residual is at least 0.5% of the measured cure-depth span, the report says the residuals curve. Predictions still use the two-parameter Jacobs fit. Oxygen inhibition and photobleaching are visible there as lack of fit, and this version does not add a third parameter.

Concentration changes use Beer–Lambert on the 1/e depth, `alpha = 1/Dp`:

```text
1/Dp = a0 + Σ (a_i * wt%_i)
```

`a_i` is a specific absorbance in 1/(wt%·µm) for each photoinitiator and absorber. Weight percents are normalized to 100 before use. `a0` is the residual absorption of everything else, solved from the measured `Dp`. A negative residual means the coefficients contradict the measurement: scaling stops, and cure predictions use the measured `Dp` and `Ec`. The same fallback applies when a photoinitiator or absorber changes and has no absorptivity.

A molar absorptivity `ε` in L/(mol·cm), molecular weight `M` in g/mol, and mix density `ρ` in g/cm³ convert as:

```text
a = ln(10) * ε * ρ / (M * 1000)
```

That is the base-10 Beer law rewritten for the natural-log depth `Dp`, with path converted from cm to µm. Diluent changes `Dp` only by changing the weight percent of the absorbing species. Inhibitor weight percent is reported and leaves `Dp` and `Ec` unchanged. `Ec` in every concentration result is the measured critical energy. One working curve does not separate quantum yield, inhibitor, oxygen, and functionality, so this version does not scale `Ec`. A second working curve would be required before any `Ec` model is added.

When scaling is applied, the prediction interval carries the measured curve's micrometer scatter through the new `Dp`. Supplied absorptivities are taken as exact.

Viscosity is a separate temperature fit:

```text
ln(η) = ln(A) + Ea / (R T)
```

`T` is in kelvin and `η` is in mPa·s. With at least four points, a squared term in `1/T` is tested with the same 0.5% residual rule. When those residuals curve, a Vogel–Fulcher–Tammann model is also fit:

```text
ln(η) = ln(η0) + B / (T - T0)
```

The lower AIC is kept. A perfect fit reports AIC as a perfect fit. Predictions carry a range flag outside the measured temperatures. The number applies when every oligomer and diluent keeps its share of the oligomer-plus-diluent total. Photoinitiator, absorber, and inhibitor loadings can change, and the report then states that those loadings are assumed to leave viscosity unchanged. A change in oligomer or diluent share gets a withheld viscosity and the reason, until you supply a series at the new shares or pure-component viscosities.

Cure and viscosity are independent. A warmer resin keeps the working curve you measured.

## Inputs

`recipe.yaml`

- `wavelength_nm`, `layer_thickness_um`, component `name`, `role`, and `wt_percent`
- roles: `oligomer`, `diluent`, `photoinitiator`, `absorber`, `inhibitor`
- optional `density_g_per_cm3`
- optional `specific_absorbance_per_wt_percent_per_um`, or `molar_absorptivity_l_per_mol_cm` with `molecular_weight_g_per_mol`
- absorptivity belongs on the photoinitiator or absorber

`working_curve.csv`

- `exposure_mJ_per_cm2`, `cure_depth_um`
- optional `uncertainty_um`, used as replicate standard errors
- at least three points and two distinct exposures
- lines starting with `#` are ignored

`viscosity.csv`

- `temperature_C`, `viscosity_mPa_s`
- at least three points and two distinct temperatures

`query.yaml`

- optional `recipe.components` with the same component names and roles, giving the full new composition in weight percent
- `exposures_mJ_per_cm2`, `layer_thicknesses_um`, `overcure_targets_um`, `temperatures_C`
- omitted layer thicknesses use the measured recipe

Mark example files with `synthetic: true`. Omit that key, or set it false, when the files are your measurements.

## Synthetic example

The example curve is `Dp = 100 µm`, `Ec = 10 mJ/cm²`. Photoinitiator absorbance is `0.002` per wt% per µm at 2 wt%, and absorber absorbance is `0.02` at 0.2 wt%, so:

```text
1/Dp = 0.002 + 0.004 + 0.004 = 0.01
```

`examples/query.yaml` raises the absorber to 0.4 wt% and lowers the diluent by the same amount:

```text
1/Dp = 0.002 + 0.004 + 0.008 = 0.014
Dp = 71.4286 µm
Ec = 10 mJ/cm²
```

At 40 mJ/cm² and a 50 µm layer, cure depth is 99.021 µm and overcure is 49.021 µm. The exposure for 20 µm of overcure on that layer is 26.6446 mJ/cm². Viscosity is withheld because the diluent share changed. 500 mJ/cm² is outside the measured exposures.

`examples/query_same_matrix.yaml` keeps the measured composition. Viscosity at 30 °C is 593.009 mPa·s. 80 °C is outside the measured temperatures and is still reported, with the range flag set. The series is Arrhenius with `Ea = 45000 J/mol` and 800 mPa·s at 25 °C.

```bash
PYTHONPATH=src python3 -m resin_predictor \
  --recipe examples/recipe.yaml \
  --curve examples/working_curve.csv \
  --viscosity examples/viscosity.csv \
  --query examples/query.yaml \
  --json-out result.json \
  --report-out result.txt
```

The text report repeats the fixed-`Ec` assumption on the concentration block and on every cure result. `--confidence` defaults to 0.95.

Install the command as `resin-predictor` with:

```bash
python3 -m pip install -e ".[dev]"
```

Run the tests with:

```bash
python3 -m pytest
```
