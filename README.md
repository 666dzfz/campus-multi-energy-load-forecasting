# Campus Multi-Energy Forecasting with a Weekly Seasonal Reference and Linear Residual Correction

Research code and results for *Applied Sciences* manuscript `applsci-4736116`.

The model starts with the electricity, cooling or heating value recorded at the same hour one week earlier. A separate linear regression estimates the correction for each energy series and forecast hour. The experiments compare 24, 48, 72 and 96 h forecasts at ASU Tempe and Kitakyushu.

## Explore the results

| Experiment | Code and results |
| --- | --- |
| ASU historical Ridge on matched training windows | [Script](run_matched_origin_ridge.py) · [Results](matched_origin_ridge_results.json) |
| NLinear with the same archived weather inputs | [Script](run_same_weather_nlinear.py) · [Three-seed results](same_weather_nlinear_validation.zip) |
| ASU parameter sensitivity | [Script](run_asu_parameter_sensitivity.py) · [24 h](h24_parameter_sensitivity.json) · [48 h](h48_parameter_sensitivity.json) · [72 h](h72_parameter_sensitivity.json) · [96 h](h96_parameter_sensitivity.json) |
| Component ablations and daily reference | [Four-horizon comparison](run_paper_four_horizon_ablation_20261024.py) |
| Historical neural baselines | [Model comparisons](run_paper_popular_models_20261024.py) · [Tuning](run_fair_neural_baseline_tuning.py) |
| Kitakyushu selection and evaluation | [Scripts, settings, weather inputs and results](kitakyushu_reproduction_bundle.zip) |

### ASU Tempe

Mean validation MAPE (%) across electricity, cooling and heating. The two models use the same forecast origins and weather inputs.

| Model | 24 h | 48 h | 72 h | 96 h |
| --- | ---: | ---: | ---: | ---: |
| Weekly model | 5.692 | 7.663 | 9.160 | 10.135 |
| NLinear with archived weather | 5.702 | 7.164 | 8.218 | 8.901 |

The sensitivity analysis varies the loss function, ε, L2 penalty, temperature thresholds and fusion weight. Each horizon has a saved configuration and a JSON summary with results by energy series.

### Kitakyushu

Download the [energy-station workbooks from Figshare, version 2](https://doi.org/10.6084/m9.figshare.24978645) and extract the [reproduction bundle](kitakyushu_reproduction_bundle.zip). Follow the directory layout in its README. The scripts select settings on rolling windows in 2021 and evaluate forecasts from January through October 2022. The bundle includes the archived JMA GSM temperature fields.

## Run the ASU experiments

The analysis used Python 3.7.1 and the package versions in [requirements.txt](requirements.txt). For neural comparisons, add the external `test_model` and `layers` packages to the Python import path.

Supply the 2021–2023 processed hourly series and its timestamped companion file locally. The weather-assisted scripts use archived GFS temperature fields from [Open-Meteo Previous Runs](https://open-meteo.com/en/docs/previous-runs-api). Prepare the local forecast cache before running the weather comparisons.

Set the input paths in PowerShell and check the forecast windows.

```powershell
$env:ASU_CSV = 'C:\path\to\asu_processed.csv'
$env:ASU_DATED_CSV = 'C:\path\to\asu_dated.csv'
python run_paper_multihorizon_batch.py --check-only
```

Run the matched-window Ridge comparison and check the weather and sensitivity inputs.

```powershell
python run_matched_origin_ridge.py
python run_same_weather_nlinear.py --check-only
python run_asu_parameter_sensitivity.py --check-only --horizons 24 48 72 96
```

Remove `--check-only` to fit the corresponding models. The [24 h](run_h24_conservative_lead_validation.py) and [48–96 h](run_h48_h72_h96_conservative_lead_validation.py) scripts evaluate the weekly model with archived temperature forecasts.

<details>
<summary>ASU input checksums (SHA-256)</summary>

| Local input | SHA-256 |
| --- | --- |
| `ASU_CSV` | `d00f3e0d14dcc13ba6e1a1e57f1157bbeee77afe45b6b19aee77a64eb1b44afb` |
| `ASU_DATED_CSV` | `c8062476ec089ec9e641b57ee7d247f12182fcc8d1ca654c17909708c0c1d3a6` |

</details>

Weather data by [Open-Meteo](https://open-meteo.com/), shared under [CC BY 4.0](https://open-meteo.com/en/license).
