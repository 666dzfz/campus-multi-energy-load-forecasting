# Campus Multi-Energy Forecasting with a Weekly Seasonal Reference and Linear Residual Correction

Research code and results for *Applied Sciences* manuscript `applsci-4736116`.

The model starts with the electricity, cooling or heating value recorded at the same hour one week earlier. A separate linear regression estimates the correction for each energy series and forecast hour. The experiments compare 24, 48, 72 and 96 h forecasts at ASU Tempe and Kitakyushu.

[Reproduction guide](REPRODUCE.md) | [Supplement S1, Table 4](Supplement_S1/) | [Supplement S2, Table 9](Supplement_S2/) | [Additional analyses](analysis/)

[Additional comparisons](round2/README.md) · [Kitakyushu baselines and zero clipping](round2/kit_results.json) · [ASU later period](round2/asu_results.json)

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

Download the [energy-station workbooks from Figshare, version 2](https://doi.org/10.6084/m9.figshare.24978645.v2) and extract the [reproduction bundle](kitakyushu_reproduction_bundle.zip). Follow the directory layout in its README. The scripts select settings on rolling windows in 2021 and evaluate forecasts from January through October 2022. The bundle includes the archived JMA GSM temperature fields.

## Run the ASU experiments

The experiments used Python 3.7.1 and the versions in [requirements.txt](requirements.txt). The repository includes [model definitions](test_model), [network layers](layers), [masking utilities](utils), the four fixed blend settings and 74 archived Open-Meteo GFS responses for training and validation, plus one later-period file. Run this offline check from the repository root to verify the files and exercise nine models on synthetic input at each horizon.

```sh
python verify_asu.py
```

If the legacy Windows environment reports a NumPy DLL error, preload PyTorch as the pipeline does. For example, in PowerShell run the baseline check as follows:

~~~powershell
python -c 'import torch,sys,runpy;sys.argv.pop(0);runpy.run_path(sys.argv[0],run_name="__main__")' run_fair_neural_baseline_tuning.py --datasets main --horizons 24 --models dlinear nlinear segrnn itransformer patchtst gru timemixer --check-only
~~~

### Study inputs and reproduction

The repository includes the two ASU Tempe project files used in the experiments. The [processed series](data/asu_processed.csv) contains 23,807 rows. The [dated companion](data/asu_dated.csv) contains 23,810 rows. We align the first 23,807 rows by position and check their electricity values. The three remaining rows (two later timestamps and one undated row) are outside the analysis. Both files retain their original project checksums.

These are processed 2021–2023 project inputs. The project archive does not document the original meter download or cleaning history. The scripts use the included files by default. The environment variables `ASU_CSV` and `ASU_DATED_CSV` override the paths.

The [pipeline](run_asu_pipeline.py) verifies the inputs, fits the historical controls, regenerates the intermediate Ridge and fusion predictions, and fits the weekly model for 24, 48, 72 and 96 h. It then checks the ablation and NLinear cohorts. The pipeline sets MKL, OpenMP and OpenBLAS to one thread to reproduce the Ridge fits. Run from a fresh checkout to avoid reusing prior results.

```sh
python verify_asu.py --inputs
python run_asu_pipeline.py
```

For the seven 24 h historical baselines in Table 11, verify the training and validation splits with the following command. Remove `--check-only` to train.

```sh
python run_fair_neural_baseline_tuning.py --datasets main --horizons 24 --models dlinear nlinear segrnn itransformer patchtst gru timemixer --check-only
```

Run the following experiments separately after the pipeline.

```sh
python run_matched_origin_ridge.py
python run_paper_four_horizon_ablation_20261024.py --run
python run_same_weather_nlinear.py
python run_asu_parameter_sensitivity.py --horizons 24 48 72 96
```

The [Open-Meteo Previous Runs](https://open-meteo.com/en/docs/previous-runs-api) responses are stored in [day 1](h24_archived_forecast_temperature_screen), [days 2–4](h96_leadtime_weather_robust_trainonly) and [day 5](conservative_lead_multihorizon_validation/day5_cache). Day 1 supports the intermediate comparison. The main analysis uses days 2–5.

<details>
<summary>ASU input checksums (SHA-256)</summary>

| Local input | SHA-256 |
| --- | --- |
| `ASU_CSV` | `d00f3e0d14dcc13ba6e1a1e57f1157bbeee77afe45b6b19aee77a64eb1b44afb` |
| `ASU_DATED_CSV` | `c8062476ec089ec9e641b57ee7d247f12182fcc8d1ca654c17909708c0c1d3a6` |

</details>

Weather data by [Open-Meteo](https://open-meteo.com/), shared under [CC BY 4.0](https://open-meteo.com/en/license).

## Model sources

The local forecast modules adapt [Time-Series-Library](https://github.com/thuml/Time-Series-Library) and [FITS](https://github.com/VEWOXIC/FITS). The TimeMixer variant includes optional FITS postprocessing and a multi-task implementation. The [notices](notices) directory contains the upstream licenses and the notices supplied with the project.
