# Campus multi-energy load forecasting: research code

This repository accompanies the major-revision working manuscript **Multi-Energy Load Forecasting with a Weekly Anchor and Parallel Linear Residual Heads** (Applied Sciences manuscript `applsci-4736116`). The scripts document the forecasting and comparison procedures. The manuscript's results are not claimed as independently reproduced by cloning this repository alone.

## Data and provenance

The ASU analysis used a processed 2021–2023 hourly CSV received in an earlier project archive. The original download route, complete cleaning record, and permission to redistribute this processed file have not yet been established. **The ASU CSV is intentionally absent from this repository.** Do not infer that a different public Arizona State University data release is byte-identical to it.

The Kitakyushu energy-station dataset is available from [Figshare, version 2](https://doi.org/10.6084/m9.figshare.24978645). Weather forecast inputs were obtained from the [Open-Meteo Previous Runs API](https://open-meteo.com/en/docs/previous-runs-api). The ASU derived input files and forecast cache are absent. The Kitakyushu bundle includes its recorded weather JSON; exact issue times of individual forecasts remain unverified.

For an authorized local copy of the paper's ASU processed data, set `ASU_CSV` to the processed hourly CSV and `ASU_DATED_CSV` to its timestamped alignment copy. The exact files used in the existing analysis had SHA-256 hashes `d00f3e0d14dcc13ba6e1a1e57f1157bbeee77afe45b6b19aee77a64eb1b44afb` and `c8062476ec089ec9e641b57ee7d247f12182fcc8d1ca654c17909708c0c1d3a6`, respectively. Hashes identify files; they do not establish upstream provenance or redistribution rights.

## Code map

- `run_paper_multihorizon_batch.py`: chronological, gap-safe window construction, historical baselines, metrics, and neural comparison wrapper.
- `run_paper_popular_models_20261024.py`: historical-input neural baseline comparisons.
- `run_h24_conservative_lead_validation.py` and `run_h48_h72_h96_conservative_lead_validation.py`: archived-temperature residual-head evaluations.
- `run_paper_four_horizon_ablation_20261024.py`: four-horizon component ablations, including the repeated-last-day reference.
- `run_matched_origin_ridge.py`: historical Ridge refit on the same every-fourth training origins as the neural baselines. Its verified output is `matched_origin_ridge_results.json`.
- Other Python files are local dependencies of these entry points.

## Environment and checks

The saved analyses used Python 3.7.1, NumPy 1.17.4, pandas 0.25.3, scikit-learn 0.23.1, and PyTorch 1.13.1+cpu. The neural wrappers also import model implementations from a separate `test_model` and `layers` tree; those third-party/model sources are **not included** here. Therefore the repository currently supports code inspection and the historical Ridge check with authorized inputs, but is not yet a self-contained reproduction of every model in the manuscript.

In PowerShell, with the required packages installed and the authorized input files present:

```powershell
$env:ASU_CSV = 'C:\path\to\asu_processed.csv'
$env:ASU_DATED_CSV = 'C:\path\to\asu_dated.csv'
python run_paper_multihorizon_batch.py --check-only
python run_matched_origin_ridge.py
```

The matched-origin Ridge output reports mean ASU validation MAPE (%) of **6.494, 8.215, 9.503, and 10.396** for horizons 24, 48, 72, and 96 h. It uses 4,023, 4,005, 3,987, and 3,969 training origins, respectively; all four horizons use the unchanged validation origins. Ridge alpha is selected on a training-only chronological holdout.

## Kitakyushu held-out evaluation

The file `kitakyushu_reproduction_bundle.zip` contains the recorded 2021 rolling-selection script, the 2022 held-out scoring script, the frozen pre-test recipe, summaries, result JSON files, and the cached JMA GSM fixed-lead temperature fields. The original campus workbooks are available from [Figshare](https://doi.org/10.6084/m9.figshare.24978645); they are not duplicated in this repository. The bundle preserves file hashes so the public workbooks can be checked against the ones used here.

The archived temperature JSON files are unmodified Open-Meteo API responses. Weather data by [Open-Meteo.com](https://open-meteo.com/), shared under [CC BY 4.0](https://open-meteo.com/en/license). Fixed-lead Previous Runs fields do not establish the exact release timestamp of each individual forecast. The bundle README gives the directory layout and requirements.

The ASU scripts have been copied with machine-specific file paths replaced by environment variables. The source manifest records SHA-256 hashes of those staged scripts. No ASU load data, credentials, checkpoints, or unpublished reviewer correspondence are included.
