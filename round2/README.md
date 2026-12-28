# Additional comparisons

## ASU later period (Table 11)
Use the environment in the repository requirements.txt, with Python 3.7.1. Run from the repository root. The program uses data/asu_processed.csv and data/asu_dated.csv by default.

    python round2/asu_later.py

The fit uses 14,890 training origins. Validation MAPE is 5.692%. On the 2,358 previously examined later origins the 24 h weekly fit scores 5.473%. For 46 windows missing at least one forecast value, observations one day before the affected target hour supply the missing values. The remaining 2,312 complete windows score 5.423%. See [results](asu_results.json).

Additional GFS temperatures from [Open-Meteo Previous Runs](https://previous-runs-api.open-meteo.com/v1/forecast?latitude=33.42&longitude=-111.93&start_date=2023-09-24&end_date=2023-12-31&hourly=temperature_2m_previous_day2&models=gfs_global&timezone=America%2FPhoenix&temperature_unit=celsius), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Kitakyushu (Table 4)
Use a fresh checkout. The preparation step extracts the original fitting scripts and archived weather, omitting the saved 2022 summary folder so that the fitting script produces prediction arrays.

    python round2/prepare_kit.py

Place the 2020–2022 load and weather workbooks from [Figshare v2](https://doi.org/10.6084/m9.figshare.24978645.v2) in round2/kitakyushu/loads and round2/kitakyushu/weather. The Windows reference environment for the Kitakyushu fits used Python 3.13.5, NumPy 2.1.3, SciPy 1.15.3, pandas 2.2.3, scikit-learn 1.6.1, openpyxl 3.1.5 and Intel MKL 2023.1 (14 BLAS threads). Run Kitakyushu in a separate shell from the ASU pipeline. On the reference machine the single-thread ASU settings changed the last digits of the iterative Ridge scores. In PowerShell set the following before fitting:

    $env:MKL_NUM_THREADS='14'
    $env:OMP_NUM_THREADS='20'

Run these commands from the repository root:

    python round2/kitakyushu/run_2022_frozen_test_once.py
    python round2/kit_compare.py

The comparison script uses NumPy, pandas and openpyxl. It checks the stored predictions against the workbook targets, fits a shared NLinear least-squares map on 2021 data and evaluates January–October 2022. Daily and weekly repetition use observed history. Each method is scored before and after flooring forecasts at zero. See [results](kit_results.json). The fields macro, mae, active and negative are the mean scaled MAE, per-series MAE in kW, positive-hour MAE in kW and count of negative predictions. Gain is the relative reduction in macro from Ridge to weekly correction in percent.
