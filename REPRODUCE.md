# Reproduction guide for applsci-4736116

Run the commands from the repository root in a fresh working copy.

## Check the distribution before running experiments

Run python check_package.py with Python 3.7 or newer. This checks file integrity only. Some experiments replace saved outputs, so retain the original ZIP.

The 152 files from [the public repository](https://github.com/666dzfz/campus-multi-energy-load-forecasting/tree/1d23c0fe434b243a91fa54a45a2214e3ea5bccff) are included here. Additional analyses in this distribution cover historical and matched-input intervals, error metrics and the external Tempe benchmark. See [Supplement S1](Supplement_S1/) and [Supplement S2](Supplement_S2/). Use README.md and round2/README.md for environment versions and commands. Use separate environments for Kitakyushu and ASU.

## Kitakyushu, Tables 3-7

1. Run python round2/prepare_kit.py in a fresh copy.
2. Obtain the 2020-2022 workbooks from [Figshare version 2](https://doi.org/10.6084/m9.figshare.24978645.v2). Place load files in round2/kitakyushu/loads and weather files in round2/kitakyushu/weather. Follow round2/README.md for the thread settings.
3. Run python round2/kitakyushu/run_2022_frozen_test_once.py and then python round2/kit_compare.py. The frozen run supplies the predictions. Table 4 compares the repeat forecasts, NLinear and the fitted models with and without clipping.
4. For Table 4 panel B, copy Supplement_S1/kit_paired.py into round2/ and run python round2/kit_paired.py. Compare the output with Supplement_S1/kit_paired.json.

## ASU, Tables 2 and 8-18

The two ASU CSV files are archived analysis inputs. The collection and cleaning history before this archive is unavailable. Run python verify_asu.py --inputs and python run_asu_pipeline.py. The last steps of the pipeline check inputs. Launch the individual fits as specified in README.md.

- Table 9. Run python analysis/calculate_ashrae_metrics.py after the pipeline. Run python Supplement_S2/asu_cv.py data/asu_processed.csv to calculate the corrected-reference scores from the supplied ablation summary.
- Tables 10-12. See the model comparison, neural tuning and matched-input commands in README.md. Run python round2/asu_later.py for the later 24-hour comparison.
- Tables 13-17. See the archived-weather, model comparison, sensitivity and ablation scripts. Run python run_paper_four_horizon_ablation_20261024.py --run for the four-horizon ablations.
- Table 18. After the pipeline and ablations, run python analysis/audit_matched_feature_intervals.py. The historical Ridge contrast in the figure uses python audit_conservative_lead_block_bootstrap.py.

## External Tempe benchmark, Table 19

Use [MES-Diff](https://github.com/hkuedl/MES-Diff-Federated-Probabilistic-Multi-energy-Load-Forecasting/tree/43cd44a75777fa44293f0062a4b7025165dcc04a/diff_TimeXer/test_results/Bayes_central). Save Electricity/actual.npy, Chillwater/actual.npy and Steam/actual.npy as asu_external/elec.npy, cool.npy and steam.npy respectively, all in asu_external/. Use NumPy 1.20 or newer for python asu_external/extract_targets.py. This checks the upstream files against manifest.txt and reconstructs the series. Run python run_asu_external_history.py with the ASU fitting environment.
