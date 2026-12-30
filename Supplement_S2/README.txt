Supplement S2 | applsci-4736116 | Table 9

Run python asu_cv.py path/to/asu_processed.csv with Python 3, NumPy and pandas.
The input file is available at https://github.com/666dzfz/campus-multi-energy-load-forecasting/blob/1d23c0fe434b243a91fa54a45a2214e3ea5bccff/data/asu_processed.csv

The included ablation_summary.json supplies per-target RMSE values from the four original validation reports and the corresponding origin ranges (zero-based, end exclusive). Each origin marks the first forecast target row. The script verifies the data checksum and computes the mean observation across all origin-lead pairs separately by series. CV(RMSE) is 100 times RMSE divided by this mean. Output order is electricity, cooling and heating. main_frozen denotes weekly and daily_anchor denotes the corrected last-day model. The two models use the same fusion weights within each horizon.

To regenerate the summary, first follow the repository README to run the ASU pipeline and run_paper_four_horizon_ablation_20261024.py --run in the original environment. Then pass the generated paper_four_horizon_ablation_20261024/sklearn_0_23_1 directory as a second argument to asu_cv.py. This step reads all four report.json files and the daily_anchor target caches. The comparisons are descriptive and use the same ASU validation period as Table 17.
