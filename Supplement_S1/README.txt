Supplement S1 | applsci-4736116 | Table 4, panel B
Place kit_paired.py next to round2/kit_compare.py in the repository below. Follow round2/README.md to prepare the Kitakyushu forecasts first.
https://github.com/666dzfz/campus-multi-energy-load-forecasting/tree/1d23c0fe434b243a91fa54a45a2214e3ea5bccff/round2

From the repository root, run python round2/kit_paired.py with NumPy installed. The program reads the matched predictions and their metadata from round2/kitakyushu/frozen_2022_test_once/h{24,48,72,96} and writes round2/kit_paired.json. For an existing local experiment package place the script beside kit_compare.py and run python kit_paired.py.

For each horizon, gain_pct compares the clipped weekly correction with clipped weather Ridge. interval_168 and interval_336 give pointwise 95% percentile intervals for the percentage gain using 10,000 paired circular block samples (seed 4736116 + horizon + block length). In each draw, blocks are sampled with replacement and the final block is truncated to the original sample length. These intervals describe variation over the observed evaluation period conditional on the fitted models.

For each thermal service, zero_kw and active_kw are additive contributions to total_kw (MAE of clipped Ridge minus MAE of clipped correction). Both use all forecast elements as denominator. positive_hour_mae_difference_kw is the unweighted conditional difference on positive demand. All regime contributions are descriptive estimates. The provided JSON uses the original frozen predictions. Numerical differences can occur with different BLAS settings.
