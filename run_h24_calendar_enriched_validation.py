# -*- coding: utf-8 -*-
"""24-hour calendar-enriched causal load forecast; validation only.

Adds known future clock, weekday, season and US federal holiday indicators
to the existing past-only features. Selects blend/feedback on a chronological
training-period holdout, not on the formal validation or test periods.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

from run_mt_timemixer_h24_gap_safe import DATED_CSV, VAL_END, TRAIN_END
from run_h24_multiday_ridge_validation import prepare_data
from run_h24_ensemble_feedback_validation import (
    eligible_indices, feedback_prediction, fit_or_load, kw_mae, predict_both,
)


HERE = Path(__file__).resolve().parent
OUT = HERE / "h24_calendar_enriched_validation"


def known_calendar(origins, dates):
    future = origins[:, None] + np.arange(24)[None, :]
    target_dates = dates[future.reshape(-1)]
    hour = target_dates.hour.values.astype(np.float32).reshape(-1, 24)
    week = target_dates.dayofweek.values.astype(np.float32).reshape(-1, 24)
    year_day = target_dates.dayofyear.values.astype(np.float32).reshape(-1, 24)
    holiday_list = USFederalHolidayCalendar().holidays(
        start=dates[0].normalize(), end=dates[-1].normalize())
    holiday = target_dates.normalize().isin(holiday_list).astype(np.float32).reshape(-1, 24)
    weekend = (week >= 5).astype(np.float32)
    calendar = np.stack((
        np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24),
        np.sin(2 * np.pi * week / 7), np.cos(2 * np.pi * week / 7),
        np.sin(2 * np.pi * year_day / 365.25),
        np.cos(2 * np.pi * year_day / 365.25),
        weekend, holiday,
    ), axis=2)
    return calendar.reshape(len(origins), -1).astype(np.float32)


def append_features(x, origins, dates):
    return np.concatenate((x, known_calendar(origins, dates)), axis=1)


def score_candidate(ridge, tree, actual, baseline, origins, q, blend, feedback):
    forecast = (1.0 - blend) * ridge + blend * tree
    indices = eligible_indices(origins, int(origins[0]))
    corrected = feedback_prediction(forecast, actual, baseline,
                                    indices, q, feedback)
    return indices[0], corrected


def main():
    (x_train, y_train, b_train, t_train,
     x_val, y_val, b_val, t_val, scale, scaled) = prepare_data()
    raw_dates = pd.read_csv(DATED_CSV, usecols=["DATE"], nrows=VAL_END)
    dates = pd.DatetimeIndex(pd.to_datetime(raw_dates["DATE"], errors="raise"))
    if len(dates) != VAL_END:
        raise RuntimeError("Calendar source is not aligned to validation end")
    x_train = append_features(x_train, t_train, dates)
    x_val = append_features(x_val, t_val, dates)
    cut = int(len(t_train) * .8)
    OUT.mkdir(exist_ok=True)
    inner_model = fit_or_load(OUT / "inner_models.joblib",
                              x_train[:cut], y_train[:cut], b_train[:cut])
    ridge, tree = predict_both(inner_model, x_train[cut:], b_train[cut:])
    inner_t = t_train[cut:]
    q_inner = np.quantile(scaled[:int(inner_t[0]), -3], [.5, .75])
    best = (float("inf"), None)
    for blend in (.25, .5, .75):
        for feedback in (0., .25, .5):
            i, candidate = score_candidate(ridge, tree, y_train[cut:],
                                           b_train[cut:], inner_t, q_inner,
                                           blend, feedback)
            score = kw_mae(y_train[cut:][i, :, 0], candidate, scale[0])
            if score < best[0]:
                best = (score, (blend, feedback))
    print("Calendar-enriched inner best: KW MAE {:.2f}, blend {:.2f}, "
          "feedback {:.2f}".format(best[0], *best[1]), flush=True)
    if best[0] >= 746.96:
        print("Did not beat prior training-period choice (746.96). "
              "Formal validation/test not scored.", flush=True)
        return
    full_model = fit_or_load(OUT / "full_models.joblib",
                             x_train, y_train, b_train)
    val_ridge, val_tree = predict_both(full_model, x_val, b_val)
    q_full = np.quantile(scaled[:TRAIN_END, -3], [.5, .75])
    i, prediction = score_candidate(val_ridge, val_tree, y_val, b_val,
                                    t_val, q_full, *best[1])
    print("Formal validation KW MAE {:.2f} on {} origins".format(
        kw_mae(y_val[i, :, 0], prediction, scale[0]), len(i)), flush=True)
    result = OUT / "validation_predictions.npz"
    np.savez_compressed(str(result), origins=t_val[i],
                        actual_kw=y_val[i, :, 0].astype(np.float32),
                        candidate_kw=prediction.astype(np.float32),
                        kw_scale=np.array([scale[0]], np.float32))
    print("Saved: {}".format(result), flush=True)
    print("No test rows loaded or scored.", flush=True)


if __name__ == "__main__":
    main()
