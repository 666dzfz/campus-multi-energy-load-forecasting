# -*- coding: utf-8 -*-
"""Training-selected fusion of two 24-hour neural experts and Ridge/tree.

Combines the already fitted three-seed compact local-normalization models
with the weather-aided 168-hour model. Weights are selected on a training-
period chronological holdout and evaluated once on formal validation.
No test rows are loaded or scored.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from run_mt_timemixer_h24_gap_safe import DATED_CSV, VAL_END, TRAIN_END
from run_h24_multiday_ridge_validation import prepare_data
from run_h24_ensemble_feedback_validation import (
    OUT as BASE_OUT, eligible_indices, feedback_prediction, kw_mae,
    predict_both,
)
from run_h24_multi_expert_selection_validation import neural_forecast
import run_h24_localnorm_expert_validation as compact
import run_h24_weather_aided_localnorm_validation as weather


HERE = Path(__file__).resolve().parent
WEATHER_OUT = HERE / "h24_weather_aided_localnorm_validation"


def forecast_weather(stage, arrays):
    state = weather.read_state(
        WEATHER_OUT / ("inner_checkpoint.pt" if stage == "inner"
                       else "full_checkpoint.pt"))
    model = weather.WeatherLocalKW()
    model.load_state_dict(state["best_state"] if stage == "inner"
                          else state["model"])
    return weather.infer(model, arrays)


def components(x, baseline, compact_features, compact_spread,
               weather_arrays, stage):
    ordinary = joblib.load(str(BASE_OUT /
                              ("inner_models.joblib" if stage == "inner"
                               else "full_models.joblib")))
    ridge, tree = predict_both(ordinary, x, baseline)
    base = .5 * ridge + .5 * tree
    local = neural_forecast(compact_features, baseline, compact_spread, stage)
    future_weather = forecast_weather(stage, weather_arrays)
    return base, local, future_weather


def scored(parts, weights, actual, baseline, origins, quantiles):
    base, local, weather_pred = parts
    local_weight, weather_weight = weights
    combined = ((1. - local_weight - weather_weight) * base +
                local_weight * local + weather_weight * weather_pred)
    indices = eligible_indices(origins, int(origins[0]))
    prediction = feedback_prediction(combined, actual, baseline,
                                     indices, quantiles, .25)
    return indices[0], prediction


def main():
    (x_train, y_train, b_train, t_train,
     x_val, y_val, b_val, t_val, scale, scaled) = prepare_data()
    dates = pd.DatetimeIndex(pd.to_datetime(
        pd.read_csv(DATED_CSV, usecols=["DATE"], nrows=VAL_END)["DATE"],
        errors="raise"))
    cal = weather.calendar_features(dates)
    compact_train, spread_train = compact.make_features(x_train)
    compact_val, spread_val = compact.make_features(x_val)
    cut = int(len(t_train) * .8)
    inner_t = t_train[cut:]
    weather_inner_arrays = weather.windows(scaled, cal, inner_t, False)
    inner_parts = components(x_train[cut:], b_train[cut:],
                              compact_train[cut:], spread_train[cut:],
                              weather_inner_arrays, "inner")
    q_inner = np.quantile(scaled[:int(inner_t[0]), -3], [.5, .75])
    best = (float("inf"), None)
    for lw in (0., .1, .2, .3, .4):
        for ww in (0., .1, .2, .3, .4, .5, .6):
            if lw + ww > .9:
                continue
            i, pred = scored(inner_parts, (lw, ww), y_train[cut:],
                             b_train[cut:], inner_t, q_inner)
            error = kw_mae(y_train[cut:][i, :, 0], pred, scale[0])
            if error < best[0]:
                best = (error, (lw, ww))
    print("Training-period choice: KW MAE {:.2f}; compact {:.2f}, "
          "weather-aided {:.2f}".format(best[0], *best[1]), flush=True)

    weather_val_arrays = weather.windows(scaled, cal, t_val, False)
    val_parts = components(x_val, b_val, compact_val, spread_val,
                           weather_val_arrays, "full")
    q_full = np.quantile(scaled[:TRAIN_END, -3], [.5, .75])
    i, selected = scored(val_parts, best[1], y_val, b_val, t_val, q_full)
    _, weather_only = scored(val_parts, (0., .3), y_val, b_val, t_val, q_full)
    _, compact_only = scored(val_parts, (.25, 0.), y_val, b_val, t_val, q_full)
    truth = y_val[i, :, 0]
    print("Formal validation, identical {} origins:".format(len(i)), flush=True)
    print("  Weather-aided mixture KW MAE {:.2f}".format(
        kw_mae(truth, weather_only, scale[0])), flush=True)
    print("  Three-seed compact mixture KW MAE {:.2f}".format(
        kw_mae(truth, compact_only, scale[0])), flush=True)
    print("  Training-selected fusion KW MAE {:.2f}".format(
        kw_mae(truth, selected, scale[0])), flush=True)
    result = HERE / "h24_weather_neural_fusion_validation.npz"
    np.savez_compressed(str(result), origins=t_val[i],
                        actual_kw=truth.astype(np.float32),
                        weather_kw=weather_only.astype(np.float32),
                        compact_kw=compact_only.astype(np.float32),
                        candidate_kw=selected.astype(np.float32),
                        kw_scale=np.array([scale[0]], np.float32),
                        compact_weight=np.array([best[1][0]], np.float32),
                        weather_weight=np.array([best[1][1]], np.float32))
    print("Saved: {}".format(result), flush=True)
    print("Validation only; no test rows loaded or scored.", flush=True)


if __name__ == "__main__":
    main()
