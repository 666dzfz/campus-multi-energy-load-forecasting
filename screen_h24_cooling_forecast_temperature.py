# -*- coding: utf-8 -*-
"""Fast, training-only screen of archived day-ahead weather for H24 cooling.

Run with the oldcode PyCharm interpreter. Uses the already cached Open-Meteo
GFS previous-day1 temperature. Fits only Ridge models, never a tree or neural
network. A is the earlier (warmer) training-period holdout, B is the later
(cooler) holdout. The recipe is selected on A and checked on B. Neither formal
validation nor test targets are scored. A positive screen is not a paper result.
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from run_h24_ensemble_feedback_validation import OUT as BASE_OUT, eligible_indices
from run_h24_multiday_ridge_validation import prepare_data
from run_mt_timemixer_h24_gap_safe import DATED_CSV, MAIN_CSV, TRAIN_END
from screen_h24_archived_forecast_temperature import (future_temperature,
                                                        load_forecast)


HERE = Path(__file__).resolve().parent
OUT = HERE / "h24_cooling_forecast_temperature_screen"
RIDGE_FILE = BASE_OUT / "inner_models.joblib"
WEIGHTS = (0., .25, .5, .75, 1.)


def mae(actual, prediction, scale):
    return float(np.mean(np.abs(actual - prediction)) * scale)


def features(x, forecast_scaled, low, span):
    """Add only forecast information known at the prediction origin."""
    past_temperature = x[:, 288:-4].reshape(-1, 24, 9)[:, :, 0]
    temp_c = forecast_scaled * span + low
    cooling_degree = [np.maximum(temp_c - threshold, 0.) / span
                      for threshold in (18., 25., 32.)]
    return np.concatenate((x, forecast_scaled,
                           forecast_scaled - past_temperature,
                           *cooling_degree), axis=1)


def fit_predict(x_fit, y_fit, b_fit, x_hold, b_hold, alpha):
    scaler = StandardScaler().fit(x_fit)
    model = Ridge(alpha=alpha, solver="lsqr")
    model.fit(scaler.transform(x_fit), y_fit - b_fit)
    return b_hold + model.predict(scaler.transform(x_hold))


def main():
    if not RIDGE_FILE.is_file():
        raise FileNotFoundError("Missing existing training-only Ridge: {}"
                                .format(RIDGE_FILE))
    (x_train, y_train, b_train, t_train,
     _x_val, _y_val, _b_val, _t_val, scale, _scaled) = prepare_data()
    cut = int(len(t_train) * .8)
    dates = pd.DatetimeIndex(pd.to_datetime(pd.read_csv(
        DATED_CSV, usecols=["DATE"], nrows=TRAIN_END)["DATE"], errors="raise"))
    if len(dates) != TRAIN_END or dates.has_duplicates:
        raise RuntimeError("Main date alignment failed")
    forecast = load_forecast(dates)  # Reuses local JSON chunks.
    observed_train = pd.read_csv(MAIN_CSV, usecols=["temperature"],
                                 nrows=TRAIN_END)["temperature"].to_numpy(
                                     dtype=np.float32)
    low = float(np.min(observed_train))
    span = max(float(np.max(observed_train) - low), 1e-6)
    overlap = np.isfinite(forecast) & np.isfinite(observed_train)
    if overlap.sum() < 5000:
        raise RuntimeError("Too little archived forecast coverage")
    alignment_error = float(np.mean(np.abs(
        forecast[overlap] - observed_train[overlap])))
    if alignment_error > 3.:
        raise RuntimeError("Forecast time alignment is suspect: {:.2f} C"
                           .format(alignment_error))

    forecast_fit = future_temperature(t_train[:cut], forecast, low, span)
    forecast_hold = future_temperature(t_train[cut:], forecast, low, span)
    fit_ok = np.isfinite(forecast_fit).all(axis=1)
    allowed = eligible_indices(t_train[cut:], int(t_train[cut]))[0]
    held = allowed[np.isfinite(forecast_hold[allowed]).all(axis=1)]
    if fit_ok.sum() < 8000 or len(held) < 2000:
        raise RuntimeError("Too few complete training/holdout forecast windows")
    print("Main training-only screen: {} fit / {} matched holdout origins; "
          "no formal validation/test scoring".format(fit_ok.sum(), len(held)),
          flush=True)
    print("Forecast temperature alignment MAE {:.2f} C; cached GFS is "
          "matched at main DATE minus 7 h".format(alignment_error),
          flush=True)

    ridge_state = joblib.load(str(RIDGE_FILE))
    existing_all = b_train[cut:] + ridge_state["ridge"].predict(
        ridge_state["scaler"].transform(x_train[cut:])).reshape(-1, 24, 3)
    existing = existing_all[held, :, 1]
    truth = y_train[cut:][held, :, 1]
    middle = len(held) // 2
    reference_a = mae(truth[:middle], existing[:middle], scale[1])
    reference_b = mae(truth[middle:], existing[middle:], scale[1])
    print("Matched existing cooling Ridge H24 MAE: A {:.2f}, B {:.2f} "
          "(CHWTON original unit)".format(reference_a, reference_b),
          flush=True)
    print("A: {} to {}; B: {} to {}".format(
        dates[int(t_train[cut:][held[0]])],
        dates[int(t_train[cut:][held[middle - 1]])],
        dates[int(t_train[cut:][held[middle]])],
        dates[int(t_train[cut:][held[-1]])]), flush=True)

    x_fit = x_train[:cut][fit_ok]
    y_fit = y_train[:cut][fit_ok, :, 1]
    b_fit = b_train[:cut][fit_ok, :, 1]
    x_hold = x_train[cut:][held]
    b_hold = b_train[cut:][held, :, 1]
    augmented_fit = features(x_fit, forecast_fit[fit_ok], low, span)
    augmented_hold = features(x_hold, forecast_hold[held], low, span)
    candidates = []
    for label, fit_x, hold_x, alpha in (
            ("past-only control", x_fit, x_hold, 10.),
            ("archived-GFS cooling", augmented_fit, augmented_hold, 10.),
            ("archived-GFS cooling", augmented_fit, augmented_hold, 100.)):
        prediction = fit_predict(fit_x, y_fit, b_fit, hold_x, b_hold, alpha)
        print("{} alpha {:g} standalone: A {:.2f}, B {:.2f}".format(
            label, alpha,
            mae(truth[:middle], prediction[:middle], scale[1]),
            mae(truth[middle:], prediction[middle:], scale[1])), flush=True)
        for weight in WEIGHTS:
            blended = (1. - weight) * existing + weight * prediction
            score_a = mae(truth[:middle], blended[:middle], scale[1])
            score_b = mae(truth[middle:], blended[middle:], scale[1])
            candidates.append((score_a, score_b, label, alpha, weight))
    for label in ("past-only control", "archived-GFS cooling"):
        selected = min((row for row in candidates if row[2] == label),
                       key=lambda row: row[0])
        print("A-selected {} alpha {:g}, blend {:.2f}: "
              "A {:.2f} (gain {:+.2f}), B {:.2f} (gain {:+.2f})".format(
                  label, selected[3], selected[4], selected[0],
                  reference_a - selected[0], selected[1],
                  reference_b - selected[1]), flush=True)
        if label == "archived-GFS cooling":
            gfs = selected
        else:
            control = selected
    gain_a = reference_a - gfs[0]
    gain_b = reference_b - gfs[1]
    incremental_a = control[0] - gfs[0]
    incremental_b = control[1] - gfs[1]
    passed = (gfs[4] > 0. and gain_a >= 80. and gain_b >= 20. and
              incremental_a > 10. and incremental_b >= 0.)
    OUT.mkdir(exist_ok=True)
    result = {
        "target": "CHWTON, original main CSV unit", "horizon_hours": 24,
        "fit_origins": int(fit_ok.sum()), "holdout_origins": int(len(held)),
        "existing_cooling_mae_a": reference_a,
        "existing_cooling_mae_b": reference_b,
        "gfs_selected_alpha": gfs[3], "gfs_selected_blend": gfs[4],
        "gfs_cooling_mae_a": gfs[0], "gfs_cooling_mae_b": gfs[1],
        "gfs_gain_a": gain_a, "gfs_gain_b": gain_b,
        "gfs_incremental_over_past_only_a": incremental_a,
        "gfs_incremental_over_past_only_b": incremental_b,
        "three_load_mean_gain_if_other_heads_fixed_a": gain_a / 3.,
        "three_load_mean_gain_if_other_heads_fixed_b": gain_b / 3.,
        "passed_gate": bool(passed),
        "note": "Training-period screen only; not formal validation or test."
    }
    (OUT / "screen_result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    if passed:
        print("GATE PASSED: next step is locked formal validation, not test.",
              flush=True)
    else:
        print("GATE FAILED: stop this weather-cooling candidate; do not "
              "retrain or score test.", flush=True)


if __name__ == "__main__":
    main()
