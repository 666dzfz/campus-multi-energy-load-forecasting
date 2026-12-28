# -*- coding: utf-8 -*-
"""Locked formal validation of archived-temperature H24 cooling correction.

The training-only screen selected Ridge(alpha=10), 100% candidate weight.
Those values are fixed here. Only original 2021--2023 training rows fit the
model. GFS previous_day1 temperature is a genuine prior-day forecast, not
future observed weather. This script NEVER loads or scores test rows.

Rerun after network interruption: successfully downloaded GFS chunks are
cached. The output compares cooling MAE and the arithmetic mean of all three
load MAEs on precisely aligned formal-validation origins.
"""

import json
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from run_h24_multiday_ridge_validation import prepare_data
from run_mt_timemixer_h24_gap_safe import DATED_CSV, MAIN_CSV, TRAIN_END, VAL_END
from screen_h24_archived_forecast_temperature import (fetch_chunk,
                                                        future_temperature,
                                                        load_forecast)
from screen_h24_cooling_forecast_temperature import features, fit_predict


HERE = Path(__file__).resolve().parent
OUT = HERE / "h24_cooling_forecast_temperature_validation"
RIDGE_PRED = HERE / "h24_multiday_ridge_validation" / "validation_predictions.npz"
STITCHED_PRED = HERE / "h24_stitched_12h24h_validation.npz"
ALPHA = 10.
WEIGHT = 1.


def mae(actual, prediction, scale):
    return float(np.mean(np.abs(actual - prediction)) * scale)


def append_validation_forecast(dates):
    """Use cached train forecast and download valid times for validation."""
    train_forecast = load_forecast(dates)
    forecast = np.full(VAL_END, np.nan, dtype=np.float32)
    forecast[:TRAIN_END] = train_forecast
    first_local = (dates[TRAIN_END] - timedelta(hours=7)).normalize()
    last_local = (dates[VAL_END - 1] - timedelta(hours=7)).normalize()
    values = {}
    start = first_local
    while start <= last_local:
        end = min(start + timedelta(days=39), last_local)
        stamps, temperatures = fetch_chunk(start, end)
        for stamp, temperature in zip(stamps, temperatures):
            if stamp in values:
                raise RuntimeError("Duplicate forecast timestamp")
            values[stamp] = temperature
        start = end + timedelta(days=1)
    for i in range(TRAIN_END, VAL_END):
        local_time = dates[i] - timedelta(hours=7)
        temperature = values.get(local_time)
        if temperature is not None:
            forecast[i] = float(temperature)
    return forecast


def main():
    if not RIDGE_PRED.is_file() or not STITCHED_PRED.is_file():
        raise FileNotFoundError("Existing frozen Ridge/stitched validation "
                                "predictions are required")
    (x_train, y_train, b_train, t_train,
     x_val, y_val, b_val, t_val, scale, _scaled) = prepare_data()
    dates = pd.DatetimeIndex(pd.to_datetime(pd.read_csv(
        DATED_CSV, usecols=["DATE"], nrows=VAL_END)["DATE"], errors="raise"))
    if len(dates) != VAL_END or dates.has_duplicates:
        raise RuntimeError("Main date alignment failed")
    forecast = append_validation_forecast(dates)
    observed_training_temperature = pd.read_csv(
        MAIN_CSV, usecols=["temperature"], nrows=TRAIN_END)[
            "temperature"].to_numpy(dtype=np.float32)
    low = float(np.min(observed_training_temperature))
    span = max(float(np.max(observed_training_temperature) - low), 1e-6)
    weather_train = future_temperature(t_train, forecast, low, span)
    weather_val = future_temperature(t_val, forecast, low, span)
    train_ok = np.isfinite(weather_train).all(axis=1)
    val_ok = np.isfinite(weather_val).all(axis=1)
    if train_ok.sum() < 11000 or val_ok.sum() < 4400:
        raise RuntimeError("Incomplete archived GFS coverage; cannot "
                           "make a fair formal-validation comparison")
    print("Locked 168h -> 24h cooling validation; train {} / validation {} "
          "complete origins; test not loaded".format(
              int(train_ok.sum()), int(val_ok.sum())), flush=True)
    print("Frozen recipe: Ridge alpha={:g}, blend weight={:g}; "
          "future weather is archived previous-day1 forecast".format(
              ALPHA, WEIGHT), flush=True)

    x_fit = x_train[train_ok]
    y_fit = y_train[train_ok, :, 1]
    b_fit = b_train[train_ok, :, 1]
    x_score = x_val[val_ok]
    b_score = b_val[val_ok, :, 1]
    aug_fit = features(x_fit, weather_train[train_ok], low, span)
    aug_score = features(x_score, weather_val[val_ok], low, span)
    candidate = fit_predict(aug_fit, y_fit, b_fit, aug_score, b_score,
                            ALPHA)
    # Training-only control on identical rows isolates the value of GFS.
    past_control = fit_predict(x_fit, y_fit, b_fit, x_score, b_score, ALPHA)
    score_origins = t_val[val_ok]
    truth = y_val[val_ok, :, 1]

    with np.load(str(RIDGE_PRED)) as saved:
        if not np.array_equal(saved["origins"], t_val):
            raise RuntimeError("Ridge validation origins do not match")
        if not np.allclose(saved["actual"], y_val, atol=1e-5):
            raise RuntimeError("Ridge validation targets do not match")
        if not np.allclose(saved["scale"], scale, rtol=1e-5):
            raise RuntimeError("Ridge target scales do not match")
        frozen_three = saved["prediction"][val_ok]
    old_cooling = frozen_three[:, :, 1]
    old_mae = mae(truth, old_cooling, scale[1])
    new_mae = mae(truth, candidate, scale[1])
    control_mae = mae(truth, past_control, scale[1])
    print("FORMAL validation cooling MAE, identical origins: existing "
          "{:.2f}; past-only control {:.2f}; archived-GFS {:.2f}; "
          "gain versus existing {:+.2f}".format(
              old_mae, control_mae, new_mae, old_mae - new_mae),
          flush=True)

    with np.load(str(STITCHED_PRED)) as stitched:
        kw_origins = stitched["origins"].copy()
        kw_actual = stitched["actual_kw"].copy()
        kw_prediction = stitched["stitched_kw"].copy()
    common, cooling_idx, kw_idx = np.intersect1d(
        score_origins, kw_origins, return_indices=True)
    if len(common) < 4400:
        raise RuntimeError("Too few identical origins for three-load mean")
    actual_three = y_val[val_ok][cooling_idx]
    frozen_common = frozen_three[cooling_idx]
    kw_training_min = float(pd.read_csv(
        MAIN_CSV, usecols=["KW"], nrows=TRAIN_END)["KW"].min())
    kw_actual_original = (actual_three[:, :, 0] * scale[0] +
                          kw_training_min)
    if not np.allclose(kw_actual[kw_idx], kw_actual_original, atol=.02):
        raise RuntimeError("KW and cooling actuals are not aligned")
    electric_mae = mae(kw_actual[kw_idx], kw_prediction[kw_idx], 1.)
    heating_mae = mae(actual_three[:, :, 2], frozen_common[:, :, 2],
                      scale[2])
    old_cooling_common = mae(actual_three[:, :, 1],
                             frozen_common[:, :, 1], scale[1])
    new_cooling_common = mae(actual_three[:, :, 1],
                             candidate[cooling_idx], scale[1])
    old_mean = (electric_mae + old_cooling_common + heating_mae) / 3.
    new_mean = (electric_mae + new_cooling_common + heating_mae) / 3.
    print("SAME {} origins: electricity {:.2f}, cooling {:.2f} -> {:.2f}, "
          "heating {:.2f}; arithmetic mean {:.2f} -> {:.2f}".format(
              len(common), electric_mae, old_cooling_common,
              new_cooling_common, heating_mae, old_mean, new_mean),
          flush=True)
    print("These are FORMAL VALIDATION results, not test results. "
          "The arithmetic mean mixes three original target units.",
          flush=True)
    OUT.mkdir(exist_ok=True)
    result = {
        "dataset": "main ASU 2021-2023", "forecast_horizon_h": 24,
        "history_h": 168, "alpha_locked_from_training_screen": ALPHA,
        "blend_locked_from_training_screen": WEIGHT,
        "complete_validation_origins": int(val_ok.sum()),
        "identical_three_load_origins": int(len(common)),
        "cooling_existing_mae": old_mae,
        "cooling_past_only_control_mae": control_mae,
        "cooling_archived_gfs_mae": new_mae,
        "three_load_electricity_mae": electric_mae,
        "three_load_old_cooling_mae": old_cooling_common,
        "three_load_new_cooling_mae": new_cooling_common,
        "three_load_heating_mae": heating_mae,
        "three_load_old_arithmetic_mean_mae": old_mean,
        "three_load_new_arithmetic_mean_mae": new_mean,
        "note": "Formal validation only; no test labels loaded or scored."
    }
    (OUT / "formal_validation_metrics.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    np.savez_compressed(str(OUT / "formal_validation_predictions.npz"),
                        origins=score_origins, actual_cooling=truth,
                        existing_cooling=old_cooling,
                        past_only_cooling=past_control,
                        archived_gfs_cooling=candidate,
                        cooling_scale=np.asarray(scale[1], np.float32))
    print("Saved: {}".format(OUT / "formal_validation_metrics.json"),
          flush=True)


if __name__ == "__main__":
    main()
