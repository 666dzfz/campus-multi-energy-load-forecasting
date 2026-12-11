# -*- coding: utf-8 -*-
"""Gap-safe, test-blind 24-hour forecast from multiday history.

This is a diagnostic competitor for MT-TimeMixer. It fits a regularized
linear correction to same-hour-yesterday. All preprocessing and alpha
selection use training windows only. The validation set is evaluated once.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from run_mt_timemixer_h24_gap_safe import (
    DATED_CSV, DailyResidualMT, HERE, INPUTS, MAIN_CSV, TARGETS,
    TRAIN_END, VAL_END, load_checkpoint,
)


HISTORY = 168
HORIZON = 24
OUT = Path(__file__).resolve().parent / "h24_multiday_ridge_validation"


def mae(actual, predicted, scale):
    return (np.abs(actual - predicted) * scale[None, None, :]).mean(axis=(0, 1))


def prepare_data(include_test=False):
    nrows = None if include_test else VAL_END
    main_data = pd.read_csv(MAIN_CSV, usecols=list(INPUTS), nrows=nrows)
    # The dated source contains two additional late-2023 hours and one
    # undated trailing row. Use only the prefix that has a matching record
    # in the 23807-row main dataset; never append or score those extra rows.
    dated = pd.read_csv(DATED_CSV, usecols=["DATE", "KW"],
                        nrows=len(main_data))
    if len(main_data) != len(dated) or len(main_data) < VAL_END:
        raise ValueError("Main and dated rows lack the fixed validation boundary")
    if not include_test and len(main_data) != VAL_END:
        raise ValueError("Validation-only loader read unexpected rows")
    if include_test and len(main_data) != 23807:
        raise ValueError("Expected exactly 23807 rows for the final test")
    if not np.array_equal(main_data["KW"].to_numpy(np.float32),
                          dated["KW"].to_numpy(np.float32)):
        raise ValueError("Main and dated rows do not align")
    date = pd.DatetimeIndex(pd.to_datetime(dated["DATE"], errors="raise"))
    if date.has_duplicates or not date.is_monotonic_increasing:
        raise ValueError("Dates are not strictly increasing")
    gap = np.diff(date.values).astype("timedelta64[h]").astype(int) != 1
    segment = np.cumsum(np.r_[0, gap.astype(np.int64)])

    raw = main_data[list(INPUTS)].to_numpy(np.float32)
    if not np.isfinite(raw).all():
        raise ValueError("Input contains non-finite values")
    train_min = raw[:TRAIN_END].min(axis=0)
    train_range = np.maximum(raw[:TRAIN_END].max(axis=0) - train_min, 1e-8)
    scaled = (raw - train_min) / train_range
    target_scale = train_range[-3:].astype(np.float64)

    def windows(start, stop):
        t = np.arange(max(HISTORY, start), stop - HORIZON + 1)
        t = t[segment[t - HISTORY] == segment[t + HORIZON - 1]]
        feature = []
        truth = []
        base = []
        for origin in t:
            lagged_loads = [scaled[origin - lag:origin - lag + HORIZON, -3:]
                            for lag in (24, 48, 72, 168)]
            recent_weather = scaled[origin - 24:origin, :-3]
            hour = date[origin].hour
            week_hour = date[origin].dayofweek * 24 + hour
            periodic = np.array([
                np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24),
                np.sin(2 * np.pi * week_hour / 168),
                np.cos(2 * np.pi * week_hour / 168),
            ], dtype=np.float32)
            feature.append(np.concatenate([
                *(part.reshape(-1) for part in lagged_loads),
                recent_weather.reshape(-1), periodic,
            ]))
            truth.append(scaled[origin:origin + HORIZON, -3:])
            base.append(lagged_loads[0])
        return (np.asarray(feature, np.float32),
                np.asarray(truth, np.float32),
                np.asarray(base, np.float32), t)

    x_train, y_train, b_train, t_train = windows(HISTORY, TRAIN_END)
    x_val, y_val, b_val, t_val = windows(TRAIN_END, VAL_END)
    result = (x_train, y_train, b_train, t_train,
              x_val, y_val, b_val, t_val, target_scale, scaled)
    if include_test:
        result += windows(VAL_END, len(main_data))
    return result


def main():
    (x_train, y_train, b_train, t_train,
     x_val, y_val, b_val, t_val, target_scale, scaled) = prepare_data()
    print("Gap-safe origins: train {}, validation {}; test not loaded".format(
        len(t_train), len(t_val)), flush=True)
    inner_cut = int(len(x_train) * .8)
    scaler_inner = StandardScaler().fit(x_train[:inner_cut])
    a = scaler_inner.transform(x_train[:inner_cut])
    b = scaler_inner.transform(x_train[inner_cut:])
    residual = (y_train - b_train).reshape(len(x_train), -1)
    best_alpha, best_kw = None, float("inf")
    for alpha in (1., 10., 100., 1000.):
        model = Ridge(alpha=alpha, solver="lsqr")
        model.fit(a, residual[:inner_cut])
        forecast = (b_train[inner_cut:] +
                    model.predict(b).reshape(-1, HORIZON, 3))
        kw_error = mae(y_train[inner_cut:], forecast, target_scale)[0]
        print("Inner-train alpha {:g}: KW MAE {:.2f}".format(alpha, kw_error),
              flush=True)
        if kw_error < best_kw:
            best_kw, best_alpha = float(kw_error), alpha

    scaler = StandardScaler().fit(x_train)
    model = Ridge(alpha=best_alpha, solver="lsqr")
    model.fit(scaler.transform(x_train), residual)
    prediction = b_val + model.predict(scaler.transform(x_val)).reshape(-1, HORIZON, 3)
    baseline = mae(y_val, b_val, target_scale)
    improved = mae(y_val, prediction, target_scale)
    print("Selected alpha from training only: {}".format(best_alpha), flush=True)
    print("24-hour validation same-hour-yesterday MAE: KW {:.2f}, cooling {:.2f}, heating {:.2f}".format(
        *baseline), flush=True)
    print("24-hour validation multiday Ridge MAE: KW {:.2f}, cooling {:.2f}, heating {:.2f}".format(
        *improved), flush=True)
    checkpoint = HERE / "mt_timemixer_h24_daily_residual_seed7" / "checkpoint.pt"
    if checkpoint.is_file():
        state = load_checkpoint(checkpoint)
        mt = DailyResidualMT()
        mt.load_state_dict(state["best_model"])
        mt.eval()
        mt_input = torch.from_numpy(np.stack(
            [scaled[t - 24:t] for t in t_val]).astype(np.float32))
        mt_parts = []
        with torch.no_grad():
            for batch in mt_input.split(128):
                mt_parts.append(mt(batch).numpy())
        mt_prediction = np.concatenate(mt_parts)
        mt_error = mae(y_val, mt_prediction, target_scale)
        print("24-hour validation MT daily residual (same cohort): KW {:.2f}, cooling {:.2f}, heating {:.2f}".format(
            *mt_error), flush=True)
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT / "validation_predictions.npz",
                        origins=t_val, prediction=prediction.astype(np.float32),
                        actual=y_val, scale=target_scale.astype(np.float32))
    print("Validation only. No test labels were read or scored.", flush=True)


if __name__ == "__main__":
    main()
