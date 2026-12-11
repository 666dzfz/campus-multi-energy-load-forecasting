# -*- coding: utf-8 -*-
"""Screen genuinely available day-ahead weather as an H24 KW input.

Only the 2021--2023 MAIN training period is used for fitting and scoring.
Open-Meteo's GFS ``temperature_2m_previous_day1`` is the temperature
forecast issued 24 hours before each valid hour. Consequently, at an
origin t, every t..t+23 forecast in the 24-hour target is already available.
The main dataset's DATE label behaves as UTC, whereas the weather API is
queried in Tempe local time (UTC-7). A training-only temperature alignment
check found a 7-hour displacement (4.52 C -> 1.90 C MAE), so the API local
timestamp is matched to main DATE minus seven hours.
The observed future temperature is NEVER used. The formal validation and
test scores are not calculated here.

Run in the existing PyCharm oldcode interpreter. Downloaded monthly chunks
are cached, so a network interruption can be resumed by rerunning the file.
This is a research screen, not evidence of a 580--600 kW result.
"""

import json
import os
import time
import urllib.parse
import urllib.request
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from run_h24_multiday_ridge_validation import prepare_data
from run_mt_timemixer_h24_gap_safe import DATED_CSV, MAIN_CSV, TRAIN_END
from screen_h24_local_scale_residual import strong_inner_reference


HERE = Path(__file__).resolve().parent
OUT = HERE / "h24_archived_forecast_temperature_screen"
API = "https://previous-runs-api.open-meteo.com/v1/forecast"
FIELD = "temperature_2m_previous_day1"
FIRST_AVAILABLE = pd.Timestamp("2021-03-23")
LATITUDE, LONGITUDE = 33.42, -111.93  # ASU Tempe vicinity


def fetch_chunk(start, end):
    """Return archived GFS day-ahead temperature; cache valid API responses."""
    path = OUT / "gfs_{}_{}.json".format(start.date(), end.date())
    if path.exists():
        with path.open("r", encoding="utf-8") as handle:
            result = json.load(handle)
    else:
        query = urllib.parse.urlencode({
            "latitude": LATITUDE, "longitude": LONGITUDE,
            "start_date": str(start.date()), "end_date": str(end.date()),
            "hourly": FIELD, "models": "gfs_global",
            "timezone": "America/Phoenix", "temperature_unit": "celsius",
        })
        request = urllib.request.Request(
            API + "?" + query,
            headers={"User-Agent": "ASU-H24-research-screen/1.0"})
        last_error = None
        for attempt in range(3):
            try:
                with urllib.request.urlopen(request, timeout=90) as response:
                    result = json.load(response)
                break
            except Exception as exc:
                last_error = exc
                if attempt < 2:
                    time.sleep(2 * (attempt + 1))
        else:
            raise RuntimeError("Archived forecast download failed for {}..{}: {}"
                               .format(start.date(), end.date(), last_error))
        if result.get("error"):
            raise RuntimeError("Open-Meteo API: {}".format(result))
        if FIELD not in result.get("hourly", {}):
            raise RuntimeError("No archived GFS day-ahead temperature in: {}"
                               .format(result.keys()))
        temporary = path.with_suffix(".tmp")
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(result, handle)
        os.replace(str(temporary), str(path))
        print("Downloaded {}..{}".format(start.date(), end.date()), flush=True)
    if result.get("error") or FIELD not in result.get("hourly", {}):
        raise RuntimeError("Cached API response is invalid: {}".format(path))
    if result.get("utc_offset_seconds") != -7 * 3600:
        raise RuntimeError("Archived forecast is not in Arizona local time")
    timestamps = pd.DatetimeIndex(pd.to_datetime(result["hourly"]["time"]))
    values = result["hourly"][FIELD]
    if len(timestamps) != len(values) or timestamps.has_duplicates:
        raise RuntimeError("Archived temperature timestamps are invalid")
    return timestamps, values


def load_forecast(main_dates):
    first = FIRST_AVAILABLE
    last = main_dates[TRAIN_END - 1].normalize()
    if first > last:
        raise RuntimeError("No archived forecast dates intersect main training")
    downloaded = {}
    start = first
    while start <= last:
        end = min(start + timedelta(days=39), last)
        times, values = fetch_chunk(start, end)
        for stamp, value in zip(times, values):
            if stamp in downloaded:
                raise RuntimeError("Duplicate archived weather timestamp")
            downloaded[stamp] = value
        start = end + timedelta(days=1)
    output = np.full(TRAIN_END, np.nan, dtype=np.float32)
    for index, stamp in enumerate(main_dates[:TRAIN_END]):
        local_valid_time = stamp - timedelta(hours=7)
        value = downloaded.get(local_valid_time)
        if value is not None:
            output[index] = float(value)
    return output


def future_temperature(origins, forecast, low, span):
    index = origins[:, None] + np.arange(24)[None, :]
    values = forecast[index]
    return ((values - low) / span).astype(np.float32)


def mae(truth, prediction, scale):
    return float(np.mean(np.abs(truth - prediction)) * scale)


def fit_predict(x_fit, y_fit, b_fit, x_hold, b_hold, alpha, weather_fit,
                weather_hold):
    """Fit an inexpensive KW residual control or forecast-temperature model."""
    if weather_fit is not None:
        past_fit = x_fit[:, 288:-4].reshape(-1, 24, 9)[:, :, 0]
        past_hold = x_hold[:, 288:-4].reshape(-1, 24, 9)[:, :, 0]
        x_fit = np.concatenate((x_fit, weather_fit,
                                weather_fit - past_fit), axis=1)
        x_hold = np.concatenate((x_hold, weather_hold,
                                 weather_hold - past_hold), axis=1)
    normalizer = StandardScaler().fit(x_fit)
    model = Ridge(alpha=alpha, solver="lsqr")
    model.fit(normalizer.transform(x_fit),
              y_fit[:, :, 0] - b_fit[:, :, 0])
    return b_hold[:, :, 0] + model.predict(normalizer.transform(x_hold))


def main():
    OUT.mkdir(exist_ok=True)
    (x_train, y_train, b_train, t_train,
     _x_val, _y_val, _b_val, _t_val, scale, scaled) = prepare_data()
    dates = pd.DatetimeIndex(pd.to_datetime(pd.read_csv(
        DATED_CSV, usecols=["DATE"], nrows=TRAIN_END)["DATE"], errors="raise"))
    if len(dates) != TRAIN_END or dates.has_duplicates:
        raise RuntimeError("Main date alignment failed")
    cut = int(len(t_train) * .8)
    print("Main-training screen only: {} fit / {} holdout origins; "
          "no formal validation/test scoring".format(cut, len(t_train) - cut),
          flush=True)
    forecast = load_forecast(dates)
    temperature = pd.read_csv(MAIN_CSV, usecols=["temperature"],
                              nrows=TRAIN_END)["temperature"].to_numpy(
                                  dtype=np.float32)
    low = float(np.min(temperature))
    span = max(float(np.max(temperature) - low), 1e-6)
    available = np.isfinite(forecast)
    overlap = available & np.isfinite(temperature)
    if overlap.sum() < 5000:
        raise RuntimeError("Too little archived forecast coverage")
    alignment_mae = float(np.mean(np.abs(
        forecast[overlap] - temperature[overlap])))
    print("UTC-to-Tempe alignment: main DATE - 7 h; forecast coverage {:.1f}% "
          "of training rows; temperature MAE versus station observations "
          "{:.2f} C".format(100 * available.mean(), alignment_mae),
          flush=True)
    if alignment_mae > 3.0:
        raise RuntimeError("Archived temperature alignment remains poor; "
                           "do not evaluate this candidate")
    w_fit_all = future_temperature(t_train[:cut], forecast, low, span)
    w_hold_all = future_temperature(t_train[cut:], forecast, low, span)
    fit_mask = np.isfinite(w_fit_all).all(axis=1)
    hold_mask = np.isfinite(w_hold_all).all(axis=1)
    if fit_mask.sum() < 8000:
        raise RuntimeError("Too few complete fit windows with GFS forecasts")

    allowed, strong = strong_inner_reference(
        x_train[cut:], y_train[cut:], b_train[cut:], t_train[cut:],
        scaled, dates)
    common = hold_mask[allowed]
    held = allowed[common]
    strong = strong[common]
    if len(held) < 2000:
        raise RuntimeError("Too few matched strong-baseline holdout origins")
    truth = y_train[cut:][held, :, 0]
    x_fit = x_train[:cut][fit_mask]
    y_fit = y_train[:cut][fit_mask]
    b_fit = b_train[:cut][fit_mask]
    x_hold = x_train[cut:][held]
    b_hold = b_train[cut:][held]
    w_fit = w_fit_all[fit_mask]
    w_hold = w_hold_all[held]
    midpoint = len(held) // 2
    strong_a = mae(truth[:midpoint, 12:], strong[:midpoint, 12:], scale[0])
    strong_b = mae(truth[midpoint:, 12:], strong[midpoint:, 12:], scale[0])
    print("MATCHED strong tail12: A {:.2f}, B {:.2f} kW on {} origins"
          .format(strong_a, strong_b, len(held)), flush=True)
    print("Complete forecast-temperature fit windows: {}".format(len(x_fit)),
          flush=True)

    candidates = []
    for label, weather_fit, weather_hold, alpha in (
            ("past-only Ridge", None, None, 10.),
            ("archived-GFS Ridge", w_fit, w_hold, 10.),
            ("archived-GFS Ridge", w_fit, w_hold, 100.)):
        raw = fit_predict(x_fit, y_fit, b_fit, x_hold, b_hold, alpha,
                          weather_fit, weather_hold)
        raw_a = mae(truth[:midpoint, 12:], raw[:midpoint, 12:], scale[0])
        raw_b = mae(truth[midpoint:, 12:], raw[midpoint:, 12:], scale[0])
        print("{} alpha {} standalone tail12 A {:.2f}, B {:.2f}"
              .format(label, alpha, raw_a, raw_b), flush=True)
        for weight in (.25, .5, .75, 1.):
            blended = (1. - weight) * strong + weight * raw
            score_a = mae(truth[:midpoint, 12:], blended[:midpoint, 12:],
                          scale[0])
            score_b = mae(truth[midpoint:, 12:], blended[midpoint:, 12:],
                          scale[0])
            candidates.append((score_a, score_b, label, alpha, weight))
    selected = min(candidates, key=lambda row: row[0])
    print("A-selected blend: {} alpha {}, weight {:.2f}; tail12 A {:.2f} "
          "(gain {:+.2f}), B {:.2f} (gain {:+.2f})".format(
              selected[2], selected[3], selected[4], selected[0],
              strong_a - selected[0], selected[1], strong_b - selected[1]),
          flush=True)
    forecast_only = [row for row in candidates
                     if row[2] == "archived-GFS Ridge"]
    best_gfs = min(forecast_only, key=lambda row: row[0])
    print("Best GFS candidate by A: gain A {:+.2f}, B {:+.2f} kW".format(
        strong_a - best_gfs[0], strong_b - best_gfs[1]), flush=True)
    passed = (best_gfs[0] <= strong_a - 15. and
              best_gfs[1] <= strong_b - 15.)
    result = {"forecast_source": "Open-Meteo previous runs GFS day1 2m temp",
              "main_date_minus_api_local_hours": 7,
              "observed_temperature_alignment_mae_c": alignment_mae,
              "fit_origins": int(len(x_fit)), "holdout_origins": int(len(held)),
              "strong_tail_a_kw": strong_a, "strong_tail_b_kw": strong_b,
              "best_gfs_by_a": {"alpha": best_gfs[3],
                                "blend_weight": best_gfs[4],
                                "tail_a_kw": best_gfs[0],
                                "tail_b_kw": best_gfs[1]},
              "passed_two_period_gate": passed}
    with (OUT / "screen_result_utc_aligned.json").open(
            "w", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
    if passed:
        print("GATE PASSED: archived forecast temperature improved both "
              "training-period segments. Next: lock settings, then run "
              "formal validation. Not a 600-kW claim.", flush=True)
    else:
        print("GATE FAILED: do not train a full H24 model from this simple "
              "GFS-temperature/Ridge candidate. Formal validation/test "
              "not scored.", flush=True)


if __name__ == "__main__":
    main()
