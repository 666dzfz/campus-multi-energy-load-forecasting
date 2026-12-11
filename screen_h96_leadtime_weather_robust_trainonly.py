# -*- coding: utf-8 -*-
"""H96 training-only screen with weather truly available at issue time.

For forecast hours 1-24, 25-48, 49-72 and 73-96, use archived GFS
temperature at respectively 1, 2, 3 and 4 days before each valid hour.
Thus every weather value was issued no later than the forecast origin.
The robust learner is unchanged from the earlier H24/H48/H72 screens.
Only training-period A/B origins are scored; no formal validation/test.
"""
from __future__ import print_function

import json
import os
import time
import argparse
import urllib.parse
import urllib.request
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge, SGDRegressor
from sklearn.preprocessing import StandardScaler

import run_paper_multihorizon_batch as batch
from screen_h24_archived_forecast_temperature import load_forecast
from screen_h24_solar_temperature_trainonly import augmented
from screen_multihorizon_issue_weather_robust_trainonly import causal_24h_lag_features

HERE = Path(__file__).resolve().parent
OUT = HERE / "h96_leadtime_weather_robust_trainonly"
START = pd.Timestamp("2021-03-23")
HORIZON = 96
FIELDS = tuple("temperature_2m_previous_day{}".format(k) for k in (2, 3, 4))
ALPHA = {48: 10.0, 72: 10.0, 96: 100.0}


def fetch_chunk(start, end):
    OUT.mkdir(exist_ok=True)
    path = OUT / "gfs_leads_{}_{}.json".format(start.date(), end.date())
    if path.exists():
        result = json.loads(path.read_text(encoding="utf-8"))
    else:
        query = urllib.parse.urlencode({
            "latitude": 33.42, "longitude": -111.93,
            "start_date": str(start.date()), "end_date": str(end.date()),
            "hourly": ",".join(FIELDS), "models": "gfs_global",
            "timezone": "America/Phoenix", "temperature_unit": "celsius"})
        request = urllib.request.Request(
            "https://previous-runs-api.open-meteo.com/v1/forecast?" + query,
            headers={"User-Agent": "ASU-causal-multihorizon-training/1.0"})
        for attempt in range(3):
            try:
                with urllib.request.urlopen(request, timeout=60) as response:
                    result = json.load(response)
                break
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(2 * (attempt + 1))
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(result), encoding="utf-8")
        os.replace(str(tmp), str(path))
        print("Cached {}..{}".format(start.date(), end.date()), flush=True)
    if result.get("error") or result.get("utc_offset_seconds") != -7 * 3600:
        raise ValueError("Invalid cached GFS issue-time response")
    hourly = result.get("hourly", {})
    dates = pd.DatetimeIndex(pd.to_datetime(hourly.get("time", [])))
    if dates.has_duplicates or any(len(hourly.get(field, [])) != len(dates)
                                   for field in FIELDS):
        raise ValueError("Incomplete GFS lead-time response")
    return dates, hourly


def load_leads(main_dates):
    last = main_dates[-1].normalize()
    output = {k: np.full(len(main_dates), np.nan, np.float32) for k in (2, 3, 4)}
    records = {}
    start = START
    while start <= last:
        end = min(start + timedelta(days=39), last)
        dates, hourly = fetch_chunk(start, end)
        for i, local_time in enumerate(dates):
            if local_time in records:
                raise ValueError("Duplicate GFS timestamp")
            records[local_time] = tuple(hourly[field][i] for field in FIELDS)
        start = end + timedelta(days=1)
    for i, date in enumerate(main_dates):
        record = records.get(date - timedelta(hours=7))
        if record is None:
            continue
        for offset, value in zip((2, 3, 4), record):
            if value is not None:
                output[offset][i] = float(value)
    return output


def horizon_weather(index, weather, low, span, horizon):
    pieces = []
    for segment in range(horizon // 24):
        valid = index[:, None] + segment * 24 + np.arange(24)[None, :]
        pieces.append(((weather[segment + 1][valid] - low) / span).astype(np.float32))
    return pieces


def lead_features(x, pieces, dates, origins, low, span):
    extras = [augmented(x, piece, dates, origins + 24 * k,
                        low, span)[:, x.shape[1]:]
              for k, piece in enumerate(pieces)]
    return np.concatenate([x] + extras, axis=1)


def metric(data, actual, prediction, section):
    return batch.scores(data, actual[section], prediction[section])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--horizon", type=int, default=96, choices=(48, 72, 96))
    args = parser.parse_args()
    horizon = args.horizon
    result_dir = HERE / "h{}_leadtime_weather_robust_trainonly".format(horizon)
    data = batch.load_dataset("main")
    dates = data["dates"][:data["train_end"]]
    first_day = load_forecast(dates)  # Existing verified previous_day1 cache.
    later_days = load_leads(dates)
    weather = dict(later_days)
    weather[1] = first_day
    observed = pd.read_csv(str(batch.MAIN_CSV), usecols=["temperature"],
                           nrows=data["train_end"])["temperature"].to_numpy(np.float32)
    low, span = float(observed.min()), float(observed.max() - observed.min())
    index = batch.origins(data, horizon, "train")
    cut = int(len(index) * .8)
    fit_index = index[:cut]
    held_index = index[cut:]
    held_index = held_index[held_index >= int(fit_index[-1]) + horizon]
    fit_weather = horizon_weather(fit_index, weather, low, span, horizon)
    hold_weather = horizon_weather(held_index, weather, low, span, horizon)
    fit_mask = np.logical_and.reduce([np.isfinite(p).all(axis=1) for p in fit_weather])
    hold_mask = np.logical_and.reduce([np.isfinite(p).all(axis=1) for p in hold_weather])
    fit_index = fit_index[fit_mask]
    held_index = held_index[hold_mask]
    fit_weather = [p[fit_mask] for p in fit_weather]
    hold_weather = [p[hold_mask] for p in hold_weather]
    if len(fit_index) < 10000 or len(held_index) < 2800:
        raise RuntimeError("Too few complete issue-time weather origins")
    fit = batch.windows(data, fit_index, horizon)
    held = batch.windows(data, held_index, horizon)
    x_fit = causal_24h_lag_features(data, fit_index)
    x_hold = causal_24h_lag_features(data, held_index)
    print("TRAIN ONLY H{}: fit {} / held {}; no formal validation/test".format(
        horizon, len(fit_index), len(held_index)), flush=True)
    base_scale = StandardScaler().fit(x_fit)
    base = Ridge(alpha=ALPHA[horizon], solver="lsqr")
    base.fit(base_scale.transform(x_fit),
             (fit["truth"] - fit["weekly"]).reshape(len(fit_index), -1))
    reference = held["weekly"] + base.predict(
        base_scale.transform(x_hold)).reshape(-1, horizon, 3)

    xf = lead_features(x_fit, fit_weather, data["dates"], fit_index, low, span)
    xh = lead_features(x_hold, hold_weather, data["dates"], held_index, low, span)
    scale = StandardScaler().fit(xf)
    xf = np.clip(scale.transform(xf), -6., 6.).astype(np.float32)
    xh = np.clip(scale.transform(xh), -6., 6.).astype(np.float32)
    target = (fit["truth"] - fit["weekly"]).astype(np.float32)
    candidate = np.empty_like(held["truth"])
    for task in range(3):
        for hour in range(horizon):
            model = SGDRegressor(
                loss="epsilon_insensitive", epsilon=.003,
                penalty="l2", alpha=1e-4, learning_rate="adaptive",
                eta0=.003, max_iter=500, tol=1e-4,
                random_state=42 + 24 * task + hour)
            model.fit(xf, target[:, hour, task])
            candidate[:, hour, task] = (held["weekly"][:, hour, task] +
                                        model.predict(xh))
        print("Robust H{} target {}/3 complete".format(horizon, task + 1), flush=True)
    half = len(held_index) // 2
    sections = {}
    for name, section in (("A", slice(0, half)), ("B", slice(half, None)),
                          ("all", slice(None))):
        before = metric(data, held["truth"], reference, section)
        after = metric(data, held["truth"], candidate, section)
        sections[name] = {"origins": len(held_index[section]),
                          "ridge": before, "robust_lead_weather": after,
                          "mean_mape_gain_pp": float(np.mean(before["MAPE_percent"]) -
                                                     np.mean(after["MAPE_percent"]))}
        print("H{} {}: MAE {} -> {}; mean MAPE {:.3f}% -> {:.3f}%".format(
            horizon, name, np.round(before["MAE"], 2), np.round(after["MAE"], 2),
            np.mean(before["MAPE_percent"]), np.mean(after["MAPE_percent"])),
            flush=True)
    passed = bool(all(sections[k]["mean_mape_gain_pp"] >= .10 and
                      np.all(np.asarray(sections[k]["robust_lead_weather"]["MAE"]) <
                             np.asarray(sections[k]["ridge"]["MAE"]))
                      for k in ("A", "B")))
    payload = {"status": "TRAINING ONLY; no formal validation/test scoring",
               "method": "four issue-time GFS lead blocks + fixed robust residual heads",
               "horizon": horizon, "fit_origins": len(fit_index),
               "held_origins": len(held_index), "sections": sections,
               "passed_prespecified_gate": passed}
    result_dir.mkdir(exist_ok=True)
    (result_dir / "screen_result.json").write_text(json.dumps(payload, indent=2),
                                                     encoding="utf-8")
    np.savez_compressed(str(result_dir / "holdout_predictions.npz"),
                        origins=held_index, actual=held["truth"], ridge=reference,
                        candidate=candidate, target_lower=data["target_lower"],
                        target_width=data["target_width"])
    print("All-three both-halves gate: {}".format(passed), flush=True)


if __name__ == "__main__":
    main()
