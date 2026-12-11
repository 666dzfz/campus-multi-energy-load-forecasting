# -*- coding: utf-8 -*-
"""Re-evaluate H48/H72/H96 using a 25-hour nominal GFS run margin.

For future 24-hour block k (1-based), use Previous Runs day(k+1), not day(k).
The former's nominal fixed-lead reference is 48..25 hours before the forecast
origin. Historical publication timestamps are not supplied by this API.
Training-only blend weights and all other learner settings remain frozen.
Only pre-validation rows are parsed; full-file hashes do not interpret later
labels. Previously inspected validation is NOT
independent confirmation; the old weather design is retained for comparison.
"""
from __future__ import print_function

import argparse
import json
import os
import time
import urllib.parse
import urllib.request
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import SGDRegressor
from sklearn.preprocessing import StandardScaler

import run_paper_multihorizon_batch as batch
from run_h24_conservative_lead_validation import (
    load_prevalidation_data, scores_in_sections)
from screen_h96_leadtime_weather_robust_trainonly import (
    START, load_leads, lead_features)
from screen_multihorizon_issue_weather_robust_trainonly import causal_24h_lag_features

HERE = Path(__file__).resolve().parent
OUT = HERE / "conservative_lead_multihorizon_validation"
OLD = HERE / "four_horizon_leadweather_robust_frozen_validation"
FROZEN = HERE / "four_horizon_leadweather_blends_trainonly"
DAY5 = OUT / "day5_cache"
API = "https://previous-runs-api.open-meteo.com/v1/forecast"
FIELD = "temperature_2m_previous_day5"


def day5_chunk(start, end):
    DAY5.mkdir(parents=True, exist_ok=True)
    path = DAY5 / "gfs_day5_{}_{}.json".format(start.date(), end.date())
    if path.is_file():
        obj = json.loads(path.read_text(encoding="utf-8"))
    else:
        query = urllib.parse.urlencode({
            "latitude": 33.42, "longitude": -111.93,
            "start_date": str(start.date()), "end_date": str(end.date()),
            "hourly": FIELD, "models": "gfs_global",
            "timezone": "America/Phoenix", "temperature_unit": "celsius"})
        request = urllib.request.Request(
            API + "?" + query,
            headers={"User-Agent": "ASU-conservative-lead-sensitivity/1.0"})
        direct_opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({}))
        for attempt in range(3):
            try:
                with urllib.request.urlopen(request, timeout=90) as response:
                    obj = json.load(response)
                break
            except UnicodeDecodeError:
                # Python 3.7 on this Windows host can fail decoding the
                # registry proxy lookup before sending the HTTPS request.
                try:
                    with direct_opener.open(request, timeout=90) as response:
                        obj = json.load(response)
                    break
                except Exception:
                    if attempt == 2:
                        raise
                    time.sleep(2 * (attempt + 1))
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(2 * (attempt + 1))
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(obj), encoding="utf-8")
        os.replace(str(temporary), str(path))
        print("Cached day5 {}..{}".format(start.date(), end.date()), flush=True)
    if obj.get("error") or obj.get("utc_offset_seconds") != -7 * 3600:
        raise ValueError("Invalid day5 GFS response: {}".format(path))
    hourly = obj.get("hourly", {})
    dates = pd.DatetimeIndex(pd.to_datetime(hourly.get("time", [])))
    values = hourly.get(FIELD, [])
    if dates.has_duplicates or len(dates) != len(values):
        raise ValueError("Invalid day5 timestamps or values: {}".format(path))
    return dates, values


def load_day5(main_dates):
    result = np.full(len(main_dates), np.nan, np.float32)
    first = START
    last = main_dates[-1].normalize()
    records = {}
    while first <= last:
        end = min(first + timedelta(days=39), last)
        dates, values = day5_chunk(first, end)
        for stamp, value in zip(dates, values):
            if stamp in records:
                raise ValueError("Duplicate day5 GFS timestamp")
            records[stamp] = value
        first = end + timedelta(days=1)
    for i, date in enumerate(main_dates):
        value = records.get(date - timedelta(hours=7))
        if value is not None:
            result[i] = float(value)
    return result


def weather_blocks(indices, weather, horizon, low, span):
    chunks = []
    for k in range(horizon // 24):
        valid = indices[:, None] + 24 * k + np.arange(24)[None, :]
        chunks.append(((weather[k + 2][valid] - low) / span).astype(np.float32))
    return chunks


def run_one(data, frame, weather, horizon):
    result_dir = OUT / "h{}".format(horizon)
    result_file = result_dir / "validation_result.json"
    if result_file.is_file():
        saved = json.loads(result_file.read_text(encoding="utf-8"))
        if saved.get("data_sha256") != data["input_sha256"]:
            raise ValueError("Saved result belongs to changed data")
        print("H{} already complete: {}".format(horizon, result_file), flush=True)
        return
    frozen = json.loads((FROZEN / "h{}_frozen_blend.json".format(
        horizon)).read_text(encoding="utf-8"))
    weight = float(frozen["chosen_weight"])
    if not 0 <= weight <= 1:
        raise ValueError("Invalid frozen weight")
    old_file = OLD / "h{}".format(horizon) / "validation_predictions.npz"
    with np.load(str(old_file), allow_pickle=False) as saved:
        old_origins = saved["origins"].copy()
        old_actual = saved["actual"].copy()
        old_fused = saved["frozen_fusion"].copy()
        old_strong = saved["strong_Ridge"].copy()
        old_matched = saved["matched_Ridge"].copy()
        if not np.allclose(saved["target_width"], data["target_width"]):
            raise ValueError("Archived target scaling changed")
    fit_idx = batch.origins(data, horizon, "train")
    val_idx = batch.origins(data, horizon, "val")
    temp = frame["temperature"].to_numpy(np.float32)[:data["train_end"]]
    low, span = float(temp.min()), float(temp.max() - temp.min())
    fit_weather = weather_blocks(fit_idx, weather, horizon, low, span)
    val_weather = weather_blocks(val_idx, weather, horizon, low, span)
    fit_ok = np.logical_and.reduce([np.isfinite(x).all(axis=1)
                                    for x in fit_weather])
    val_ok = np.logical_and.reduce([np.isfinite(x).all(axis=1)
                                    for x in val_weather])
    fit_idx = fit_idx[fit_ok]
    val_idx = val_idx[val_ok]
    fit_weather = [x[fit_ok] for x in fit_weather]
    val_weather = [x[val_ok] for x in val_weather]
    if len(fit_idx) < 14000 or len(val_idx) < 4200:
        raise RuntimeError("H{} insufficient conservative weather coverage".format(horizon))
    pos = np.searchsorted(old_origins, val_idx)
    if np.any(pos >= len(old_origins)) or not np.array_equal(
            old_origins[pos], val_idx):
        raise ValueError("H{} conservative and old cohorts cannot match".format(horizon))
    fit = batch.windows(data, fit_idx, horizon)
    val = batch.windows(data, val_idx, horizon)
    if not np.allclose(old_actual[pos], val["truth"], atol=1e-6):
        raise ValueError("H{} archived validation targets differ".format(horizon))
    # For block k, the last valid hour has nominal fixed-lead reference t-25 h.
    for k in range(horizon // 24):
        valid_time = data["dates"].values[val_idx[:, None] + 24*k +
                                               np.arange(24)[None, :]]
        origin_time = data["dates"].values[val_idx][:, None]
        age = (origin_time - (valid_time - np.timedelta64(24*(k+2), "h")))
        if int(age.min() / np.timedelta64(1, "h")) != 25:
            raise ValueError("H{} block {} lacks 25-hour margin".format(horizon, k))
    x_fit = causal_24h_lag_features(data, fit_idx)
    x_val = causal_24h_lag_features(data, val_idx)
    xf = lead_features(x_fit, fit_weather, data["dates"], fit_idx, low, span)
    xv = lead_features(x_val, val_weather, data["dates"], val_idx, low, span)
    normalizer = StandardScaler().fit(xf)
    xf = np.clip(normalizer.transform(xf), -6., 6.).astype(np.float32)
    xv = np.clip(normalizer.transform(xv), -6., 6.).astype(np.float32)
    target = (fit["truth"] - fit["weekly"]).astype(np.float32)
    result_dir.mkdir(parents=True, exist_ok=True)
    print("H{} conservative: train {} / validation {}, fixed weight {:.2f}".format(
        horizon, len(fit_idx), len(val_idx), weight), flush=True)
    robust = np.empty_like(val["truth"])
    for task in range(3):
        target_file = result_dir / "target_{}.npz".format(task)
        if target_file.is_file():
            with np.load(str(target_file), allow_pickle=False) as saved:
                if not np.array_equal(saved["origins"], val_idx):
                    raise ValueError("Cached target cohort mismatch")
                robust[:, :, task] = saved["prediction"]
            print("H{} target {} resumed".format(horizon, task + 1), flush=True)
            continue
        for hour in range(horizon):
            model = SGDRegressor(
                loss="epsilon_insensitive", epsilon=.003,
                penalty="l2", alpha=1e-4, learning_rate="adaptive",
                eta0=.003, max_iter=500, tol=1e-4,
                random_state=42 + 24 * task + hour)
            model.fit(xf, target[:, hour, task])
            robust[:, hour, task] = (val["weekly"][:, hour, task] +
                                     model.predict(xv))
        np.savez_compressed(str(target_file), origins=val_idx,
                            prediction=robust[:, :, task])
        print("H{} target {}/3 fitted".format(horizon, task + 1), flush=True)
    conservative = ((1-weight)*old_matched[pos] + weight*robust).astype(np.float32)
    predictions = {
        "strong_history_ridge": old_strong[pos],
        "old_lead_weather": old_fused[pos],
        "conservative_lead_weather": conservative,
    }
    sections = scores_in_sections(data, val["truth"], predictions)
    for section in ("A", "B", "all"):
        metrics = sections[section]
        print("H{} {}: mean MAPE strong {:.3f} / old {:.3f} / conservative {:.3f}; "
              "conservative MAE {}".format(
                  horizon, section, *[np.mean(metrics[name]["MAPE_percent"])
                                       for name in predictions],
                  np.round(metrics["conservative_lead_weather"]["MAE"], 2)),
              flush=True)
    result = {
        "status": "REUSED VALIDATION, NOT INDEPENDENT CONFIRMATION",
        "horizon": horizon,
        "forecast_fields": ["temperature_2m_previous_day{}".format(k+2)
                            for k in range(horizon//24)],
        "nominal_fixed_lead_margin_hours": {"minimum_per_block": 25},
        "publication_time_verified": False,
        "old_training_only_fusion_weight_reused": weight,
        "data_sha256": data["input_sha256"],
        "dated_sha256": data["dated_sha256"],
        "cohort": {"training": len(fit_idx), "validation": len(val_idx)},
        "sections": sections,
    }
    result_file.write_text(json.dumps(result, indent=2), encoding="utf-8")
    np.savez_compressed(str(result_dir / "validation_predictions.npz"),
                        origins=val_idx, actual=val["truth"],
                        strong_history_ridge=predictions["strong_history_ridge"],
                        old_lead_weather=predictions["old_lead_weather"],
                        conservative_lead_weather=conservative,
                        target_lower=data["target_lower"],
                        target_width=data["target_width"])
    print("H{} saved; post-validation labels were not parsed or scored.".format(horizon), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--horizons", nargs="+", type=int, default=[48, 72, 96])
    args = parser.parse_args()
    if any(h not in (48, 72, 96) for h in args.horizons):
        parser.error("Only 48, 72, 96 are supported here")
    data, frame = load_prevalidation_data()
    weather = load_leads(data["dates"])
    if 96 in args.horizons:
        weather[5] = load_day5(data["dates"])
    for horizon in args.horizons:
        run_one(data, frame, weather, horizon)


if __name__ == "__main__":
    main()
