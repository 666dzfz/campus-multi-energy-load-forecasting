# -*- coding: utf-8 -*-
"""Conservative H24 weather-lead sensitivity on train and reused validation.

Uses Open-Meteo GFS temperature_2m_previous_day2 for *every* future hour.
For future offsets 0..23, the API's fixed-lead reference precedes the
forecast origin by 48..25 hours. This leaves at least 25 nominal hours,
but is not a record of the actual publication time of an individual run.

The existing H24 weekly-anchor robust residual recipe and its training-only
chosen fusion weight (1.0) are held fixed. This script parses and scores only
training/validation rows; full-file hashes do not interpret later labels.
Its validation period has
also been used for prior research and is NOT independent confirmation.
"""
from __future__ import print_function

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import SGDRegressor
from sklearn.preprocessing import StandardScaler

import run_paper_multihorizon_batch as batch
from screen_h96_leadtime_weather_robust_trainonly import load_leads, lead_features
from screen_multihorizon_issue_weather_robust_trainonly import causal_24h_lag_features

HERE = Path(__file__).resolve().parent
OUT = HERE / "h24_conservative_lead_validation"
OLD = (HERE / "four_horizon_leadweather_robust_frozen_validation" /
       "h24" / "validation_predictions.npz")
FROZEN = (HERE / "four_horizon_leadweather_blends_trainonly" /
          "h24_frozen_blend.json")
HORIZON = 24
NAMES = ("KW", "CHWTON", "HTmmBTU")


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_prevalidation_data():
    """Parse only training and validation rows; hash full input files."""
    train_end, val_end = 16664, 21426
    columns = list(batch.MAIN_INPUTS)
    frame = pd.read_csv(str(batch.MAIN_CSV), usecols=columns, nrows=val_end)
    dated = pd.read_csv(str(batch.MAIN_DATED), usecols=["DATE", "KW"],
                        nrows=val_end)
    if len(frame) != val_end or len(dated) != val_end:
        raise ValueError("Expected complete training and validation rows")
    if not np.array_equal(frame["KW"].to_numpy(np.float32),
                          dated["KW"].to_numpy(np.float32)):
        raise ValueError("Dated and modeling files differ in KW or row order")
    dates = pd.DatetimeIndex(pd.to_datetime(dated["DATE"], errors="raise"))
    if dates.has_duplicates or not dates.is_monotonic_increasing:
        raise ValueError("Invalid dated main-series ordering")
    raw = frame[columns].to_numpy(np.float32)
    if not np.isfinite(raw).all():
        raise ValueError("Nonfinite model input")
    lower = raw[:train_end].min(axis=0)
    width = np.maximum(raw[:train_end].max(axis=0) - lower, 1e-8)
    scaled = ((raw - lower) / width).astype(np.float32)
    delta = np.diff(dates.values).astype("timedelta64[h]").astype(np.int64)
    segments = np.cumsum(np.r_[0, (delta != 1).astype(np.int64)])
    return {
        "scaled": scaled, "dates": dates, "segments": segments,
        "train_end": train_end, "val_end": val_end,
        "target_lower": lower[-3:].astype(np.float64),
        "target_width": width[-3:].astype(np.float64),
        "input_sha256": file_sha256(batch.MAIN_CSV),
        "dated_sha256": file_sha256(batch.MAIN_DATED),
    }, frame


def scores_in_sections(data, truth, predictions):
    half = len(truth) // 2
    return {
        name: {key: batch.scores(data, truth[section], value[section])
               for key, value in predictions.items()}
        for name, section in (("A", slice(0, half)),
                              ("B", slice(half, None)),
                              ("all", slice(None)))
    }


def main():
    if not FROZEN.is_file() or not OLD.is_file():
        raise FileNotFoundError("Frozen H24 recipe and old comparison are required")
    frozen = json.loads(FROZEN.read_text(encoding="utf-8"))
    if float(frozen["chosen_weight"]) != 1.0:
        raise ValueError("Expected the pre-existing H24 robust-only weight of 1")
    data, frame = load_prevalidation_data()
    train_idx = batch.origins(data, HORIZON, "train")
    val_idx = batch.origins(data, HORIZON, "val")
    with np.load(str(OLD), allow_pickle=False) as saved:
        old_origins = saved["origins"].copy()
        old_truth = saved["actual"].copy()
        old_robust = saved["frozen_fusion"].copy()
        old_ridge = saved["strong_Ridge"].copy()
        if not np.allclose(saved["target_width"], data["target_width"]):
            raise ValueError("Target scaling differs from archived reference")

    # The same cached Open-Meteo request used in the previous multi-horizon
    # project includes day2. Cached responses are validated by load_leads.
    day2 = load_leads(data["dates"])[2]
    fit_values = day2[train_idx[:, None] + np.arange(24)[None, :]]
    val_values = day2[val_idx[:, None] + np.arange(24)[None, :]]
    fit_ok = np.isfinite(fit_values).all(axis=1)
    val_ok = np.isfinite(val_values).all(axis=1)
    train_idx, fit_values = train_idx[fit_ok], fit_values[fit_ok]
    val_idx, val_values = val_idx[val_ok], val_values[val_ok]
    if len(train_idx) < 14000 or len(val_idx) < 4300:
        raise RuntimeError("Too few complete day2 forecast windows")
    position = np.searchsorted(old_origins, val_idx)
    if np.any(position >= len(old_origins)) or not np.array_equal(
            old_origins[position], val_idx):
        raise ValueError("Day2 origins are not a subset of frozen day1 origins")
    fit = batch.windows(data, train_idx, HORIZON)
    val = batch.windows(data, val_idx, HORIZON)
    if not np.allclose(old_truth[position], val["truth"], atol=1e-6):
        raise ValueError("Archived and current validation targets differ")
    # Verify continuity and the nominal origin-to-fixed-lead margin.
    offsets = np.arange(24).astype("timedelta64[h]")
    issue_times = data["dates"].values[val_idx][:, None]
    valid_times = data["dates"].values[val_idx[:, None] + np.arange(24)[None, :]]
    if not np.array_equal(valid_times - issue_times, np.broadcast_to(
            offsets[None, :], valid_times.shape)):
        raise ValueError("Validation windows are not hourly continuous")
    nominal_ages = (issue_times - (valid_times - np.timedelta64(48, "h")))
    min_age = int(nominal_ages.min() / np.timedelta64(1, "h"))
    if min_age != 25:
        raise ValueError("Unexpected minimum nominal weather lead: {}".format(min_age))

    low = float(frame["temperature"].to_numpy(np.float32)[:data["train_end"]].min())
    high = float(frame["temperature"].to_numpy(np.float32)[:data["train_end"]].max())
    span = high - low
    if span <= 0:
        raise ValueError("Invalid training-only temperature range")
    fit_weather = ((fit_values - low) / span).astype(np.float32)
    val_weather = ((val_values - low) / span).astype(np.float32)
    x_fit = causal_24h_lag_features(data, train_idx)
    x_val = causal_24h_lag_features(data, val_idx)
    xf = lead_features(x_fit, [fit_weather], data["dates"], train_idx, low, span)
    xv = lead_features(x_val, [val_weather], data["dates"], val_idx, low, span)
    scaler = StandardScaler().fit(xf)
    xf = np.clip(scaler.transform(xf), -6., 6.).astype(np.float32)
    xv = np.clip(scaler.transform(xv), -6., 6.).astype(np.float32)
    target = (fit["truth"] - fit["weekly"]).astype(np.float32)
    print("H24 conservative day2: {} train / {} validation origins; "
          "minimum nominal margin {} h; no later labels parsed/scored".format(
              len(train_idx), len(val_idx), min_age), flush=True)
    candidate = np.empty_like(val["truth"])
    for task in range(3):
        for hour in range(HORIZON):
            model = SGDRegressor(
                loss="epsilon_insensitive", epsilon=.003,
                penalty="l2", alpha=1e-4, learning_rate="adaptive",
                eta0=.003, max_iter=500, tol=1e-4,
                random_state=42 + 24 * task + hour)
            model.fit(xf, target[:, hour, task])
            candidate[:, hour, task] = (val["weekly"][:, hour, task] +
                                        model.predict(xv))
        print("Fitted target {}/3".format(task + 1), flush=True)
    predictions = {
        "strong_history_ridge": old_ridge[position],
        "old_day1_robust": old_robust[position],
        "conservative_day2_robust": candidate,
    }
    sections = scores_in_sections(data, val["truth"], predictions)
    for name in ("A", "B", "all"):
        print("{}: Ridge {} / day1 {} / conservative day2 {}; "
              "mean MAPE {:.3f}% / {:.3f}% / {:.3f}%".format(
                  name,
                  np.round(sections[name]["strong_history_ridge"]["MAE"], 2),
                  np.round(sections[name]["old_day1_robust"]["MAE"], 2),
                  np.round(sections[name]["conservative_day2_robust"]["MAE"], 2),
                  np.mean(sections[name]["strong_history_ridge"]["MAPE_percent"]),
                  np.mean(sections[name]["old_day1_robust"]["MAPE_percent"]),
                  np.mean(sections[name]["conservative_day2_robust"]["MAPE_percent"])),
              flush=True)
    payload = {
        "status": "REUSED VALIDATION, NOT INDEPENDENT CONFIRMATION",
        "task": "ASU main 168-hour history to future 24-hour three-load trajectories",
        "forecast_field": "temperature_2m_previous_day2",
        "nominal_fixed_lead_margin_hours": {"minimum": 25, "maximum": 48},
        "publication_time_verified": False,
        "publication_note": "Previous Runs provides fixed lead relative to valid hour, not historical run publication timestamps. Typical global-model distribution delay is not a guaranteed maximum.",
        "old_frozen_weight_reused": 1.0,
        "data_sha256": data["input_sha256"],
        "dated_sha256": data["dated_sha256"],
        "cohort": {"training": len(train_idx), "validation": len(val_idx)},
        "sections": sections,
    }
    OUT.mkdir(exist_ok=True)
    (OUT / "validation_result.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    np.savez_compressed(str(OUT / "validation_predictions.npz"),
                        origins=val_idx, actual=val["truth"],
                        strong_history_ridge=predictions["strong_history_ridge"],
                        old_day1_robust=predictions["old_day1_robust"],
                        conservative_day2_robust=candidate,
                        target_lower=data["target_lower"],
                        target_width=data["target_width"])
    print("Saved {}. Post-validation labels were not parsed or scored.".format(
        OUT / "validation_result.json"), flush=True)


if __name__ == "__main__":
    main()
