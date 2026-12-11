# -*- coding: utf-8 -*-
"""Train-only, gap-safe audit of one robust three-load method at H48/72/96.

The frozen method extends the H24 experiment without changing its learner:
168 hours of observed history, the next 24 hours of archived issue-time GFS
temperature, solar/calendar features, a weekly seasonal anchor and fixed
epsilon-insensitive residual heads. For targets beyond hour 24 it NEVER uses
weather forecasts that were unavailable at issuance. Ridge and the robust
candidate fit exactly the same origins; the latter simply has extra causal
forecast features. Two successive nonoverlapping training holdouts audit it.
Formal validation and all test rows are excluded from model fitting/scoring.
"""
from __future__ import print_function

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge, SGDRegressor
from sklearn.preprocessing import StandardScaler

import run_paper_multihorizon_batch as batch
from screen_h24_archived_forecast_temperature import load_forecast
from screen_h24_solar_temperature_trainonly import augmented

HERE = Path(__file__).resolve().parent
OUT = HERE / "multihorizon_issue_weather_robust_trainonly"
ALPHA = {24: 10.0, 48: 10.0, 72: 10.0, 96: 100.0}


def measure(data, truth, prediction, section):
    return batch.scores(data, truth[section], prediction[section])


def causal_24h_lag_features(data, index):
    """The fixed 508-column H24 recipe, independent of output horizon."""
    values = data["scaled"]
    lagged = [values[index[:, None] - lag + np.arange(24)[None, :], -3:]
              .reshape(len(index), -1) for lag in (24, 48, 72, 168)]
    weather = values[index[:, None] - 24 + np.arange(24)[None, :], :-3]
    hour = data["dates"][index].hour.to_numpy()
    dow = data["dates"][index].dayofweek.to_numpy()
    periodic = np.column_stack((
        np.sin(2 * np.pi * hour / 24.), np.cos(2 * np.pi * hour / 24.),
        np.sin(2 * np.pi * (24 * dow + hour) / 168.),
        np.cos(2 * np.pi * (24 * dow + hour) / 168.),
    ))
    result = np.concatenate(lagged + [weather.reshape(len(index), -1),
                                      periodic], axis=1).astype(np.float32)
    if result.shape[1] != 508:
        raise ValueError("Expected the fixed 508-column causal history recipe")
    return result


def run_horizon(data, forecast, temp_low, temp_span, horizon):
    result_path = OUT / ("h{}".format(horizon)) / "screen_result.json"
    if result_path.is_file():
        saved = json.loads(result_path.read_text(encoding="utf-8"))
        if saved.get("signature") != data["signature"]:
            raise RuntimeError("Existing H{} result belongs to different data".format(horizon))
        print("H{} existing audit reused: {}".format(horizon, result_path), flush=True)
        return saved["passed_prespecified_gate"]

    index = batch.origins(data, horizon, "train")
    cut = int(len(index) * .8)
    fit_index = index[:cut]
    held_index = index[cut:]
    # Purge target overlap at the fitting/holdout boundary.
    held_index = held_index[held_index >= int(fit_index[-1]) + horizon]
    weather_fit = forecast[fit_index[:, None] + np.arange(24)[None, :]]
    weather_hold = forecast[held_index[:, None] + np.arange(24)[None, :]]
    fit_index = fit_index[np.isfinite(weather_fit).all(axis=1)]
    held_index = held_index[np.isfinite(weather_hold).all(axis=1)]
    weather_fit = forecast[fit_index[:, None] + np.arange(24)[None, :]]
    weather_hold = forecast[held_index[:, None] + np.arange(24)[None, :]]
    if len(fit_index) < 10000 or len(held_index) < 2800:
        raise RuntimeError("H{} insufficient matched, purged training origins".format(horizon))
    # Normalization of GFS temperature uses observed temperature from the
    # training period only; no future weather observation is an input.
    weather_fit = ((weather_fit - temp_low) / temp_span).astype(np.float32)
    weather_hold = ((weather_hold - temp_low) / temp_span).astype(np.float32)
    fit = batch.windows(data, fit_index, horizon)
    held = batch.windows(data, held_index, horizon)
    x_fit = causal_24h_lag_features(data, fit_index)
    x_held = causal_24h_lag_features(data, held_index)
    print("H{} TRAIN ONLY: fit {} / held {} origins; no formal validation/test".format(
        horizon, len(fit_index), len(held_index)), flush=True)

    target = (fit["truth"] - fit["weekly"]).reshape(len(fit_index), -1)
    ridge_scale = StandardScaler().fit(x_fit)
    ridge = Ridge(alpha=ALPHA[horizon], solver="lsqr")
    ridge.fit(ridge_scale.transform(x_fit), target)
    reference = held["weekly"] + ridge.predict(
        ridge_scale.transform(x_held)).reshape(-1, horizon, 3)

    features_fit = augmented(x_fit, weather_fit, data["dates"],
                             fit_index, temp_low, temp_span)
    features_hold = augmented(x_held, weather_hold, data["dates"],
                              held_index, temp_low, temp_span)
    robust_scale = StandardScaler().fit(features_fit)
    xf = np.clip(robust_scale.transform(features_fit), -6.0, 6.0).astype(np.float32)
    xh = np.clip(robust_scale.transform(features_hold), -6.0, 6.0).astype(np.float32)
    residual = (fit["truth"] - fit["weekly"]).astype(np.float32)
    candidate = np.empty_like(held["truth"])
    for target_id in range(3):
        for hour in range(horizon):
            model = SGDRegressor(
                loss="epsilon_insensitive", epsilon=.003,
                penalty="l2", alpha=1e-4, learning_rate="adaptive",
                eta0=.003, max_iter=500, tol=1e-4,
                random_state=42 + 24 * target_id + hour)
            model.fit(xf, residual[:, hour, target_id])
            candidate[:, hour, target_id] = (held["weekly"][:, hour, target_id] +
                                             model.predict(xh))
        print("H{} robust target {}/3 complete".format(horizon, target_id + 1),
              flush=True)

    half = len(held_index) // 2
    sections = {}
    for label, section in (("A", slice(0, half)), ("B", slice(half, None)),
                           ("all", slice(None))):
        before = measure(data, held["truth"], reference, section)
        after = measure(data, held["truth"], candidate, section)
        mean_before = float(np.mean(before["MAPE_percent"]))
        mean_after = float(np.mean(after["MAPE_percent"]))
        sections[label] = {"origins": len(held_index[section]),
                           "ridge": before, "robust_weather": after,
                           "mean_MAPE_gain_pp": mean_before - mean_after}
        print("H{} {}: MAE {} -> {}; mean MAPE {:.3f}% -> {:.3f}%".format(
            horizon, label, np.round(before["MAE"], 2),
            np.round(after["MAE"], 2), mean_before, mean_after), flush=True)
    passed = bool(all(sections[k]["mean_MAPE_gain_pp"] >= .10 and
                      np.all(np.asarray(sections[k]["robust_weather"]["MAE"]) <
                             np.asarray(sections[k]["ridge"]["MAE"]))
                      for k in ("A", "B")))
    result_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"status": "TRAINING ONLY; no formal validation/test scoring",
               "signature": data["signature"], "horizon": horizon,
               "issue_time_weather": "only next 24h previous_day1 GFS forecast",
               "fit_origins": len(fit_index), "held_origins": len(held_index),
               "reference_ridge_alpha": ALPHA[horizon],
               "sections": sections, "passed_prespecified_gate": passed}
    result_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    np.savez_compressed(str(result_path.parent / "holdout_predictions.npz"),
                        origins=held_index, actual=held["truth"],
                        ridge=reference, robust=candidate,
                        target_lower=data["target_lower"],
                        target_width=data["target_width"])
    print("H{} all-three both-halves gate: {}".format(horizon, passed), flush=True)
    return passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--horizons", nargs="+", type=int, default=[48])
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if any(h not in ALPHA for h in args.horizons):
        parser.error("Only horizons 24, 48, 72, 96 are supported")
    data = batch.load_dataset("main")
    for horizon in args.horizons:
        index = batch.origins(data, horizon, "train")
        print("H{}: {} gap-safe training origins".format(horizon, len(index)), flush=True)
    if args.check_only:
        print("CHECK PASSED; no model trained or labels scored", flush=True)
        return
    weather = load_forecast(data["dates"][:data["train_end"]])
    observed = pd.read_csv(str(batch.MAIN_CSV), usecols=["temperature"],
                           nrows=data["train_end"])["temperature"].to_numpy(np.float32)
    low = float(observed.min())
    span = float(observed.max() - low)
    if span <= 0:
        raise ValueError("Temperature has zero training range")
    for horizon in args.horizons:
        passed = run_horizon(data, weather, low, span, horizon)
        if not passed:
            print("STOP: H{} failed predeclared gate; no later horizons run".format(horizon),
                  flush=True)
            break


if __name__ == "__main__":
    main()
