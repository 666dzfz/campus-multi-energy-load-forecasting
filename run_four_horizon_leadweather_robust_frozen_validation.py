# -*- coding: utf-8 -*-
"""One frozen, validation-only H24/48/72/96 three-load evaluation.

Training A chose a single skip weight per horizon; training B audited it.
This script refits each candidate on all weather-complete TRAIN origins and
evaluates the locked recipe on the chronological formal VALIDATION period.
It compares (1) a same-fit 508-feature Ridge control and (2) the archived,
stronger 724-feature Ridge on identical weather-complete origins.
No test labels or metrics are read or scored.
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
from run_h24_cooling_forecast_temperature_validation import append_validation_forecast
from screen_h96_leadtime_weather_robust_trainonly import (
    lead_features, load_leads, horizon_weather)
from screen_multihorizon_issue_weather_robust_trainonly import causal_24h_lag_features

HERE = Path(__file__).resolve().parent
OUT = HERE / "four_horizon_leadweather_robust_frozen_validation"
FROZEN = HERE / "four_horizon_leadweather_blends_trainonly"
ALPHA = {24: 10.0, 48: 10.0, 72: 10.0, 96: 100.0}


def same_cohort_official_ridge(data, horizon, origins, actual):
    path = (HERE / "paper_multihorizon_batch" / "main" /
            "h{}".format(horizon) / "ridge" / "validation_predictions.npz")
    with np.load(str(path), allow_pickle=False) as archive:
        reference_origins = archive["origins"]
        positions = np.searchsorted(reference_origins, origins)
        if (np.any(positions >= len(reference_origins)) or
                not np.array_equal(reference_origins[positions], origins) or
                not np.allclose(archive["actual"][positions], actual, atol=1e-6)):
            raise ValueError("H{} archived Ridge cohort or targets differ".format(horizon))
        if not np.allclose(archive["target_width"], data["target_width"], rtol=1e-6):
            raise ValueError("H{} target unit scale mismatch".format(horizon))
        return archive["prediction"][positions].copy()


def evaluate(data, actual, matched, strong, fused, section):
    return {"matched_Ridge": batch.scores(data, actual[section], matched[section]),
            "strong_Ridge": batch.scores(data, actual[section], strong[section]),
            "frozen_fusion": batch.scores(data, actual[section], fused[section])}


def gate(sections, baseline):
    for name in ("A", "B"):
        row = sections[name]
        before = row[baseline]
        after = row["frozen_fusion"]
        if (not np.all(np.asarray(after["MAE"]) < np.asarray(before["MAE"])) or
                np.mean(before["MAPE_percent"]) -
                np.mean(after["MAPE_percent"]) < .1):
            return False
    return True


def run_one(data, horizon, weather, low, span):
    destination = OUT / "h{}".format(horizon)
    result_path = destination / "validation_result.json"
    if result_path.is_file():
        saved = json.loads(result_path.read_text(encoding="utf-8"))
        if saved.get("signature") != data["signature"]:
            raise RuntimeError("Existing H{} result uses different input data".format(horizon))
        print("H{} saved frozen result reused: {}".format(horizon, result_path), flush=True)
        return
    frozen_path = FROZEN / "h{}_frozen_blend.json".format(horizon)
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    if not frozen["passed_prespecified_gate"]:
        raise RuntimeError("H{} frozen training-period gate did not pass".format(horizon))
    weight = float(frozen["chosen_weight"])
    train_idx = batch.origins(data, horizon, "train")
    val_idx = batch.origins(data, horizon, "val")
    train_weather = horizon_weather(train_idx, weather, low, span, horizon)
    val_weather = horizon_weather(val_idx, weather, low, span, horizon)
    fit_mask = np.logical_and.reduce([np.isfinite(p).all(axis=1) for p in train_weather])
    score_mask = np.logical_and.reduce([np.isfinite(p).all(axis=1) for p in val_weather])
    train_idx = train_idx[fit_mask]
    val_idx = val_idx[score_mask]
    train_weather = [p[fit_mask] for p in train_weather]
    val_weather = [p[score_mask] for p in val_weather]
    if len(train_idx) < 14000 or len(val_idx) < 4300:
        raise RuntimeError("H{} insufficient matched archived forecasts".format(horizon))
    fit = batch.windows(data, train_idx, horizon)
    val = batch.windows(data, val_idx, horizon)
    strong = same_cohort_official_ridge(data, horizon, val_idx, val["truth"])
    x_fit = causal_24h_lag_features(data, train_idx)
    x_val = causal_24h_lag_features(data, val_idx)
    print("H{} locked validation: {} training / {} validation origins; weight {}".format(
        horizon, len(train_idx), len(val_idx), weight), flush=True)

    base_scale = StandardScaler().fit(x_fit)
    base = Ridge(alpha=ALPHA[horizon], solver="lsqr")
    base.fit(base_scale.transform(x_fit),
             (fit["truth"]-fit["weekly"]).reshape(len(train_idx), -1))
    matched = val["weekly"] + base.predict(
        base_scale.transform(x_val)).reshape(-1, horizon, 3)

    xf = lead_features(x_fit, train_weather, data["dates"], train_idx, low, span)
    xv = lead_features(x_val, val_weather, data["dates"], val_idx, low, span)
    scale_features = StandardScaler().fit(xf)
    xf = np.clip(scale_features.transform(xf), -6., 6.).astype(np.float32)
    xv = np.clip(scale_features.transform(xv), -6., 6.).astype(np.float32)
    target = (fit["truth"] - fit["weekly"]).astype(np.float32)
    robust = np.empty_like(val["truth"])
    for task in range(3):
        for hour in range(horizon):
            model = SGDRegressor(
                loss="epsilon_insensitive", epsilon=.003,
                penalty="l2", alpha=1e-4, learning_rate="adaptive",
                eta0=.003, max_iter=500, tol=1e-4,
                random_state=42 + 24 * task + hour)
            model.fit(xf, target[:, hour, task])
            robust[:, hour, task] = (val["weekly"][:, hour, task] +
                                     model.predict(xv))
        print("H{} frozen robust task {}/3 fitted".format(horizon, task+1), flush=True)
    fused = ((1-weight)*matched + weight*robust).astype(np.float32)
    half = len(val_idx)//2
    sections = {}
    for name, section in (("A", slice(0, half)), ("B", slice(half, None)),
                          ("all", slice(None))):
        report = evaluate(data, val["truth"], matched, strong, fused, section)
        report["origins"] = len(val_idx[section])
        sections[name] = report
        print("H{} {}: MAE matched {} / strong {} -> fused {}; "
              "mean MAPE {:.3f}% / {:.3f}% -> {:.3f}%".format(
                  horizon, name, np.round(report["matched_Ridge"]["MAE"], 2),
                  np.round(report["strong_Ridge"]["MAE"], 2),
                  np.round(report["frozen_fusion"]["MAE"], 2),
                  np.mean(report["matched_Ridge"]["MAPE_percent"]),
                  np.mean(report["strong_Ridge"]["MAPE_percent"]),
                  np.mean(report["frozen_fusion"]["MAPE_percent"])), flush=True)
    matched_pass = gate(sections, "matched_Ridge")
    strong_pass = gate(sections, "strong_Ridge")
    destination.mkdir(parents=True, exist_ok=True)
    payload = {
        "status": "FROZEN VALIDATION; reused historical validation period, not independent test",
        "signature": data["signature"], "horizon": horizon,
        "fit_origins": len(train_idx), "score_origins": len(val_idx),
        "weight_frozen_from_training_A": weight, "sections": sections,
        "passed_matched_Ridge_both_halves_all_loads": matched_pass,
        "passed_strong_Ridge_both_halves_all_loads": strong_pass,
        "caveat": "This formal validation period was used in past candidate searches; do not treat as untouched independent confirmation or tune from it.",
    }
    result_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    np.savez_compressed(str(destination / "validation_predictions.npz"),
                        origins=val_idx, actual=val["truth"],
                        matched_Ridge=matched, strong_Ridge=strong,
                        robust=robust, frozen_fusion=fused,
                        target_lower=data["target_lower"],
                        target_width=data["target_width"])
    print("H{} gates matched/strong: {}/{}; no test labels scored".format(
        horizon, matched_pass, strong_pass), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--horizons", nargs="+", type=int, default=[24, 48, 72, 96])
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if any(h not in (24, 48, 72, 96) for h in args.horizons):
        parser.error("Allowed horizons: 24, 48, 72, 96")
    data = batch.load_dataset("main")
    for horizon in args.horizons:
        path = FROZEN / "h{}_frozen_blend.json".format(horizon)
        if not path.is_file():
            raise FileNotFoundError(str(path))
    if args.check_only:
        print("Frozen settings and cohorts found; no fit or label scoring", flush=True)
        return
    dates = data["dates"][:data["val_end"]]
    weather = {1: append_validation_forecast(dates)}
    if any(h > 24 for h in args.horizons):
        weather.update(load_leads(dates))
    observed = pd.read_csv(str(batch.MAIN_CSV), usecols=["temperature"],
                           nrows=data["train_end"])["temperature"].to_numpy(np.float32)
    low, span = float(observed.min()), float(observed.max()-observed.min())
    for horizon in args.horizons:
        run_one(data, horizon, weather, low, span)


if __name__ == "__main__":
    main()
