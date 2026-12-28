# -*- coding: utf-8 -*-
"""One-factor sensitivity study for the ASU weekly-reference residual model.

Run in the existing project directory with the oldcode Python environment:
    python run_asu_parameter_sensitivity.py --check-only
    python run_asu_parameter_sensitivity.py             # 48, 72, 96 h
    python run_asu_parameter_sensitivity.py --horizons 24

Every fit and score uses rows strictly before the paper's ASU validation
period. The final fifth of eligible training origins is split into A and B;
H-1 origins are purged at each fit/A and A/B boundary so target windows do
not overlap. This script never selects a variant on the ASU validation rows.
"""
from __future__ import print_function

import argparse
import json
import os
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge, SGDRegressor
from sklearn.preprocessing import StandardScaler

import run_paper_multihorizon_batch as batch
from run_h24_conservative_lead_validation import load_prevalidation_data
from run_h48_h72_h96_conservative_lead_validation import load_day5, weather_blocks
from screen_h96_leadtime_weather_robust_trainonly import load_leads, lead_features
from screen_multihorizon_issue_weather_robust_trainonly import ALPHA as RIDGE_ALPHA
from screen_multihorizon_issue_weather_robust_trainonly import causal_24h_lag_features
from screen_h24_solar_temperature_trainonly import sun_position


HERE = Path(__file__).resolve().parent
OUT = HERE / "asu_parameter_sensitivity"
FROZEN = (HERE / "four_horizon_leadweather_blends_trainonly"
          if (HERE / "four_horizon_leadweather_blends_trainonly").is_dir()
          else HERE)
BASE_EPSILON = 0.003
BASE_ALPHA = 1e-4
BASE_THRESHOLDS = (18.0, 25.0, 32.0)
LOSSES = ("epsilon_insensitive", "huber", "squared_loss")
WEIGHTS = (0.0, 0.1, 0.25, 0.5, 0.75, 1.0)


def parameter_cases():
    cases = [("reference", "epsilon_insensitive", BASE_EPSILON,
              BASE_ALPHA, 0.0)]
    cases += [("epsilon_{}".format(value), "epsilon_insensitive", value,
               BASE_ALPHA, 0.0) for value in (0.001, 0.01)]
    cases += [("alpha_{}".format(value), "epsilon_insensitive", BASE_EPSILON,
               value, 0.0) for value in (1e-5, 1e-3)]
    cases += [("threshold_shift_{:+g}C".format(shift), "epsilon_insensitive",
               BASE_EPSILON, BASE_ALPHA, shift) for shift in (-2.0, 2.0)]
    cases += [("loss_{}".format(loss), loss, BASE_EPSILON, BASE_ALPHA, 0.0)
              for loss in LOSSES if loss != "epsilon_insensitive"]
    return cases


def feature_matrix(history, pieces, dates, origins, low, span, shift):
    """Original lead_features, with only the degree-day thresholds shifted."""
    if history.shape[1] < 508 or (history.shape[1] - 292) % 24:
        raise ValueError("Unexpected historical-feature layout")
    past_temperature = history[:, 288:-4].reshape(len(history), 24, -1)[:, :, 0]
    blocks = []
    for block, forecast_scaled in enumerate(pieces):
        temperature_c = forecast_scaled * span + low
        degree = [np.maximum(temperature_c - (threshold + shift), 0.0) / span
                  for threshold in BASE_THRESHOLDS]
        sun = sun_position(dates, origins + 24 * block)
        warm = degree[1]
        blocks.extend([forecast_scaled,
                       forecast_scaled - past_temperature,
                       *degree, sun, sun ** 2, warm * sun])
    return np.concatenate([history] + blocks, axis=1).astype(np.float32)


def mean_mape(scores):
    return float(np.mean(scores["MAPE_percent"]))


def summary(data, truth, prediction, a_slice, b_slice):
    return {
        "A": batch.scores(data, truth[a_slice], prediction[a_slice]),
        "B": batch.scores(data, truth[b_slice], prediction[b_slice]),
    }


def fit_heads(x_fit, target, x_hold, weekly, loss, epsilon, alpha):
    horizon = target.shape[1]
    if loss == "squared_loss":
        # SGD with the paper's learning rate failed to converge for this loss.
        # Ridge solves the same separable L2-penalized squared objective exactly:
        # SGD uses mean squared loss + alpha*||w||^2, whereas Ridge uses the
        # summed squared loss, hence the factor len(x_fit).
        exact = Ridge(alpha=alpha * len(x_fit), solver="lsqr")
        exact.fit(x_fit, target.reshape(len(x_fit), -1))
        prediction = weekly + exact.predict(x_hold).reshape(-1, horizon, 3)
        if not np.isfinite(prediction).all():
            raise FloatingPointError("Nonfinite exact squared-loss prediction")
        print("  squared_loss: all three targets fitted with exact Ridge", flush=True)
        return prediction.astype(np.float32)
    prediction = np.empty_like(weekly)
    for task in range(3):
        for hour in range(horizon):
            model = SGDRegressor(
                loss=loss, epsilon=epsilon, penalty="l2", alpha=alpha,
                learning_rate="adaptive", eta0=0.003, max_iter=500,
                tol=1e-4, random_state=42 + 24 * task + hour)
            model.fit(x_fit, target[:, hour, task])
            prediction[:, hour, task] = (weekly[:, hour, task]
                                          + model.predict(x_hold))
        print("  {}: target {}/3 fitted".format(loss, task + 1), flush=True)
    if not np.isfinite(prediction).all():
        raise FloatingPointError("Nonfinite predictions from {}".format(loss))
    return prediction


def train_period_cohorts(data, weather, horizon, low, span):
    origins = batch.origins(data, horizon, "train")
    pieces = weather_blocks(origins, weather, horizon, low, span)
    complete = np.logical_and.reduce([np.isfinite(piece).all(axis=1)
                                      for piece in pieces])
    origins = origins[complete]
    pieces = [piece[complete] for piece in pieces]
    cut = int(len(origins) * 0.8)
    a_start = int(origins[cut])
    fit_mask = origins[:cut] + horizon - 1 < a_start
    fit_idx = origins[:cut][fit_mask]
    fit_pieces = [piece[:cut][fit_mask] for piece in pieces]
    tail_idx = origins[cut:]
    tail_pieces = [piece[cut:] for piece in pieces]
    half = len(tail_idx) // 2
    b_start = int(tail_idx[half])
    a_mask = tail_idx[:half] + horizon - 1 < b_start
    a_idx = tail_idx[:half][a_mask]
    b_idx = tail_idx[half:]
    hold_idx = np.concatenate([a_idx, b_idx])
    hold_pieces = [np.concatenate([piece[:half][a_mask], piece[half:]])
                   for piece in tail_pieces]
    if min(len(fit_idx), len(a_idx), len(b_idx)) < 1000:
        raise RuntimeError("Insufficient nonoverlapping train-period cohorts")
    if fit_idx[-1] + horizon - 1 >= a_idx[0]:
        raise AssertionError("Fit/A target-window overlap")
    if a_idx[-1] + horizon - 1 >= b_idx[0]:
        raise AssertionError("A/B target-window overlap")
    return fit_idx, fit_pieces, hold_idx, hold_pieces, len(a_idx)


def run_one(data, frame, weather, horizon, quick=False,
            selected_cases=None, existing=None):
    frozen = json.loads((FROZEN / "h{}_frozen_blend.json".format(horizon))
                        .read_text(encoding="utf-8"))
    fixed_weight = float(frozen["chosen_weight"])
    temperature = frame["temperature"].to_numpy(np.float32)[:data["train_end"]]
    low, span = float(temperature.min()), float(temperature.max() - temperature.min())
    fit_idx, fit_weather, hold_idx, hold_weather, n_a = train_period_cohorts(
        data, weather, horizon, low, span)
    fit = batch.windows(data, fit_idx, horizon)
    hold = batch.windows(data, hold_idx, horizon)
    fit_history = causal_24h_lag_features(data, fit_idx)
    hold_history = causal_24h_lag_features(data, hold_idx)
    raw_fit = feature_matrix(fit_history, fit_weather, data["dates"],
                             fit_idx, low, span, 0.0)
    raw_hold = feature_matrix(hold_history, hold_weather, data["dates"],
                              hold_idx, low, span, 0.0)
    # A direct equivalence check guards against drifting from the paper model.
    original = lead_features(fit_history[:2], [p[:2] for p in fit_weather],
                             data["dates"], fit_idx[:2], low, span)
    if not np.allclose(raw_fit[:2], original, rtol=1e-5, atol=1e-6):
        raise AssertionError("Threshold-zero features differ from paper model")
    print("H{}: fit {}, A {}, B {}, features {}, fixed weight {}".format(
        horizon, len(fit_idx), n_a, len(hold_idx) - n_a,
        raw_fit.shape[1], fixed_weight), flush=True)
    if quick:
        return {"horizon": horizon, "fit_origins": len(fit_idx),
                "A_origins": n_a, "B_origins": len(hold_idx)-n_a,
                "feature_count": raw_fit.shape[1], "check_only": True}

    ridge_scaler = StandardScaler().fit(fit_history)
    ridge = Ridge(alpha=RIDGE_ALPHA[horizon], solver="lsqr")
    ridge.fit(ridge_scaler.transform(fit_history),
              (fit["truth"] - fit["weekly"]).reshape(len(fit_idx), -1))
    ridge_pred = (hold["weekly"] + ridge.predict(
        ridge_scaler.transform(hold_history)).reshape(-1, horizon, 3))
    truth, weekly = hold["truth"], hold["weekly"]
    target = fit["truth"] - fit["weekly"]
    a_slice, b_slice = slice(0, n_a), slice(n_a, None)
    if existing is not None and (existing.get("data_sha256") != data["input_sha256"]
                                 or existing.get("fit_origins") != len(fit_idx)
                                 or existing.get("A_origins") != n_a):
        raise ValueError("Saved sensitivity result uses a different cohort")
    outcomes = dict(existing["cases"]) if existing is not None else {}
    baseline_pred = None
    for label, loss, epsilon, alpha, shift in parameter_cases():
        if selected_cases is not None and label not in selected_cases:
            continue
        print("H{} {}".format(horizon, label), flush=True)
        if shift:
            variant_fit = feature_matrix(fit_history, fit_weather,
                                         data["dates"], fit_idx, low, span, shift)
            variant_hold = feature_matrix(hold_history, hold_weather,
                                          data["dates"], hold_idx, low, span, shift)
        else:
            variant_fit, variant_hold = raw_fit, raw_hold
        scaler = StandardScaler().fit(variant_fit)
        x_fit = np.clip(scaler.transform(variant_fit), -6., 6.).astype(np.float32)
        x_hold = np.clip(scaler.transform(variant_hold), -6., 6.).astype(np.float32)
        try:
            robust = fit_heads(x_fit, target, x_hold, weekly,
                               loss, epsilon, alpha)
            if label == "reference":
                baseline_pred = robust.copy()
            fused = (1 - fixed_weight) * ridge_pred + fixed_weight * robust
            outcomes[label] = {"loss": loss, "epsilon": epsilon,
                               "alpha": alpha,
                               "optimizer": ("exact_ridge" if loss == "squared_loss"
                                             else "SGDRegressor"),
                               "thresholds_C": [v + shift for v in BASE_THRESHOLDS],
                               "fusion_weight": fixed_weight,
                               "scores": summary(data, truth, fused,
                                                 a_slice, b_slice)}
        except (FloatingPointError, ValueError) as exc:
            outcomes[label] = {"error": str(exc)}
        del x_fit, x_hold
    if baseline_pred is None and existing is None:
        raise RuntimeError("Reference fit failed; cannot sweep fusion weights")
    if baseline_pred is not None:
        for weight in WEIGHTS:
            fused = (1 - weight) * ridge_pred + weight * baseline_pred
            outcomes["weight_{}".format(weight)] = {
                "fusion_weight": weight,
                "scores": summary(data, truth, fused, a_slice, b_slice)}
    for label, result in outcomes.items():
        if "scores" in result:
            print("H{} {:24s} mean MAPE A {:.3f}% B {:.3f}%".format(
                horizon, label, mean_mape(result["scores"]["A"]),
                mean_mape(result["scores"]["B"])), flush=True)
        else:
            print("H{} {} FAILED: {}".format(horizon, label,
                                            result["error"]), flush=True)
    return {"horizon": horizon, "data_sha256": data["input_sha256"],
            "dated_sha256": data["dated_sha256"],
            "fit_origins": len(fit_idx), "A_origins": n_a,
            "B_origins": len(hold_idx)-n_a,
            "fitting_last_target_row": int(fit_idx[-1] + horizon - 1),
            "A_first_origin": int(hold_idx[0]),
            "A_last_target_row": int(hold_idx[n_a-1] + horizon - 1),
            "B_first_origin": int(hold_idx[n_a]),
            "ridge_alpha": RIDGE_ALPHA[horizon], "fixed_fusion_weight": fixed_weight,
            "metric": "mean of three load MAPE percentages, with target MAE/RMSE also saved",
            "validation_rows_used": False, "cases": outcomes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--horizons", type=int, nargs="+", default=[48, 72, 96],
                        choices=(24, 48, 72, 96))
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--cases", nargs="+",
                        choices=[case[0] for case in parameter_cases()],
                        help="Recalculate only these cases and retain existing results")
    args = parser.parse_args()
    data, frame = load_prevalidation_data()
    weather = load_leads(data["dates"])
    if 96 in args.horizons:
        weather[5] = load_day5(data["dates"])
    OUT.mkdir(exist_ok=True)
    for horizon in args.horizons:
        path = OUT / "h{}_sensitivity.json".format(horizon)
        existing = (json.loads(path.read_text(encoding="utf-8"))
                    if args.cases and path.is_file() else None)
        result = run_one(data, frame, weather, horizon,
                         quick=args.check_only,
                         selected_cases=set(args.cases) if args.cases else None,
                         existing=existing)
        if not args.check_only:
            temp = path.with_suffix(".tmp")
            temp.write_text(json.dumps(result, indent=2), encoding="utf-8")
            os.replace(str(temp), str(path))
            print("Saved {}".format(path), flush=True)


if __name__ == "__main__":
    main()
