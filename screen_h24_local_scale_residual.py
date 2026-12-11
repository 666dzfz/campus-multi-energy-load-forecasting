# -*- coding: utf-8 -*-
"""Cheap, strong-baseline-matched 24-hour KW candidate screen.

Candidate: locally normalized 7-day load profiles + past weather + KNOWN
future calendar -> Ridge prediction of residual to yesterday's same hour.
The model is fitted on the first 80% of training origins. Its last-20%
training-period predictions are compared with the EXISTING weather-aided
strong 24-hour ensemble fitted on those same first-80% origins. Alpha is
selected on the first half of that holdout, then the second half must also
improve. Only after that gate passes is one full-training refit and formal
validation allowed. Test rows are never loaded or scored.

This is a candidate and an efficient diagnostic, not an originality claim.
"""

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from run_h24_multiday_ridge_validation import prepare_data
from run_mt_timemixer_h24_gap_safe import (
    DATED_CSV, MAIN_CSV, TRAIN_END, VAL_END,
)
from run_h24_weather_neural_fusion_validation import components, scored
import run_h24_localnorm_expert_validation as compact
import run_h24_weather_aided_localnorm_validation as weather


HERE = Path(__file__).resolve().parent
OUT = HERE / "h24_local_scale_residual_screen"
FROZEN = HERE / "h24_stitched_12h24h_validation.npz"
ALPHAS = (10., 100., 1000.)


def features(x, origins, calendar):
    n = len(origins)
    if x.shape[1] != 508:
        raise ValueError("Expected four lagged daily profiles and past weather")
    past_load = x[:, :288].reshape(n, 4, 24, 3)
    center = past_load.mean(axis=(1, 2))
    spread = np.maximum(past_load.std(axis=(1, 2)), .03)
    local_profile = ((past_load - center[:, None, None, :]) /
                     spread[:, None, None, :]).reshape(n, -1)
    known_future = np.stack([calendar[t:t + 24] for t in origins])
    result = np.concatenate((local_profile, x[:, 288:-4],
                             known_future.reshape(n, -1),
                             center, spread), axis=1).astype(np.float32)
    if not np.isfinite(result).all():
        raise ValueError("Non-finite local features")
    return result, spread[:, 0].astype(np.float32)


def strong_inner_reference(x, y, baseline, origins, scaled, dates):
    """Use the already fitted 80%-training strong model, not weak Ridge."""
    local_x, local_spread = compact.make_features(x)
    cal = weather.calendar_features(dates)
    past_arrays = weather.windows(scaled, cal, origins, False)
    parts = components(x, baseline, local_x, local_spread,
                       past_arrays, "inner")
    quantiles = np.quantile(scaled[:int(origins[0]), -3], [.5, .75])
    return scored(parts, (0., .3), y, baseline, origins, quantiles)


def signature(x, y, origins):
    digest = hashlib.sha256()
    for item in (x, y, origins):
        digest.update(np.ascontiguousarray(item).tobytes())
    return {"version": "h24_local_scale_residual_v1",
            "training_sha256": digest.hexdigest(),
            "alphas": list(ALPHAS), "history": 168, "horizon": 24,
            "train_end": TRAIN_END, "val_end": VAL_END}


def mae(actual, forecast, kw_scale):
    return float(np.abs(actual - forecast).mean() * kw_scale)


def main():
    if not FROZEN.is_file():
        raise FileNotFoundError("Frozen strong 24-hour validation forecast missing")
    (x_train, y_train, b_train, t_train,
     x_val, y_val, b_val, t_val, scale, scaled) = prepare_data()
    dates = pd.DatetimeIndex(pd.to_datetime(
        pd.read_csv(DATED_CSV, usecols=["DATE"], nrows=VAL_END)["DATE"],
        errors="raise"))
    calendar = weather.calendar_features(dates)
    cut = int(len(t_train) * .8)
    OUT.mkdir(exist_ok=True)
    expected = signature(x_train, y_train, t_train)
    sig_file = OUT / "signature.json"
    if sig_file.is_file():
        if json.loads(sig_file.read_text(encoding="utf-8")) != expected:
            raise RuntimeError("Stale data or settings in candidate output folder")
    else:
        sig_file.write_text(json.dumps(expected, indent=2), encoding="utf-8")
    print("Strong-baseline screen: first {} training origins fit, last {} "
          "origins holdout; no test rows.".format(cut, len(t_train) - cut),
          flush=True)

    x_fit, spread_fit = features(x_train[:cut], t_train[:cut], calendar)
    x_hold, spread_hold = features(x_train[cut:], t_train[cut:], calendar)
    target_fit = ((y_train[:cut, :, 0] - b_train[:cut, :, 0]) /
                  spread_fit[:, None])
    scaler = StandardScaler().fit(x_fit)
    fit_scaled = scaler.transform(x_fit)
    hold_scaled = scaler.transform(x_hold)

    print("Loading completed 80%-training weather-aided strong checkpoints...",
          flush=True)
    allowed, reference = strong_inner_reference(
        x_train[cut:], y_train[cut:], b_train[cut:], t_train[cut:],
        scaled, dates)
    truth = y_train[cut:][allowed, :, 0]
    middle = len(allowed) // 2
    print("Strong reference tail12: holdout A {:.2f}, B {:.2f}, full {:.2f}"
          .format(mae(truth[:middle, 12:], reference[:middle, 12:], scale[0]),
                  mae(truth[middle:, 12:], reference[middle:, 12:], scale[0]),
                  mae(truth[:, 12:], reference[:, 12:], scale[0])), flush=True)

    candidates = []
    for alpha in ALPHAS:
        model = Ridge(alpha=alpha, solver="lsqr")
        model.fit(fit_scaled, target_fit)
        output = (b_train[cut:, :, 0] +
                  model.predict(hold_scaled) * spread_hold[:, None])
        part = output[allowed, 12:]
        first = mae(truth[:middle, 12:], part[:middle], scale[0])
        second = mae(truth[middle:, 12:], part[middle:], scale[0])
        candidates.append((first, second, alpha))
        print("alpha {:6g}: candidate tail12 A {:.2f}, B {:.2f}, full {:.2f}"
              .format(alpha, first, second,
                      mae(truth[:, 12:], part, scale[0])), flush=True)
    _, second, selected_alpha = min(candidates, key=lambda row: row[0])
    baseline_first = mae(truth[:middle, 12:], reference[:middle, 12:], scale[0])
    baseline_second = mae(truth[middle:, 12:], reference[middle:, 12:], scale[0])
    selected_first = next(row[0] for row in candidates
                          if row[2] == selected_alpha)
    print("Training-only alpha selection: {}. Against SAME strong baseline: "
          "A gain {:+.2f}, B gain {:+.2f} kW".format(
              selected_alpha, baseline_first - selected_first,
              baseline_second - second), flush=True)
    if baseline_first - selected_first < 10. or baseline_second - second < 10.:
        print("Gate failed. Formal validation/test NOT scored. Do not run a "
              "full 24-hour extension of this candidate.", flush=True)
        return

    print("Gate passed. One full-training refit with locked alpha...", flush=True)
    all_x, all_spread = features(x_train, t_train, calendar)
    val_x, val_spread = features(x_val, t_val, calendar)
    full_scaler = StandardScaler().fit(all_x)
    full_model = Ridge(alpha=selected_alpha, solver="lsqr")
    full_target = ((y_train[:, :, 0] - b_train[:, :, 0]) /
                   all_spread[:, None])
    full_model.fit(full_scaler.transform(all_x), full_target)
    joblib.dump({"scaler": full_scaler, "ridge": full_model,
                 "selected_alpha": selected_alpha},
                str(OUT / "full_model.joblib"), compress=1)
    val_pred = (b_val[:, :, 0] +
                full_model.predict(full_scaler.transform(val_x)) *
                val_spread[:, None])
    with np.load(str(FROZEN), allow_pickle=False) as saved:
        origins = saved["origins"].astype(np.int64)
        actual = saved["actual_kw"].astype(np.float32)
        frozen = saved["stitched_kw"].astype(np.float32)
    pos = np.searchsorted(t_val, origins)
    if np.any(pos >= len(t_val)) or not np.array_equal(t_val[pos], origins):
        raise RuntimeError("Formal validation cohorts differ")
    kw_min = float(pd.read_csv(MAIN_CSV, usecols=["KW"],
                               nrows=TRAIN_END)["KW"].min())
    if not np.allclose(y_val[pos, :, 0] * scale[0] + kw_min, actual, atol=.2):
        raise RuntimeError("Formal validation KW labels differ")
    candidate = frozen.copy()
    candidate[:, 12:] = val_pred[pos, 12:] * scale[0] + kw_min
    print("Formal validation, {} identical origins:".format(len(origins)),
          flush=True)
    for label, prediction in (("Frozen", frozen), ("Local-scale residual", candidate)):
        errors = np.abs(prediction - actual)
        print("  {} KW MAE: full24 {:.2f}; tail12 {:.2f}".format(
            label, errors.mean(), errors[:, 12:].mean()), flush=True)
    np.savez_compressed(str(OUT / "validation_predictions.npz"),
                        origins=origins, actual_kw=actual, frozen_kw=frozen,
                        local_residual_kw=candidate)
    print("Validation only. Test rows were not loaded or scored.", flush=True)


if __name__ == "__main__":
    main()
