# -*- coding: utf-8 -*-
"""Train-period selection of three already-fitted 24-hour KW expert families.

Families: multiday Ridge/tree, three-seed locally normalized neural forecast,
and calendar-enriched Ridge/tree. Only training-period holdout labels select
nonnegative mixing weights. Formal validation is scored afterward. Test rows
are never loaded. All component checkpoints must already be available.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from run_mt_timemixer_h24_gap_safe import DATED_CSV, VAL_END, TRAIN_END
from run_h24_multiday_ridge_validation import prepare_data
from run_h24_ensemble_feedback_validation import (
    OUT as BASE_OUT, eligible_indices, feedback_prediction, kw_mae,
    predict_both,
)
from run_h24_calendar_enriched_validation import append_features
import run_h24_localnorm_expert_validation as neural


HERE = Path(__file__).resolve().parent
CALENDAR_OUT = HERE / "h24_calendar_enriched_validation"
SEEDS = (7, 42, 2024)


def neural_folder(seed):
    return HERE / ("h24_localnorm_expert_validation" if seed == 7 else
                   "h24_localnorm_expert_seed{}".format(seed))


def neural_forecast(features, baseline, spread, stage):
    predictions = []
    for seed in SEEDS:
        state = neural.load_state(neural_folder(seed) /
                                  ("inner_checkpoint.pt" if stage == "inner"
                                   else "full_checkpoint.pt"))
        model = neural.LocalNormExpert(features.shape[1])
        model.load_state_dict(state["best_state"] if stage == "inner"
                              else state["model"])
        predictions.append(neural.predict(model, features, baseline, spread))
    return np.mean(np.stack(predictions, axis=0), axis=0)


def ingredients(x, base, t, dates, stage, f_neural, s_neural):
    root = BASE_OUT / ("inner_models.joblib" if stage == "inner"
                       else "full_models.joblib")
    ordinary = joblib.load(str(root))
    ridge, tree = predict_both(ordinary, x, base)
    plain = 0.5 * ridge + 0.5 * tree
    calendar_model = joblib.load(str(CALENDAR_OUT /
                                      ("inner_models.joblib" if stage == "inner"
                                       else "full_models.joblib")))
    cal_x = append_features(x, t, dates)
    cal_ridge, cal_tree = predict_both(calendar_model, cal_x, base)
    calendar = 0.75 * cal_ridge + 0.25 * cal_tree
    local = neural_forecast(f_neural, base, s_neural, stage)
    return plain, local, calendar


def corrected(parts, weights, actual, base, origins, q):
    plain, local, calendar = parts
    neural_weight, calendar_weight = weights
    forecast = ((1.0 - neural_weight - calendar_weight) * plain +
                neural_weight * local + calendar_weight * calendar)
    idx = eligible_indices(origins, int(origins[0]))
    output = feedback_prediction(forecast, actual, base, idx, q, 0.25)
    return idx[0], output


def main():
    (x_train, y_train, b_train, t_train,
     x_val, y_val, b_val, t_val, scale, scaled) = prepare_data()
    dates = pd.DatetimeIndex(pd.to_datetime(
        pd.read_csv(DATED_CSV, usecols=["DATE"], nrows=VAL_END)["DATE"],
        errors="raise"))
    f_train, s_train = neural.make_features(x_train)
    f_val, s_val = neural.make_features(x_val)
    cut = int(len(t_train) * 0.8)
    inner_t = t_train[cut:]
    inner_parts = ingredients(x_train[cut:], b_train[cut:], inner_t,
                              dates, "inner", f_train[cut:], s_train[cut:])
    q_inner = np.quantile(scaled[:int(inner_t[0]), -3], [0.5, 0.75])
    best = (float("inf"), None)
    for nw in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5):
        for cw in (0.0, 0.1, 0.2, 0.3, 0.4):
            if nw + cw > 0.8:
                continue
            i, forecast = corrected(inner_parts, (nw, cw), y_train[cut:],
                                    b_train[cut:], inner_t, q_inner)
            score = kw_mae(y_train[cut:][i, :, 0], forecast, scale[0])
            if score < best[0]:
                best = (score, (nw, cw))
    print("Training-period selection: KW MAE {:.2f}; neural {:.2f}; "
          "calendar {:.2f}".format(best[0], *best[1]), flush=True)
    full_parts = ingredients(x_val, b_val, t_val, dates, "full", f_val, s_val)
    q_full = np.quantile(scaled[:TRAIN_END, -3], [0.5, 0.75])
    i, selected = corrected(full_parts, best[1], y_val, b_val, t_val, q_full)
    _, reference = corrected(full_parts, (0.25, 0.0), y_val, b_val,
                             t_val, q_full)
    actual = y_val[i, :, 0]
    print("Formal validation, identical {} origins:".format(len(i)), flush=True)
    print("  Existing neural-ensemble recipe: KW MAE {:.2f}".format(
        kw_mae(actual, reference, scale[0])), flush=True)
    print("  Training-selected three-family recipe: KW MAE {:.2f}".format(
        kw_mae(actual, selected, scale[0])), flush=True)
    path = HERE / "h24_multi_expert_selection_validation.npz"
    np.savez_compressed(str(path), origins=t_val[i],
                        actual_kw=actual.astype(np.float32),
                        reference_kw=reference.astype(np.float32),
                        candidate_kw=selected.astype(np.float32),
                        kw_scale=np.array([scale[0]], np.float32),
                        neural_weight=np.array([best[1][0]], np.float32),
                        calendar_weight=np.array([best[1][1]], np.float32))
    print("Saved: {}".format(path), flush=True)
    print("Validation only. No test rows loaded or scored.", flush=True)


if __name__ == "__main__":
    main()
