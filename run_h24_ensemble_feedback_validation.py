# -*- coding: utf-8 -*-
"""24-hour adaptation of the earlier 12-hour KW ensemble; validation only.

The earlier 608.66 result was for 12 hours and its fitted networks cannot
forecast 24 hours. This script retrains two 24-hour experts (multiday Ridge
and nonlinear ExtraTrees), chooses their blend and a causal error-feedback
strength on a chronological training-period holdout, and then evaluates the
frozen recipe on the formal validation period. No test rows are loaded.

Run in the existing PyCharm oldcode interpreter. Completed model stages are
cached; rerunning resumes from the most recent completed stage. Tree fitting
itself cannot resume halfway through a single fit.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from run_h24_multiday_ridge_validation import (
    HORIZON, TRAIN_END, VAL_END, prepare_data,
)


HERE = Path(__file__).resolve().parent
OUT = HERE / "h24_ensemble_feedback_validation"
BLENDS = (0.0, 0.25, 0.5, 0.75, 1.0)
FEEDBACK = (0.0, 0.25, 0.5, 0.75)


def make_expert():
    return ExtraTreesRegressor(
        n_estimators=96, max_depth=18, min_samples_leaf=8,
        max_features=0.5, random_state=7, n_jobs=4,
    )


def kw_mae(actual, predicted, kw_scale):
    return float(np.abs(actual - predicted).mean() * kw_scale)


def signature(x_train, y_train, t_train):
    digest = hashlib.sha256()
    for array in (x_train, y_train, t_train):
        digest.update(np.ascontiguousarray(array).tobytes())
    return {
        "sha256_training_windows": digest.hexdigest(),
        "horizon": HORIZON, "train_end": TRAIN_END, "val_end": VAL_END,
        "expert": "ExtraTrees_96_depth18_leaf8_features0.5_seed7",
        "ridge_alpha": 10.0, "inner_fraction": 0.8,
        "blends": list(BLENDS), "feedback": list(FEEDBACK),
    }


def write_json_atomic(path, value):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2)
    os.replace(str(temporary), str(path))


def save_joblib_atomic(path, value):
    temporary = path.with_suffix(".tmp")
    joblib.dump(value, str(temporary), compress=1)
    os.replace(str(temporary), str(path))


def fit_or_load(path, x_fit, y_fit, b_fit):
    if path.exists():
        print("Reusing completed stage: {}".format(path.name), flush=True)
        return joblib.load(str(path))
    print("Training {} on {} origins...".format(path.name, len(x_fit)), flush=True)
    residual = y_fit - b_fit
    scaler = StandardScaler().fit(x_fit)
    ridge = Ridge(alpha=10.0, solver="lsqr")
    ridge.fit(scaler.transform(x_fit), residual.reshape(len(x_fit), -1))
    expert = make_expert()
    expert.fit(x_fit, residual[:, :, 0])
    state = {"scaler": scaler, "ridge": ridge, "expert": expert}
    save_joblib_atomic(path, state)
    return state


def predict_both(state, x, base):
    ridge = base + state["ridge"].predict(
        state["scaler"].transform(x)).reshape(-1, HORIZON, 3)
    expert_kw = base[:, :, 0] + state["expert"].predict(x)
    return ridge[:, :, 0], expert_kw


def eligible_indices(origins, first_allowed):
    """Require older forecasts to come from the same held-out period."""
    lookup = {int(t): i for i, t in enumerate(origins)}
    current, previous_12, previous_24 = [], [], []
    for i, t in enumerate(origins):
        if t < first_allowed + 24:
            continue
        j12 = lookup.get(int(t) - 12)
        j24 = lookup.get(int(t) - 24)
        if j12 is not None and j24 is not None:
            current.append(i)
            previous_12.append(j12)
            previous_24.append(j24)
    if not current:
        raise RuntimeError("No contiguous origins permit causal feedback")
    return tuple(np.asarray(part, dtype=np.int64)
                 for part in (current, previous_12, previous_24))


def feedback_prediction(blended, truth, base, indices, quantiles, strength):
    """At origin t, use only observed errors from horizons ending by t-1."""
    current, previous_12, previous_24 = indices
    q50, q75 = quantiles
    recent_level = base[current, :, 0].mean(axis=1)
    taper = np.clip((q75 - recent_level) / max(q75 - q50, 1e-6), 0, 1)
    # Forecast made at t-12: only its first 12 target hours are now known.
    prior_12 = (truth[previous_12, :12, 0] -
                blended[previous_12, :12]).mean(axis=1)
    # Forecast made at t-24: all 24 target hours are now known.
    prior_24 = (truth[previous_24, :, 0] -
                blended[previous_24]).mean(axis=1)
    drift = 0.75 * prior_12 + 0.25 * prior_24
    return blended[current] + strength * taper[:, None] * drift[:, None]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-only", action="store_true",
                        help="Validate data/window logic without fitting models")
    args = parser.parse_args()
    (x_train, y_train, b_train, t_train,
     x_val, y_val, b_val, t_val, scale, scaled) = prepare_data()
    if HORIZON != 24 or y_train.shape[1:] != (24, 3):
        raise RuntimeError("Expected a genuine 24-hour, three-target problem")
    cut = int(len(t_train) * 0.8)
    inner_t = t_train[cut:]
    inner_indices = eligible_indices(inner_t, int(inner_t[0]))
    val_indices = eligible_indices(t_val, int(t_val[0]))
    print("24-hour horizon, 168-hour history; train {} / inner holdout {} / "
          "formal validation {} origins".format(cut, len(inner_t), len(t_val)),
          flush=True)
    print("Causal feedback cohorts: inner {}, validation {}; test not loaded".format(
        len(inner_indices[0]), len(val_indices[0])), flush=True)
    if args.check_only:
        print("Integrity check passed. No models trained; no test rows loaded.",
              flush=True)
        return

    OUT.mkdir(exist_ok=True)
    expected = signature(x_train, y_train, t_train)
    signature_file = OUT / "run_signature.json"
    if signature_file.exists():
        if json.loads(signature_file.read_text(encoding="utf-8")) != expected:
            raise RuntimeError("Data or configuration changed; cached stages are unsafe")
    else:
        write_json_atomic(signature_file, expected)

    inner_state = fit_or_load(OUT / "inner_models.joblib",
                              x_train[:cut], y_train[:cut], b_train[:cut])
    inner_ridge, inner_expert = predict_both(
        inner_state, x_train[cut:], b_train[cut:])
    q_inner = np.quantile(scaled[:int(inner_t[0]), -3], [0.5, 0.75])
    best = (float("inf"), 0.0, 0.0)
    i = inner_indices[0]
    for blend in BLENDS:
        combined = (1.0 - blend) * inner_ridge + blend * inner_expert
        for strength in FEEDBACK:
            corrected = feedback_prediction(
                combined, y_train[cut:], b_train[cut:], inner_indices,
                q_inner, strength)
            score = kw_mae(y_train[cut:][i, :, 0], corrected, scale[0])
            if score < best[0]:
                best = (score, blend, strength)
    print("Training-period selection: blend {:.2f}, feedback {:.2f}, "
          "KW MAE {:.2f}".format(best[1], best[2], best[0]), flush=True)

    full_state = fit_or_load(OUT / "full_models.joblib",
                             x_train, y_train, b_train)
    val_ridge, val_expert = predict_both(full_state, x_val, b_val)
    blended = (1.0 - best[1]) * val_ridge + best[1] * val_expert
    q_full = np.quantile(scaled[:TRAIN_END, -3], [0.5, 0.75])
    corrected = feedback_prediction(
        blended, y_val, b_val, val_indices, q_full, best[2])
    v = val_indices[0]
    true_kw = y_val[v, :, 0]
    print("Formal validation, identical causal-feedback cohort:", flush=True)
    print("  Ridge KW MAE {:.2f}".format(
        kw_mae(true_kw, val_ridge[v], scale[0])), flush=True)
    print("  Tree KW MAE {:.2f}".format(
        kw_mae(true_kw, val_expert[v], scale[0])), flush=True)
    print("  Selected blend KW MAE {:.2f}".format(
        kw_mae(true_kw, blended[v], scale[0])), flush=True)
    print("  Selected blend + causal feedback KW MAE {:.2f}".format(
        kw_mae(true_kw, corrected, scale[0])), flush=True)

    result = OUT / "formal_validation_predictions.npz"
    np.savez_compressed(str(result), origins=t_val[v],
                        actual_kw=true_kw.astype(np.float32),
                        ridge_kw=val_ridge[v].astype(np.float32),
                        tree_kw=val_expert[v].astype(np.float32),
                        blend_kw=blended[v].astype(np.float32),
                        feedback_kw=corrected.astype(np.float32),
                        kw_scale=np.array([scale[0]], np.float32),
                        selected_blend=np.array([best[1]], np.float32),
                        selected_feedback=np.array([best[2]], np.float32))
    print("Saved: {}".format(result), flush=True)
    print("Validation only. This is an exploratory 24-hour adaptation, not "
          "the 12-hour 608.66 model. No test rows were loaded or scored.",
          flush=True)


if __name__ == "__main__":
    main()
