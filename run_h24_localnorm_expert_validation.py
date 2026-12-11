# -*- coding: utf-8 -*-
"""Resumable 24-hour local-normalization expert; validation only.

Past 168-hour load information is represented by the same four aligned
24-hour lags as the other 24-hour models. The load lags are normalized at
each forecast origin; a compact neural expert learns a correction to the
previous day's 24-hour load. A training-period holdout selects the epoch
and blend with the existing Ridge/tree ensemble. The test period is never
loaded. This is a 24-hour adaptation, not reuse of 12-hour weights.
"""

import copy
import hashlib
import json
import os
import random
from pathlib import Path

import joblib
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from run_h24_multiday_ridge_validation import TRAIN_END, prepare_data
from run_h24_ensemble_feedback_validation import (
    OUT as BASE_OUT, eligible_indices, feedback_prediction, kw_mae,
    predict_both,
)


HERE = Path(__file__).resolve().parent
OUT = HERE / "h24_localnorm_expert_validation"
SEED = 7
MAX_EPOCHS = 100
PATIENCE = 14
BATCH_SIZE = 256


class LocalNormExpert(nn.Module):
    def __init__(self, n_features):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(n_features, 256), nn.GELU(), nn.Dropout(0.08),
            nn.Linear(256, 128), nn.GELU(), nn.Dropout(0.08),
            nn.Linear(128, 24),
        )
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def forward(self, features):
        return self.network(features)


def make_features(x):
    # Layout from run_h24_multiday_ridge_validation: four 24x3 load lags,
    # then 24x9 observed past exogenous variables, then four calendar values.
    if x.shape[1] != 508:
        raise RuntimeError("Unexpected feature layout: {}".format(x.shape))
    loads = x[:, :288].reshape(-1, 4, 24, 3)
    center = loads.mean(axis=(1, 2), keepdims=True)
    spread = np.maximum(loads.std(axis=(1, 2), keepdims=True), 0.03)
    local = ((loads - center) / spread).reshape(len(x), -1)
    # Preserve absolute context as well as per-origin normalized shape.
    context = np.concatenate((center.reshape(len(x), 3),
                              spread.reshape(len(x), 3)), axis=1)
    features = np.concatenate((local, x[:, 288:], context), axis=1)
    return features.astype(np.float32), spread[:, 0, 0, 0].astype(np.float32)


def predict(model, features, baseline, spread):
    model.eval()
    output = []
    with torch.no_grad():
        for batch in torch.from_numpy(features).split(1024):
            output.append(model(batch).numpy())
    residual = np.concatenate(output)
    return baseline[:, :, 0] + residual * spread[:, None]


def set_seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(4)


def load_state(path):
    try:
        return torch.load(str(path), map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(str(path), map_location="cpu")


def save_state(path, state):
    temporary = path.with_suffix(".tmp")
    torch.save(state, str(temporary))
    os.replace(str(temporary), str(path))


def one_epoch(model, optimizer, loader):
    model.train()
    for features, base_kw, spread, truth in loader:
        optimizer.zero_grad()
        prediction = base_kw + model(features) * spread[:, None]
        loss = torch.mean(torch.abs(prediction - truth))
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()


def make_loader(features, base, spread, truth, shuffle):
    data = TensorDataset(torch.from_numpy(features),
                         torch.from_numpy(base[:, :, 0].astype(np.float32)),
                         torch.from_numpy(spread),
                         torch.from_numpy(truth[:, :, 0].astype(np.float32)))
    return DataLoader(data, batch_size=BATCH_SIZE, shuffle=shuffle,
                      num_workers=0)


def restore_rng(state):
    torch.set_rng_state(state["torch_rng"])
    np.random.set_state(state["numpy_rng"])
    random.setstate(state["python_rng"])


def state_to_save(model, optimizer, next_epoch, **extra):
    state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
             "next_epoch": next_epoch, "torch_rng": torch.get_rng_state(),
             "numpy_rng": np.random.get_state(), "python_rng": random.getstate()}
    state.update(extra)
    return state


def train_inner(features, base, spread, truth, cut, scale):
    path = OUT / "inner_checkpoint.pt"
    set_seed()
    model = LocalNormExpert(features.shape[1])
    optimizer = torch.optim.AdamW(model.parameters(), lr=7e-4,
                                  weight_decay=2e-4)
    loader = make_loader(features[:cut], base[:cut], spread[:cut],
                         truth[:cut], True)
    first, best, best_epoch, bad = 0, float("inf"), 0, 0
    best_state = copy.deepcopy(model.state_dict())
    if path.exists():
        state = load_state(path)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        first, best, best_epoch, bad = (state["next_epoch"], state["best"],
                                       state["best_epoch"], state["bad"])
        best_state = state["best_state"]
        restore_rng(state)
        print("Resuming inner training at epoch {}".format(first), flush=True)
    for epoch in range(first, MAX_EPOCHS):
        if bad >= PATIENCE:
            break
        one_epoch(model, optimizer, loader)
        val_prediction = predict(model, features[cut:], base[cut:], spread[cut:])
        score = kw_mae(truth[cut:, :, 0], val_prediction, scale)
        if score < best - 0.01:
            best, best_epoch, bad = score, epoch + 1, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
        save_state(path, state_to_save(
            model, optimizer, epoch + 1, best=best, best_epoch=best_epoch,
            bad=bad, best_state=best_state))
        if epoch < 3 or (epoch + 1) % 10 == 0 or bad >= PATIENCE:
            print("inner epoch {:3d}: KW MAE {:.2f}; best {:.2f} at {}".format(
                epoch + 1, score, best, best_epoch), flush=True)
        if bad >= PATIENCE:
            break
    if best_epoch < 1:
        raise RuntimeError("No inner epoch selected")
    model.load_state_dict(best_state)
    return model, best_epoch


def train_full(features, base, spread, truth, epochs):
    path = OUT / "full_checkpoint.pt"
    set_seed()
    model = LocalNormExpert(features.shape[1])
    optimizer = torch.optim.AdamW(model.parameters(), lr=7e-4,
                                  weight_decay=2e-4)
    loader = make_loader(features, base, spread, truth, True)
    first = 0
    if path.exists():
        state = load_state(path)
        if state["selected_epochs"] != epochs:
            raise RuntimeError("Cached full fit used a different inner-selected epoch")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        first = state["next_epoch"]
        restore_rng(state)
        print("Resuming full training at epoch {}".format(first), flush=True)
    for epoch in range(first, epochs):
        one_epoch(model, optimizer, loader)
        save_state(path, state_to_save(
            model, optimizer, epoch + 1, selected_epochs=epochs))
        if epoch < 3 or (epoch + 1) % 10 == 0 or epoch + 1 == epochs:
            print("full retrain {}/{}".format(epoch + 1, epochs), flush=True)
    return model


def main():
    if not (BASE_OUT / "inner_models.joblib").exists():
        raise FileNotFoundError("Run run_h24_ensemble_feedback_validation.py first")
    (x_train, y_train, b_train, t_train,
     x_val, y_val, b_val, t_val, scale, scaled) = prepare_data()
    f_train, s_train = make_features(x_train)
    f_val, s_val = make_features(x_val)
    cut = int(len(t_train) * 0.8)
    OUT.mkdir(exist_ok=True)
    digest = hashlib.sha256()
    digest.update(x_train.tobytes())
    digest.update(y_train.tobytes())
    expected = {"training_sha256": digest.hexdigest(), "seed": SEED,
                "history": 168, "horizon": 24, "max_epochs": MAX_EPOCHS}
    sig = OUT / "signature.json"
    if sig.exists():
        if json.loads(sig.read_text(encoding="utf-8")) != expected:
            raise RuntimeError("Data/settings changed; refusing stale checkpoint")
    else:
        sig.write_text(json.dumps(expected, indent=2), encoding="utf-8")

    inner_model, selected_epoch = train_inner(
        f_train, b_train, s_train, y_train, cut, scale[0])
    neural_inner = predict(inner_model, f_train[cut:], b_train[cut:],
                           s_train[cut:])
    base_state = joblib.load(str(BASE_OUT / "inner_models.joblib"))
    ridge, tree = predict_both(base_state, x_train[cut:], b_train[cut:])
    base_inner = 0.5 * ridge + 0.5 * tree
    inner_origins = t_train[cut:]
    indices = eligible_indices(inner_origins, int(inner_origins[0]))
    q_inner = np.quantile(scaled[:int(inner_origins[0]), -3], [0.5, 0.75])
    best = (float("inf"), 0.0)
    for neural_weight in (0.0, 0.25, 0.5, 0.75, 1.0):
        combined = ((1.0 - neural_weight) * base_inner +
                    neural_weight * neural_inner)
        corrected = feedback_prediction(
            combined, y_train[cut:], b_train[cut:], indices, q_inner, 0.25)
        score = kw_mae(y_train[cut:][indices[0], :, 0], corrected, scale[0])
        print("inner ensemble neural weight {:.2f}: KW MAE {:.2f}".format(
            neural_weight, score), flush=True)
        if score < best[0]:
            best = (score, neural_weight)
    print("Selected {} epochs and neural blend {:.2f} on training only".format(
        selected_epoch, best[1]), flush=True)
    if best[1] == 0.0:
        print("Neural expert did not help on the training-period holdout. "
              "No formal validation or test labels scored.", flush=True)
        return

    full_model = train_full(f_train, b_train, s_train, y_train, selected_epoch)
    neural_val = predict(full_model, f_val, b_val, s_val)
    full_state = joblib.load(str(BASE_OUT / "full_models.joblib"))
    ridge_val, tree_val = predict_both(full_state, x_val, b_val)
    base_val = 0.5 * ridge_val + 0.5 * tree_val
    idx = eligible_indices(t_val, int(t_val[0]))
    q_full = np.quantile(scaled[:TRAIN_END, -3], [0.5, 0.75])
    reference = feedback_prediction(
        base_val, y_val, b_val, idx, q_full, 0.25)
    combined_val = (1.0 - best[1]) * base_val + best[1] * neural_val
    candidate = feedback_prediction(
        combined_val, y_val, b_val, idx, q_full, 0.25)
    truth = y_val[idx[0], :, 0]
    print("Formal validation, same {} origins:".format(len(idx[0])), flush=True)
    print("  Previous ensemble: KW MAE {:.2f}".format(
        kw_mae(truth, reference, scale[0])), flush=True)
    print("  Plus local-normalized neural expert: KW MAE {:.2f}".format(
        kw_mae(truth, candidate, scale[0])), flush=True)
    np.savez_compressed(str(OUT / "validation_predictions.npz"),
                        origins=t_val[idx[0]], actual_kw=truth.astype(np.float32),
                        reference_kw=reference.astype(np.float32),
                        candidate_kw=candidate.astype(np.float32),
                        kw_scale=np.array([scale[0]], np.float32),
                        neural_blend=np.array([best[1]], np.float32))
    print("Validation only. No test rows loaded or scored.", flush=True)


if __name__ == "__main__":
    main()
