# -*- coding: utf-8 -*-
"""Resumable 24-hour weather-aided, locally normalized KW expert.

At forecast origin t, only observations through t-1 and known future
calendar features are inputs. Observed future weather is an auxiliary
TRAINING TARGET, never a forecast input. Hyperparameters and blending are
chosen on a chronological holdout inside the training period. The formal
validation period is evaluated afterward; test rows are never loaded.
"""

import copy
import hashlib
import json
import os
import random
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from run_mt_timemixer_h24_gap_safe import DATED_CSV, TRAIN_END, VAL_END
from run_h24_multiday_ridge_validation import prepare_data
from run_h24_ensemble_feedback_validation import (
    OUT as BASE_OUT, eligible_indices, feedback_prediction, kw_mae,
    predict_both,
)


HERE = Path(__file__).resolve().parent
OUT = HERE / "h24_weather_aided_localnorm_validation"
SEED, MAX_EPOCHS, PATIENCE, BATCH = 7, 100, 16, 256


def calendar_features(dates):
    hour = dates.hour.values
    weekday = dates.dayofweek.values
    day = dates.dayofyear.values
    return np.column_stack((
        np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24),
        np.sin(2 * np.pi * weekday / 7), np.cos(2 * np.pi * weekday / 7),
        np.sin(2 * np.pi * day / 365.25),
        np.cos(2 * np.pi * day / 365.25),
        (weekday >= 5).astype(np.float32),
    )).astype(np.float32)


def windows(scaled, cal, origins, training):
    recent = np.stack([scaled[t - 24:t] for t in origins]).astype(np.float32)
    history = np.stack([scaled[t - 168:t, -3:] for t in origins]).astype(np.float32)
    future_cal = np.stack([cal[t:t + 24] for t in origins]).astype(np.float32)
    truth = np.stack([scaled[t:t + 24, -3] for t in origins]).astype(np.float32)
    result = [recent, history, future_cal, truth]
    if training:
        future_weather = np.stack([scaled[t:t + 24, :6] for t in origins]).astype(np.float32)
        result.append(future_weather)
    return tuple(result)


class WeatherLocalKW(nn.Module):
    def __init__(self):
        super().__init__()
        self.recent = nn.GRU(12, 64, batch_first=True)
        self.long = nn.Sequential(nn.Linear(168 * 3, 64), nn.GELU(),
                                  nn.Linear(64, 64), nn.GELU())
        self.calendar = nn.Sequential(nn.Linear(24 * 7, 48), nn.GELU())
        self.weather = nn.Sequential(nn.Linear(64 + 48 + 24 * 6, 128),
                                      nn.GELU(), nn.Linear(128, 24 * 6))
        self.load = nn.Sequential(
            nn.Linear(64 + 64 + 48 + 24 * 6 + 24 * 3, 192),
            nn.GELU(), nn.Dropout(.10), nn.Linear(192, 24))
        nn.init.zeros_(self.load[-1].weight)
        nn.init.zeros_(self.load[-1].bias)

    def forward(self, recent, history, future_cal):
        batch = len(recent)
        center = history.mean(dim=1, keepdim=True)
        spread = history.std(dim=1, keepdim=True,
                             unbiased=False).clamp_min(.03)
        history_local = (history - center) / spread
        recent_local = recent.clone()
        recent_local[:, :, -3:] = (recent[:, :, -3:] - center) / spread
        _, state = self.recent(recent_local)
        short = state[-1]
        long = self.long(history_local.reshape(batch, -1))
        calendar = self.calendar(future_cal.reshape(batch, -1))
        past_weather = recent[:, :, :6]
        weather_change = self.weather(torch.cat((
            short, calendar, past_weather.reshape(batch, -1)), dim=1))
        weather_hat = past_weather + weather_change.reshape(batch, 24, 6)
        yesterday_local = recent_local[:, :, -3:]
        load_change = self.load(torch.cat((
            short, long, calendar, weather_hat.reshape(batch, -1),
            yesterday_local.reshape(batch, -1)), dim=1))
        prediction = (recent[:, :, -3] +
                      load_change * spread[:, 0, 0][:, None])
        return prediction, weather_hat


def set_seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(4)


def loader(arrays, batch, shuffle):
    data = TensorDataset(*(torch.from_numpy(x) for x in arrays))
    return DataLoader(data, batch_size=batch, shuffle=shuffle, num_workers=0)


def infer(model, arrays):
    model.eval()
    predictions = []
    with torch.no_grad():
        for recent, history, future_cal, _ in loader(arrays, 512, False):
            forecast, _ = model(recent, history, future_cal)
            predictions.append(forecast.numpy())
    return np.concatenate(predictions)


def train_epoch(model, optimizer, data):
    model.train()
    for recent, history, future_cal, truth, weather in data:
        optimizer.zero_grad()
        forecast, weather_hat = model(recent, history, future_cal)
        loss = (torch.mean(torch.abs(forecast - truth)) +
                .12 * torch.mean(torch.abs(weather_hat - weather)))
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()


def read_state(path):
    try:
        return torch.load(str(path), map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(str(path), map_location="cpu")


def save_state(path, state):
    temporary = path.with_suffix(".tmp")
    torch.save(state, str(temporary))
    os.replace(str(temporary), str(path))


def checkpoint(model, optimizer, next_epoch, **extra):
    state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
             "next_epoch": next_epoch, "torch_rng": torch.get_rng_state(),
             "numpy_rng": np.random.get_state(), "python_rng": random.getstate()}
    state.update(extra)
    return state


def restore(state):
    torch.set_rng_state(state["torch_rng"])
    np.random.set_state(state["numpy_rng"])
    random.setstate(state["python_rng"])


def fit_inner(train_arrays, holdout_arrays, scale):
    path = OUT / "inner_checkpoint.pt"
    set_seed()
    model = WeatherLocalKW()
    optimizer = torch.optim.AdamW(model.parameters(), lr=7e-4,
                                  weight_decay=2e-4)
    train_data = loader(train_arrays, BATCH, True)
    first, best, best_epoch, bad = 0, float("inf"), 0, 0
    best_state = copy.deepcopy(model.state_dict())
    if path.exists():
        state = read_state(path)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        first, best, best_epoch, bad = (state["next_epoch"], state["best"],
                                       state["best_epoch"], state["bad"])
        best_state = state["best_state"]
        restore(state)
        print("Resuming inner training at epoch {}".format(first), flush=True)
    for epoch in range(first, MAX_EPOCHS):
        if bad >= PATIENCE:
            break
        train_epoch(model, optimizer, train_data)
        prediction = infer(model, holdout_arrays)
        score = kw_mae(holdout_arrays[3], prediction, scale)
        if score < best - .01:
            best, best_epoch, bad = score, epoch + 1, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
        save_state(path, checkpoint(model, optimizer, epoch + 1,
                                    best=best, best_epoch=best_epoch,
                                    bad=bad, best_state=best_state))
        if epoch < 3 or (epoch + 1) % 10 == 0 or bad >= PATIENCE:
            print("inner epoch {:3d}: KW MAE {:.2f}; best {:.2f} at {}".format(
                epoch + 1, score, best, best_epoch), flush=True)
        if bad >= PATIENCE:
            break
    if best_epoch < 1:
        raise RuntimeError("No inner checkpoint selected")
    model.load_state_dict(best_state)
    return model, best_epoch


def fit_full(arrays, epochs):
    path = OUT / "full_checkpoint.pt"
    set_seed()
    model = WeatherLocalKW()
    optimizer = torch.optim.AdamW(model.parameters(), lr=7e-4,
                                  weight_decay=2e-4)
    full_data = loader(arrays, BATCH, True)
    first = 0
    if path.exists():
        state = read_state(path)
        if state["selected_epochs"] != epochs:
            raise RuntimeError("Cached full model used a different selected epoch")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        first = state["next_epoch"]
        restore(state)
        print("Resuming full training at epoch {}".format(first), flush=True)
    for epoch in range(first, epochs):
        train_epoch(model, optimizer, full_data)
        save_state(path, checkpoint(model, optimizer, epoch + 1,
                                    selected_epochs=epochs))
        if epoch < 3 or (epoch + 1) % 10 == 0 or epoch + 1 == epochs:
            print("full retrain {}/{}".format(epoch + 1, epochs), flush=True)
    return model


def main():
    if not (BASE_OUT / "inner_models.joblib").exists():
        raise FileNotFoundError("Run run_h24_ensemble_feedback_validation.py first")
    (x_train, y_train, b_train, t_train,
     x_val, y_val, b_val, t_val, scale, scaled) = prepare_data()
    raw_dates = pd.read_csv(DATED_CSV, usecols=["DATE"], nrows=VAL_END)
    dates = pd.DatetimeIndex(pd.to_datetime(raw_dates["DATE"], errors="raise"))
    cal = calendar_features(dates)
    train_arrays = windows(scaled, cal, t_train, True)
    val_arrays = windows(scaled, cal, t_val, False)
    cut = int(len(t_train) * .8)
    OUT.mkdir(exist_ok=True)
    digest = hashlib.sha256()
    digest.update(t_train.tobytes())
    digest.update(train_arrays[0].tobytes())
    digest.update(train_arrays[3].tobytes())
    expected = {"train_sha256": digest.hexdigest(), "seed": SEED,
                "history": 168, "forecast": 24, "max_epochs": MAX_EPOCHS}
    sig = OUT / "signature.json"
    if sig.exists():
        if json.loads(sig.read_text(encoding="utf-8")) != expected:
            raise RuntimeError("Input/settings changed; refusing stale checkpoint")
    else:
        sig.write_text(json.dumps(expected, indent=2), encoding="utf-8")
    inner_model, epoch = fit_inner(tuple(a[:cut] for a in train_arrays),
                                   tuple(a[cut:] for a in train_arrays[:4]),
                                   scale[0])
    weather_inner = infer(inner_model, tuple(a[cut:] for a in train_arrays[:4]))
    base_state = joblib.load(str(BASE_OUT / "inner_models.joblib"))
    ridge, tree = predict_both(base_state, x_train[cut:], b_train[cut:])
    old = .5 * ridge + .5 * tree
    inner_t = t_train[cut:]
    idx = eligible_indices(inner_t, int(inner_t[0]))
    q_inner = np.quantile(scaled[:int(inner_t[0]), -3], [.5, .75])
    best = (float("inf"), 0.0)
    for weight in (0., .1, .2, .3, .4, .5):
        blend = (1. - weight) * old + weight * weather_inner
        corrected = feedback_prediction(blend, y_train[cut:],
                                         b_train[cut:], idx, q_inner, .25)
        score = kw_mae(y_train[cut:][idx[0], :, 0], corrected, scale[0])
        print("inner weather-aided weight {:.2f}: KW MAE {:.2f}".format(
            weight, score), flush=True)
        if score < best[0]:
            best = (score, weight)
    print("Selected {} epochs and weight {:.2f} on training only".format(
        epoch, best[1]), flush=True)
    if best[1] == 0.0:
        print("No inner gain. Formal validation/test not scored.", flush=True)
        return
    full_model = fit_full(train_arrays, epoch)
    weather_val = infer(full_model, val_arrays)
    full_state = joblib.load(str(BASE_OUT / "full_models.joblib"))
    ridge_val, tree_val = predict_both(full_state, x_val, b_val)
    old_val = .5 * ridge_val + .5 * tree_val
    val_idx = eligible_indices(t_val, int(t_val[0]))
    q_full = np.quantile(scaled[:TRAIN_END, -3], [.5, .75])
    old_corr = feedback_prediction(old_val, y_val, b_val,
                                    val_idx, q_full, .25)
    blend_val = (1. - best[1]) * old_val + best[1] * weather_val
    candidate = feedback_prediction(blend_val, y_val, b_val,
                                     val_idx, q_full, .25)
    truth = y_val[val_idx[0], :, 0]
    print("Formal validation, {} identical origins:".format(len(val_idx[0])),
          flush=True)
    print("  Previous blend + feedback KW MAE {:.2f}".format(
        kw_mae(truth, old_corr, scale[0])), flush=True)
    print("  Weather-aided expert blend KW MAE {:.2f}".format(
        kw_mae(truth, candidate, scale[0])), flush=True)
    result = OUT / "validation_predictions.npz"
    np.savez_compressed(str(result), origins=t_val[val_idx[0]],
                        actual_kw=truth.astype(np.float32),
                        reference_kw=old_corr.astype(np.float32),
                        candidate_kw=candidate.astype(np.float32),
                        kw_scale=np.array([scale[0]], np.float32),
                        weather_weight=np.array([best[1]], np.float32))
    print("Saved: {}".format(result), flush=True)
    print("Validation only. No test rows loaded or scored.", flush=True)


if __name__ == "__main__":
    main()
