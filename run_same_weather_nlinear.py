# -*- coding: utf-8 -*-
"""Matched-input ASU validation: paper model versus NLinear + archived GFS.

The baseline receives the same 168-hour measured history and the same
forecast-time temperature/solar features used by the manuscript model. Both
use every weather-complete training origin and identical validation origins.
An inner chronological slice of TRAINING ONLY selects the neural epoch;
the selected number of epochs is then refitted on the entire training cohort.

This is a descriptive comparison on the already explored ASU validation set,
not an independent test. Forecast publication timestamps remain unaudited.
"""
from __future__ import print_function

import argparse
import hashlib
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import run_paper_multihorizon_batch as batch
import run_paper_four_horizon_ablation_20261024 as ab


HERE = Path(__file__).resolve().parent
OUT = HERE / "same_weather_nlinear_validation"
VERSION = "matched-weather-nlinear-v1"
HORIZONS = (24, 48, 72, 96)
SEEDS = (42, 2024, 7)


class WeatherNLinear(nn.Module):
    """Channel-independent NLinear plus a shared per-hour weather correction."""

    def __init__(self, horizon):
        super(WeatherNLinear, self).__init__()
        self.history = nn.Linear(168, horizon)
        self.weather = nn.Linear(8, 3)

    def forward(self, history, future):
        last = history[:, -1:, :].detach()
        nlinear = self.history((history - last).transpose(1, 2))
        nlinear = nlinear.transpose(1, 2)[:, :, -3:] + last[:, :, -3:]
        return nlinear + self.weather(future)


def weather_by_hour(full_features, horizon):
    """Undo the manuscript's [8 x 24] column layout for each lead-day."""
    extra = full_features[:, ab.HIST:]
    expected = (len(extra), 8 * horizon)
    if extra.shape != expected:
        raise ValueError("Future feature shape {} != {}".format(extra.shape, expected))
    return (extra.reshape(len(extra), horizon // 24, 8, 24)
            .transpose(0, 1, 3, 2).reshape(len(extra), horizon, 8)
            .astype(np.float32))


def cohort(data, frame, weather, horizon):
    val_origin, truth, main, _, weight = ab.load_reference(data, horizon)
    fit_origin = batch.origins(data, horizon, "train")
    low, span = ab.temperature_scale(frame, data)
    fit_pieces = ab.weather_blocks(fit_origin, weather, horizon, low, span)
    val_pieces = ab.weather_blocks(val_origin, weather, horizon, low, span)
    mask = np.logical_and.reduce([np.isfinite(x).all(axis=1) for x in fit_pieces])
    if not all(np.isfinite(x).all() for x in val_pieces):
        raise ValueError("Reference validation cohort has missing weather")
    fit_origin = fit_origin[mask]
    fit_pieces = [x[mask] for x in fit_pieces]
    fit = batch.windows(data, fit_origin, horizon, need_sequence=True)
    val = batch.windows(data, val_origin, horizon, need_sequence=True)
    fit_hist = ab.causal_24h_lag_features(data, fit_origin)
    val_hist = ab.causal_24h_lag_features(data, val_origin)
    fit_full = ab.lead_features(fit_hist, fit_pieces, data["dates"], fit_origin, low, span)
    val_full = ab.lead_features(val_hist, val_pieces, data["dates"], val_origin, low, span)
    if not np.allclose(val["truth"], truth, atol=1e-6):
        raise ValueError("Saved and current targets differ")
    expected_fit = 14890 - (horizon - 24) * 2
    expected_val = 4548 - (horizon - 24) * 2
    if len(fit_origin) != expected_fit or len(val_origin) != expected_val:
        raise ValueError("Unexpected matched cohort H{}: train {}, val {}".format(
            horizon, len(fit_origin), len(val_origin)))
    return {"fit_origin": fit_origin, "val_origin": val_origin,
            "fit_history": fit["sequence"], "val_history": val["sequence"],
            "fit_future": weather_by_hour(fit_full, horizon),
            "val_future": weather_by_hour(val_full, horizon),
            "fit_truth": fit["truth"], "val_truth": truth,
            "main": main, "frozen_lambda": weight}


def predict(model, history, future):
    model.eval()
    pieces = []
    with torch.no_grad():
        for i in range(0, len(history), 256):
            value = model(torch.from_numpy(history[i:i + 256]),
                          torch.from_numpy(future[i:i + 256]))
            pieces.append(value.numpy())
    return np.concatenate(pieces, axis=0).astype(np.float32)


def train_epochs(history, future, truth, horizon, seed, epochs):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = WeatherNLinear(horizon)
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-4, weight_decay=1e-4)
    loader = DataLoader(TensorDataset(torch.from_numpy(history),
                                      torch.from_numpy(future),
                                      torch.from_numpy(truth)),
                        batch_size=64, shuffle=True)
    for _ in range(epochs):
        model.train()
        for x, z, y in loader:
            output = model(x, z)
            loss = torch.mean((output - y) ** 2)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss")
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
    return model


def choose_epoch(c, horizon, seed, max_epochs, patience):
    """Purged chronological inner split; no ASU validation label is used."""
    origins = c["fit_origin"]
    boundary = int(len(origins) * .8)
    inner_origin = origins[boundary:]
    fit_index = np.flatnonzero(origins + horizon <= inner_origin[0])
    inner_index = np.arange(boundary, len(origins))
    if len(fit_index) < 100 or len(inner_index) < 100:
        raise ValueError("Insufficient purged inner training split")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = WeatherNLinear(horizon)
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-4, weight_decay=1e-4)
    loader = DataLoader(TensorDataset(
        torch.from_numpy(c["fit_history"][fit_index]),
        torch.from_numpy(c["fit_future"][fit_index]),
        torch.from_numpy(c["fit_truth"][fit_index])),
        batch_size=64, shuffle=True)
    best_loss, best_epoch, bad = float("inf"), 0, 0
    for epoch in range(1, max_epochs + 1):
        model.train()
        for x, z, y in loader:
            output = model(x, z)
            loss = torch.mean((output - y) ** 2)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite inner training loss")
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        estimate = predict(model, c["fit_history"][inner_index],
                           c["fit_future"][inner_index])
        inner_loss = float(np.mean(np.abs(estimate - c["fit_truth"][inner_index])))
        if inner_loss < best_loss - 1e-6:
            best_loss, best_epoch, bad = inner_loss, epoch, 0
        else:
            bad += 1
        if epoch <= 3 or epoch % 10 == 0 or bad >= patience:
            print("  seed {} inner epoch {} MAE {:.6f}, best {}".format(
                seed, epoch, inner_loss, best_epoch), flush=True)
        if bad >= patience:
            break
    return best_epoch, len(fit_index), len(inner_index)


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(str(temp), str(path))


def run_one(data, frame, weather, horizon, args):
    c = cohort(data, frame, weather, horizon)
    print("H{}: {} matched training / {} matched validation origins".format(
        horizon, len(c["fit_origin"]), len(c["val_origin"])), flush=True)
    if args.check_only:
        with torch.no_grad():
            sample = WeatherNLinear(horizon)(
                torch.from_numpy(c["fit_history"][:2]),
                torch.from_numpy(c["fit_future"][:2]))
        if tuple(sample.shape) != (2, horizon, 3):
            raise ValueError("NLinear forward shape is wrong")
        return
    directory = OUT / "h{}".format(horizon)
    directory.mkdir(parents=True, exist_ok=True)
    source = {"csv_sha256": data["input_sha256"],
              "dated_sha256": data["dated_sha256"],
              "train_origin_sha256": hashlib.sha256(c["fit_origin"].tobytes()).hexdigest(),
              "validation_origin_sha256": hashlib.sha256(c["val_origin"].tobytes()).hexdigest()}
    results = {}
    for seed in args.seeds:
        target = directory / "seed_{}.npz".format(seed)
        report = directory / "seed_{}.json".format(seed)
        if target.exists() or report.exists():
            if not target.exists() or not report.exists():
                raise ValueError("Incomplete cached seed {}; remove or repair it".format(seed))
            saved = json.loads(report.read_text(encoding="utf-8"))
            if saved.get("version") != VERSION or saved.get("source") != source or (
                    saved.get("max_epochs") != args.max_epochs or
                    saved.get("patience") != args.patience):
                raise ValueError("Incompatible cached seed {}".format(seed))
            with np.load(str(target), allow_pickle=False) as z:
                if not np.array_equal(z["origins"], c["val_origin"]) or not np.allclose(
                        z["actual"], c["val_truth"], atol=1e-6):
                    raise ValueError("Cached prediction cohort differs")
            results[seed] = saved
            print("  seed {} resumed".format(seed), flush=True)
            continue
        selected, inner_fit_n, inner_val_n = choose_epoch(
            c, horizon, seed, args.max_epochs, args.patience)
        model = train_epochs(c["fit_history"], c["fit_future"],
                             c["fit_truth"], horizon, seed, selected)
        prediction = predict(model, c["val_history"], c["val_future"])
        if prediction.shape != c["val_truth"].shape or not np.isfinite(prediction).all():
            raise ValueError("Invalid NLinear validation predictions")
        metrics = batch.scores(data, c["val_truth"], prediction)
        np.savez_compressed(str(target), origins=c["val_origin"],
                            actual=c["val_truth"], prediction=prediction,
                            target_lower=data["target_lower"],
                            target_width=data["target_width"])
        saved = {"version": VERSION, "source": source, "horizon_h": horizon,
                 "seed": seed, "max_epochs": args.max_epochs,
                 "patience": args.patience, "selected_epoch": selected,
                 "inner_fit_origins": inner_fit_n,
                 "inner_selection_origins": inner_val_n,
                 "train_origins": len(c["fit_origin"]),
                 "validation_origins": len(c["val_origin"]),
                 "validation_metrics": metrics}
        atomic_json(report, saved)
        results[seed] = saved
        print("  seed {} selected epoch {}, mean MAPE {:.4f}%".format(
            seed, selected, np.mean(metrics["MAPE_percent"])), flush=True)
    main_metrics = batch.scores(data, c["val_truth"], c["main"])
    summary = {"version": VERSION, "status": "explored ASU validation; descriptive only",
               "horizon_h": horizon, "source": source,
               "train_origins": len(c["fit_origin"]),
               "validation_origins": len(c["val_origin"]),
               "frozen_main_lambda": c["frozen_lambda"],
               "input_protocol": "168 h measured history; identical archived GFS temperature and derived solar features at forecast issue time",
               "main_model": main_metrics,
               "nlinear_weather_seeds": {str(k): v["validation_metrics"] for k, v in results.items()},
               "nlinear_weather_seed_mean": {name: np.mean(
                   [v["validation_metrics"][name] for v in results.values()], axis=0).tolist()
                   for name in ("MAE", "RMSE", "MAPE_percent")},
               "forecast_publication_timestamps_audited": False}
    atomic_json(directory / "summary.json", summary)
    print("  main mean MAPE {:.4f}% / NLinear+weather seed mean {:.4f}%".format(
        np.mean(main_metrics["MAPE_percent"]),
        np.mean(summary["nlinear_weather_seed_mean"]["MAPE_percent"])), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--horizons", nargs="+", type=int, choices=HORIZONS,
                        default=list(HORIZONS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--max-epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if args.max_epochs < 1 or args.patience < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Positive training settings and unique seeds are required")
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    data, frame = ab.load_prevalidation_data()
    missing = ab.cached_weather_files(data["dates"], max(args.horizons))
    if missing:
        raise FileNotFoundError("Missing local weather cache; first: {}".format(missing[0]))
    weather = ab.read_weather_cache(data["dates"], max(args.horizons))
    for horizon in args.horizons:
        run_one(data, frame, weather, horizon, args)
    print("INPUT CHECK PASSED" if args.check_only else "RESULTS: {}".format(OUT), flush=True)


if __name__ == "__main__":
    main()
