# -*- coding: utf-8 -*-
"""One-entry, resumable ASU dual-dataset multi-horizon experiment batch.

Run with the user's existing PyCharm ``oldcode`` interpreter:

    python run_paper_multihorizon_batch.py --check-only
    python run_paper_multihorizon_batch.py --suite all

The four horizons are genuine FUTURE 24/48/72/96-hour forecasts from the
preceding 168 hours. This is a NEW, matched-protocol experiment, not a reuse
of the old 12-hour predictions or of the separately explored H24 stitched
model. The test period has already been inspected in the broader project:
its results are descriptive/exploratory, not independent confirmation.b

Output is under ``paper_multihorizon_batch`` next to this script. Completed
cases are skipped. Neural jobs save an atomic checkpoint after every epoch;
rerunning this file resumes the current seed. No future weather or loads are
fed to the model. All scalers and Ridge alpha selection use training rows.
"""

from __future__ import print_function

import argparse
import copy
import hashlib
import json
import os
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler


HERE = Path(os.path.abspath(__file__)).parent
OUT = HERE / "paper_multihorizon_batch"
MAIN_CSV = Path(os.environ.get("ASU_CSV", str(HERE / "data" / "asu_processed.csv")))
MAIN_DATED = Path(os.environ.get("ASU_DATED_CSV", str(HERE / "data" / "asu_dated.csv")))
SECOND_CSV = Path(os.environ.get("KITAKYUSHU_CSV", str(HERE / "data" / "kitakyushu_processed.csv")))
PROJECT_DIR = HERE
HISTORY = 168
HORIZONS = (24, 48, 72, 96)
SEEDS = (42, 2024, 7)
TARGETS_MAIN = ("KW", "CHWTON", "HTmmBTU")
TARGETS_SECOND = ("KW", "CHWTON(KW)", "HTmmBTU(KW)")
MAIN_INPUTS = (
    "temperature", "dew_point_temperature", "station_level_pressure",
    "sea_level_pressure", "wet_bulb_temperature", "altimeter",
    "DayOfYear_cos", "Combined mmBTU", "GHG", *TARGETS_MAIN,
)
SECOND_WEATHER = (
    "Temperature", "Dew Point", "Relative Humidity", "Wind Speed",
    "Wind Direction", "Pressure", "GHI", "DNI", "DHI",
)
SECOND_INPUTS = SECOND_WEATHER + TARGETS_SECOND


def atomic_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with open(str(temporary), "w", encoding="utf-8") as handle:
        json.dump(obj, handle, indent=2, ensure_ascii=False)
    os.replace(str(temporary), str(path))


def digest(path):
    size = path.stat().st_size
    h = hashlib.sha256()
    with open(str(path), "rb") as handle:
        h.update(handle.read(1024 * 1024))
        handle.seek(max(0, size - 1024 * 1024))
        h.update(handle.read(1024 * 1024))
    return {"path": str(path), "size": size, "edge_sha256": h.hexdigest()}


def load_dataset(name):
    if name == "main":
        if not MAIN_CSV.is_file() or not MAIN_DATED.is_file():
            raise FileNotFoundError("Missing main CSV or its dated alignment copy")
        frame = pd.read_csv(str(MAIN_CSV), usecols=list(MAIN_INPUTS))
        dated = pd.read_csv(str(MAIN_DATED), usecols=["DATE", "KW"], nrows=len(frame))
        if len(frame) != 23807 or len(dated) != len(frame):
            raise ValueError("Main dataset must have 23807 matching rows")
        if not np.array_equal(frame["KW"].to_numpy(np.float32),
                              dated["KW"].to_numpy(np.float32)):
            raise ValueError("Main CSV and dated copy do not align row by row")
        dates = pd.DatetimeIndex(pd.to_datetime(dated["DATE"], errors="raise"))
        train_end, val_end = 16664, 21426
        inputs, targets = MAIN_INPUTS, TARGETS_MAIN
        sources = [digest(MAIN_CSV), digest(MAIN_DATED)]
    elif name == "second":
        if not SECOND_CSV.is_file():
            raise FileNotFoundError("Missing second dataset: " + str(SECOND_CSV))
        frame = pd.read_csv(str(SECOND_CSV), usecols=["tstamp2"] + list(SECOND_INPUTS))
        if len(frame) != 17520:
            raise ValueError("Second dataset must have exactly 17520 hourly rows")
        dates = pd.DatetimeIndex(pd.to_datetime(frame["tstamp2"], errors="raise"))
        train_end, val_end = 12264, 15768
        inputs, targets = SECOND_INPUTS, TARGETS_SECOND
        sources = [digest(SECOND_CSV)]
    else:
        raise ValueError(name)
    if dates.has_duplicates or not dates.is_monotonic_increasing:
        raise ValueError(name + " dates have duplicates or are not chronological")
    raw = frame[list(inputs)].to_numpy(dtype=np.float32)
    if not np.isfinite(raw).all():
        raise ValueError(name + " has NaN or infinite model values")
    lower = raw[:train_end].min(axis=0)
    width = np.maximum(raw[:train_end].max(axis=0) - lower, 1e-8)
    scaled = ((raw - lower) / width).astype(np.float32)
    # A changed CSV must not silently reuse checkpoints from an older file.
    signature = {
        "dataset": name, "sources": sources, "rows": len(frame),
        "train_end": train_end, "val_end": val_end,
        "history": HISTORY, "inputs": list(inputs), "targets": list(targets),
    }
    hour_delta = np.diff(dates.values).astype("timedelta64[h]").astype(np.int64)
    segments = np.cumsum(np.r_[0, (hour_delta != 1).astype(np.int64)])
    return {
        "name": name, "scaled": scaled, "dates": dates, "segments": segments,
        "train_end": train_end, "val_end": val_end,
        "target_lower": lower[-3:].astype(np.float64),
        "target_width": width[-3:].astype(np.float64),
        "targets": targets, "signature": signature,
    }


def origins(data, horizon, split):
    if split == "train":
        start, stop = HISTORY, data["train_end"]
    elif split == "val":
        start, stop = data["train_end"], data["val_end"]
    elif split == "test":
        start, stop = data["val_end"], len(data["scaled"])
    else:
        raise ValueError(split)
    index = np.arange(max(start, HISTORY), stop - horizon + 1, dtype=np.int32)
    seg = data["segments"]
    return index[seg[index - HISTORY] == seg[index + horizon - 1]]


def windows(data, index, horizon, need_sequence=False, need_linear=False):
    raw = data["scaled"]
    future = index[:, None] + np.arange(horizon)[None, :]
    truth = raw[future, -3:].astype(np.float32)
    daily = raw[index[:, None] - 24 + (np.arange(horizon) % 24)[None, :], -3:]
    weekly = raw[index[:, None] - 168 + np.arange(horizon)[None, :], -3:]
    result = {"truth": truth, "daily": daily, "weekly": weekly, "origins": index}
    if need_sequence:
        back = index[:, None] - HISTORY + np.arange(HISTORY)[None, :]
        result["sequence"] = raw[back].astype(np.float32)
    if need_linear:
        # Every feature below is observable at the forecast issue time.
        back = index[:, None] - HISTORY + np.arange(HISTORY)[None, :]
        load_history = raw[back, -3:].reshape(len(index), -1)
        weather_back = index[:, None] - 24 + np.arange(24)[None, :]
        weather = raw[weather_back, :-3].reshape(len(index), -1)
        hour = data["dates"][index].hour.to_numpy()
        dow = data["dates"][index].dayofweek.to_numpy()
        periodic = np.column_stack((
            np.sin(2 * np.pi * hour / 24.), np.cos(2 * np.pi * hour / 24.),
            np.sin(2 * np.pi * (dow * 24 + hour) / 168.),
            np.cos(2 * np.pi * (dow * 24 + hour) / 168.),
        )).astype(np.float32)
        result["linear"] = np.concatenate((load_history, weather, periodic), axis=1)
    return result


def scores(data, truth_scaled, predicted_scaled):
    actual = truth_scaled * data["target_width"][None, None, :] + data["target_lower"][None, None, :]
    pred = predicted_scaled * data["target_width"][None, None, :] + data["target_lower"][None, None, :]
    difference = pred - actual
    return {
        "MAE": np.abs(difference).mean(axis=(0, 1)).round(6).tolist(),
        "RMSE": np.sqrt(np.square(difference).mean(axis=(0, 1))).round(6).tolist(),
        "MAPE_percent": (100 * np.mean(np.abs(difference) /
                          np.maximum(np.abs(actual), 1e-6), axis=(0, 1))).round(6).tolist(),
    }


def case_path(dataset, horizon, model, seed=None):
    label = model if seed is None else model + "_seed" + str(seed)
    return OUT / dataset / ("h" + str(horizon)) / label


def check_signature(directory, signature):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "signature.json"
    if path.is_file():
        with open(str(path), encoding="utf-8") as handle:
            existing = json.load(handle)
        if existing != signature:
            raise RuntimeError("Changed experiment configuration; refusing stale cache: " + str(directory))
    else:
        atomic_json(path, signature)


def save_case(directory, data, horizon, model, seed, val, test, val_pred, test_pred, extra=None):
    np.savez_compressed(str(directory / "validation_predictions.npz"),
                        origins=val["origins"], actual=val["truth"],
                        prediction=val_pred.astype(np.float32),
                        target_lower=data["target_lower"], target_width=data["target_width"])
    np.savez_compressed(str(directory / "test_predictions.npz"),
                        origins=test["origins"], actual=test["truth"],
                        prediction=test_pred.astype(np.float32),
                        target_lower=data["target_lower"], target_width=data["target_width"])
    payload = {
        "dataset": data["name"], "horizon": horizon, "history": HISTORY,
        "model": model, "seed": seed, "targets": list(data["targets"]),
        "train_end": data["train_end"], "val_end": data["val_end"],
        "validation_origins": len(val["origins"]), "test_origins": len(test["origins"]),
        "validation": scores(data, val["truth"], val_pred),
        "test_exploratory_reused_period": scores(data, test["truth"], test_pred),
        "test_warning": "Previously inspected period; not independent confirmation",
        "extra": extra or {},
    }
    atomic_json(directory / "result.json", payload)
    print("DONE {} H{} {} seed={} | VAL MAE {} | exploratory TEST MAE {}".format(
        data["name"], horizon, model, seed,
        np.round(payload["validation"]["MAE"], 2),
        np.round(payload["test_exploratory_reused_period"]["MAE"], 2)), flush=True)


def run_classic(data, horizon, model):
    directory = case_path(data["name"], horizon, model)
    signature = dict(data["signature"], horizon=horizon, model=model,
                     protocol="168h-past-to-Hh-future-gap-safe-v1")
    check_signature(directory, signature)
    if (directory / "result.json").is_file():
        print("SKIP completed", directory, flush=True)
        return
    val_idx = origins(data, horizon, "val")
    test_idx = origins(data, horizon, "test")
    if min(len(val_idx), len(test_idx)) == 0:
        raise RuntimeError("No gap-safe validation or test windows")
    val = windows(data, val_idx, horizon, need_linear=(model == "ridge"))
    test = windows(data, test_idx, horizon, need_linear=(model == "ridge"))
    extra = {}
    if model in ("daily", "weekly"):
        val_pred, test_pred = val[model], test[model]
    elif model == "ridge":
        train_idx = origins(data, horizon, "train")
        train = windows(data, train_idx, horizon, need_linear=True)
        x = train["linear"]
        target = (train["truth"] - train["weekly"]).reshape(len(x), -1)
        cut = int(len(x) * .8)
        # Training-only chronological holdout; formal validation not used for alpha.
        inner_scaler = StandardScaler().fit(x[:cut])
        x_fit = inner_scaler.transform(x[:cut])
        x_hold = inner_scaler.transform(x[cut:])
        alpha_scores = {}
        for alpha in (10., 100., 1000.):
            fit = Ridge(alpha=alpha, solver="lsqr")
            fit.fit(x_fit, target[:cut])
            p = train["weekly"][cut:] + fit.predict(x_hold).reshape(-1, horizon, 3)
            alpha_scores[str(alpha)] = float(np.abs(p - train["truth"][cut:]).mean())
        alpha = min(alpha_scores, key=alpha_scores.get)
        scaler = StandardScaler().fit(x)
        fit = Ridge(alpha=float(alpha), solver="lsqr")
        fit.fit(scaler.transform(x), target)
        val_pred = val["weekly"] + fit.predict(scaler.transform(val["linear"])).reshape(-1, horizon, 3)
        test_pred = test["weekly"] + fit.predict(scaler.transform(test["linear"])).reshape(-1, horizon, 3)
        extra = {"alpha": float(alpha), "training_only_alpha_scores": alpha_scores,
                 "train_origins": len(train_idx)}
    else:
        raise ValueError(model)
    save_case(directory, data, horizon, model, None, val, test, val_pred, test_pred, extra)


def make_neural(model_name, horizon):
    import torch
    import torch.nn as nn
    if model_name == "gru":
        class SharedGRU(nn.Module):
            def __init__(self):
                super(SharedGRU, self).__init__()
                self.encoder = nn.GRU(12, 64, num_layers=2, batch_first=True,
                                      dropout=.1)
                self.head = nn.Linear(64, horizon * 3)
                nn.init.zeros_(self.head.weight)
                nn.init.zeros_(self.head.bias)

            def forward(self, x):
                _, h = self.encoder(x)
                return self.head(h[-1]).view(-1, horizon, 3)
        return SharedGRU()
    if model_name in ("timemixer", "mt_timemixer"):
        sys.path.insert(0, str(PROJECT_DIR))
        sys.path.insert(0, str(PROJECT_DIR / "test_model"))
        if model_name == "timemixer":
            from test_model.TimeMixer import Model
        else:
            from test_model.TimeMixer_MTL import Model
        cfg = SimpleNamespace(
            task_name="long_term_forecast", seq_len=HISTORY,
            pred_in_len=horizon, pred_len=horizon,
            enc_in=12, c_out=3, d_model=64, d_ff=128,
            e_layers=2, dropout=.1, down_sampling_window=2,
            down_sampling_layers=3, down_sampling_method="avg",
            channel_independence=False, decomp_method="moving_avg",
            moving_avg=5, top_k=5, embed="fixed", freq="h",
            use_norm=0, use_fits=False, individual=False,
        )
        return Model(cfg)
    raise ValueError(model_name)


def atomic_torch_save(path, state):
    import torch
    temporary = path.with_name(path.name + ".tmp")
    torch.save(state, str(temporary))
    os.replace(str(temporary), str(path))


def neural_predict(model, x, baseline, model_name, batch_size=128):
    import torch
    model.eval()
    parts = []
    with torch.no_grad():
        for start in range(0, len(x), batch_size):
            output = model(torch.from_numpy(x[start:start + batch_size])).numpy()
            if model_name == "gru":
                output += baseline[start:start + batch_size]
            parts.append(output.astype(np.float32))
    return np.concatenate(parts, axis=0)


def run_neural(data, horizon, model_name, seed, max_epochs, patience, train_stride):
    import torch
    from torch.utils.data import DataLoader, TensorDataset
    directory = case_path(data["name"], horizon, model_name, seed)
    signature = dict(data["signature"], horizon=horizon, model=model_name,
                     seed=seed, max_epochs=max_epochs, patience=patience,
                     train_stride=train_stride, batch_size=64,
                     protocol="168h-past-to-Hh-future-gap-safe-v1")
    check_signature(directory, signature)
    if (directory / "result.json").is_file():
        print("SKIP completed", directory, flush=True)
        return
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    train_idx = origins(data, horizon, "train")[::train_stride]
    val_idx = origins(data, horizon, "val")
    test_idx = origins(data, horizon, "test")
    train = windows(data, train_idx, horizon, need_sequence=True)
    val = windows(data, val_idx, horizon, need_sequence=True)
    # Test features/labels are loaded only after all tuning has completed.
    model = make_neural(model_name, horizon)
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-4, weight_decay=1e-4)
    loader = DataLoader(TensorDataset(torch.from_numpy(train["sequence"]),
                                      torch.from_numpy(train["truth"]),
                                      torch.from_numpy(train["weekly"])),
                        batch_size=64, shuffle=True)
    checkpoint = directory / "checkpoint.pt"
    start_epoch, best_loss, best_epoch, bad = 0, float("inf"), -1, 0
    best_model = None
    if checkpoint.is_file():
        state = torch.load(str(checkpoint), map_location="cpu")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start_epoch = state["next_epoch"]
        best_loss, best_epoch, bad = state["best_loss"], state["best_epoch"], state["bad"]
        best_model = state["best_model"]
        torch.set_rng_state(state["torch_rng"])
        np.random.set_state(state["numpy_rng"])
        random.setstate(state["python_rng"])
        print("RESUME {} H{} {} seed {} at epoch {}".format(
            data["name"], horizon, model_name, seed, start_epoch), flush=True)
    for epoch in range(start_epoch, max_epochs):
        model.train()
        for xb, yb, bb in loader:
            output = model(xb)
            if model_name == "gru":
                output = output + bb
            loss = torch.mean((output - yb) ** 2)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        prediction = neural_predict(model, val["sequence"], val["weekly"], model_name)
        val_loss = float(np.abs(prediction - val["truth"]).mean())
        if val_loss < best_loss - 1e-6:
            best_loss, best_epoch, bad = val_loss, epoch + 1, 0
            best_model = copy.deepcopy(model.state_dict())
        else:
            bad += 1
        atomic_torch_save(checkpoint, {
            "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "next_epoch": epoch + 1, "best_loss": best_loss,
            "best_epoch": best_epoch, "bad": bad, "best_model": best_model,
            "torch_rng": torch.get_rng_state(), "numpy_rng": np.random.get_state(),
            "python_rng": random.getstate(),
        })
        if epoch < 3 or (epoch + 1) % 10 == 0 or bad >= patience:
            print("{} H{} {} seed {} epoch {:3d}: val scaled MAE {:.5f}, best epoch {}".format(
                data["name"], horizon, model_name, seed, epoch + 1,
                val_loss, best_epoch), flush=True)
        if bad >= patience:
            break
    if best_model is None:
        raise RuntimeError("No trained best model: " + str(directory))
    model.load_state_dict(best_model)
    val_pred = neural_predict(model, val["sequence"], val["weekly"], model_name)
    del train
    test = windows(data, test_idx, horizon, need_sequence=True)
    test_pred = neural_predict(model, test["sequence"], test["weekly"], model_name)
    save_case(directory, data, horizon, model_name, seed, val, test,
              val_pred, test_pred,
              {"best_epoch": best_epoch, "best_scaled_val_mae": best_loss,
               "train_origins_after_stride": len(train_idx),
               "same_neural_recipe": "MSE, Adam 2e-4, batch 64, early stop on scaled validation MAE"})


def write_summary():
    rows = []
    for path in OUT.glob("*/h*/*/result.json"):
        with open(str(path), encoding="utf-8") as handle:
            result = json.load(handle)
        for split, key in (("validation", "validation"),
                           ("exploratory_test", "test_exploratory_reused_period")):
            for index, target in enumerate(result["targets"]):
                metric = result[key]
                rows.append({
                    "dataset": result["dataset"], "horizon": result["horizon"],
                    "history": HISTORY, "model": result["model"],
                    "seed": result["seed"], "split": split, "target": target,
                    "origins": result["validation_origins"] if split == "validation"
                    else result["test_origins"],
                    "MAE_native_unit": metric["MAE"][index],
                    "RMSE_native_unit": metric["RMSE"][index],
                    "MAPE_percent": metric["MAPE_percent"][index],
                })
    if rows:
        table = pd.DataFrame(rows).sort_values(
            ["dataset", "horizon", "model", "seed", "split", "target"],
            na_position="first")
        table.to_csv(str(OUT / "all_results.csv"), index=False, encoding="utf-8-sig")
        print("Summary: " + str(OUT / "all_results.csv"), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true",
                        help="Check CSVs, origin counts, and model forward shapes; no training/scoring")
    parser.add_argument("--suite", choices=("fast", "all"), default="all",
                        help="fast=seasonal+Ridge; all=also 3-seed GRU+TimeMixer+MT-TimeMixer")
    parser.add_argument("--datasets", nargs="+", choices=("main", "second"),
                        default=["main", "second"])
    parser.add_argument("--horizons", nargs="+", type=int, default=list(HORIZONS))
    parser.add_argument("--max-epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--train-stride", type=int, default=4)
    args = parser.parse_args()
    if any(h not in HORIZONS for h in args.horizons):
        parser.error("Allowed horizons: 24, 48, 72, 96")
    if min(args.max_epochs, args.patience, args.train_stride) < 1:
        parser.error("Epochs, patience, and stride must be positive")
    OUT.mkdir(parents=True, exist_ok=True)
    print("Protocol: past 168 h -> future {}; fixed chronological splits; gap-safe windows".format(
        args.horizons), flush=True)
    print("Reused test periods are EXPLORATORY; never interpret them as fresh independent tests.", flush=True)
    for name in args.datasets:
        data = load_dataset(name)
        print("\nDATASET {} rows={} gaps={} train_end={} val_end={}".format(
            name, len(data["scaled"]), int(data["segments"][-1]),
            data["train_end"], data["val_end"]), flush=True)
        for horizon in args.horizons:
            counts = [len(origins(data, horizon, split)) for split in ("train", "val", "test")]
            print("H{} gap-safe origins train/val/test: {}".format(horizon, counts), flush=True)
            if args.check_only:
                if min(counts) == 0:
                    raise RuntimeError("Empty split for {} H{}".format(name, horizon))
                for split in ("train", "val", "test"):
                    index = origins(data, horizon, split)[:2]
                    sample = windows(data, index, horizon, need_sequence=True,
                                     need_linear=True)
                    assert sample["sequence"].shape == (len(index), HISTORY, 12)
                    assert sample["truth"].shape == (len(index), horizon, 3)
                if args.suite == "all":
                    import torch
                    with torch.no_grad():
                        for model_name in ("gru", "timemixer", "mt_timemixer"):
                            model = make_neural(model_name, horizon)
                            pred = model(torch.zeros(1, HISTORY, 12))
                            assert tuple(pred.shape) == (1, horizon, 3)
                            print("  forward OK", model_name, tuple(pred.shape), flush=True)
                continue
            for model_name in ("daily", "weekly", "ridge"):
                run_classic(data, horizon, model_name)
                write_summary()
            if args.suite == "all":
                for model_name in ("gru", "timemixer", "mt_timemixer"):
                    for seed in SEEDS:
                        run_neural(data, horizon, model_name, seed,
                                   args.max_epochs, args.patience, args.train_stride)
                        write_summary()
        del data
    if args.check_only:
        print("CHECK PASSED. No training or metric scoring was performed.", flush=True)
    else:
        print("BATCH FINISHED. Keep all results and predictions for paper tables/figures.", flush=True)


if __name__ == "__main__":
    main()
