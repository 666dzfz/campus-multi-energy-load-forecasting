# -*- coding: utf-8 -*-
"""Tune historical-input neural baselines without using report/test labels.

Run with the project's oldcode environment. The ASU and Kitakyushu later
periods have been inspected in this project, so their scores are exploratory.
The script uses every eligible training origin for its final fits and applies
the same search grid to the selected historical-input baselines. Hyperparameters and
epoch count are selected on a purged chronological slice of training only.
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
from torch.utils.data import DataLoader, TensorDataset

import run_paper_multihorizon_batch as batch


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "fair_neural_baseline_tuning"
VERSION = "training-only-neural-grid-v1"
CORE_MODELS = ("gru", "timemixer", "mt_timemixer")
ASU_MODELS = CORE_MODELS + (
    "dlinear", "nlinear", "patchtst", "itransformer", "segrnn", "timesnet",
)


def make_model(name, horizon):
    if name in CORE_MODELS:
        return batch.make_neural(name, horizon)
    from run_paper_popular_models_20261024 import make_model as make_popular_model
    return make_popular_model(name, horizon)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(str(temp), str(path))


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_loader(window, seed, batch_size):
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(TensorDataset(torch.from_numpy(window["sequence"]),
                                    torch.from_numpy(window["truth"]),
                                    torch.from_numpy(window["weekly"])),
                      batch_size=batch_size, shuffle=True, generator=generator)


def load_epoch_checkpoint(path, signature, model, optimizer, loader):
    if not path.is_file():
        return {}
    state = torch.load(str(path), map_location="cpu")
    if state["signature"] != signature:
        raise ValueError("Incompatible epoch checkpoint: " + str(path))
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["torch_rng"])
    loader.generator.set_state(state["loader_rng"])
    np.random.set_state(state["numpy_rng"])
    random.setstate(state["python_rng"])
    progress = state["progress"]
    print("  {} resumed after epoch {}".format(path.stem, progress["epoch"]), flush=True)
    return progress


def save_epoch_checkpoint(path, signature, model, optimizer, loader, progress):
    temporary = path.with_suffix(".pt.tmp")
    torch.save({
        "signature": signature, "progress": progress, "model": model.state_dict(),
        "optimizer": optimizer.state_dict(), "torch_rng": torch.get_rng_state(),
        "loader_rng": loader.generator.get_state(), "numpy_rng": np.random.get_state(),
        "python_rng": random.getstate(),
    }, str(temporary))
    os.replace(str(temporary), str(path))


def train_epoch(model, loader, optimizer, name):
    model.train()
    for x, y, weekly in loader:
        prediction = model(x)
        if name == "gru":
            prediction = prediction + weekly
        loss = torch.mean((prediction - y) ** 2)
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite training loss")
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()


def train_only_split(origins, horizon):
    cut = int(len(origins) * 0.8)
    inner_first = origins[cut]
    fit_count = int(np.searchsorted(origins + horizon, inner_first, side="right"))
    if fit_count < 100 or len(origins) - cut < 100:
        raise ValueError("Insufficient purged training-only blocks")
    return origins[:fit_count], origins[cut:], cut - fit_count


def matched_training_origins(data, horizon):
    """Use the manuscript's weather-complete ASU fitting cohort."""
    origins = batch.origins(data, horizon, "train")
    if data["name"] != "main":
        return origins
    import run_paper_four_horizon_ablation_20261024 as ab
    prevalidation, frame = ab.load_prevalidation_data()
    if not np.array_equal(prevalidation["dates"].values,
                          data["dates"][:prevalidation["val_end"]].values):
        raise ValueError("ASU data and weather archive timestamps differ")
    missing = ab.cached_weather_files(prevalidation["dates"], horizon)
    if missing:
        raise FileNotFoundError("Missing archived ASU weather: " + missing[0])
    weather = ab.read_weather_cache(prevalidation["dates"], horizon)
    low, span = ab.temperature_scale(frame, prevalidation)
    blocks = ab.weather_blocks(origins, weather, horizon, low, span)
    mask = np.logical_and.reduce([np.isfinite(x).all(axis=1) for x in blocks])
    matched = origins[mask]
    expected = 14890 - (horizon - 24) * 2
    if len(matched) != expected:
        raise ValueError("ASU matched fitting cohort H{}: {} != {}".format(
            horizon, len(matched), expected))
    return matched


def select_candidate(data, horizon, name, train_origins, config, args, checkpoint, protocol):
    inner_fit, inner_check, purge = train_only_split(train_origins, horizon)
    fit = batch.windows(data, inner_fit, horizon, need_sequence=True)
    check = batch.windows(data, inner_check, horizon, need_sequence=True)
    seed_everything(args.selection_seed)
    model = make_model(name, horizon)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"],
                                 weight_decay=config["weight_decay"])
    loader = make_loader(fit, args.selection_seed, args.batch_size)
    signature = {"protocol": protocol, "config": config}
    state = load_epoch_checkpoint(checkpoint, signature, model, optimizer, loader)
    best_score = state.get("best_score", float("inf"))
    best_epoch, stale = state.get("best_epoch", 0), state.get("stale", 0)
    trace = state.get("trace", [])
    for epoch in range(state.get("epoch", 0) + 1, args.max_epochs + 1):
        if stale >= args.patience:
            break
        train_epoch(model, loader, optimizer, name)
        estimate = batch.neural_predict(model, check["sequence"],
                                        check["weekly"], name)
        score = float(np.abs(estimate - check["truth"]).mean())
        trace.append(round(score, 8))
        if score < best_score - 1e-7:
            best_score, best_epoch, stale = score, epoch, 0
        else:
            stale += 1
        save_epoch_checkpoint(checkpoint, signature, model, optimizer, loader, {
            "epoch": epoch, "best_score": best_score, "best_epoch": best_epoch,
            "stale": stale, "trace": trace,
        })
        if epoch <= 2 or epoch % 5 == 0 or stale >= args.patience:
            print("  {} H{} lr={} wd={} epoch={} inner_MAE={:.6f} best={}".format(
                name, horizon, config["lr"], config["weight_decay"],
                epoch, score, best_epoch), flush=True)
        if stale >= args.patience:
            break
    return {"config": config, "selected_epoch": best_epoch,
            "selection_scaled_MAE": best_score, "inner_fit_origins": len(inner_fit),
            "inner_selection_origins": len(inner_check), "purged_origins": purge,
            "trace": trace}


def fit_full(data, horizon, name, origins, config, epoch_count, seed, args, checkpoint, protocol):
    training = batch.windows(data, origins, horizon, need_sequence=True)
    seed_everything(seed)
    model = make_model(name, horizon)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"],
                                 weight_decay=config["weight_decay"])
    loader = make_loader(training, seed, args.batch_size)
    signature = {"protocol": protocol, "config": config, "seed": seed, "epochs": epoch_count}
    state = load_epoch_checkpoint(checkpoint, signature, model, optimizer, loader)
    for epoch in range(state.get("epoch", 0) + 1, epoch_count + 1):
        train_epoch(model, loader, optimizer, name)
        save_epoch_checkpoint(checkpoint, signature, model, optimizer, loader, {"epoch": epoch})
        if epoch == 1 or epoch % 5 == 0 or epoch == epoch_count:
            print("  {} H{} refit seed={} epoch={}/{}".format(
                name, horizon, seed, epoch, epoch_count), flush=True)
    return model


def run_case(data, horizon, name, args):
    train_origins = matched_training_origins(data, horizon)
    val_origins = batch.origins(data, horizon, "val")
    test_origins = batch.origins(data, horizon, "test")
    inner_fit, inner_check, purge = train_only_split(train_origins, horizon)
    print("{} H{}: training={} inner_fit={} inner_check={} purge={} val={} later={}".format(
        data["name"], horizon, len(train_origins), len(inner_fit),
        len(inner_check), purge, len(val_origins), len(test_origins)), flush=True)
    if args.check_only:
        sample = batch.windows(data, train_origins[:2], horizon, need_sequence=True)
        model = make_model(name, horizon)
        prediction = batch.neural_predict(model, sample["sequence"],
                                          sample["weekly"], name)
        if prediction.shape != sample["truth"].shape:
            raise ValueError("Forward shape mismatch")
        return

    dest = OUT / data["name"] / "h{}".format(horizon) / name
    dest.mkdir(parents=True, exist_ok=True)
    protocol = {"version": VERSION, "data_signature": data["signature"],
                "horizon": horizon, "model": name,
                "selection_seed": args.selection_seed,
                "learning_rates": args.learning_rates,
                "weight_decays": args.weight_decays,
                "max_epochs": args.max_epochs, "patience": args.patience,
                "batch_size": args.batch_size,
                "train_origin_sha256": hashlib.sha256(train_origins.tobytes()).hexdigest()}
    selected_path = dest / "selection.json"
    if selected_path.exists():
        selected = json.loads(selected_path.read_text(encoding="utf-8"))
        if selected["protocol"] != protocol:
            raise ValueError("Incompatible cached search: " + str(selected_path))
    else:
        candidates = []
        for lr_index, lr in enumerate(args.learning_rates):
            for decay_index, decay in enumerate(args.weight_decays):
                config = {"lr": lr, "weight_decay": decay}
                candidate_path = dest / "candidate_{}_{}.json".format(
                    lr_index, decay_index)
                if candidate_path.exists():
                    cached = json.loads(candidate_path.read_text(encoding="utf-8"))
                    if cached["protocol"] != protocol or cached["result"]["config"] != config:
                        raise ValueError("Incompatible cached candidate: " + str(candidate_path))
                    result = cached["result"]
                    print("  candidate lr={} wd={} resumed".format(lr, decay), flush=True)
                else:
                    checkpoint = candidate_path.with_suffix(".pt")
                    result = select_candidate(data, horizon, name,
                                              train_origins, config, args, checkpoint, protocol)
                    write_json(candidate_path, {"protocol": protocol,
                                                "result": result})
                    checkpoint.unlink()
                candidates.append(result)
        winner = min(candidates, key=lambda x: x["selection_scaled_MAE"])
        selected = {"protocol": protocol, "candidates": candidates,
                    "winner": winner}
        write_json(selected_path, selected)
    winner = selected["winner"]
    print("  winner lr={} wd={} epochs={}".format(
        winner["config"]["lr"], winner["config"]["weight_decay"],
        winner["selected_epoch"]), flush=True)

    # Neither report period is evaluated until the complete search is frozen.
    val = batch.windows(data, val_origins, horizon, need_sequence=True)
    later = batch.windows(data, test_origins, horizon, need_sequence=True)
    for seed in args.seeds:
        result_path = dest / "seed_{}.json".format(seed)
        if result_path.exists():
            prior = json.loads(result_path.read_text(encoding="utf-8"))
            if prior["protocol"] != protocol or prior["winner"] != winner:
                raise ValueError("Incompatible cached seed: " + str(result_path))
            print("  seed {} resumed".format(seed), flush=True)
            continue
        checkpoint = result_path.with_suffix(".pt")
        model = fit_full(data, horizon, name, train_origins, winner["config"],
                         winner["selected_epoch"], seed, args, checkpoint, protocol)
        val_prediction = batch.neural_predict(model, val["sequence"],
                                               val["weekly"], name)
        later_prediction = batch.neural_predict(model, later["sequence"],
                                                 later["weekly"], name)
        report = {"protocol": protocol, "winner": winner, "seed": seed,
                  "train_origins": len(train_origins),
                  "validation_origins": len(val_origins),
                  "later_origins": len(test_origins),
                  "validation": batch.scores(data, val["truth"], val_prediction),
                  "later_exploratory": batch.scores(data, later["truth"], later_prediction),
                  "later_period_status": "Previously inspected; not a fresh independent test"}
        write_json(result_path, report)
        checkpoint.unlink()
        print("  seed {} validation mean MAPE {:.3f}%".format(
            seed, np.mean(report["validation"]["MAPE_percent"])), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=("main", "second"),
                        default=["main", "second"])
    parser.add_argument("--horizons", nargs="+", type=int, choices=batch.HORIZONS,
                        default=list(batch.HORIZONS))
    parser.add_argument("--models", nargs="+", choices=ASU_MODELS,
                        default=list(CORE_MODELS))
    parser.add_argument("--learning-rates", nargs="+", type=float,
                        default=[0.0001, 0.0002])
    parser.add_argument("--weight-decays", nargs="+", type=float,
                        default=[0.0, 0.0001])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 2024, 7])
    parser.add_argument("--selection-seed", type=int, default=42)
    parser.add_argument("--max-epochs", type=int, default=60)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if min(args.learning_rates) <= 0 or min(args.weight_decays) < 0 or min(
            args.max_epochs, args.patience, args.batch_size) < 1:
        parser.error("Training parameters must be positive, with nonnegative decay")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Seeds must be unique")
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    for dataset in args.datasets:
        data = batch.load_dataset(dataset)
        for horizon in args.horizons:
            for name in args.models:
                run_case(data, horizon, name, args)
    print("CHECK PASSED" if args.check_only else "RESULTS: {}".format(OUT),
          flush=True)


if __name__ == "__main__":
    main()
