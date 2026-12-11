# -*- coding: utf-8 -*-
"""Resumable ASU historical-input comparison with six default models.

Uses the exact ASU train/validation splits and 168h inputs from
run_paper_multihorizon_batch.py. It reads no test targets and no future
weather. Results are descriptive because this validation period was explored.

Direct run (including PyCharm without arguments): fit all models/horizons/seeds.
Use --check-only to verify forward passes, or --models/--horizons/--seeds to
run a subset. A complete paper table requires all six default models, four
horizons, and three seeds. The optional LSTM is CPU-expensive and is excluded
from the default paper suite. Checkpoints are written after every epoch.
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
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

import run_paper_multihorizon_batch as batch


HERE = Path(__file__).resolve().parent
OUT = HERE / "paper_popular_models_20261024_v2"
MODELS = ("dlinear", "nlinear", "lstm", "patchtst", "itransformer", "segrnn", "timesnet")
DEFAULT_MODELS = tuple(name for name in MODELS if name != "lstm")
HORIZONS = (24, 48, 72, 96)
SEEDS = (42, 2024, 7)
VERSION = "popular-history-baselines-v1"
MODEL_REVISIONS = {name: 1 for name in MODELS}


class NLinear(nn.Module):
    """Channel-independent NLinear, last-value normalized [Zeng et al.]."""
    def __init__(self, horizon):
        super(NLinear, self).__init__()
        self.projection = nn.Linear(168, horizon)

    def forward(self, x):
        last = x[:, -1:, :].detach()
        return self.projection((x - last).transpose(1, 2)).transpose(1, 2) + last


class SharedLSTM(nn.Module):
    """GRU-matched two-layer recurrent residual baseline."""
    def __init__(self, horizon):
        super(SharedLSTM, self).__init__()
        self.encoder = nn.LSTM(12, 64, num_layers=2, batch_first=True, dropout=.1)
        self.head = nn.Linear(64, horizon * 3)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.horizon = horizon

    def forward(self, x):
        _, (hidden, _) = self.encoder(x)
        return self.head(hidden[-1]).view(-1, self.horizon, 3)


class ThreeTargetAdapter(nn.Module):
    """Retain the three load channels, which are last in MAIN_INPUTS."""
    def __init__(self, core, transposed_input=False, call_forecast=False,
                 loads_first=False):
        super(ThreeTargetAdapter, self).__init__()
        self.core = core
        self.transposed_input = transposed_input
        self.call_forecast = call_forecast
        self.loads_first = loads_first

    def forward(self, x):
        if self.loads_first:
            x = torch.cat((x[:, :, -3:], x[:, :, :-3]), dim=2)
        input_tensor = x.transpose(1, 2) if self.transposed_input else x
        # The local PatchTST forward() selects its first 3 (weather) channels.
        # Use its underlying 12-channel forecast() and select the actual load
        # channels, which are last in the shared ASU input ordering.
        if self.call_forecast:
            output = self.core.forecast(input_tensor, None, None, None)
        else:
            output = self.core(input_tensor, None, None, None)
        if output.ndim != 3 or output.shape[2] not in (3, 12):
            raise RuntimeError("Expected 3- or 12-channel direct model output")
        return output if output.shape[2] == 3 else output[:, :, -3:]


def make_model(name, horizon):
    if name == "nlinear":
        return ThreeTargetAdapterForNLinear(NLinear(horizon))
    if name == "lstm":
        return SharedLSTM(horizon)
    sys.path.insert(0, str(batch.PROJECT_DIR))
    cfg = SimpleNamespace(
        task_name="long_term_forecast", seq_len=168, pred_len=horizon,
        label_len=48, enc_in=12, c_out=(3 if name == "timesnet" else 12),
        d_model=64, d_ff=128,
        e_layers=2, d_layers=1, dropout=.1, embed="fixed", freq="h",
        moving_avg=25, n_heads=4, factor=3, activation="gelu",
        output_attention=False, seg_len=24, top_k=3, num_kernels=3,
    )
    modules = {
        "dlinear": "DLinear", "patchtst": "PatchTST",
        "itransformer": "iTransformer", "segrnn": "SegRNN",
        "timesnet": "TimesNet",
    }
    module = __import__("test_model." + modules[name], fromlist=["Model"])
    # These two local modules expect [B,C,L] at their entry points.
    return ThreeTargetAdapter(module.Model(cfg),
                              transposed_input=(name in ("patchtst", "timesnet")),
                              call_forecast=(name == "patchtst"),
                              loads_first=(name == "timesnet"))


class ThreeTargetAdapterForNLinear(nn.Module):
    def __init__(self, core):
        super(ThreeTargetAdapterForNLinear, self).__init__()
        self.core = core

    def forward(self, x):
        return self.core(x)[:, :, -3:]


def source_digest(name):
    paths = []
    if name not in ("nlinear", "lstm"):
        filename = {"dlinear":"DLinear", "patchtst":"PatchTST",
                    "itransformer":"iTransformer", "segrnn":"SegRNN",
                    "timesnet":"TimesNet"}[name] + ".py"
        paths.append(batch.PROJECT_DIR / "test_model" / filename)
    digest = hashlib.sha256()
    digest.update((VERSION + name + str(MODEL_REVISIONS[name])).encode("utf-8"))
    for path in paths:
        with open(str(path), "rb") as handle:
            digest.update(handle.read())
    return digest.hexdigest()


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    os.replace(str(temporary), str(path))


def atomic_torch(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(value, str(temporary))
    os.replace(str(temporary), str(path))


def predict(model, sequence, weekly, name):
    model.eval()
    pieces = []
    with torch.no_grad():
        for start in range(0, len(sequence), 128):
            output = model(torch.from_numpy(sequence[start:start + 128]))
            if name == "lstm":
                output += torch.from_numpy(weekly[start:start + 128])
            pieces.append(output.numpy().astype(np.float32))
    return np.concatenate(pieces, axis=0)


def run_one(data, horizon, name, seed, max_epochs, patience, stride):
    directory = OUT / "h{}".format(horizon) / name / "seed_{}".format(seed)
    directory.mkdir(parents=True, exist_ok=True)
    train_index = batch.origins(data, horizon, "train")[::stride]
    val_index = batch.origins(data, horizon, "val")
    signature = {
        "version": VERSION, "dataset": data["signature"], "horizon": horizon,
        "model": name, "seed": seed, "max_epochs": max_epochs,
        "patience": patience, "train_stride": stride, "code_sha256": source_digest(name),
        "model_revision": MODEL_REVISIONS[name],
        "train_origins_sha256": hashlib.sha256(train_index.tobytes()).hexdigest(),
        "validation_origins_sha256": hashlib.sha256(val_index.tobytes()).hexdigest(),
        "torch": torch.__version__, "numpy": np.__version__,
    }
    identity = hashlib.sha256(json.dumps(signature, sort_keys=True).encode("utf-8")).hexdigest()
    signature_path = directory / "signature.json"
    if signature_path.is_file():
        old = json.loads(signature_path.read_text(encoding="utf-8"))
        if old != signature:
            raise RuntimeError("Stale/incompatible checkpoint: " + str(directory))
    else:
        atomic_json(signature_path, signature)
    result_path = directory / "result.json"
    if result_path.is_file():
        print("SKIP completed H{} {} seed {}".format(horizon, name, seed), flush=True)
        return
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    train = batch.windows(data, train_index, horizon, need_sequence=True)
    val = batch.windows(data, val_index, horizon, need_sequence=True)
    model = make_model(name, horizon)
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-4, weight_decay=1e-4)
    loader = DataLoader(TensorDataset(torch.from_numpy(train["sequence"]),
                                      torch.from_numpy(train["truth"]),
                                      torch.from_numpy(train["weekly"])),
                        batch_size=64, shuffle=True)
    checkpoint = directory / "checkpoint.pt"
    start_epoch, best_loss, best_epoch, bad, best_model = 0, float("inf"), 0, 0, None
    if checkpoint.is_file():
        state = torch.load(str(checkpoint), map_location="cpu")
        if state["identity"] != identity:
            raise RuntimeError("Checkpoint identity mismatch: " + str(checkpoint))
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start_epoch = state["next_epoch"]
        best_loss, best_epoch, bad = state["best_loss"], state["best_epoch"], state["bad"]
        best_model = state["best_model"]
        torch.set_rng_state(state["torch_rng"])
        np.random.set_state(state["numpy_rng"])
        random.setstate(state["python_rng"])
        print("RESUME H{} {} seed {} epoch {}".format(horizon, name, seed, start_epoch), flush=True)
    for epoch in range(start_epoch, max_epochs):
        model.train()
        for xb, yb, bb in loader:
            output = model(xb)
            if name == "lstm":
                output = output + bb
            loss = torch.mean((output - yb) ** 2)
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite training loss H{} {} seed {}".format(horizon, name, seed))
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        prediction = predict(model, val["sequence"], val["weekly"], name)
        val_loss = float(np.abs(prediction - val["truth"]).mean())
        if val_loss < best_loss - 1e-6:
            best_loss, best_epoch, bad = val_loss, epoch + 1, 0
            best_model = copy.deepcopy(model.state_dict())
        else:
            bad += 1
        atomic_torch(checkpoint, {
            "identity": identity, "model": model.state_dict(),
            "optimizer": optimizer.state_dict(), "next_epoch": epoch + 1,
            "best_loss": best_loss, "best_epoch": best_epoch, "bad": bad,
            "best_model": best_model, "torch_rng": torch.get_rng_state(),
            "numpy_rng": np.random.get_state(), "python_rng": random.getstate(),
        })
        if epoch < 3 or (epoch + 1) % 10 == 0 or bad >= patience:
            print("H{} {} seed {} epoch {} val scaled MAE {:.6f}, best {}".format(
                horizon, name, seed, epoch + 1, val_loss, best_epoch), flush=True)
        if bad >= patience:
            break
    if best_model is None:
        raise RuntimeError("No best model: " + str(directory))
    model.load_state_dict(best_model)
    prediction = predict(model, val["sequence"], val["weekly"], name)
    if prediction.shape != val["truth"].shape or not np.isfinite(prediction).all():
        raise RuntimeError("Invalid validation prediction")
    metrics = batch.scores(data, val["truth"], prediction)
    np.savez_compressed(str(directory / "validation_predictions.npz"),
                        origins=val_index, actual=val["truth"], prediction=prediction,
                        target_lower=data["target_lower"], target_width=data["target_width"])
    atomic_json(result_path, {
        "identity": identity, "status": "COMPLETED; DESCRIPTIVE REUSED VALIDATION",
        "dataset": "ASU", "horizon": horizon, "model": name, "seed": seed,
        "history_hours": 168, "train_origins": len(train_index),
        "validation_origins": len(val_index), "train_stride": stride,
        "max_epochs": max_epochs, "best_epoch": best_epoch,
        "best_scaled_validation_mae": best_loss, "validation": metrics,
        "target_order": list(batch.TARGETS_MAIN),
        "input_protocol": "12 measured past channels, no future weather/load; 168h to Hh",
        "training_recipe": "MSE, Adam 2e-4, batch 64, patience {}, 1e-4 weight decay".format(patience),
    })
    print("DONE H{} {} seed {} mean MAPE {:.3f}%".format(
        horizon, name, seed, np.mean(metrics["MAPE_percent"])), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(DEFAULT_MODELS))
    parser.add_argument("--horizons", nargs="+", type=int, choices=HORIZONS, default=list(HORIZONS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--max-epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--train-stride", type=int, default=4)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    if args.check_only and args.run:
        parser.error("Choose at most one of --check-only and --run")
    if min(args.max_epochs, args.patience, args.train_stride) < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Positive budget and unique seeds required")
    data = batch.load_dataset("main")
    print("ASU rows {} | horizons {} | models {} | seeds {}".format(
        len(data["scaled"]), args.horizons, args.models, args.seeds), flush=True)
    print("No future weather; validation previously explored, not independent test.", flush=True)
    for horizon in args.horizons:
        counts = [len(batch.origins(data, horizon, split)) for split in ("train", "val")]
        print("H{} origins train/validation {}".format(horizon, counts), flush=True)
        if args.check_only:
            with torch.no_grad():
                for name in args.models:
                    output = make_model(name, horizon)(torch.zeros(2, 168, 12))
                    if tuple(output.shape) != (2, horizon, 3) or not torch.isfinite(output).all():
                        raise RuntimeError("Forward check failed: {} H{}".format(name, horizon))
                    print("  forward OK", name, tuple(output.shape), flush=True)
            continue
        for name in args.models:
            for seed in args.seeds:
                run_one(data, horizon, name, seed, args.max_epochs, args.patience, args.train_stride)
    print("FINISHED" if not args.check_only else "CHECK PASSED", flush=True)


if __name__ == "__main__":
    main()
