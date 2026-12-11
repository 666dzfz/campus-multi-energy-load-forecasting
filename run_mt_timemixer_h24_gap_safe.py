# -*- coding: utf-8 -*-
"""Main-dataset MT-TimeMixer: real 24-hour forecasts, resumable validation.

Default: 24 past hours -> 24 future hours, 12 historical input variables,
three load outputs. Only the training rows fit min-max scales. The dated ASU
copy is used to reject windows that cross missing-hour gaps. The test rows
are neither loaded nor scored by this script.

PyCharm: choose the existing oldcode interpreter and click Run. Running the
same file again resumes the per-epoch checkpoint. For mechanical checks:
  python run_mt_timemixer_h24_gap_safe.py --check-only
For the fair 24-hour baseline, after this model is complete:
  python run_mt_timemixer_h24_gap_safe.py --variant original
"""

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
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


HERE = Path(__file__).resolve().parent
MAIN_CSV = Path(os.environ.get("ASU_CSV", str(HERE / "data" / "asu_processed.csv")))
DATED_CSV = Path(os.environ.get("ASU_DATED_CSV", str(HERE / "data" / "asu_dated.csv")))
PROJECT_DIR = HERE
TRAIN_END, VAL_END = 16664, 21426
INPUT_HOURS, FORECAST_HOURS = 24, 24
SEED, BATCH, PATIENCE = 7, 128, 40
TARGETS = ("KW", "CHWTON", "HTmmBTU")
INPUTS = (
    "temperature", "dew_point_temperature", "station_level_pressure",
    "sea_level_pressure", "wet_bulb_temperature", "altimeter",
    "DayOfYear_cos", "Combined mmBTU", "GHG", *TARGETS,
)

sys.path.insert(0, str(PROJECT_DIR))
sys.path.insert(0, str(PROJECT_DIR / "test_model"))
from test_model.TimeMixer_MTL import Model as TimeMixerMTL  # noqa: E402


def config():
    return SimpleNamespace(
        task_name="long_term_forecast", seq_len=INPUT_HOURS,
        pred_in_len=FORECAST_HOURS, pred_len=FORECAST_HOURS,
        enc_in=len(INPUTS), c_out=3, d_model=64, d_ff=128,
        e_layers=2, dropout=.1, down_sampling_window=2,
        down_sampling_layers=3, down_sampling_method="avg",
        channel_independence=False, decomp_method="moving_avg",
        moving_avg=5, top_k=5, embed="fixed", freq="h",
        use_norm=0, use_fits=False, individual=False,
    )


class WeightedMSE(nn.Module):
    def __init__(self):
        super().__init__()
        self.log_vars = nn.Parameter(torch.zeros(3))

    def forward(self, prediction, truth):
        loss = prediction.new_zeros(())
        for k in range(3):
            mse = nn.functional.mse_loss(prediction[:, :, k], truth[:, :, k])
            loss = loss + torch.exp(-self.log_vars[k]) * mse + self.log_vars[k]
        return loss


class LoadStateNormalizedMT(nn.Module):
    """MT-TimeMixer with per-origin load-only normalization and restoration."""

    def __init__(self):
        super().__init__()
        self.backbone = TimeMixerMTL(config())

    def forward(self, x):
        loads = x[:, :, -3:]
        center = loads.mean(dim=1, keepdim=True)
        spread = loads.std(dim=1, keepdim=True,
                           unbiased=False).clamp_min(.03)
        local_input = x.clone()
        local_input[:, :, -3:] = (loads - center) / spread
        local_forecast = self.backbone(local_input)
        return local_forecast * spread + center


class DailyResidualMT(nn.Module):
    """MT-TimeMixer learns a correction to the causal same-hour yesterday load.

    The 24 input hours and 24 output hours are aligned by clock hour. The
    residual is expressed in the train-fitted global target scale, so the
    network's gradient is not attenuated by a local standard deviation.
    """

    def __init__(self):
        super().__init__()
        self.backbone = TimeMixerMTL(config())
        for head in self.backbone.heads:
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def forward(self, x):
        loads = x[:, :, -3:]
        center = loads.mean(dim=1, keepdim=True)
        spread = loads.std(dim=1, keepdim=True,
                           unbiased=False).clamp_min(.03)
        local_input = x.clone()
        local_input[:, :, -3:] = (loads - center) / spread
        return loads + self.backbone(local_input)


def make_model(variant):
    if variant == "local_norm":
        return LoadStateNormalizedMT()
    if variant == "daily_residual":
        return DailyResidualMT()
    return TimeMixerMTL(config())


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_data():
    if not MAIN_CSV.is_file() or not DATED_CSV.is_file():
        raise FileNotFoundError("Main or dated ASU CSV is missing")
    main = pd.read_csv(MAIN_CSV, nrows=VAL_END)
    dated = pd.read_csv(DATED_CSV, usecols=["DATE", "KW"], nrows=VAL_END)
    if len(main) != VAL_END or len(dated) != VAL_END:
        raise ValueError("CSV rows do not reach the fixed validation boundary")
    missing = [name for name in INPUTS if name not in main.columns]
    if missing:
        raise ValueError("Main CSV is missing: {}".format(missing))
    kw_main = main["KW"].to_numpy(np.float32)
    kw_dated = dated["KW"].to_numpy(np.float32)
    if not np.array_equal(kw_main, kw_dated):
        raise ValueError("Dated copy does not match main CSV row-for-row")
    dates = pd.DatetimeIndex(pd.to_datetime(dated["DATE"], errors="raise"))
    if not dates.is_monotonic_increasing or dates.has_duplicates:
        raise ValueError("Dated ASU rows are not chronologically unique")
    gaps = np.diff(dates.values).astype("timedelta64[h]").astype(int) != 1
    segment = np.cumsum(np.r_[0, gaps.astype(int)])
    raw_x = main[list(INPUTS)].to_numpy(np.float32)
    raw_y = main[list(TARGETS)].to_numpy(np.float32)
    if not np.isfinite(raw_x).all() or not np.isfinite(raw_y).all():
        raise ValueError("NaN or Inf in original rows")
    x_min = raw_x[:TRAIN_END].min(0)
    x_scale = np.maximum(raw_x[:TRAIN_END].max(0) - x_min, 1e-8)
    y_min = raw_y[:TRAIN_END].min(0)
    y_scale = np.maximum(raw_y[:TRAIN_END].max(0) - y_min, 1e-8)
    x = ((raw_x - x_min) / x_scale).astype(np.float32)
    y = ((raw_y - y_min) / y_scale).astype(np.float32)

    def dataset(begin, end):
        origins = np.arange(begin, end - FORECAST_HOURS + 1)
        keep = segment[origins - INPUT_HOURS] == \
            segment[origins + FORECAST_HOURS - 1]
        origins = origins[keep]
        xs = np.stack([x[t - INPUT_HOURS:t] for t in origins]).astype(np.float32)
        ys = np.stack([y[t:t + FORECAST_HOURS] for t in origins]).astype(np.float32)
        return TensorDataset(torch.from_numpy(xs), torch.from_numpy(ys)), origins

    train, train_origins = dataset(INPUT_HOURS, TRAIN_END)
    val, val_origins = dataset(TRAIN_END, VAL_END)
    digest = hashlib.sha256()
    digest.update(raw_x.tobytes())
    digest.update(raw_y.tobytes())
    digest.update(dates.values.tobytes())
    return train, val, y_scale, len(gaps.nonzero()[0]), digest.hexdigest(), \
        train_origins, val_origins


def load_checkpoint(path):
    try:
        return torch.load(str(path), map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(str(path), map_location="cpu")


def save_checkpoint(path, state):
    temporary = path.with_suffix(".tmp")
    torch.save(state, str(temporary))
    os.replace(str(temporary), str(path))


def score(model, loader, y_scale):
    model.eval()
    totals = np.zeros(3, dtype=np.float64)
    count = 0
    with torch.no_grad():
        for x, y in loader:
            prediction = model(x)
            error = np.abs(prediction.numpy() - y.numpy())
            totals += (error * y_scale[None, None, :]).sum((0, 1))
            count += len(x) * FORECAST_HOURS
    return totals / count


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=("local_norm", "original", "daily_residual"),
                        default="local_norm")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--max-epochs", type=int, default=300)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    train, val, y_scale, gap_count, data_digest, train_t, val_t = load_data()
    output = HERE / "mt_timemixer_h24_{}_seed{}".format(args.variant, args.seed)
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = output / "checkpoint.pt"
    signature_file = output / "signature.json"
    signature = {
        "data_sha256_until_validation_end": data_digest,
        "variant": args.variant, "seed": args.seed,
        "input_hours": INPUT_HOURS, "forecast_hours": FORECAST_HOURS,
        "train_end": TRAIN_END, "validation_end": VAL_END,
        "gap_safe": True,
    }
    if signature_file.exists():
        if json.loads(signature_file.read_text(encoding="utf-8")) != signature:
            raise RuntimeError("Data/settings changed; will not reuse checkpoint")
    else:
        signature_file.write_text(json.dumps(signature, indent=2), encoding="utf-8")
    print("24-hour forecast; historical input {} h; {} dated gaps".format(
        INPUT_HOURS, gap_count), flush=True)
    print("Gap-safe windows: training {}, validation {}; test not loaded".format(
        len(train), len(val)), flush=True)
    print("Model {}, seed {}; output {}".format(
        args.variant, args.seed, output), flush=True)
    model = make_model(args.variant)
    if args.check_only:
        with torch.no_grad():
            prediction = model(train.tensors[0][:2])
        if tuple(prediction.shape) != (2, FORECAST_HOURS, 3):
            raise RuntimeError("Unexpected output shape: {}".format(prediction.shape))
        print("Integrity check passed; no training and no test scoring.", flush=True)
        return

    seed_everything(args.seed)
    model = make_model(args.variant)
    criterion = WeightedMSE()
    optimizer = torch.optim.Adam(list(model.parameters()) +
                                 list(criterion.parameters()),
                                 lr=2e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=300)
    train_loader = DataLoader(train, batch_size=BATCH, shuffle=True)
    val_loader = DataLoader(val, batch_size=256, shuffle=False)
    first, best_kw, best_epoch, bad, best_model = 0, float("inf"), 0, 0, None
    best_joint, best_joint_epoch, best_joint_model = float("inf"), 0, None
    if checkpoint.exists():
        state = load_checkpoint(checkpoint)
        model.load_state_dict(state["model"])
        criterion.load_state_dict(state["criterion"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        first, best_kw = state["next_epoch"], state["best_kw"]
        best_epoch, bad, best_model = (state["best_epoch"], state["bad"],
                                       state["best_model"])
        best_joint, best_joint_epoch, best_joint_model = (
            state["best_joint"], state["best_joint_epoch"], state["best_joint_model"])
        torch.set_rng_state(state["torch_rng"])
        np.random.set_state(state["numpy_rng"])
        random.setstate(state["python_rng"])
        print("Resuming at epoch {}".format(first), flush=True)
    for epoch in range(first, args.max_epochs):
        model.train()
        for x, y in train_loader:
            optimizer.zero_grad()
            criterion(model(x), y).backward()
            nn.utils.clip_grad_norm_(list(model.parameters()) +
                                     list(criterion.parameters()), 1.)
            optimizer.step()
        scheduler.step()
        errors = score(model, val_loader, y_scale)
        joint = float(np.mean(errors / y_scale))
        if errors[0] < best_kw:
            best_kw, best_epoch, bad = float(errors[0]), epoch + 1, 0
            best_model = copy.deepcopy(model.state_dict())
        else:
            bad += 1
        if joint < best_joint:
            best_joint, best_joint_epoch = joint, epoch + 1
            best_joint_model = copy.deepcopy(model.state_dict())
        save_checkpoint(checkpoint, {
            "model": model.state_dict(), "criterion": criterion.state_dict(),
            "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
            "next_epoch": epoch + 1, "best_kw": best_kw,
            "best_epoch": best_epoch, "bad": bad, "best_model": best_model,
            "best_joint": best_joint, "best_joint_epoch": best_joint_epoch,
            "best_joint_model": best_joint_model,
            "torch_rng": torch.get_rng_state(), "numpy_rng": np.random.get_state(),
            "python_rng": random.getstate(),
        })
        if epoch < 3 or (epoch + 1) % 20 == 0 or bad >= PATIENCE:
            print("epoch {:3d}: val KW {:.2f}, CHWTON {:.2f}, "
                  "HTmmBTU {:.2f}; best KW {:.2f} at {}".format(
                      epoch + 1, *errors, best_kw, best_epoch), flush=True)
        if bad >= PATIENCE:
            print("Early stop: 40 epochs without KW improvement", flush=True)
            break
    if best_model is not None:
        model.load_state_dict(best_model)
        values = score(model, val_loader, y_scale)
        print("BEST KW-selected validation: KW {:.2f}, CHWTON {:.2f}, "
              "HTmmBTU {:.2f}; epoch {}".format(*values, best_epoch), flush=True)
    if best_joint_model is not None:
        model.load_state_dict(best_joint_model)
        values = score(model, val_loader, y_scale)
        print("BEST three-target-selected validation: KW {:.2f}, CHWTON {:.2f}, "
              "HTmmBTU {:.2f}; epoch {}".format(*values, best_joint_epoch), flush=True)
    print("Validation only. No test labels were read or scored.", flush=True)


if __name__ == "__main__":
    main()
