# -*- coding: utf-8 -*-
"""Descriptive paired block intervals for conservative weather forecasts.

The validation period has been repeatedly inspected. These are descriptive
within-period uncertainty intervals, not independent statistical confirmation.
"""
from __future__ import print_function

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SOURCES = {
    24: HERE / "h24_conservative_lead_validation" / "validation_predictions.npz",
    48: HERE / "conservative_lead_multihorizon_validation" / "h48" / "validation_predictions.npz",
    72: HERE / "conservative_lead_multihorizon_validation" / "h72" / "validation_predictions.npz",
    96: HERE / "conservative_lead_multihorizon_validation" / "h96" / "validation_predictions.npz",
}
OUT = HERE / "conservative_lead_multihorizon_validation" / "paired_block_bootstrap.json"
BLOCK = 168
REPLICATES = 2000


def one(horizon, path):
    with np.load(str(path), allow_pickle=False) as saved:
        actual = saved["actual"].astype(np.float64)
        baseline = saved["strong_history_ridge"].astype(np.float64)
        candidate = saved["conservative_day2_robust" if horizon == 24
                          else "conservative_lead_weather"].astype(np.float64)
        lower = saved["target_lower"].astype(np.float64)
        width = saved["target_width"].astype(np.float64)
        origins = saved["origins"].copy()
    if actual.shape != baseline.shape or actual.shape != candidate.shape:
        raise ValueError("H{} prediction shape mismatch".format(horizon))
    target = actual * width + lower
    denom = np.maximum(np.abs(target), 1e-6)
    before = 100*np.abs((actual-baseline)*width)/denom
    after = 100*np.abs((actual-candidate)*width)/denom
    per_origin = (before-after).mean(axis=(1, 2))
    n = len(per_origin)
    rng = np.random.RandomState(20261014+horizon)
    blocks = (n+BLOCK-1)//BLOCK
    starts = rng.randint(0, n-BLOCK+1, size=(REPLICATES, blocks))
    positions = (starts[:, :, None] + np.arange(BLOCK)[None, None, :])
    positions = positions.reshape(REPLICATES, -1)[:, :n]
    draws = per_origin[positions].mean(axis=1)
    bounds = np.percentile(draws, (2.5, 97.5))
    half = n//2
    return {
        "horizon": horizon,
        "origins": n,
        "origin_range": [int(origins[0]), int(origins[-1])],
        "mean_MAPE_gain_pp": float(per_origin.mean()),
        "first_half_gain_pp": float(per_origin[:half].mean()),
        "second_half_gain_pp": float(per_origin[half:].mean()),
        "block_length": BLOCK,
        "replicates": REPLICATES,
        "descriptive_95_percentile_interval_pp": bounds.tolist(),
    }


def main():
    rows = []
    for horizon, source in SOURCES.items():
        if not source.is_file():
            print("H{} missing; skipped".format(horizon), flush=True)
            continue
        row = one(horizon, source)
        rows.append(row)
        print("H{} gain {:+.3f} pp, interval [{:+.3f}, {:+.3f}]".format(
            horizon, row["mean_MAPE_gain_pp"],
            *row["descriptive_95_percentile_interval_pp"]), flush=True)
    if not rows:
        raise RuntimeError("No conservative predictions are available")
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps({
        "status": "REUSED VALIDATION descriptive intervals; not independent confirmation",
        "method": "paired 168-origin moving-block bootstrap, 2000 draws",
        "results": rows,
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
