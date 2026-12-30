"""Paired moving-block intervals for Table 18's matched-feature contrast.

All inputs are saved validation predictions from the published experiment.
No ASU row-level data are written to the output file.
"""

import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent / "matched_feature_paired_intervals.json"
BLOCK = 168
DRAWS = 2000


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


results = []
for horizon in (24, 48, 72, 96):
    source = (
        ROOT / "h24_conservative_lead_validation/validation_predictions.npz"
        if horizon == 24
        else ROOT / f"conservative_lead_multihorizon_validation/h{horizon}/validation_predictions.npz"
    )
    control = ROOT / (
        "paper_four_horizon_ablation_20261024/sklearn_0_23_1/"
        f"h{horizon}/same_feature_ridge/prediction.npz"
    )
    historical = ROOT / f"four_horizon_leadweather_robust_frozen_validation/h{horizon}/validation_predictions.npz"
    frozen = ROOT / f"four_horizon_leadweather_blends_trainonly/h{horizon}_frozen_blend.json"
    with np.load(source, allow_pickle=False) as z:
        origins = z["origins"].copy()
        truth = z["actual"].copy()
        head = z["conservative_day2_robust" if horizon == 24 else "conservative_lead_weather"].copy()
        lower = z["target_lower"].copy()
        width = z["target_width"].copy()
    with np.load(control, allow_pickle=False) as z:
        assert np.array_equal(origins, z["origins"]), f"H{horizon}: origin mismatch"
        ridge_head = z["prediction"].copy()
    with np.load(historical, allow_pickle=False) as z:
        source_origins = z["origins"]
        position = np.searchsorted(source_origins, origins)
        assert np.array_equal(source_origins[position], origins)
        history_ridge = z["matched_Ridge"][position].copy()
    weight = float(json.loads(frozen.read_text(encoding="utf-8"))["chosen_weight"])
    ridge = (1 - weight) * history_ridge + weight * ridge_head
    assert truth.shape == head.shape == ridge.shape
    actual = truth * width + lower
    denominator = np.maximum(np.abs(actual), 1e-6)
    # Difference in three-target mean MAPE at each origin, averaged over lead hours.
    paired = (100 * (np.abs((ridge - truth) * width) - np.abs((head - truth) * width)) / denominator).mean(axis=(1, 2))
    point = float(paired.mean())
    rng = np.random.default_rng(4736116 + horizon)
    n = len(paired)
    n_blocks = int(np.ceil(n / BLOCK))
    draws = np.empty(DRAWS)
    for i in range(DRAWS):
        starts = rng.integers(0, n - BLOCK + 1, n_blocks)
        sample = np.concatenate([np.arange(s, s + BLOCK) for s in starts])[:n]
        draws[i] = paired[sample].mean()
    interval = np.quantile(draws, [0.025, 0.975]).tolist()
    results.append({
        "horizon_h": horizon,
        "origins": n,
        "point_difference_pp": point,
        "paired_moving_block_95pct_interval_pp": interval,
        "block_origins": BLOCK,
        "bootstrap_draws": DRAWS,
        "source_sha256": digest(source),
        "control_sha256": digest(control),
        "historical_sha256": digest(historical),
        "frozen_weight": weight,
    })

OUT.write_text(json.dumps(results, indent=2), encoding="utf-8")
print(json.dumps(results, indent=2))
