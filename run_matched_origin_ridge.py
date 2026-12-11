"""Recompute historical-input Ridge on the neural baselines' training origins.

This is a supplementary fairness check. It leaves all submitted scores intact.
The ASU validation origins are identical to those of the original Table 3.
"""

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_paper_multihorizon_batch as paper


def main():
    data = paper.load_dataset("main")
    results = []
    for horizon in (24, 48, 72, 96):
        train_origins = paper.origins(data, horizon, "train")[::4]
        validation_origins = paper.origins(data, horizon, "val")
        train = paper.windows(data, train_origins, horizon, need_linear=True)
        validation = paper.windows(data, validation_origins, horizon, need_linear=True)
        x = train["linear"]
        y = (train["truth"] - train["weekly"]).reshape(len(x), -1)
        cut = int(len(x) * .8)
        inner_scaler = StandardScaler().fit(x[:cut])
        alpha_scores = {}
        for alpha in (10., 100., 1000.):
            model = Ridge(alpha=alpha, solver="lsqr")
            model.fit(inner_scaler.transform(x[:cut]), y[:cut])
            estimate = train["weekly"][cut:] + model.predict(
                inner_scaler.transform(x[cut:])).reshape(-1, horizon, 3)
            alpha_scores[str(alpha)] = float(np.abs(estimate - train["truth"][cut:]).mean())
        chosen = min(alpha_scores, key=alpha_scores.get)
        scaler = StandardScaler().fit(x)
        model = Ridge(alpha=float(chosen), solver="lsqr")
        model.fit(scaler.transform(x), y)
        pred = validation["weekly"] + model.predict(
            scaler.transform(validation["linear"])).reshape(-1, horizon, 3)
        metric = paper.scores(data, validation["truth"], pred)
        row = {"horizon_h": horizon, "train_origins": len(train_origins),
               "validation_origins": len(validation_origins), "ridge_alpha": float(chosen),
               "inner_alpha_score": alpha_scores, "validation": metric,
               "mean_mape_percent": float(np.mean(metric["MAPE_percent"]))}
        results.append(row)
        print(json.dumps(row), flush=True)
    output = HERE / "matched_origin_ridge_results.json"
    output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(output, flush=True)


if __name__ == "__main__":
    main()
