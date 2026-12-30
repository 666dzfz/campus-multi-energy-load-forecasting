"""Score saved ASU validation forecasts with CV(RMSE) and NMBE.

Each forecast-origin/lead pair is scored, matching the manuscript's MAE and
RMSE convention. These are validation forecast scores, not building-model
calibration statistics. The holdout formulas set p=0; no parameters are fitted
on these observations.
"""

import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
TARGETS = ("Electricity", "Cooling", "Heating")
ARCHIVES = {
    24: (ROOT.parent / "h24_conservative_lead_validation" / "validation_predictions.npz",
         {"strong_history_ridge": "Historical Ridge", "conservative_day2_robust": "Weekly residual head"}),
    **{
        h: (ROOT.parent / "conservative_lead_multihorizon_validation" / f"h{h}" / "validation_predictions.npz",
            {"strong_history_ridge": "Historical Ridge", "conservative_lead_weather": "Weekly residual head"})
        for h in (48, 72, 96)
    },
}
OUTPUT = ROOT / "asu_cv_rmse_nmbe_validation.json"


def score(actual, prediction):
    assert actual.shape == prediction.shape
    assert actual.ndim == 3 and actual.shape[2] == 3
    assert np.isfinite(actual).all() and np.isfinite(prediction).all()
    n = actual.shape[0] * actual.shape[1]
    y = actual.reshape(n, 3).astype(np.float64)
    yhat = prediction.reshape(n, 3).astype(np.float64)
    mean_y = y.mean(axis=0)
    assert (mean_y > 0).all()
    error = y - yhat
    rmse = np.sqrt(np.mean(error ** 2, axis=0))
    mae = np.mean(np.abs(error), axis=0)
    return {
        name: {
            "n_origin_lead_pairs": n,
            "mean_observation_processed_units": float(mean_y[j]),
            "mae_processed_units": float(mae[j]),
            "rmse_processed_units": float(rmse[j]),
            "cv_rmse_percent": float(100 * rmse[j] / mean_y[j]),
            "nmbe_percent": float(100 * error[:, j].mean() / mean_y[j]),
        }
        for j, name in enumerate(TARGETS)
    }


def main():
    results = {
        "definition": "CV(RMSE)=100*RMSE/mean(y); NMBE=100*mean(y-yhat)/mean(y); p=0 for held-out scoring. A positive NMBE indicates underprediction.",
        "aggregation": "All overlapping forecast-origin/lead pairs, as in manuscript MAE/RMSE. The hourly calibration cutoffs are reference values, not a certification of forecast quality.",
        "hourly_calibration_reference": {"cv_rmse_percent": 30, "absolute_nmbe_percent": 10},
        "horizons": {},
    }
    for horizon, (archive, methods) in ARCHIVES.items():
        with np.load(archive, allow_pickle=False) as data:
            lower = data["target_lower"].reshape(1, 1, 3)
            width = data["target_width"].reshape(1, 1, 3)
            actual = data["actual"] * width + lower
            origins = data["origins"]
            assert len(origins) == len(np.unique(origins)) == len(actual)
            one_horizon = {
                "forecast_origins": len(origins),
                "forecast_leads": horizon,
                "source_archive": str(archive.relative_to(ROOT.parent)).replace("\\", "/"),
                "methods": {label: score(actual, data[key] * width + lower) for key, label in methods.items()},
            }
            # The exact archives must reproduce the paper's MAE rows.
            expected = {
                24: ((1023.44, 1692.00, 97.11), (968.65, 1622.29, 85.60)),
                48: ((1345.04, 2153.91, 120.08), (1292.49, 2202.91, 118.47)),
                72: ((1556.40, 2509.79, 139.55), (1539.06, 2608.87, 142.09)),
                96: ((1695.41, 2760.62, 152.47), (1666.25, 2927.64, 153.93)),
            }
            for method, reference in zip(("Historical Ridge", "Weekly residual head"), expected[horizon]):
                measured = [one_horizon["methods"][method][target]["mae_processed_units"] for target in TARGETS]
                assert np.allclose(measured, reference, atol=0.08), (horizon, method, measured, reference)
        results["horizons"][str(horizon)] = one_horizon
    OUTPUT.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    for horizon, result in results["horizons"].items():
        print(f"{horizon} h; {result['forecast_origins']} origins")
        for method, loads in result["methods"].items():
            for load, values in loads.items():
                print(f"  {method:21s} {load:11s} CV(RMSE)={values['cv_rmse_percent']:7.2f}%  NMBE={values['nmbe_percent']:+7.2f}%  MAE={values['mae_processed_units']:8.2f}")


if __name__ == "__main__":
    main()
