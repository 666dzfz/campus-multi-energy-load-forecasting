# -*- coding: utf-8 -*-
r"""Matched 24/48/72/96-h ablations of the manuscript's ASU main model.

Run from this directory with the paper's original ``oldcode`` interpreter.
Use the adjacent PowerShell wrapper to add its DLL directory to PATH:

    .\run_paper_four_horizon_ablation_20261024.ps1 --check-only
    .\run_paper_four_horizon_ablation_20261024.ps1 --run

PyCharm users may also run this .py file directly with no parameters; that
defaults to the complete four-horizon run. Add --check-only in Program
arguments if only input verification is wanted.

The conservative GFS inputs are previous_day2..previous_day5, NOT the older
day1..day4 sensitivity inputs. Each horizon retains its published, training-
frozen fusion weight and its exact weather-complete validation cohort. No
post-validation labels are parsed. These are descriptive follow-up analyses:
the ASU validation period was previously explored and is not a fresh test.

The script never edits the paper. Task-level prediction caches are atomic and
resumable. A cache is rejected when source hashes, cohort, settings, or code
version differ. Weather is read only from local, previously saved JSON chunks.
"""

from __future__ import print_function

import argparse
import hashlib
import json
import os
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import Ridge, SGDRegressor
from sklearn.preprocessing import StandardScaler

import run_paper_multihorizon_batch as batch


HERE = Path(__file__).resolve().parent
OUT = (HERE / "paper_four_horizon_ablation_20261024" /
       ("sklearn_" + sklearn.__version__.replace(".", "_")))
FROZEN = HERE / "four_horizon_leadweather_blends_trainonly"
OLD = HERE / "four_horizon_leadweather_robust_frozen_validation"
CONSERVATIVE = HERE / "conservative_lead_multihorizon_validation"
H24 = HERE / "h24_conservative_lead_validation" / "validation_predictions.npz"
VARIANTS = (
    "no_future",          # history-only robust head; calendar remains available
    "no_temperature",     # remove all future-temperature terms and interactions
    "no_solar",           # remove future solar geometry and interactions
    "same_feature_ridge", # same Z, but Ridge head; head AND loss change
    "daily_anchor",       # replace anchor in BOTH residual branches
)
ALPHA = {24: 10.0, 48: 10.0, 72: 10.0, 96: 100.0}
VERSION = "conservative-ablation-v1-20261024"
BLOCK = 8 * 24       # 5 temperature-related and 3 solar-related 24-h vectors
HIST = 508
START = pd.Timestamp("2021-03-23")


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_prevalidation_data():
    """Replicate the evaluated pre-validation normalization, without test rows."""
    train_end, val_end = 16664, 21426
    frame = pd.read_csv(str(batch.MAIN_CSV), usecols=list(batch.MAIN_INPUTS),
                        nrows=val_end)
    dated = pd.read_csv(str(batch.MAIN_DATED), usecols=["DATE", "KW"],
                        nrows=val_end)
    if len(frame) != val_end or len(dated) != val_end or not np.array_equal(
            frame["KW"].to_numpy(np.float32), dated["KW"].to_numpy(np.float32)):
        raise ValueError("Main data and dated copy do not align")
    dates = pd.DatetimeIndex(pd.to_datetime(dated["DATE"], errors="raise"))
    if dates.has_duplicates or not dates.is_monotonic_increasing:
        raise ValueError("Main timestamps are not unique and increasing")
    raw = frame[list(batch.MAIN_INPUTS)].to_numpy(np.float32)
    if not np.isfinite(raw).all():
        raise ValueError("Nonfinite model input")
    lower = raw[:train_end].min(axis=0)
    width = np.maximum(raw[:train_end].max(axis=0) - lower, 1e-8)
    scaled = ((raw - lower) / width).astype(np.float32)
    delta = np.diff(dates.values).astype("timedelta64[h]").astype(np.int64)
    segments = np.cumsum(np.r_[0, (delta != 1).astype(np.int64)])
    return ({"scaled": scaled, "dates": dates, "segments": segments,
             "train_end": train_end, "val_end": val_end,
             "target_lower": lower[-3:].astype(np.float64),
             "target_width": width[-3:].astype(np.float64),
             "input_sha256": file_sha256(batch.MAIN_CSV),
             "dated_sha256": file_sha256(batch.MAIN_DATED)}, frame)


def causal_24h_lag_features(data, index):
    """The evaluated 508-column history matrix, independent of horizon."""
    values = data["scaled"]
    lagged = [values[index[:, None] - lag + np.arange(24)[None, :], -3:]
              .reshape(len(index), -1) for lag in (24, 48, 72, 168)]
    weather = values[index[:, None] - 24 + np.arange(24)[None, :], :-3]
    hour = data["dates"][index].hour.to_numpy()
    dow = data["dates"][index].dayofweek.to_numpy()
    periodic = np.column_stack((
        np.sin(2 * np.pi * hour / 24.), np.cos(2 * np.pi * hour / 24.),
        np.sin(2 * np.pi * (24 * dow + hour) / 168.),
        np.cos(2 * np.pi * (24 * dow + hour) / 168.)))
    result = np.concatenate(lagged + [weather.reshape(len(index), -1),
                                      periodic], axis=1).astype(np.float32)
    if result.shape[1] != HIST:
        raise ValueError("Unexpected history feature count")
    return result


def read_weather_cache(dates, horizon):
    """Read only previously saved GFS JSON; never contact the network."""
    records = {k: {} for k in range(2, min(5, horizon // 24 + 2))}
    if horizon == 96:
        records[5] = {}
    cursor = START
    last = dates[-1].normalize()
    while cursor <= last:
        end = min(cursor + timedelta(days=39), last)
        lead_path = HERE / "h96_leadtime_weather_robust_trainonly" / (
            "gfs_leads_{}_{}.json".format(cursor.date(), end.date()))
        obj = json.loads(lead_path.read_text(encoding="utf-8"))
        if obj.get("error") or obj.get("utc_offset_seconds") != -7 * 3600:
            raise ValueError("Invalid GFS cache: {}".format(lead_path))
        hourly = obj["hourly"]
        stamps = pd.DatetimeIndex(pd.to_datetime(hourly["time"]))
        if stamps.has_duplicates:
            raise ValueError("Duplicate GFS timestamp in {}".format(lead_path))
        for day in (2, 3, 4):
            if day not in records:
                continue
            values = hourly["temperature_2m_previous_day{}".format(day)]
            if len(values) != len(stamps):
                raise ValueError("GFS cache has unequal time/value lengths")
            for stamp, value in zip(stamps, values):
                if stamp in records[day]:
                    raise ValueError("Repeated GFS timestamp across cache chunks")
                records[day][stamp] = value
        if 5 in records:
            day5_path = CONSERVATIVE / "day5_cache" / (
                "gfs_day5_{}_{}.json".format(cursor.date(), end.date()))
            obj5 = json.loads(day5_path.read_text(encoding="utf-8"))
            if obj5.get("error") or obj5.get("utc_offset_seconds") != -7 * 3600:
                raise ValueError("Invalid day5 GFS cache: {}".format(day5_path))
            h5 = obj5["hourly"]
            stamps5 = pd.DatetimeIndex(pd.to_datetime(h5["time"]))
            values5 = h5["temperature_2m_previous_day5"]
            if stamps5.has_duplicates or len(stamps5) != len(values5):
                raise ValueError("Invalid day5 time/value lengths")
            for stamp, value in zip(stamps5, values5):
                if stamp in records[5]:
                    raise ValueError("Repeated day5 timestamp across cache chunks")
                records[5][stamp] = value
        cursor = end + timedelta(days=1)
    weather = {k: np.full(len(dates), np.nan, np.float32) for k in records}
    for row, date in enumerate(dates):
        local = date - timedelta(hours=7)
        for day in records:
            value = records[day].get(local)
            if value is not None:
                weather[day][row] = float(value)
    return weather


def weather_blocks(index, weather, horizon, low, span):
    return [((weather[k + 2][index[:, None] + 24 * k + np.arange(24)[None, :]]
              - low) / span).astype(np.float32)
            for k in range(horizon // 24)]


def sun_position(dates, origins):
    """Exact solar-position recipe used in the evaluated feature assembly."""
    index = origins[:, None] + np.arange(24)[None, :]
    local = dates[index.reshape(-1)] - pd.Timedelta(hours=7)
    day = local.dayofyear.to_numpy()
    hour = local.hour.to_numpy() + local.minute.to_numpy() / 60.
    gamma = 2 * np.pi / 365. * (day - 1 + (hour - 12) / 24.)
    decl = (.006918 - .399912 * np.cos(gamma) + .070257 * np.sin(gamma)
            - .006758 * np.cos(2 * gamma) + .000907 * np.sin(2 * gamma)
            - .002697 * np.cos(3 * gamma) + .00148 * np.sin(3 * gamma))
    eq = 229.18 * (.000075 + .001868 * np.cos(gamma) - .032077 * np.sin(gamma)
                   - .014615 * np.cos(2 * gamma) - .040849 * np.sin(2 * gamma))
    solar_minutes = hour * 60 + eq + 4 * (-111.93) - 60 * (-7)
    ha = np.deg2rad(solar_minutes / 4 - 180)
    lat = np.deg2rad(33.42)
    cosine = np.sin(lat) * np.sin(decl) + np.cos(lat) * np.cos(decl) * np.cos(ha)
    return np.maximum(cosine, 0).reshape(-1, 24).astype(np.float32)


def lead_features(x, pieces, dates, origins, low, span):
    """Exact [history, 5 temperature, 3 solar] layout for each 24-h block."""
    extras = []
    for k, future_temp in enumerate(pieces):
        past_temp = x[:, 288:-4].reshape(-1, 24, 9)[:, :, 0]
        temp_c = future_temp * span + low
        degree = [np.maximum(temp_c - threshold, 0.) / span
                  for threshold in (18., 25., 32.)]
        sun = sun_position(dates, origins + 24 * k)
        warm = np.maximum(temp_c - 25., 0.) / span
        extras.append(np.concatenate((future_temp, future_temp - past_temp,
                                      *degree, sun, sun ** 2, warm * sun), axis=1))
    return np.concatenate([x] + extras, axis=1)


def cached_weather_files(dates, horizon):
    """Return missing local JSON chunks before legacy loaders can fetch them."""
    last = dates[-1].normalize()
    cursor = START
    missing = []
    while cursor <= last:
        end = min(cursor + timedelta(days=39), last)
        lead = HERE / "h96_leadtime_weather_robust_trainonly" / (
            "gfs_leads_{}_{}.json".format(cursor.date(), end.date()))
        if not lead.is_file():
            missing.append(str(lead))
        if horizon == 96:
            day5 = CONSERVATIVE / "day5_cache" / (
                "gfs_day5_{}_{}.json".format(cursor.date(), end.date()))
            if not day5.is_file():
                missing.append(str(day5))
        cursor = end + timedelta(days=1)
    return missing


def source_paths(horizon):
    if horizon == 24:
        return H24, None
    base = CONSERVATIVE / "h{}".format(horizon)
    return base / "validation_predictions.npz", base / "validation_result.json"


def load_reference(data, horizon):
    """Read the evaluated conservative output and its matched Ridge skip."""
    main_path, report_path = source_paths(horizon)
    old_path = OLD / "h{}".format(horizon) / "validation_predictions.npz"
    frozen_path = FROZEN / "h{}_frozen_blend.json".format(horizon)
    if not main_path.is_file() or not old_path.is_file() or not frozen_path.is_file():
        raise FileNotFoundError("Missing published H{} prediction or frozen weight".format(horizon))
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    weight = float(frozen["chosen_weight"])
    if not 0 <= weight <= 1:
        raise ValueError("Invalid frozen fusion weight")
    if report_path is not None:
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if report["data_sha256"] != data["input_sha256"] or report["dated_sha256"] != data["dated_sha256"]:
            raise ValueError("H{} reference belongs to changed source files".format(horizon))
        expected_fields = ["temperature_2m_previous_day{}".format(k)
                           for k in range(2, horizon // 24 + 2)]
        if report["forecast_fields"] != expected_fields:
            raise ValueError("H{} reference does not use the paper's conservative lead".format(horizon))
        if abs(float(report["old_training_only_fusion_weight_reused"]) - weight) > 1e-12:
            raise ValueError("H{} published weight differs from frozen training choice".format(horizon))
    with np.load(str(main_path), allow_pickle=False) as z:
        origins = z["origins"].copy()
        truth = z["actual"].copy()
        main = z["conservative_day2_robust" if horizon == 24 else "conservative_lead_weather"].copy()
        if not np.allclose(z["target_lower"], data["target_lower"]) or not np.allclose(
                z["target_width"], data["target_width"]):
            raise ValueError("H{} target scaling changed".format(horizon))
    with np.load(str(old_path), allow_pickle=False) as z:
        old_origins = z["origins"]
        position = np.searchsorted(old_origins, origins)
        if np.any(position >= len(old_origins)) or not np.array_equal(old_origins[position], origins):
            raise ValueError("H{} old matched-Ridge cohort does not contain conservative cohort".format(horizon))
        if not np.allclose(z["actual"][position], truth, atol=1e-6):
            raise ValueError("H{} archived target alignment changed".format(horizon))
        matched_ridge = z["matched_Ridge"][position].copy()
    if np.any(origins + horizon > data["val_end"]):
        raise ValueError("H{} validation origins cross the held-out boundary".format(horizon))
    if not np.allclose(batch.windows(data, origins, horizon)["truth"], truth, atol=1e-6):
        raise ValueError("H{} saved targets do not match current data".format(horizon))
    return origins, truth, main, matched_ridge, weight


def feature_columns(horizon, variant):
    """Select source coordinates BEFORE fitting a new training-only scaler."""
    if variant == "no_future":
        return np.arange(HIST)
    columns = list(range(HIST))
    for block in range(horizon // 24):
        first = HIST + block * BLOCK
        if variant == "no_temperature":
            # sun and sun^2 only; warm*sun is temperature-derived.
            columns.extend(range(first + 5 * 24, first + 7 * 24))
        elif variant == "no_solar":
            columns.extend(range(first, first + 5 * 24))
        else:
            columns.extend(range(first, first + BLOCK))
    return np.asarray(columns, dtype=np.int32)


def scaled_pair(fit, val):
    scaler = StandardScaler().fit(fit)
    return (np.clip(scaler.transform(fit), -6., 6.).astype(np.float32),
            np.clip(scaler.transform(val), -6., 6.).astype(np.float32))


def run_id(data, horizon, variant, origins, weight, fit_count):
    payload = {"version": VERSION, "variant": variant, "horizon": horizon,
               "weight": weight, "fit_count": fit_count,
               "input_sha256": data["input_sha256"],
               "dated_sha256": data["dated_sha256"],
               "origins_sha256": hashlib.sha256(origins.tobytes()).hexdigest(),
               "learner": "SGD epsilon=.003 L2=1e-4 seed=42+24*j+h max_iter=500",
               "ridge_alpha": ALPHA[horizon],
               "numpy_version": np.__version__,
               "sklearn_version": sklearn.__version__}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def atomic_npz(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.stem + ".tmp.npz")
    try:
        np.savez_compressed(str(temporary), **arrays)
        os.replace(str(temporary), str(path))
    finally:
        if temporary.exists():
            temporary.unlink()


def cached_or_fit_heads(directory, token, origins, x_fit, x_val, residual,
                        anchor, horizon):
    prediction = np.empty_like(anchor)
    for task in range(3):
        path = directory / "target_{}.npz".format(task)
        if path.is_file():
            with np.load(str(path), allow_pickle=False) as z:
                if (str(z["run_id"].item()) != token or
                        not np.array_equal(z["origins"], origins) or
                        z["prediction"].shape != (len(origins), horizon) or
                        not np.isfinite(z["prediction"]).all()):
                    raise ValueError("Refusing stale/incomplete cache: {}".format(path))
                prediction[:, :, task] = z["prediction"]
            print("  target {} resumed".format(task + 1), flush=True)
            continue
        for hour in range(horizon):
            model = SGDRegressor(
                loss="epsilon_insensitive", epsilon=.003,
                penalty="l2", alpha=1e-4, learning_rate="adaptive",
                eta0=.003, max_iter=500, tol=1e-4,
                random_state=42 + 24 * task + hour)
            model.fit(x_fit, residual[:, hour, task])
            prediction[:, hour, task] = anchor[:, hour, task] + model.predict(x_val)
        atomic_npz(path, run_id=np.asarray(token), origins=origins,
                   prediction=prediction[:, :, task])
        print("  target {} fitted and cached".format(task + 1), flush=True)
    return prediction


def score_sections(data, truth, prediction):
    half = len(truth) // 2
    return {key: batch.scores(data, truth[sl], prediction[sl])
            for key, sl in (("A", slice(0, half)),
                            ("B", slice(half, None)),
                            ("all", slice(None)))}


def run_one(data, frame, weather, horizon, variants):
    origins, truth, main, matched, weight = load_reference(data, horizon)
    fit_origins = batch.origins(data, horizon, "train")
    fit_weather = weather_blocks(fit_origins, weather, horizon, *temperature_scale(frame, data))
    val_weather = weather_blocks(origins, weather, horizon, *temperature_scale(frame, data))
    fit_mask = np.logical_and.reduce([np.isfinite(x).all(axis=1) for x in fit_weather])
    if not all(np.isfinite(x).all() for x in val_weather):
        raise ValueError("H{} published conservative cohort is not weather complete".format(horizon))
    fit_origins = fit_origins[fit_mask]
    fit_weather = [x[fit_mask] for x in fit_weather]
    expected_fit = 14890 - (horizon - 24) * 2
    expected_val = 4548 - (horizon - 24) * 2
    if len(fit_origins) != expected_fit or len(origins) != expected_val:
        raise ValueError("H{} expected {} / {} fit/validation origins, got {} / {}".format(
            horizon, expected_fit, expected_val, len(fit_origins), len(origins)))
    fit = batch.windows(data, fit_origins, horizon)
    val = batch.windows(data, origins, horizon)
    x_hist_fit = causal_24h_lag_features(data, fit_origins)
    x_hist_val = causal_24h_lag_features(data, origins)
    low, span = temperature_scale(frame, data)
    x_full_fit = lead_features(x_hist_fit, fit_weather, data["dates"], fit_origins, low, span)
    x_full_val = lead_features(x_hist_val, val_weather, data["dates"], origins, low, span)
    width = HIST + BLOCK * (horizon // 24)
    if x_full_fit.shape[1] != width or x_full_val.shape[1] != width or not np.array_equal(
            x_full_fit[:, :HIST], x_hist_fit):
        raise ValueError("H{} feature layout differs from evaluated model".format(horizon))
    print("H{}: {} fit / {} reused validation; lambda={:.2f}".format(
        horizon, len(fit_origins), len(origins), weight), flush=True)
    # A full-feature refit must reproduce the manuscript's frozen predictions.
    # The fit itself is optional: the evaluated predictions above are the anchor.
    predictions = {"main_frozen": main, "without_g": matched}
    if horizon == 24:
        predictions["without_R"] = main.copy()  # lambda_24 = 1 exactly
    else:
        # Recover robust g from the saved main fusion and matched Ridge.
        predictions["without_R"] = ((main - (1 - weight) * matched) / weight).astype(np.float32)
    for variant in variants:
        directory = OUT / "h{}".format(horizon) / variant
        token = run_id(data, horizon, variant, origins, weight, len(fit_origins))
        if variant == "same_feature_ridge":
            path = directory / "prediction.npz"
            if path.is_file():
                with np.load(str(path), allow_pickle=False) as z:
                    if str(z["run_id"].item()) != token or not np.array_equal(z["origins"], origins):
                        raise ValueError("Refusing stale cache: {}".format(path))
                    head = z["prediction"].copy()
            else:
                xf, xv = scaled_pair(x_full_fit, x_full_val)
                model = Ridge(alpha=ALPHA[horizon], solver="lsqr")
                model.fit(xf, (fit["truth"] - fit["weekly"]).reshape(len(fit_origins), -1))
                head = (val["weekly"] + model.predict(xv).reshape(-1, horizon, 3)).astype(np.float32)
                atomic_npz(path, run_id=np.asarray(token), origins=origins, prediction=head)
            prediction = (1 - weight) * matched + weight * head
        else:
            columns = feature_columns(horizon, variant)
            xf, xv = scaled_pair(x_full_fit[:, columns], x_full_val[:, columns])
            anchor_fit = fit["daily"] if variant == "daily_anchor" else fit["weekly"]
            anchor_val = val["daily"] if variant == "daily_anchor" else val["weekly"]
            head = cached_or_fit_heads(directory, token, origins, xf, xv,
                                       (fit["truth"] - anchor_fit).astype(np.float32),
                                       anchor_val, horizon)
            if variant == "daily_anchor":
                # Replace the anchor consistently in the Ridge skip as well.
                scaler = StandardScaler().fit(x_hist_fit)
                ridge = Ridge(alpha=ALPHA[horizon], solver="lsqr")
                ridge.fit(scaler.transform(x_hist_fit),
                          (fit["truth"] - fit["daily"]).reshape(len(fit_origins), -1))
                daily_ridge = val["daily"] + ridge.predict(
                    scaler.transform(x_hist_val)).reshape(-1, horizon, 3)
                prediction = (1 - weight) * daily_ridge + weight * head
            else:
                prediction = (1 - weight) * matched + weight * head
        if not np.isfinite(prediction).all():
            raise ValueError("Nonfinite prediction for {} H{}".format(variant, horizon))
        predictions[variant] = prediction.astype(np.float32)
        print("  {} complete".format(variant), flush=True)
    scores = {name: score_sections(data, truth, value)
              for name, value in predictions.items()}
    baseline_mape = float(np.mean(scores["main_frozen"]["all"]["MAPE_percent"]))
    report = {
        "status": "DESCRIPTIVE REUSED ASU VALIDATION; not an independent test",
        "version": VERSION, "horizon": horizon, "training_origins": len(fit_origins),
        "validation_origins": len(origins), "frozen_lambda": weight,
        "requested_variants": list(variants),
        "forecast_fields": ["temperature_2m_previous_day{}".format(k)
                            for k in range(2, horizon // 24 + 2)],
        "publication_timestamps_audited": False,
        "source_sha256": {"data": data["input_sha256"], "dates": data["dated_sha256"]},
        "software": {"numpy": np.__version__, "pandas": pd.__version__,
                     "scikit_learn": sklearn.__version__},
        "definitions": {
            "without_g": "matched 508-feature history Ridge alone (lambda=0)",
            "without_R": "conservative robust g alone (lambda=1); identical to main at 24 h",
            "no_future": "remove forecast temperature AND solar, retain history/calendar",
            "no_temperature": "retain future solar geometry, remove all future temperature and interactions",
            "no_solar": "retain future temperature, remove future solar and interactions",
            "same_feature_ridge": "same full Z; Ridge replaces robust head (solver, loss, penalty jointly differ)",
            "daily_anchor": "daily anchor in both robust and Ridge branches; lambda unchanged",
        },
        "scores": scores,
        "mean_mape_change_from_main_pp": {
            name: float(np.mean(row["all"]["MAPE_percent"]) - baseline_mape)
            for name, row in scores.items()},
        "warning": "Already explored validation; do not tune weights or claim independent confirmation from these results.",
    }
    destination = OUT / "h{}".format(horizon)
    destination.mkdir(parents=True, exist_ok=True)
    temporary = destination / "report.tmp.json"
    temporary.write_text(json.dumps(report, indent=2), encoding="utf-8")
    os.replace(str(temporary), str(destination / "report.json"))
    for name in predictions:
        print("  {:20s} mean MAPE {:.3f}% (delta {:+.3f} pp)".format(
            name, np.mean(scores[name]["all"]["MAPE_percent"]),
            report["mean_mape_change_from_main_pp"][name]), flush=True)


def write_summary(horizons):
    """Collect completed per-horizon JSONs into a paper-review CSV."""
    rows = []
    complete = set(horizons) == {24, 48, 72, 96}
    for horizon in horizons:
        path = OUT / "h{}".format(horizon) / "report.json"
        report = json.loads(path.read_text(encoding="utf-8"))
        complete = complete and set(report["requested_variants"]) == set(VARIANTS)
        for name, sections in report["scores"].items():
            score = sections["all"]
            rows.append({
                "horizon_h": horizon, "variant": name,
                "train_origins": report["training_origins"],
                "validation_origins": report["validation_origins"],
                "frozen_lambda": report["frozen_lambda"],
                "electric_MAE": score["MAE"][0],
                "cooling_MAE": score["MAE"][1],
                "heating_MAE": score["MAE"][2],
                "mean_MAPE_percent": float(np.mean(score["MAPE_percent"])),
                "delta_vs_main_pp": report["mean_mape_change_from_main_pp"][name],
            })
    label = "summary.csv" if complete else "summary_partial.csv"
    destination = OUT / label
    temporary = OUT / (label + ".tmp")
    pd.DataFrame(rows).to_csv(str(temporary), index=False, encoding="utf-8-sig")
    os.replace(str(temporary), str(destination))
    print("Combined comparison table: {}".format(destination), flush=True)


def temperature_scale(frame, data):
    observed = frame["temperature"].to_numpy(np.float32)[:data["train_end"]]
    low = float(observed.min())
    span = float(observed.max() - low)
    if span <= 0:
        raise ValueError("Invalid training-only temperature scale")
    return low, span


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--horizons", nargs="+", type=int,
                        default=[24, 48, 72, 96], choices=[24, 48, 72, 96])
    parser.add_argument("--variants", nargs="+", choices=VARIANTS,
                        default=list(VARIANTS))
    parser.add_argument("--check-only", action="store_true",
                        help="Verify inputs only; do not fit any models")
    parser.add_argument("--run", action="store_true",
                        help="Run all selected ablations (default when no mode is given)")
    args = parser.parse_args()
    if args.check_only and args.run:
        parser.error("Use --check-only or --run, not both")
    data, frame = load_prevalidation_data()
    missing = cached_weather_files(data["dates"], max(args.horizons))
    for horizon in args.horizons:
        origins, _, _, _, weight = load_reference(data, horizon)
        print("H{} reference: {} origins, frozen lambda {:.2f}".format(
            horizon, len(origins), weight), flush=True)
    if missing:
        print("Missing {} weather-cache chunks; first: {}".format(len(missing), missing[0]))
        raise FileNotFoundError("Archived weather cache is incomplete; no network request was made")
    if args.check_only:
        print("Inputs and published prediction cohorts verified; no model fitted.")
        return
    weather = read_weather_cache(data["dates"], max(args.horizons))
    for horizon in args.horizons:
        run_one(data, frame, weather, horizon, args.variants)
    write_summary(args.horizons)
    print("Finished. Reports: {}. Manuscript was not edited.".format(OUT))


if __name__ == "__main__":
    main()
