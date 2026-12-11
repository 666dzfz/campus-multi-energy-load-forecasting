# -*- coding: utf-8 -*-
"""TRAINING-ONLY H24 screen: known solar geometry + archived temperature.

Solar position is computed from issue-known timestamps and Tempe coordinates.
Future temperature is archived previous-day1 GFS, not future observations.
Select blend weights on training block A and audit on later B. No formal
validation or test labels are read or scored.
"""
from __future__ import print_function

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from run_h24_multiday_ridge_validation import prepare_data
from run_mt_timemixer_h24_gap_safe import DATED_CSV, MAIN_CSV, TRAIN_END
from screen_h24_archived_forecast_temperature import future_temperature, load_forecast
from screen_h24_cooling_forecast_temperature import features


HERE = Path(os.path.abspath(__file__)).parent
SOURCE = HERE / "h24_three_load_causal_calibration_trainonly" / "holdout_predictions.npz"
OUT = HERE / "h24_solar_temperature_trainonly"
NAMES = ("KW", "CHWTON", "HTmmBTU")


def sun_position(dates, origins):
    idx = origins[:, None]+np.arange(24)[None, :]
    local = dates[idx.reshape(-1)]-pd.Timedelta(hours=7)
    day = local.dayofyear.to_numpy()
    hour = local.hour.to_numpy()+local.minute.to_numpy()/60.
    gamma = 2*np.pi/365. * (day-1+(hour-12)/24.)
    decl = (.006918-.399912*np.cos(gamma)+.070257*np.sin(gamma)
            -.006758*np.cos(2*gamma)+.000907*np.sin(2*gamma)
            -.002697*np.cos(3*gamma)+.00148*np.sin(3*gamma))
    eq = 229.18*(.000075+.001868*np.cos(gamma)-.032077*np.sin(gamma)
                 -.014615*np.cos(2*gamma)-.040849*np.sin(2*gamma))
    solar_minutes = hour*60+eq+4*(-111.93)-60*(-7)
    ha = np.deg2rad(solar_minutes/4-180)
    lat = np.deg2rad(33.42)
    cosine = np.sin(lat)*np.sin(decl)+np.cos(lat)*np.cos(decl)*np.cos(ha)
    return np.maximum(cosine, 0).reshape(-1, 24).astype(np.float32)


def augmented(x, future_temp, dates, origins, low, span):
    base = features(x, future_temp, low, span)
    sun = sun_position(dates, origins)
    temp_c = future_temp*span+low
    warm = np.maximum(temp_c-25., 0.)/span
    return np.concatenate((base, sun, sun**2, warm*sun), axis=1)


def fit_predict(x_fit, y_fit, b_fit, x_hold, b_hold, alpha):
    scaler = StandardScaler().fit(x_fit)
    model = Ridge(alpha=alpha, solver="lsqr")
    model.fit(scaler.transform(x_fit), (y_fit-b_fit).reshape(len(x_fit), -1))
    return b_hold+model.predict(scaler.transform(x_hold)).reshape(-1, 24, 3)


def mae(a, p, scale, sl):
    return np.abs(a[sl]-p[sl]).mean(axis=(0, 1))*scale


def main():
    with np.load(str(SOURCE)) as z:
        held = z["origins"]
        truth = z["actual"]
        strong = z["reference"]
        scale = z["target_scale"]
    (x_train, y_train, b_train, t_train,
     _x_val, _y_val, _b_val, _t_val, _scale, _scaled) = prepare_data()
    dates = pd.DatetimeIndex(pd.to_datetime(pd.read_csv(
        DATED_CSV, usecols=["DATE"], nrows=TRAIN_END)["DATE"], errors="raise"))
    weather = load_forecast(dates)
    observed = pd.read_csv(MAIN_CSV, usecols=["temperature"],
                           nrows=TRAIN_END)["temperature"].to_numpy(np.float32)
    low, span = float(observed.min()), float(observed.max()-observed.min())
    fit_end = int(held[0])-24
    fit_rows = np.flatnonzero((t_train+23 < fit_end) &
                             np.isfinite(future_temperature(
                                 t_train, weather, low, span)).all(axis=1))
    index = {int(t): i for i,t in enumerate(t_train)}
    held_rows = np.asarray([index[int(t)] for t in held])
    if len(fit_rows) < 11000 or len(held) < 3000:
        raise RuntimeError("Insufficient matched training-only windows")
    if not np.allclose(y_train[held_rows], truth, atol=1e-5):
        raise RuntimeError("Holdout truth misaligned")
    tf = future_temperature(t_train[fit_rows], weather, low, span)
    th = future_temperature(held, weather, low, span)
    if not np.isfinite(th).all():
        raise RuntimeError("Missing held-out forecast weather")
    xf = augmented(x_train[fit_rows], tf, dates, t_train[fit_rows], low, span)
    xh = augmented(x_train[held_rows], th, dates, held, low, span)
    mid = len(held)//2
    before_a = mae(truth,strong,scale,slice(0,mid))
    before_b = mae(truth,strong,scale,slice(mid,None))
    candidates=[]
    for alpha in (10.,100.):
        solar=fit_predict(xf,y_train[fit_rows],b_train[fit_rows],
                          xh,b_train[held_rows],alpha)
        for weight in (.1,.25,.5,.75,1.):
            p=(1-weight)*strong+weight*solar
            a=mae(truth,p,scale,slice(0,mid))
            b=mae(truth,p,scale,slice(mid,None))
            candidates.append(dict(alpha=alpha,weight=weight,
                                   gain_A=(before_a-a).tolist(),
                                   gain_B=(before_b-b).tolist()))
    selected=max(candidates,key=lambda r:np.mean(r["gain_A"]))
    ga,gb=np.asarray(selected["gain_A"]),np.asarray(selected["gain_B"])
    passed=bool(np.all(ga>0) and np.all(gb>0) and
                ga.mean()>=10 and gb.mean()>=10)
    OUT.mkdir(exist_ok=True)
    with open(str(OUT/"screen_result.json"),"w",encoding="utf-8") as f:
        json.dump(dict(status="TRAINING ONLY; no formal validation/test",
                       fit_origins=len(fit_rows),holdout_origins=len(held),
                       candidates=candidates,selected=selected,
                       passed_gate=passed),f,indent=2)
    print("TRAINING ONLY: {} fit / {} holdout origins".format(len(fit_rows),len(held)))
    print("Selected alpha {:g}, weight {:.2f}".format(
        selected["alpha"],selected["weight"]))
    for i,name in enumerate(NAMES):
        print("{} gains: A {:+.2f}, B {:+.2f}".format(name,ga[i],gb[i]))
    print("Three-load mean gains: A {:+.2f}, B {:+.2f}; gate {}".format(
        ga.mean(),gb.mean(),"PASSED" if passed else "FAILED"))
    print("No formal validation or test rows scored.")


if __name__ == "__main__":
    main()
