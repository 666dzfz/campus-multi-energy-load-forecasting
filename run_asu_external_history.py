"""Supplementary ASU MES-Diff history-only benchmark. Run without arguments.
Time is relative. A 1-row step is assumed hourly. No weather, calendar,
fusion, or claim of evaluation of the complete manuscript model.
"""
import os
import sys
import csv
from pathlib import Path
dll = Path(sys.prefix) / 'Library' / 'bin'
if dll.is_dir():
    os.environ['PATH'] = str(dll) + os.pathsep + os.environ.get('PATH', '')
    if hasattr(os, 'add_dll_directory'):
        dll_handle = os.add_dll_directory(str(dll))
for key in ['MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS']:
    os.environ[key] = '1'
import numpy as np
from sklearn.linear_model import Ridge, SGDRegressor
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent / 'asu_external'
NAMES = ['Electricity','Cooling_Chillwater','Heating_Steam']

def main():
    path = ROOT / 'Tempe_MESDiff_targets.csv'
    with path.open(encoding='utf-8-sig') as src:
        assert next(csv.reader(src)) == ['relative_hour'] + NAMES
    data = np.loadtxt(str(path), delimiter=',', skiprows=1)
    assert data.shape == (5265,4) and np.array_equal(data[:,0], np.arange(len(data)))
    y = data[:,1:]
    assert np.isfinite(y).all() and (y>0).all()
    cut = int(len(y)*0.8)
    span = np.ptp(y[:cut],axis=0)
    assert np.all(span>0)
    rows = []
    print('First 4212 rows for fitting. Last 1053 for rolling evaluation. No tuning.')
    for h in (24,48,72,96):
        # t is the first prediction step. Training and test targets never intersect.
        fit = np.arange(168,cut-h+1)
        test = np.arange(cut,len(y)-h+1)
        assert fit[-1]+h <= test[0]
        t = np.r_[fit,test][:,None]
        n = len(fit)
        idx = t + np.arange(h)
        weekly = y[idx-168]
        truth = y[idx[n:]]
        daily = y[test[:,None]-24+np.arange(h)%24]
        # Same past 168 x 3 observations and same weekly reference for both fits.
        x = y[t+np.arange(-168,0)].reshape(len(t),-1)
        scale = StandardScaler().fit(x[:n])
        x = scale.transform(x)
        r = (y[idx[:n]]-weekly[:n])/span
        ridge = Ridge(alpha=100. if h==96 else 10.,solver='cholesky')
        ridge.fit(x[:n], r.reshape(n,-1))
        rp = weekly[n:]+ridge.predict(x[n:]).reshape(-1,h,3)*span
        ep = weekly[n:].copy()
        print('H{} fit={} test={}'.format(h,n,len(test)),flush=True)
        for j in range(3):
            for k in range(h):
                m = SGDRegressor(loss='epsilon_insensitive',epsilon=.003,alpha=.0001,
                    penalty='l2',learning_rate='adaptive',eta0=.003,max_iter=500,
                    tol=.0001,random_state=42+24*j+k)
                m.fit(x[:n],r[:,k,j])
                ep[:,k,j] += span[j]*m.predict(x[n:])
            print('  fitted '+NAMES[j],flush=True)
        for label,p in [('Daily repeat',daily),('Weekly repeat',weekly[n:]),
                         ('Weekly + Ridge',rp),('Weekly + epsilon',ep)]:
            assert np.isfinite(p).all()
            err = abs(truth-p)
            mape = (100*err/truth).mean(axis=(0,1))
            mae = err.mean(axis=(0,1))
            rows.append([h,label,n,len(test),*mape,mape.mean(),*mae])
            print('  {} mean MAPE {:.3f}%'.format(label,mape.mean()),flush=True)
    out = ROOT / 'history_only_results.csv'
    with out.open('w',newline='',encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['H','model','fit_origins','test_origins','MAPE_E_pct','MAPE_C_pct',
                    'MAPE_H_pct','mean_MAPE_pct','MAE_E','MAE_C','MAE_H'])
        w.writerows(rows)
    print('Saved',out)

if __name__ == '__main__':
    main()
