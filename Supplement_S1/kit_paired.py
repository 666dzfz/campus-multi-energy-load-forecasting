"""Paired circular moving-block bootstrap and operating-regime accounting.
Run beside kit_compare.py after preparing Kitakyushu predictions.
"""
import hashlib
import json
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parent
def paired(a, length, seed):
    rng = np.random.default_rng(seed)
    n = len(a)
    prefix = np.vstack([np.zeros(a.shape[1]), np.cumsum(np.vstack([a, a[:length]]), axis=0)])
    starts = rng.integers(0, n, (10000, (n + length - 1) // length))
    widths = np.minimum(length, n - np.arange(starts.shape[1]) * length)
    totals = (prefix[starts + widths] - prefix[starts]).sum(axis=1)
    gains = 100 * (1 - totals[:, 1] / totals[:, 0])
    return np.percentile(gains, [2.5, 97.5]).tolist()

def evaluate(h):
    folder = root / 'kitakyushu' / 'frozen_2022_test_once' / ('h%d' % h)
    meta = json.loads((folder/'result.json').read_text(encoding='utf8'))
    path = folder/'predictions.npz'
    assert hashlib.sha256(path.read_bytes()).hexdigest() == meta['predictions_sha256']
    with np.load(path, allow_pickle=False) as z:
        y = z['truth_kw']
        assert y.shape == (meta['test_origins'], h, 3) and np.all(y >= 0)
        assert np.all(np.diff(z['origin_time']) == np.timedelta64(1, 'h'))
        er, ec = [np.abs(np.maximum(0, z[key]) - y) for key in ('ridge_kw','robust_kw')]
    scale = np.asarray(meta['reference_scale_2020_kw'])
    scores = np.column_stack([(e.mean(axis=1)/scale).mean(axis=1) for e in (er,ec)])
    gain = 100*(1 - scores[:,1].mean()/scores[:,0].mean())
    result = dict(gain_pct=float(gain), origins=len(y))
    for block in (168,336):
        result['interval_%d' % block] = paired(scores,block,4736116+h+block)
    for j,label in [(1,'cooling'),(2,'heating')]:
        delta = er[:,:,j] - ec[:,:,j]
        zero = y[:,:,j] == 0
        contributions = [float(delta[m].sum()/delta.size) for m in [zero,~zero]]
        assert np.isclose(sum(contributions),delta.mean())
        result[label] = dict(zero_kw=contributions[0],active_kw=contributions[1],
            total_kw=float(delta.mean()),positive_hour_mae_difference_kw=float(delta[~zero].mean()))
    return result

if __name__ == '__main__':
    results = {h:evaluate(h) for h in (24,48,72,96)}
    (root/'kit_paired.json').write_text(json.dumps(results,indent=2),encoding='utf8')
    for h, d in results.items():
        print(h,d)
