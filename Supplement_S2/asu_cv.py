"""Table 9. Recalculate corrected daily and weekly CV(RMSE) from the ablation reports.
Run with python asu_cv.py path/to/repository/data/asu_processed.csv
Optional second argument: path to .../sklearn_0_23_1 to regenerate the summary.
"""
import json, sys, hashlib
from pathlib import Path
import numpy as np
import pandas as pd

dest = Path(__file__).resolve().parent
def extract(folder):
    records = {}
    for h in (24,48,72,96):
        sub = folder / ('h%d'%h)
        report = json.loads((sub/'report.json').read_text(encoding='utf8'))
        arrays = [np.load(sub/'daily_anchor'/('target_%d.npz'%j))['origins'] for j in range(3)]
        origins = arrays[0]
        assert all(np.array_equal(origins,v) for v in arrays)
        assert np.all(np.diff(origins)>0) and len(origins)==report['validation_origins']
        runs = [[int(v[0]),int(v[-1])+1] for v in np.split(origins, np.where(np.diff(origins)>1)[0]+1)]
        records[str(h)] = dict(sha256=report['source_sha256']['data'],origin_ranges=runs,
            scores={key:report['scores'][key]['all'] for key in ('main_frozen','daily_anchor')})
    return records

if __name__=='__main__':
    csv = Path(sys.argv[1])
    source = dest/'ablation_summary.json'
    if len(sys.argv)>2:
        source.write_text(json.dumps(extract(Path(sys.argv[2])),indent=2),encoding='utf8')
    values = pd.read_csv(csv)[['KW','CHWTON','HTmmBTU']].values.astype(float)
    out = {}
    for horizon,d in json.loads(source.read_text(encoding='utf8')).items():
        assert hashlib.sha256(csv.read_bytes()).hexdigest()==d['sha256']
        origins = np.concatenate([np.arange(*a) for a in d['origin_ranges']])
        idx = origins[:,None]+np.arange(int(horizon))
        assert idx.min()>=16664 and idx.max()<21426
        mu = values[idx].mean((0,1))
        out[horizon] = {key:(100*np.array(score['RMSE'])/mu).tolist() for key,score in d['scores'].items()}
        print(horizon,len(origins),np.round(out[horizon]['daily_anchor'],2))
    (dest/'cv_results.json').write_text(json.dumps(out,indent=2),encoding='utf8')
