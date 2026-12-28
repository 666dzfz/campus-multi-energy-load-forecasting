"""Kitakyushu. Frozen predictions from the original experiment, power in kW."""
from pathlib import Path

import json,hashlib
import pandas as pd
import numpy as np
root=Path(__file__).resolve().parent
base=root/'kitakyushu'
def loads(year):
 p=next((base/'loads').glob('*%d.xlsx'%year))
 f=pd.read_excel(p)
 assert pd.DatetimeIndex(pd.to_datetime(f.Date)).equals(pd.date_range(str(year)+'-01-01',periods=len(f),freq='h'))
 return f[['Electricity load (kW)','Cooling load (kW)','Heating load (kW)']].values.astype(float)
ref=loads(2020)
scale=np.abs(ref[168:]-ref[:-168]).mean(0)
train=loads(2021)
y=np.vstack([train,loads(2022)])
assert len(train)==8760 and np.isfinite(y).all()
def design(i):
 x=y[i[:,None]+np.arange(-168,0)]
 x=(x-x[:,-1:]).transpose(0,2,1).reshape(-1,168)
 return np.column_stack([x,np.ones(len(x))])
results={}
for h in [24,48,72,96]:
 d=base/'frozen_2022_test_once'/('h%d'%h)
 info=json.loads((d/'result.json').read_text())
 assert np.allclose(scale,info['reference_scale_2020_kw'])
 path=d/'predictions.npz'
 assert hashlib.sha256(path.read_bytes()).hexdigest()==info['predictions_sha256']
 z=np.load(str(path),allow_pickle=False)
 i=np.arange(len(train),len(y)-h+1)
 assert np.array_equal(z['origin_time'],pd.date_range('2022-01-01',periods=len(i),freq='h').values)
 lead=np.arange(h)
 truth=y[i[:,None]+lead]
 assert np.allclose(truth,z['truth_kw']) and len(i)==info['test_origins']
 fit=np.arange(168,len(train)-h+1)
 assert len(fit)==info['training_origins']
 target=(y[fit[:,None]+lead]-y[fit-1,None]).transpose(0,2,1).reshape(-1,h)
 coef=np.linalg.lstsq(design(fit),target,rcond=None)[0]
 nlinear=(design(i)@coef).reshape(len(i),3,h).transpose(0,2,1)+y[i-1,None]
 models={'daily':y[i[:,None]-24+lead%24],'weekly':y[i[:,None]-168+lead],'NLinear':nlinear,'Ridge':z['ridge_kw'],'correction':z['robust_kw']}
 def score(p):
  e=np.abs(p-truth)
  mae=e.mean((0,1))
  return {'mae':mae.tolist(),'macro':float((mae/scale).mean()),'active':[float(e[:,:,j][truth[:,:,j]>0].mean()) for j in range(3)],'negative':int((p<0).sum())}
 rec={}
 for name,p in models.items():
  rec[name]=score(p)
  rec[name+'_clip']=score(np.maximum(0,p))
 for suffix in ('','_clip'):
  rec['gain'+suffix]=100*(1-rec['correction'+suffix]['macro']/rec['Ridge'+suffix]['macro'])
 results[h]=rec
 print(h,rec['gain'],rec['gain_clip'],flush=True)
(root/'kit_results.json').write_text(json.dumps(results,indent=2))

