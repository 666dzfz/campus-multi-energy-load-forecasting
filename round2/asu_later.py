"""Fit the original 24 h algorithm once and evaluate both chronological blocks."""
import torch
import numpy as np, pandas as pd, json, sys
from pathlib import Path
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent))
from run_h24_conservative_lead_validation import batch,load_leads,lead_features,causal_24h_lag_features,SGDRegressor,StandardScaler
d=batch.load_dataset('main')
dates=d['dates']
g=load_leads(dates[:d['val_end']])[2]
j=json.loads((root/'gfs_later.json').read_text('utf8'))
assert j['utc_offset_seconds']==-25200
a=j['hourly']
w=dict(zip(pd.to_datetime(a['time']),a['temperature_2m_previous_day2']))
for file in (root.parent/'h96_leadtime_weather_robust_trainonly').glob('gfs_leads_*09-23.json'):
 a=json.loads(file.read_text('utf8'))['hourly']
 w.update(zip(pd.to_datetime(a['time']),a['temperature_2m_previous_day2']))
weather=np.r_[g,np.array([w.get(t-pd.Timedelta(hours=7),np.nan) for t in dates[d['val_end']:]],dtype=np.float32)]
temp=pd.read_csv(batch.MAIN_CSV)['temperature'].to_numpy(np.float32)[:d['train_end']]
lo,span=float(temp.min()),float(temp.max())-float(temp.min())
def block(split):
 i=batch.origins(d,24,split)
 v=weather[i[:,None]+np.arange(24)]
 keep=np.isfinite(v).all(1)
 print(split,len(i),keep.sum(),dates[i[0]],dates[i[-1]+23],flush=True)
 if split=='test':
  global complete
  complete=keep.copy()
  hist=pd.read_csv(batch.MAIN_CSV)['temperature'].to_numpy(np.float32)
  v=np.where(np.isfinite(v),v,hist[i[:,None]-24+np.arange(24)])
  keep[:]=True
 i=i[keep]
 assert len(i)=={'train':14890,'val':4548,'test':2358}[split]
 x=causal_24h_lag_features(d,i)
 feat=lead_features(x,[((v[keep]-lo)/span).astype(np.float32)],dates,i,lo,span)
 return feat,batch.windows(d,i,24),i
x,y,_=block('train')
v,b,iv=block('val')
t,c,it=block('test')
sc=StandardScaler().fit(x)
x,z=[np.clip(sc.transform(f),-6,6).astype(np.float32) for f in (x,np.concatenate([v,t]))]
out=np.concatenate([b['weekly'],c['weekly']]).copy()
for k in range(3):
 for h in range(24):
  m=SGDRegressor(loss='epsilon_insensitive',epsilon=.003,penalty='l2',alpha=1e-4,learning_rate='adaptive',eta0=.003,max_iter=500,tol=1e-4,random_state=42+24*k+h)
  m.fit(x,y['truth'][:,h,k]-y['weekly'][:,h,k])
  out[:,h,k]+=m.predict(z)
 print('target',k,flush=True)
report={}
for key,actual,pred in [('validation',b['truth'],out[:len(iv)]),('later',c['truth'],out[len(iv):])]:
 scores=batch.scores(d,actual,pred)
 scores['mean']=float(np.mean(scores['MAPE_percent']))
 report[key]=scores
q=batch.scores(d,c['truth'][complete],out[len(iv):][complete])
report.update(complete_n=int(complete.sum()),complete_mape=float(np.mean(q['MAPE_percent'])))
print(report)
assert round(report['validation']['mean'],3)==5.692
(root/'asu_results.json').write_text(json.dumps(report,indent=2))
