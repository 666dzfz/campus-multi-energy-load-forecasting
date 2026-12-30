from pathlib import Path
import csv, hashlib, numpy as np
root=Path(__file__).resolve().parent
tree=(root/'manifest.txt').read_text(encoding='utf8').splitlines()
cols=[]
for name,i in [('elec',199),('cool',160),('steam',238)]:
    f=root/(name+'.npy')
    data=f.read_bytes()
    assert hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()==tree[i+2].split('"')[3]
    a=np.load(f,allow_pickle=False).reshape(-1,24)
    assert np.isfinite(a).all()
    v=np.r_[a[:,0],a[-1,1:]]
    windows=np.lib.stride_tricks.sliding_window_view(v,24)
    err=np.max(abs(windows-a))
    print(name,a.shape,len(v),err,v.min(),v.max())
    assert np.allclose(windows,a,rtol=2e-6,atol=0.01)
    cols.append(v)
with (root/'Tempe_MESDiff_targets.csv').open('w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['relative_hour','Electricity','Cooling_Chillwater','Heating_Steam'])
    for i,row in enumerate(zip(*cols)): w.writerow([i,*row])

