"""Check MCV on frozen assignments; never regenerate or retune candidates."""
import argparse,sys,hashlib,json
from pathlib import Path
import numpy as np,pandas as pd
from scipy.spatial.distance import cdist
p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--cache',type=Path,required=True);p.add_argument('--additional-cache',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();sys.path.insert(0,str(a.base/'code'));from connectivity_core import graphs_for,score4
r=a.base/'results';rows=[];a.out.parent.mkdir(exist_ok=True,parents=True)
for phase,registry in [('primary',pd.read_csv(r/'run_registry.csv').query("phase=='external'")),('additional',pd.read_csv(r/'additional_external/registry.csv'))]:
 for t in registry.itertuples():
  if phase=='primary': X=np.loadtxt(a.cache/f'{t.dataset}.data.gz');folder=r/'replay/cases'/('external__'+t.dataset.replace('/','_')+'__0')
  else:
   q=a.additional_cache/(t.dataset+'.npz')
   if not q.exists():continue
   X=np.load(q)['X'];folder=r/'additional_external/cases'/f'additional_external__{t.dataset}__0'
  h=hashlib.sha256(np.ascontiguousarray(X).tobytes()).hexdigest();assert h==t.data_sha256
  z=np.load(folder/'labels.npz')['labels'];d=pd.read_csv(folder/'scores.csv').sort_values('candidate_id');graphs=graphs_for(cdist(X,X));v=np.array([np.mean([score4(y,len(np.unique(y)),*g)[1] for g in graphs]) for y in z]);m=d.MCV.to_numpy();delta=float(np.max(abs(v-m)));rows.append(dict(phase=phase,dataset=t.dataset,candidates=len(z),max_delta=delta,above_1e_12=int((abs(v-m)>1e-12).sum()),same_selection=int(np.argmax(v)==np.argmax(m))));print(phase,t.dataset,len(z),delta,flush=True)
 pd.DataFrame(rows).to_csv(a.out,index=False)
