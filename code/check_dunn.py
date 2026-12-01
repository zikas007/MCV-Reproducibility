"""Independent matrix-block check of all 1,807 Dunn values."""
import argparse, numpy as np, pandas as pd
from pathlib import Path
from scipy.spatial.distance import cdist
p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--base',type=Path,required=True);p.add_argument('--audit',type=Path,required=True);a=p.parse_args();d=pd.read_csv(a.audit/'dunn_scores.csv');rows=[]
for name,df in d.groupby('dataset'):
 X=np.loadtxt(a.source/'external/input_cache'/f'{name}.data.gz');D=cdist(X,X);Z=np.load(a.base/'results/replay/cases'/('external__'+name.replace('/','_')+'__0')/'labels.npz')['labels']
 for r in df.itertuples():
  z=Z[int(r.candidate_id)];g=[np.flatnonzero(z==c) for c in np.unique(z)];mx=max(D[np.ix_(i,i)].max() for i in g);mn=min(D[np.ix_(i,j)].min() for k,i in enumerate(g) for j in g[:k]);v=mn/mx if mx else np.nan;rows.append(dict(dataset=name,candidate_id=r.candidate_id,archived=r.Dunn,independent=v,abs_delta=abs(r.Dunn-v)))
q=pd.DataFrame(rows);q.to_csv(a.audit/'dunn_independent_check.csv',index=False);assert len(q)==1807 and q.abs_delta.max()<1e-12;print(len(q),q.abs_delta.max())
