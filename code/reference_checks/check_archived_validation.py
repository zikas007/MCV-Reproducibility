"""Verify archived reference results and additional candidate metrics; run from repository root."""
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, adjusted_mutual_info_score
r=Path('results'); base=pd.read_csv(r/'comparator_audit/scores.csv'); keys=['dataset','candidate_id']
for folder,col,ref,minimum in [('official_cvnn','CVNN_fpc_author','CVNN_fpc_R',True),('official_gpvi','GPVI_author','GPVI_code_R',False),('official_dbcv_repeat','DBCV_official','DBCV_R',False)]:
    d=pd.read_csv(r/folder/'comparison.csv'); s=pd.read_csv(r/folder/'selections.csv'); assert len(d)==1807 and len(s)==26 and s.same_selection.all()
    x=d[keys+[col]].merge(base[keys+[ref]],on=keys,validate='one_to_one'); assert len(x)==1807 and np.isfinite(x[col]).all()
    delta=abs(x[col]-x[ref]); print(folder,'max delta',delta.max(),'above 1e-12',(delta>1e-12).sum())
    for name,g in d.groupby('dataset'):
        cid=int(s.loc[s.dataset==name,'candidate_id' if 'candidate_id' in s else 'official_id'].iloc[0]); v=float(g.loc[g.candidate_id==cid,col].iloc[0]); assert abs(v-(g[col].min() if minimum else g[col].max()))<1e-12
p=r/'additional_external'; reg=pd.read_csv(p/'registry.csv'); d=pd.read_csv(p/'scores.csv'); s=pd.read_csv(p/'selections.csv'); n=0
for a in reg.itertuples():
    f=np.load(p/'cases'/f'additional_external__{a.dataset}__0'/'labels.npz'); y,z=f['reference'],f['labels']; assert len(y)==a.n and len(z)==a.candidates
    assert hashlib.sha256(np.ascontiguousarray(y).tobytes()).hexdigest()==a.reference_sha256
    g=d[d.dataset==a.dataset].sort_values('candidate_id'); assert list(g.candidate_id)==list(range(len(z)))
    assert np.array_equal(g.K,[len(np.unique(v)) for v in z]); assert np.allclose(g.ARI,[adjusted_rand_score(y,v) for v in z],atol=1e-12,rtol=0); assert np.allclose(g.AMI,[adjusted_mutual_info_score(y,v) for v in z],atol=1e-12,rtol=0)
    for t in s[s.dataset==a.dataset].itertuples():
        idx=g[t.method].idxmin() if t.method in ['CVNN_L','CVNN_fpc_R','DB','DCVI_all_proxy','DCVI_core_proxy'] else g[t.method].idxmax(); assert int(g.loc[idx,'candidate_id'])==t.candidate_id; n+=1
print('Extension:',len(reg),'datasets,',len(d),'candidates,',n,'selections verified')
