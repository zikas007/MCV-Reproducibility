"""Compare selectors on the fixed DCSI default eligibility subset; no retuning."""
from pathlib import Path
import argparse
import pandas as pd
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--base',type=Path,default=Path('.'));a=p.parse_args();root=a.base
out=root/'results/official_dcsi';c=pd.read_csv(out/'comparison.csv');s=pd.concat([pd.read_csv(f) for f in sorted((root/'results/replay/cases').glob('external__*/scores.csv'))],ignore_index=True)
assert len(s)==len(c)==1807
cols=['dataset','candidate_id','K','Ktrue','ARI','AMI','MCV','min_size']
d=c.merge(s[cols],on=['dataset','candidate_id'],validate='one_to_one');assert len(d)==1807
assert np.array_equal(d.author_RW_default.notna(),d.min_size>10)
assert (d.all_status=='ok').all() and (d.adapted_status=='ok').all()
for col,ref in [('DCSI_all','author_pair_all'),('DCSI_adaptive','author_pair_adapted')]:
 assert np.max(np.abs(d[col]-d[ref]))<1e-12
res=[]
for name,g in d.groupby('dataset',sort=True):
 g=g[g.author_RW_default.notna()].sort_values('candidate_id');assert len(g)
 for m in ['MCV','author_pair_all','author_pair_adapted','author_RW_default']:
  row=g.loc[g[m].idxmax()];res.append(dict(dataset=name,method=m,eligible=len(g),candidate_id=int(row.candidate_id),K=int(row.K),Ktrue=int(row.Ktrue),ARI=row.ARI,AMI=row.AMI))
r=pd.DataFrame(res);r.to_csv(out/'matched_pool_selections.csv',index=False)
rows=[]
for m,g in r.groupby('method'):
 rows.append(dict(method=m,datasets=len(g),eligible_candidates=g.eligible.sum(),exact=int((g.K==g.Ktrue).sum()),relative_RMSE=np.sqrt(np.mean(((g.K-g.Ktrue)/g.Ktrue)**2)),mean_ARI=g.ARI.mean(),mean_AMI=g.AMI.mean()))
pd.DataFrame(rows).to_csv(out/'matched_pool_summary.csv',index=False);print(pd.DataFrame(rows).to_string(index=False))
