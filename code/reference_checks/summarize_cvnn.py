from pathlib import Path
import numpy as np,pandas as pd
p=Path('official_cvnn');a=pd.read_csv(p/'author_scores.csv').merge(pd.read_csv('results/comparator_audit/scores.csv'),on=['dataset','candidate_id'],validate='one_to_one');a['abs_delta']=abs(a.CVNN_fpc_author-a.CVNN_fpc_R);a.to_csv(p/'comparison.csv',index=False);s=[]
for name,g in a.groupby('dataset'):
 f=g[np.isfinite(g.CVNN_fpc_author)]
 if len(f):
  x=f.loc[f.CVNN_fpc_author.idxmin()];s.append(dict(dataset=name,finite=len(f),total=len(g),candidate_id=x.candidate_id,same_selection=x.candidate_id==g.loc[g.CVNN_fpc_R.idxmin()].candidate_id,K=x.K,Ktrue=x.Ktrue,ARI=x.ARI))
pd.DataFrame(s).to_csv(p/'selections.csv',index=False);print('finite',np.isfinite(a.CVNN_fpc_author).sum(),'max delta',a.abs_delta.max(),'same selection',sum(x['same_selection'] for x in s))
