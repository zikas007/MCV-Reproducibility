"""Descriptive expanded rankings and matched-pool proxy comparisons."""
import numpy as np,pandas as pd
from pathlib import Path
from scipy.stats import binomtest,wilcoxon,rankdata
from comparator_audit import summarize
p=Path('results/comparator_audit');d=pd.read_csv(p/'scores.csv')
for f,cols in [('results/official_dbcv/comparison.csv',['DBCV_official']),('results/official_dcsi/comparison.csv',['author_pair_all','author_pair_adapted']),('results/audit/dunn_scores.csv',['Dunn'])]:
 a=pd.read_csv(f);d=d.merge(a[['dataset','candidate_id']+cols],on=['dataset','candidate_id'],validate='one_to_one')
methods=['MCV','Dunn','CVNN_L','CVNN_fpc_R','GPVI_paper_R','GPVI_code_R','author_pair_all','author_pair_adapted','DBCV_official','Silhouette','DB','CH'];s,t=summarize(d,methods);s.to_csv(p/'expanded_selections.csv',index=False);t.to_csv(p/'expanded_summary.csv',index=False)
s['exact']=(s.K==s.Ktrue).astype(int);s['relerr']=abs((s.K-s.Ktrue)/s.Ktrue);r=[]
for metric,sign in [('exact',-1),('relerr',1),('ARI',-1)]:
 g=s.pivot(index='dataset',columns='method',values=metric);rr=np.apply_along_axis(rankdata,1,sign*g.to_numpy()).mean(0);r.extend(dict(metric=metric,method=m,mean_rank=v) for m,v in zip(g.columns,rr))
pd.DataFrame(r).to_csv(p/'expanded_ranks.csv',index=False)
rows=[]
for metric in ['exact','relerr','ARI']:
 g=s.pivot(index='dataset',columns='method',values=metric);a=[]
 for m in methods[1:]:
  z=g.MCV-g[m];nz=z[z!=0]
  if metric=='exact':pv=binomtest(int((nz>0).sum()),len(nz),.5).pvalue if len(nz) else 1.
  else:pv=wilcoxon(z).pvalue if len(nz) else 1.
  a.append(dict(metric=metric,comparator=m,mean_delta=z.mean(),p=pv))
 a.sort(key=lambda x:x['p']);v=0
 for i,x in enumerate(a):v=max(v,min(1,x['p']*(len(a)-i)));x['holm']=v;rows.append(x)
pd.DataFrame(rows).to_csv(p/'expanded_paired_tests.csv',index=False)
finite=d[np.isfinite(d.DCVI_all_proxy)&np.isfinite(d.DCVI_core_proxy)];s,t=summarize(finite,['MCV','DCVI_all_proxy','DCVI_core_proxy']);s.to_csv(p/'proxy_matched_selections.csv',index=False);t.to_csv(p/'proxy_matched_summary.csv',index=False)
print('expanded ranks',pd.DataFrame(r).pivot(index='method',columns='metric',values='mean_rank'));print(t.to_string(index=False))
