import argparse,json,hashlib
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import binomtest,wilcoxon,rankdata
from sklearn.metrics import adjusted_rand_score,adjusted_mutual_info_score
p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();r=a.base/'results';o=a.out;o.mkdir(parents=True,exist_ok=True)
s=pd.read_csv(r/'validation_summary/external_selections.csv');rows=[];audit=[];pool=[];eps=1e-12
for phase in ['primary','additional']:
 for name,g in s[s.phase==phase].groupby('dataset'):
  folder=(r/'replay/cases'/('external__'+name.replace('/','_')+'__0')) if phase=='primary' else (r/'additional_external/cases'/('additional_external__'+name+'__0'))
  z=np.load(folder/'labels.npz');Y,Z=z['reference'],z['labels'];d=pd.read_csv(folder/'scores.csv').sort_values('candidate_id');meta=json.loads((folder/'meta.json').read_text());assert len(Z)==len(d)==meta['unique'];assert hashlib.sha256(np.ascontiguousarray(Y).tobytes()).hexdigest()==meta['reference_sha256'];assert list(d.candidate_id)==list(range(len(Z)))
  kval=np.array([len(np.unique(v)) for v in Z]);ari=np.array([adjusted_rand_score(Y,v) for v in Z]);ami=np.array([adjusted_mutual_info_score(Y,v) for v in Z]);assert (kval==d.K).all();assert np.max(abs(ari-d.ARI))<eps;assert np.max(abs(ami-d.AMI))<eps
  kt=len(np.unique(Y));assert (d.Ktrue==kt).all();assert len({v.tobytes() for v in Z})==len(Z);assert all(np.min(np.unique(v,return_counts=True)[1])>=3 for v in Z);assert np.isfinite(d.MCV).all()
  m=d.MCV.to_numpy();ix=int(np.argmax(m));mcv=g[g.method=='MCV'].iloc[0];assert ix==mcv.candidate_id;assert np.allclose(m,d[['k5','k10','k15','k20','k30']].mean(axis=1),atol=eps,rtol=0)
  exact=(kval==kt);topk=np.max(m[exact]) if exact.any() else np.nan;best_correct=int(np.argmax(np.where(exact,m,-np.inf))) if exact.any() else -1
  pool.append(dict(phase=phase,dataset=name,n=len(Y),candidates=len(Z),Ktrue=kt,K=int(kval[ix]),ARI=float(ari[ix]),oracle_ARI=float(ari.max()),oracle_Ktrue_ARI=float(ari[exact].max()) if exact.any() else np.nan,exact_K_candidates=int(exact.sum()),score_margin_correct_K=float(m[ix]-topk),ARI_best_MCV_at_Ktrue=float(ari[best_correct]) if best_correct>=0 else np.nan,regret=float(ari.max()-ari[ix]),boundary_K10=int(kval[ix]==10)))
  for t in g.itertuples():
   i=int(t.candidate_id);assert t.K==kval[i] and t.Ktrue==kt and abs(t.ARI-ari[i])<eps and abs(t.AMI-ami[i])<eps;rows.append(dict(phase=phase,dataset=name,method=t.method,K=int(kval[i]),Ktrue=kt,ARI=ari[i],AMI=ami[i],candidate_id=i))
  audit.append(dict(phase=phase,dataset=name,candidates=len(Z),max_ARI_delta=float(np.max(abs(ari-d.ARI))),max_AMI_delta=float(np.max(abs(ami-d.AMI))),max_scale_mean_delta=float(np.max(abs(m-d[['k5','k10','k15','k20','k30']].mean(axis=1))))))
s=pd.DataFrame(rows);s['exact']=(s.K==s.Ktrue).astype(int);s['relative_abs_error']=abs((s.K-s.Ktrue)/s.Ktrue);s['absolute_error']=abs(s.K-s.Ktrue);s.to_csv(o/'verified_selections.csv',index=False);pd.DataFrame(audit).to_csv(o/'assignment_audit.csv',index=False);pd.DataFrame(pool).to_csv(o/'mcv_pool_diagnostics.csv',index=False)
summary=[];ranks=[];tests=[]
for phase in ['primary','additional','combined_descriptive']:
 t=s if phase=='combined_descriptive' else s[s.phase==phase]
 for method,g in t.groupby('method'):
  summary.append(dict(phase=phase,method=method,n=len(g),exact=int(g.exact.sum()),RMSE=np.sqrt(np.mean(g.relative_abs_error**2)),MAE=g.absolute_error.mean(),mean_relative_abs_error=g.relative_abs_error.mean(),ARI=g.ARI.mean(),AMI=g.AMI.mean()))
 for metric,sign in [('exact',-1),('relative_abs_error',1),('ARI',-1),('absolute_error',1)]:
  w=t.pivot(index=['phase','dataset'],columns='method',values=metric);assert not w.isna().any().any();rr=np.apply_along_axis(rankdata,1,sign*w.to_numpy()).mean(axis=0);ranks.extend(dict(phase=phase,metric=metric,method=m,rank=v) for m,v in zip(w.columns,rr));b=[]
  for m in w.columns:
   if m=='MCV':continue
   x=(w.MCV-w[m]).to_numpy();nz=x[np.abs(x)>eps];pval=(binomtest(int((nz>0).sum()),len(nz),.5).pvalue if metric=='exact' else wilcoxon(nz).pvalue) if len(nz) else 1.;b.append(dict(phase=phase,metric=metric,comparator=m,mean_delta=x.mean(),wins=int((sign*x< -eps).sum()),ties=int((abs(x)<=eps).sum()),losses=int((sign*x>eps).sum()),p=pval))
  adj=0
  for i,v in enumerate(sorted(b,key=lambda x:x['p'])):adj=max(adj,min(1,v['p']*(len(b)-i)));v['holm']=adj;tests.append(v)
pd.DataFrame(summary).to_csv(o/'summary.csv',index=False);pd.DataFrame(ranks).to_csv(o/'mean_ranks.csv',index=False);pd.DataFrame(tests).to_csv(o/'paired_tests.csv',index=False)
rr=[];detail=[]
for name in ['3MC','zelnik6']:
 pools=[]
 for folder in ['additional_external_local','additional_external']:
  f=r/folder/'cases'/f'additional_external__{name}__0';d=pd.read_csv(f/'scores.csv');Z=np.load(f/'labels.npz')['labels'];pools.append({v.tobytes():t for v,t in zip(Z,d.itertuples())})
 l,h=pools;common=l.keys()&h.keys();dl=max(abs(l[k].MCV-h[k].MCV) for k in common);m1=max(l,key=lambda k:l[k].MCV);m2=max(h,key=lambda k:h[k].MCV);rr.append(dict(dataset=name,local=len(l),remote=len(h),shared=len(common),local_only=len(l.keys()-h.keys()),remote_only=len(h.keys()-l.keys()),shared_max_MCV_delta=dl,selected_same=m1==m2,local_K=l[m1].K,remote_K=h[m2].K,local_ARI=l[m1].ARI,remote_ARI=h[m2].ARI))
 for side,d,other in [('local',l,h),('remote',h,l)]:
  for k in d.keys()-other.keys():t=d[k];detail.append(dict(dataset=name,side=side,algorithm=t.algorithm,K=t.K,MCV=t.MCV,ARI=t.ARI))
pd.DataFrame(rr).to_csv(o/'pilot_pool_comparison.csv',index=False);pd.DataFrame(detail).to_csv(o/'pilot_unmatched_candidates.csv',index=False)
print(pd.DataFrame(audit).max(numeric_only=True));print(pd.DataFrame(rr).to_string(index=False));print(pd.DataFrame(detail).groupby(['dataset','side','algorithm']).size());print(pd.DataFrame(pool).groupby('phase').agg({'candidates':'sum','n':'sum','oracle_ARI':'mean','oracle_Ktrue_ARI':'mean','ARI':'mean','regret':'mean','boundary_K10':'sum'}));print(pd.DataFrame(tests).query("phase=='primary' and comparator=='GPVI_code_R'").to_string(index=False));print(pd.DataFrame(ranks).query("phase=='primary' and method in ['MCV','GPVI_code_R']").to_string(index=False));print(pd.DataFrame(pool).query('K!=Ktrue')[['dataset','Ktrue','K','exact_K_candidates','oracle_Ktrue_ARI','score_margin_correct_K']].to_string(index=False))
