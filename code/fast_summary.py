"""Vectorized summary of saved partitions, including family-aware bootstrap."""
import argparse,json
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import binomtest
from replay import cases,graphs_for,components,SCALES,cdist
from summarize import make_plot
from concurrent.futures import ProcessPoolExecutor

def main(root,src,plots=False):
 paths=sorted((root/'replay/cases').glob('*/scores.csv'));data=pd.concat([pd.read_csv(x) for x in paths],ignore_index=True);special=root/'replay/specialized.csv'
 if special.exists():
  sp=pd.read_csv(special);sp['phase']='external';data=data.merge(sp,on=['phase','dataset','candidate_id'],how='left',validate='many_to_one')
 keys=['phase','dataset','seed'];gb=data.groupby(keys,sort=False);methods=['MCV','macro_noF','macro_F','micro_noF','B_only','no_B','no_E','k5','k10','k15','k20','k30','grid_small','grid_large','contacts_0.05','contacts_0.2','merge_min_2','merge_min_5','CVNN_L','DBCV_R','DBCV_official','Silhouette','DB','CH','DCSI_all','DCSI_adaptive','GPVI_R'];selections=[];curves=[];data['oracle']=gb.ARI.transform('max')
 for m in methods:
  if m not in data:continue
  h=data[data[m].notna()].copy();g=h.groupby(keys,sort=False);n=g[m].transform('size');full=gb[m].transform('size').loc[h.index];h=h[n==full];g=h.groupby(keys,sort=False)
  if h.empty:continue
  z=h.loc[g[m].idxmin() if m in ['CVNN_L','DB'] else g[m].idxmax(),keys+['K','Ktrue','candidate_id','algorithm','ARI','AMI','oracle',m]].copy();z.rename(columns={m:'score'},inplace=True);z['method']=m;z['exact']=(z.K==z.Ktrue).astype(int);z['relative_error']=(z.K-z.Ktrue)/z.Ktrue;z['regret']=z.oracle-z.ARI;selections.append(z)
  c=h.groupby(keys+['K'])[m].min() if m in ['CVNN_L','DB'] else h.groupby(keys+['K'])[m].max();c=c.reset_index(name='score');c['method']=m;curves.append(c)
 s=pd.concat(selections);s.to_csv(root/'selections.csv',index=False);pd.concat(curves).to_csv(root/'curves.csv',index=False)
 def agg(g):return g.agg(N=('exact','size'),exact=('exact','sum'),RMSE=('relative_error',lambda x:np.sqrt(np.mean(x*x))),ARI=('ARI','mean'),AMI=('AMI','mean'),regret=('regret','mean')).reset_index()
 summ=agg(s.groupby(['phase','method']));summ.to_csv(root/'summary.csv',index=False);ext=s[s.phase=='external'].copy();ext['collection']=ext.dataset.str.split('/').str[0];agg(ext.groupby(['collection','method'])).to_csv(root/'collections.csv',index=False)
 rng=np.random.default_rng(20261201);pv=[]
 for m in ['DBCV_R','DBCV_official','CVNN_L','DCSI_all','DCSI_adaptive','GPVI_R','Silhouette','DB','CH']:
  x=ext[ext.method=='MCV'].merge(ext[ext.method==m],on='dataset',suffixes=('_m','_b'))
  if len(x)!=26:continue
  dif=(x.exact_m-x.exact_b).to_numpy();aa=int((dif==1).sum());bb=int((dif==-1).sum());da=(x.ARI_m-x.ARI_b).to_numpy();cols=x.collection_m.to_numpy();coll=np.unique(cols);n=np.array([(cols==c).sum() for c in coll]);de=np.array([dif[cols==c].sum() for c in coll]);dr=np.array([da[cols==c].sum() for c in coll]);sample=rng.integers(0,len(coll),(5000,len(coll)));den=n[sample].sum(1);ci=np.quantile(np.stack([de[sample].sum(1)/den,dr[sample].sum(1)/den],1),[.025,.975],axis=0);pv.append(dict(method=m,MCV_only=aa,other_only=bb,p_raw=binomtest(aa,aa+bb).pvalue if aa+bb else 1.,delta_exact=dif.mean(),delta_ARI=da.mean(),exact_low=ci[0,0],exact_high=ci[1,0],ARI_low=ci[0,1],ARI_high=ci[1,1]))
 pv=pd.DataFrame(pv);ix=pv.p_raw.sort_values().index;pv.loc[ix,'p_Holm']=np.minimum(1,np.maximum.accumulate(pv.loc[ix,'p_raw'].to_numpy()*np.arange(len(pv),0,-1)));pv.to_csv(root/'statistics.csv',index=False)
 old=[]
 for phase,fn in [('development','selection/development_candidates.csv'),('selection','selection/fresh_candidates.csv'),('external','external/external_candidates.csv')]:
  f=src/fn
  if not f.exists():continue
  h=pd.read_csv(f);h['phase']=phase;h['candidate_id']=h.groupby(['dataset','seed']).cumcount();old.append(h)
 if old:
  old=pd.concat(old);merged=data.merge(old,on=keys+['candidate_id'],suffixes=('_new','_old'));pd.DataFrame([dict(archived=len(old),replayed=len(data[data.phase!='real']),matched=len(merged),K_mismatch=int((merged.K_new!=merged.K_old).sum()),algorithm_mismatch=int((merged.algorithm_new!=merged.algorithm_old).sum()),max_MCV_delta=np.max(np.abs(merged.MCV-merged.MCV4)),max_ARI_delta=np.max(np.abs(merged.ARI_new-merged.ARI_old))) ]).to_csv(root/'archive_comparison.csv',index=False)
 r=[]
 for msize in [3,5,10]:
  for name,g in data[data.phase=='external'].groupby('dataset'):
   g=g[g.min_size>=msize].copy();g['CVNN_L']=g.cvnn_sep/max(g.cvnn_sep.max(),1e-15)+g.cvnn_comp/max(g.cvnn_comp.max(),1e-15)
   for m in ['MCV','DBCV_R','CVNN_L','Silhouette','DB','CH']:
    z=g.loc[g[m].idxmin() if m in ['CVNN_L','DB'] else g[m].idxmax()];r.append(dict(dataset=name,min_size=msize,method=m,K=z.K,Ktrue=z.Ktrue,ARI=z.ARI))
 pd.DataFrame(r).to_csv(root/'min_size.csv',index=False)
 r=[]
 for f in sorted((root/'extended/cases').glob('*/scores.csv')):
  g=pd.read_csv(f)
  for kmax in [10,15,20,30]:
   h=g[g.K<=kmax];z=h.loc[h.MCV.idxmax()];r.append(dict(dataset=z.dataset,Kmax=kmax,K=z.K,Ktrue=z.Ktrue,ARI=z.ARI,score=z.MCV,N=len(h)))
 pd.DataFrame(r).to_csv(root/'Kmax.csv',index=False)
 r=[];tasks=[];figdir=root/'plots';figdir.mkdir(exist_ok=True)
 for ph in ['external','development','selection','real']:
  for phase,name,seed,X,y in cases(src,ph):
   path=root/'replay/cases'/(phase+'__'+name.replace('/','_').replace(' ','_')+'__'+str(seed))
   if not (path/'scores.csv').exists():continue
   if name in ['wut/mk2','wut/twosplashes','graves/parabolic']:
    g=pd.read_csv(path/'scores.csv');Z=np.load(path/'labels.npz')['labels'];D=cdist(X,X);graphs=graphs_for(D);yy=np.unique(y,return_inverse=True)[1].astype(np.int64)
    for typ,z in [('reference',yy),('selected',Z[int(g.loc[g.MCV.idxmax()].candidate_id)]),('oracle',Z[int(g.loc[g.ARI.idxmax()].candidate_id)])]:
     K=len(np.unique(z))
     for k,gg in zip(SCALES,graphs):
      B,E,R,w=components(z,K,*gg);r.append(dict(dataset=name,case=typ,k=k,K=K,B=sum(w*B),E=sum(w*E),F=sum(w*(1-R)),MCV=sum(w*B*(1-E)*R)))
   if plots:tasks.append((path,X,y,figdir,['MCV','DBCV_R','CVNN_L','Silhouette','DB','CH']))
 pd.DataFrame(r).to_csv(root/'failure_components.csv',index=False)
 metas=[json.loads(p.read_text()) for p in (root/'replay').glob('cases/*/meta.json')];pd.DataFrame(metas).to_csv(root/'run_registry.csv',index=False)
 print(summ[summ.phase=='external'].round(4).to_string(index=False),flush=True);print(pv.round(4).to_string(index=False),flush=True)
 if plots:
  with ProcessPoolExecutor(max_workers=4) as pool:list(pool.map(make_plot,tasks))
 print('done',flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--root',type=Path,required=True);p.add_argument('--plots',action='store_true');a=p.parse_args();main(a.root,a.source,a.plots)
