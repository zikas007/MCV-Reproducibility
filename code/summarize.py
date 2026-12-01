from pathlib import Path
import pandas as pd,numpy as np,json,argparse
from scipy.stats import binomtest
from replay import cases,graphs_for,components,SCALES,cdist
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from concurrent.futures import ProcessPoolExecutor

def select(g,method):return g.loc[g[method].idxmin() if method in ['CVNN_L','DB'] else g[method].idxmax()]

def make_plot(task):
 path,X,y,figdir,methods=task;g=pd.read_csv(path/'scores.csv');Z=np.load(path/'labels.npz')['labels'];methods=[m for m in methods if m in g and g[m].notna().all()];fig,ax=plt.subplots(2,1+len(methods)//2+len(methods)%2,figsize=(13,6.3));ax=ax.ravel();scatter=lambda a,z:a.scatter(X[:,0],X[:,1],c=z,cmap='tab20',s=6,linewidths=0)
 scatter(ax[0],y);ax[0].set_title('Reference');ax[0].set_xticks([]);ax[0].set_yticks([])
 for i,m in enumerate(methods):
  r=select(g,m);scatter(ax[i+1],Z[int(r.candidate_id)]);ax[i+1].set_title(f'{m}: K={r.K}, ARI={r.ARI:.3f}',fontsize=9);ax[i+1].set_xticks([]);ax[i+1].set_yticks([])
 a=ax[len(methods)+1]
 for m in methods:
  v=g.groupby('K')[m].min() if m in ['CVNN_L','DB'] else g.groupby('K')[m].max();v=(-v if m in ['CVNN_L','DB'] else v);a.plot(v.index,(v-v.min())/max(v.max()-v.min(),1e-15),'.-',lw=.8,label=m)
 a.axvline(g.Ktrue.iloc[0],color='k',ls='--');a.set_title('Oriented min-max display only');a.set_xlabel('K');a.legend(fontsize=6,ncol=2);a.set_ylim(-.04,1.05)
 for aa in ax[len(methods)+2:]:aa.axis('off')
 fig.suptitle(str(g.dataset.iloc[0])+' / seed '+str(g.seed.iloc[0])+' (first two features; projection for d>2)');fig.tight_layout();fig.savefig(figdir/(path.name+'.png'),dpi=130);plt.close(fig)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--root',type=Path,required=True);p.add_argument('--plots',action='store_true');a=p.parse_args();root=a.root;replay=root/'replay';paths=sorted((replay/'cases').glob('*/scores.csv'));data=pd.concat([pd.read_csv(x) for x in paths],ignore_index=True);special=replay/'specialized.csv'
 if special.exists():
  sp=pd.read_csv(special);sp['phase']='external';data=data.merge(sp,on=['phase','dataset','candidate_id'],how='left',validate='many_to_one')
 methods=['MCV','macro_noF','macro_F','micro_noF','B_only','no_B','no_E','k5','k10','k15','k20','k30','grid_small','grid_large','contacts_0.05','contacts_0.2','merge_min_2','merge_min_5','CVNN_L','DBCV_R','DBCV_official','Silhouette','DB','CH','DCSI_all','DCSI_adaptive','GPVI_R'];methods=[m for m in methods if m in data];out=[];curves=[]
 for (phase,dataset,seed),g in data.groupby(['phase','dataset','seed']):
  for m in methods:
   if not g[m].notna().all():continue
   r=select(g,m);out.append(dict(phase=phase,dataset=dataset,seed=seed,method=m,K=int(r.K),Ktrue=int(r.Ktrue),candidate_id=int(r.candidate_id),algorithm=r.algorithm,exact=int(r.K==r.Ktrue),relative_error=(r.K-r.Ktrue)/r.Ktrue,ARI=r.ARI,AMI=r.AMI,regret=g.ARI.max()-r.ARI,score=r[m]))
   for k,h in g.groupby('K'):curves.append(dict(phase=phase,dataset=dataset,seed=seed,method=m,K=k,score=select(h,m)[m]))
 s=pd.DataFrame(out);s.to_csv(root/'selections.csv',index=False);pd.DataFrame(curves).to_csv(root/'curves.csv',index=False)
 summary=s.groupby(['phase','method']).agg(N=('exact','size'),exact=('exact','sum'),RMSE=('relative_error',lambda x:np.sqrt(np.mean(x*x))),ARI=('ARI','mean'),AMI=('AMI','mean'),regret=('regret','mean')).reset_index();summary.to_csv(root/'summary.csv',index=False)
 ext=s[s.phase=='external'].copy();ext['collection']=ext.dataset.str.split('/').str[0];ext.groupby(['collection','method']).agg(N=('exact','size'),exact=('exact','sum'),RMSE=('relative_error',lambda x:np.sqrt(np.mean(x*x))),ARI=('ARI','mean')).reset_index().to_csv(root/'collections.csv',index=False)
 rng=np.random.default_rng(20261201);pv=[]
 for m in ['DBCV_R','CVNN_L','DCSI_all','DCSI_adaptive','GPVI_R','Silhouette','DB','CH']:
  x=ext[ext.method=='MCV'].merge(ext[ext.method==m],on='dataset',suffixes=('_m','_b'))
  if len(x)!=26:continue
  dif=x.exact_m-x.exact_b; aa=int((dif==1).sum());bb=int((dif==-1).sum());diffari=x.ARI_m-x.ARI_b;coll=x.collection_m.unique();boot=[]
  for _ in range(5000):
   sampled=rng.choice(coll,len(coll),replace=True);ix=np.concatenate([np.flatnonzero(x.collection_m==c) for c in sampled]);boot.append([dif.iloc[ix].mean(),diffari.iloc[ix].mean()])
  ci=np.quantile(boot,[.025,.975],axis=0);pv.append(dict(method=m,MCV_only=aa,other_only=bb,p_raw=binomtest(aa,aa+bb).pvalue if aa+bb else 1.,delta_exact=dif.mean(),delta_ARI=diffari.mean(),exact_low=ci[0,0],exact_high=ci[1,0],ARI_low=ci[0,1],ARI_high=ci[1,1]))
 pv=pd.DataFrame(pv);ix=pv.p_raw.sort_values().index;pv.loc[ix,'p_Holm']=np.minimum(1,np.maximum.accumulate(pv.loc[ix,'p_raw'].to_numpy()*np.arange(len(pv),0,-1)));pv.to_csv(root/'statistics.csv',index=False)
 # Compare archived and replayed scores, by candidate ordinal within case.
 old=[]
 for phase,fn in [('development','selection/development_candidates.csv'),('selection','selection/fresh_candidates.csv'),('external','external/external_candidates.csv')]:
  h=pd.read_csv(a.source/fn);h['phase']=phase;h['candidate_id']=h.groupby(['dataset','seed']).cumcount();old.append(h)
 old=pd.concat(old);merged=data.merge(old,on=['phase','dataset','seed','candidate_id'],suffixes=('_new','_old'));pd.DataFrame([dict(archived=len(old),replayed=len(data[data.phase!='real']),matched=len(merged),K_mismatch=int((merged.K_new!=merged.K_old).sum()),algorithm_mismatch=int((merged.algorithm_new!=merged.algorithm_old).sum()),max_MCV_delta=np.max(np.abs(merged.MCV-merged.MCV4)),max_ARI_delta=np.max(np.abs(merged.ARI_new-merged.ARI_old))) ]).to_csv(root/'archive_comparison.csv',index=False)
 # Minimum-size filtering on same candidate pool, no claim about min size 2.
 r=[]
 for msize in [3,5,10]:
  for name,g in data[data.phase=='external'].groupby('dataset'):
   g=g[g.min_size>=msize]
   if len(g):
    for m in ['MCV','DBCV_R','CVNN_L','Silhouette','DB','CH']:
     if m=='CVNN_L':g=g.copy();g[m]=g.cvnn_sep/max(g.cvnn_sep.max(),1e-15)+g.cvnn_comp/max(g.cvnn_comp.max(),1e-15)
     z=select(g,m);r.append(dict(dataset=name,min_size=msize,method=m,K=z.K,Ktrue=z.Ktrue,ARI=z.ARI))
 pd.DataFrame(r).to_csv(root/'min_size.csv',index=False)
 # Expanded K pool; nominal pool is not replaced.
 r=[]
 for f in sorted((root/'extended/cases').glob('*/scores.csv')):
  g=pd.read_csv(f)
  for kmax in [10,15,20,30]:
   h=g[g.K<=kmax];z=select(h,'MCV');r.append(dict(dataset=z.dataset,Kmax=kmax,K=z.K,Ktrue=z.Ktrue,ARI=z.ARI,score=z.MCV,N=len(h)))
 pd.DataFrame(r).to_csv(root/'Kmax.csv',index=False)
 # Per-scale B/E/F weighted averages: reference, selected and oracle in three failure cases.
 r=[];tasks=[];figdir=root/'plots';figdir.mkdir(exist_ok=True)
 for phase,name,seed,X,y in [x for ph in ['external','development','selection','real'] for x in cases(a.source,ph)]:
  path=replay/'cases'/(phase+'__'+name.replace('/','_').replace(' ','_')+'__'+str(seed));g=pd.read_csv(path/'scores.csv');Z=np.load(path/'labels.npz')['labels'];
  if name in ['wut/mk2','wut/twosplashes','graves/parabolic']:
   D=cdist(X,X);graphs=graphs_for(D);yy=np.unique(y,return_inverse=True)[1].astype(np.int64)
   for typ,z in [('reference',yy),('selected',Z[int(select(g,'MCV').candidate_id)]),('oracle',Z[int(g.loc[g.ARI.idxmax()].candidate_id)])]:
    K=len(np.unique(z));v=[]
    for k,gg in zip(SCALES,graphs):
     B,E,R,w=components(z,K,*gg);r.append(dict(dataset=name,case=typ,k=k,K=K,B=sum(w*B),E=sum(w*E),F=sum(w*(1-R)),MCV=sum(w*B*(1-E)*R)))
  if a.plots:tasks.append((path,X,y,figdir,['MCV','DBCV_R','CVNN_L','Silhouette','DB','CH']))
 pd.DataFrame(r).to_csv(root/'failure_components.csv',index=False)
 metas=[json.loads(p.read_text()) for p in replay.glob('cases/*/meta.json')];pd.DataFrame(metas).to_csv(root/'run_registry.csv',index=False)
 if a.plots:
  with ProcessPoolExecutor(max_workers=4) as pool:list(pool.map(make_plot,tasks))
 print(summary[summary.phase=='external'].round(4).to_string(index=False));print(pv.round(4).to_string(index=False));print('done')
