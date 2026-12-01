"""Audit of frozen MCV. Use the original replay modules on PYTHONPATH.
python benchmark_audit.py --base <replay package> --source <versioned input directory> --official <comparison.csv> --out <output directory>"""
from replay import *
from scipy.stats import wilcoxon, binomtest
import itertools
@njit(cache=True)
def dunn(D,z):
 s=np.inf; d=0.
 for i in range(len(z)):
  for j in range(i):
   if z[i]==z[j]:d=max(d,D[i,j])
   else:s=min(s,D[i,j])
 return s/d if d>0 else np.nan

def canon(z):
 _,first,inv=np.unique(z,return_index=True,return_inverse=True);return np.argsort(np.argsort(first))[inv].astype(np.int64)
def eligible(X,z):
 z=z.copy();ok=np.flatnonzero(z>=0);no=np.flatnonzero(z<0)
 if len(np.unique(z[ok]))<2:return None
 if len(no):z[no]=z[ok[NearestNeighbors(n_neighbors=1).fit(X[ok]).kneighbors(X[no],return_distance=False).ravel()]]
 z=canon(z)
 return z if z.max()+1<=10 and np.bincount(z).min()>=3 else None

def family(a):return 'Kmeans' if a=='Kmeans' else 'Hierarchical' if a in ['average','complete','single','ward'] else 'Spectral' if a.startswith('Spectral') else 'Density'
def sc(z,G):
 z=canon(z);cs=[components(z,z.max()+1,*g) for g in G];return np.mean([np.sum(p*B*(1-E)*R) for B,E,R,p in cs]),np.mean([np.sum(p*B*(1-E)) for B,E,R,p in cs]),np.mean([np.sum(p*(1-R)) for B,E,R,p in cs])
M=['MCV','DBCV_official','Silhouette','DB','CH','Dunn','CVNN_L','DCSI_adaptive','DCSI_all','GPVI_R'];low={'DB','CVNN_L'}
def choose(d,m):
 if m=='CVNN_L':
  v=d.cvnn_sep/max(d.cvnn_sep.max(),1e-15)+d.cvnn_comp/max(d.cvnn_comp.max(),1e-15)
 else:v=d[m]
 if not v.notna().any():return None
 return d.loc[v.idxmin() if m in low else v.idxmax()]
def rec(d,r,m,p,rep=0):return dict(dataset=r.dataset,collection=r.dataset.split('/')[0],method=m,pool=p,rep=rep,n_candidates=len(d),n_counts=d.K.nunique(),reference_available=int((d.K==r.Ktrue).any()),oracle=d.ARI.max(),K=int(r.K),Ktrue=int(r.Ktrue),exact=int(r.K==r.Ktrue),relerr=(r.K-r.Ktrue)/r.Ktrue,ARI=r.ARI,AMI=r.AMI,candidate_id=int(r.candidate_id))
def one(task):
 _,name,seed,X,y,base,off,spec=task; dest=base/'results/replay/cases'/('external__'+name.replace('/','_')+'__0');df=pd.read_csv(dest/'scores.csv');a=np.load(dest/'labels.npz');Z=a['labels'];assert np.array_equal(a['reference'],y)
 df=df.merge(off[off.dataset==name][['candidate_id','DBCV_official']],on='candidate_id',validate='one_to_one').merge(spec[spec.dataset==name].drop(columns='dataset'),on='candidate_id',validate='one_to_one');assert len(df)==len(Z)
 D=cdist(X,X);G=graphs_for(D);df['Dunn']=[dunn(D,z) for z in Z];lookup={z.tobytes():i for i,z in enumerate(Z)};mem={i:{family(a)} for i,a in enumerate(df.algorithm)};algs={i:{a} for i,a in enumerate(df.algorithm)};unseen=0;matched=set()
 for alg,z in candidate_stream(X,seed,10):
  z=eligible(X,z)
  if z is None:continue
  i=lookup.get(z.tobytes())
  if i is None:unseen+=1;continue
  mem[i].add(family(alg));algs[i].add(alg);matched.add(i)
 print(f'{name}: regenerated unmatched occurrences={unseen}; archived candidates not regenerated={len(Z)-len(matched)}',flush=True)
 prov=[dict(dataset=name,candidate_id=i,families=';'.join(sorted(v)),algorithms=';'.join(sorted(algs[i])),regenerated=int(i in matched),unmatched_occurrences=unseen) for i,v in mem.items()]
 pools={'All':df};pools.update({f:df[df.candidate_id.map(lambda i:f in mem[i])] for f in ['Kmeans','Hierarchical','Spectral','Density']});sel=[];bal=[];cover=[];rng=np.random.default_rng(4401)
 for p,d in pools.items():
  cover.append(dict(dataset=name,pool=p,candidates=len(d),counts=d.K.nunique(),reference_available=int((d.K==df.Ktrue.iloc[0]).any()),oracle=d.ARI.max() if len(d) else np.nan))
  for m in M:
   r=choose(d,m)
   if r is not None:sel.append(rec(d,r,m,p))
 groups=[g.index.to_numpy() for _,g in df.groupby('K')]
 for rep in range(100):
  d=df.loc[[rng.choice(g) for g in groups]].sort_values('candidate_id')
  for m in M:
   r=choose(d,m)
   if r is not None:bal.append(rec(d,r,m,'Balanced_one_per_K',rep))
 scales=[rec(df,choose(df,m),m,'All') for m in ['MCV','k5','k10','k15','k20','k30','grid_small','grid_large']];ref=canon(y);labs=np.unique(ref);s0,s1,f0=sc(ref,G);corr=[]
 def record(z,kind,level,rep):
  z=canon(z)
  if len(np.unique(z))<2 or np.bincount(z).min()<3:return
  a,b,f=sc(z,G);corr.append(dict(dataset=name,kind=kind,level=level,rep=rep,K=len(np.unique(z)),ARI=adjusted_rand_score(ref,z),MCV=a,noF=b,F=f,reference_MCV=s0,reference_noF=s1,reference_F=f0,margin_MCV=s0-a,margin_noF=s1-b))
 for level in [.05,.1,.2,.3,.4]:
  for rep in range(5):
   z=ref.copy();ix=rng.choice(len(z),int(round(level*len(z))),replace=False);z[ix]=(z[ix]+rng.integers(1,len(labs),len(ix)))%len(labs);record(z,'misassignment',level,rep)
 for rep,(a,b) in enumerate(itertools.combinations(labs,2)):
  z=ref.copy();z[z==b]=a;record(z,'merge',1,rep)
 for c in labs:
  ix=np.flatnonzero(ref==c);xx=X[ix]-X[ix].mean(axis=0);v=np.linalg.svd(xx,full_matrices=False)[2][0];order=ix[np.argsort(xx@v,kind='stable')]
  for pieces in [2,3,4]:
   z=ref.copy()
   for j,part in enumerate(np.array_split(order,pieces)[1:]):z[part]=len(labs)+j
   record(z,'split',pieces,int(c))
 perm=[]
 for rep in range(5):
  ix=rng.permutation(len(y));v=sc(ref[ix],graphs_for(D[np.ix_(ix,ix)]))[0];perm.append(dict(dataset=name,rep=rep,base=s0,permuted=v,delta=v-s0))
 z=Z[int(df.loc[df.MCV.idxmax(),'candidate_id'])];K=z.max()+1;times=[]
 funcs={'MCV':lambda:np.mean([score5(z,K,*g)[1] for g in G]),'Dunn':lambda:dunn(D,z),'Silhouette':lambda:silhouette_score(D,z,metric='precomputed'),'DB':lambda:davies_bouldin_score(X,z),'CH':lambda:calinski_harabasz_score(X,z),'DBCV_R':lambda:dbcv(D,z,X.shape[1])}
 for m,fn in funcs.items():
  fn();ts=[]
  for _ in range(3):t=time.perf_counter();fn();ts.append(time.perf_counter()-t)
  times.append(dict(dataset=name,method=m,n=len(z),K=K,seconds=np.median(ts)))
 return sel,bal,cover,scales,corr,prov,df[['dataset','candidate_id','Dunn']].to_dict('records'),perm,times

def metrics(d):return pd.Series(dict(N=len(d),exact=d.exact.mean(),RMSE=np.sqrt(np.mean(d.relerr**2)),MAE=np.mean(abs(d.K-d.Ktrue)),ARI=d.ARI.mean(),AMI=d.AMI.mean(),oracle=d.oracle.mean(),regret=(d.oracle-d.ARI).mean(),K_available=d.reference_available.mean()))
def holm(v):
 a=np.asarray(v);p=np.empty(len(a));i=np.argsort(a);p[i]=np.minimum(1,np.maximum.accumulate(a[i]*(len(a)-np.arange(len(a)))));return p
def stat(s,out):
 s=s[s.pool=='All'].copy();s['absrel']=abs(s.relerr);s['count_error']=abs(s.K-s.Ktrue)
 for col,asc in [('exact',False),('absrel',True),('ARI',False)]:s['rank_'+col]=s.groupby('dataset')[col].rank(ascending=asc,method='average')
 s.groupby('method')[['rank_exact','rank_absrel','rank_ARI']].mean().to_csv(out/'mean_ranks.csv');rng=np.random.default_rng(773);cols=s.collection.unique();rows=[]
 for m in M[1:]:
  a=s[s.method=='MCV'].set_index('dataset');b=s[s.method==m].set_index('dataset');d=a[['collection','exact','ARI','absrel','count_error']].join(b[['exact','ARI','absrel','count_error']],rsuffix='_other',how='inner')
  for met in ['exact','ARI','absrel','count_error']:
   diff=(d[met]-d[met+'_other']).to_numpy();grp=d.collection.to_numpy();boot=[np.concatenate([diff[grp==c] for c in rng.choice(cols,len(cols),replace=True)]).mean() for _ in range(5000)]
   if met=='exact':
    n1=(diff>0).sum();n2=(diff<0).sum();p=binomtest(n1,n1+n2,.5).pvalue if n1+n2 else 1.
   else:p=wilcoxon(diff).pvalue if np.any(diff!=0) else 1.
   rows.append(dict(comparator=m,metric=met,N=len(diff),mean_delta=diff.mean(),median_delta=np.median(diff),low=np.quantile(boot,.025),high=np.quantile(boot,.975),p=p))
 r=pd.DataFrame(rows);r['holm']=r.groupby('metric').p.transform(holm);r.to_csv(out/'paired_statistics.csv',index=False)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--official',type=Path,required=True);p.add_argument('--workers',type=int,default=4);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
 off=pd.read_csv(a.official);spec=pd.read_csv(a.base/'results/replay/specialized.csv');tasks=[(*r,a.base,off,spec) for r in cases(a.source,'external')];reg=pd.read_csv(a.base/'results/run_registry.csv').set_index(['phase','dataset','seed'])
 for ph,n,seed,X,y,*_ in tasks:
  r=reg.loc[(ph,n,seed)];assert hashlib.sha256(np.ascontiguousarray(X).tobytes()).hexdigest()==r.data_sha256;assert hashlib.sha256(np.ascontiguousarray(y).tobytes()).hexdigest()==r.reference_sha256
 dunn(np.array([[0.,1.],[1.,0.]]),np.array([0,1]));components(np.array([0,0,0,1,1,1],dtype=np.int64),2,np.array([0],dtype=np.int64),np.array([1],dtype=np.int64),np.array([.5]));score5(np.array([0,0,0,1,1,1],dtype=np.int64),2,np.array([0],dtype=np.int64),np.array([1],dtype=np.int64),np.array([.5]));names=['pool_selections','balanced_selections','pool_coverage','scale_selections','corruption_detail','candidate_provenance','dunn_scores','permutation_audit','timings'];res=[[] for _ in names]
 with ProcessPoolExecutor(max_workers=a.workers) as pool:
  for task,rr in zip(tasks,pool.map(one,tasks)):
   for dest,vals in zip(res,rr):dest.extend(vals)
   print(task[1],len(rr[0]),len(rr[4]),flush=True)
 ds={n:pd.DataFrame(r) for n,r in zip(names,res)}
 for n,d in ds.items():d.to_csv(a.out/(n+'.csv'),index=False)
 s=ds['pool_selections'];s.groupby(['pool','method']).apply(metrics,include_groups=False).reset_index().to_csv(a.out/'pool_summary.csv',index=False);b=ds['balanced_selections'];b.groupby(['rep','method']).apply(metrics,include_groups=False).reset_index().to_csv(a.out/'balanced_replicates.csv',index=False);b.groupby('method').apply(metrics,include_groups=False).to_csv(a.out/'balanced_summary.csv');sca=ds['scale_selections'].groupby(['method','collection']).apply(metrics,include_groups=False).reset_index();sca.to_csv(a.out/'scale_collections.csv',index=False);sca.groupby('method')[['exact','RMSE','ARI']].agg(['mean','std','min','max']).to_csv(a.out/'scale_stability.csv');c=ds['corruption_detail'];c['preferred_MCV']=c.margin_MCV>1e-12;c['preferred_noF']=c.margin_noF>1e-12;c['delta_margin']=c.margin_MCV-c.margin_noF;c.groupby(['kind','level'])[['preferred_MCV','preferred_noF','margin_MCV','margin_noF','delta_margin']].agg(['count','mean']).to_csv(a.out/'corruption_summary.csv');c.groupby(['dataset','kind','level'])[['preferred_MCV','preferred_noF','delta_margin']].mean().to_csv(a.out/'corruption_by_dataset.csv');stat(s,a.out);print('DONE',len(ds['dunn_scores']),len(c),flush=True)
