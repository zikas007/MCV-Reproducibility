from candidate_models import *
import argparse,json,hashlib,platform,importlib.metadata as md,resource
from concurrent.futures import ProcessPoolExecutor
try:
 from hdbscan.validity import validity_index as official
except ImportError: official=None
@njit(cache=True)
def components(z,K,i,j,w,frac=.1,minimum=3):
 n=len(z);p=np.arange(n);sz=np.ones(n,np.int64);strength=np.zeros(n);counts=np.bincount(z,minlength=K);pairs=np.zeros(K);extp=np.zeros(n);ratio=np.ones(K)
 for e in range(len(w)):
  a,b=i[e],j[e];c,d=z[a],z[b];v=w[e]
  if c==d:
   ra,rb=root(p,a),root(p,b)
   if ra!=rb:
    sa,sb=sz[ra],sz[rb];pairs[c]+=v*sa*sb
    if sa>=minimum and sb>=minimum:
     ref=min(strength[ra]/(sa-1),strength[rb]/(sb-1))
     if ref>0:ratio[c]=min(ratio[c],v/ref)
    if sa<sb:ra,rb=rb,ra
    p[rb]=ra;sz[ra]+=sz[rb];strength[ra]+=strength[rb]+v
  else:extp[a]=max(extp[a],v);extp[b]=max(extp[b],v)
 big=np.zeros(K,np.int64)
 for a in range(n):
  if p[a]==a and sz[a]>=minimum:big[z[a]]+=1
 B=np.zeros(K);E=np.zeros(K);R=ratio.copy()
 for c in range(K):
  m=counts[c]
  if m<2:R[c]=0.;continue
  if big[c]>=2:R[c]=0.
  B[c]=pairs[c]/(m*(m-1)/2.);vals=np.sort(extp[z==c]);E[c]=np.mean(vals[-max(1,int(np.ceil(frac*m))):])
 return B,E,R,counts/n

def candidate_stream(X,seed,kmax):
 yield from candidates(X,seed)
 if kmax>10:
  ks=list(range(11,kmax+1));hier={m:cut_tree(linkage(X,method=m),n_clusters=ks) for m in ['average','complete','single','ward']}
  for ix,k in enumerate(ks):
   yield 'Kmeans',KMeans(n_clusters=k,n_init=10,random_state=seed).fit_predict(X)
   for m,z in hier.items():yield m,z[:,ix]
   for nn in [5,10,20]:yield f'Spectral-{nn}',SpectralClustering(n_clusters=k,affinity='nearest_neighbors',n_neighbors=nn,random_state=seed,assign_labels='cluster_qr').fit_predict(X)

def cases(src,phase):
 if phase=='external':
  for p in sorted((src/'external/input_cache').glob('*/*.data.gz')):
   X=np.loadtxt(p);y=np.loadtxt(str(p).replace('.data.gz','.labels0.gz')).astype(int)
   if (y==0).any():continue
   yield phase,p.parent.name+'/'+p.name.split('.')[0],0,X,y
 elif phase=='development':
  for p in sorted((src/'development/generated').glob('*.npz')):
   a=np.load(p);name,seed=p.stem.rsplit('_',1);yield phase,name,int(seed),a['X'],a['y']
  for p in sorted((src/'development/data').glob('*.txt')):
   a=np.loadtxt(p);yield phase,p.stem,0,a[:,:2],a[:,2].astype(int)
 elif phase=='selection':
  for p in sorted((src/'selection/fresh_data').glob('*.npz')):
   a=np.load(p);name,seed=p.stem.rsplit('_',1);yield phase,name,int(seed),a['X'],a['y']
 elif phase=='real':
  from sklearn.datasets import load_iris,load_wine,load_breast_cancer
  for name,fn in [('Iris',load_iris),('Wine',load_wine),('BreastCancer',load_breast_cancer)]:
   X,y=fn(return_X_y=True);yield phase,name,0,X,y

def run_one(task):
 phase,name,seed,X,y,kmax,out=task;out=Path(out);ident=phase+'__'+name.replace('/','_').replace(' ','_')+'__'+str(seed);dest=out/'cases'/ident;dest.mkdir(parents=True,exist_ok=True)
 start=time.perf_counter();D=cdist(X,X);graphs=graphs_for(D);graph_seconds=time.perf_counter()-start;d=D.copy();np.fill_diagonal(d,np.inf);nn=np.argsort(d,axis=1)[:,:5]; rows=[];labels=[];seen=set();counts={'generated':0,'excluded':0,'duplicate':0};failure=[];detail=[]
 for alg,z in candidate_stream(X,seed,kmax):
  counts['generated']+=1;z=z.copy();ok=np.flatnonzero(z>=0);no=np.flatnonzero(z<0)
  if len(np.unique(z[ok]))<2:counts['excluded']+=1;continue
  if len(no):z[no]=z[ok[NearestNeighbors(n_neighbors=1).fit(X[ok]).kneighbors(X[no],return_distance=False).ravel()]]
  _,first,inv=np.unique(z,return_index=True,return_inverse=True);z=np.argsort(np.argsort(first))[inv].astype(np.int64);K=len(first)
  if K>kmax or np.min(np.bincount(z))<3:counts['excluded']+=1;continue
  key=z.tobytes()
  if key in seen:counts['duplicate']+=1;continue
  seen.add(key);idx=len(labels);labels.append(z);st=time.perf_counter();a,b,c,dd=np.mean([score5(z,K,*g) for g in graphs],axis=0);mcv_seconds=time.perf_counter()-st
  cs=[components(z,K,*g) for g in graphs];nom=np.array([np.sum(p*B*(1-E)*R) for B,E,R,p in cs]);assert abs(nom.mean()-b)<1e-12
  row=dict(phase=phase,dataset=name,seed=seed,candidate_id=idx,algorithm=alg,K=K,Ktrue=len(np.unique(y)),min_size=int(np.min(np.bincount(z))),rejected=len(no),ARI=adjusted_rand_score(y,z),AMI=adjusted_mutual_info_score(y,z),MCV=b,macro_noF=a,macro_F=np.mean([np.mean(B*(1-E)*R) for B,E,R,p in cs]),micro_noF=np.mean([np.sum(p*B*(1-E)) for B,E,R,p in cs]),B_only=np.mean([np.sum(p*B) for B,E,R,p in cs]),no_B=np.mean([np.sum(p*(1-E)*R) for B,E,R,p in cs]),no_E=np.mean([np.sum(p*B*R) for B,E,R,p in cs]),MCV_seconds=mcv_seconds)
  for k,v in zip(SCALES,nom):row[f'k{k}']=v
  row['grid_small']=nom[:3].mean();row['grid_large']=nom[2:].mean()
  for q in [.05,.20]:row[f'contacts_{q}']=np.mean([np.sum(p*B*(1-E)*R) for B,E,R,p in [components(z,K,*g,q,3) for g in graphs]])
  for m in [2,5]:row[f'merge_min_{m}']=np.mean([np.sum(p*B*(1-E)*R) for B,E,R,p in [components(z,K,*g,.1,m) for g in graphs]])
  row['cvnn_sep']=max(np.mean((z[nn]!=z[:,None])[z==cl]) for cl in range(K));row['cvnn_comp']=sum(D[np.ix_(z==cl,z==cl)].sum()/(np.sum(z==cl)*(np.sum(z==cl)-1)) for cl in range(K))
  row['Silhouette']=silhouette_score(D,z,metric='precomputed');row['DB']=davies_bouldin_score(X,z);row['CH']=calinski_harabasz_score(X,z)
  try:row['DBCV_R']=dbcv(D,z,X.shape[1])
  except Exception as e: row['DBCV_R']=np.nan;failure.append([idx,'DBCV_R',str(e)])
  if official is not None:
   try:row['DBCV_official']=official(D,z,metric='precomputed',d=X.shape[1])
   except Exception as e:row['DBCV_official']=np.nan;failure.append([idx,'DBCV_official',str(e)])
  rows.append(row)
  if name in ['wut/mk2','wut/twosplashes','graves/parabolic']:
   for k,(B,E,R,p) in zip(SCALES,cs):
    for cl in range(K):detail.append(dict(candidate_id=idx,k=k,cluster=cl,size=round(p[cl]*len(y)),B=B[cl],E=E[cl],F=1-R[cl],contribution=p[cl]*B[cl]*(1-E[cl])*R[cl]))
 df=pd.DataFrame(rows);df['CVNN_L']=df.cvnn_sep/max(df.cvnn_sep.max(),1e-15)+df.cvnn_comp/max(df.cvnn_comp.max(),1e-15);df.to_csv(dest/'scores.csv',index=False);np.savez_compressed(dest/'labels.npz',labels=np.stack(labels),reference=y)
 if detail:pd.DataFrame(detail).to_csv(dest/'components.csv',index=False)
 meta=dict(phase=phase,dataset=name,seed=seed,n=len(y),dim=X.shape[1],data_sha256=hashlib.sha256(np.ascontiguousarray(X).tobytes()).hexdigest(),reference_sha256=hashlib.sha256(np.ascontiguousarray(y).tobytes()).hexdigest(),graph_seconds=graph_seconds,total_seconds=time.perf_counter()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,**counts,unique=len(rows),failures=failure,kmax=kmax)
 (dest/'meta.json').write_text(json.dumps(meta,indent=2));return ident,len(rows),meta['total_seconds']
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--phase',nargs='+',default=['external']);p.add_argument('--kmax',type=int,default=10);p.add_argument('--workers',type=int,default=4);p.add_argument('--only',nargs='*');a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
 (a.out/'environment.json').write_text(json.dumps(dict(python=platform.python_version(),platform=platform.platform(),packages={n:md.version(n) for n in ['numpy','scipy','pandas','numba','scikit-learn','matplotlib']},official_DBCV=official is not None),indent=2))
 tasks=[(*x,a.kmax,a.out) for ph in a.phase for x in cases(a.source,ph) if not a.only or x[1] in a.only]
 components(np.array([0,0,0,1,1,1],dtype=np.int64),2,np.array([0],dtype=np.int64),np.array([1],dtype=np.int64),np.array([.5]));score5(np.array([0,0,0,1,1,1],dtype=np.int64),2,np.array([0],dtype=np.int64),np.array([1],dtype=np.int64),np.array([.5]))
 with ProcessPoolExecutor(max_workers=a.workers) as pool:
  for r in pool.map(run_one,tasks):print(r,flush=True)
