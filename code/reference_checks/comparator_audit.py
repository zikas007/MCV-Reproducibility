"""Independent comparator translations; DCVI-inspired proxies are NOT original DCVI."""
from pathlib import Path
import sys,argparse,json
import numpy as np,pandas as pd
from scipy.spatial.distance import cdist
from scipy.sparse import csr_matrix,coo_matrix
from scipy.sparse.csgraph import minimum_spanning_tree,connected_components
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from specialized import gpvi

def tree(A):
 i,j=np.triu_indices(len(A),1);w=A[i,j];T=minimum_spanning_tree(csr_matrix((np.where(w==0,1e-15,w),(i,j)),shape=A.shape)).tocoo();return T.row,T.col,A[T.row,T.col]

def gpvi_code(D,z,nxcheck=False):
 ids=[];leaf=[];inside=[]
 for c in np.unique(z):
  j=np.flatnonzero(z==c);A=np.round(D[np.ix_(j,j)],3);m=len(j)
  if nxcheck:
   import networkx as nx
   G=nx.Graph();G.add_nodes_from(range(m));G.add_weighted_edges_from((i,k,float(A[i,k])) for i in range(m) for k in range(i+1,m));T=nx.minimum_spanning_tree(G);a,b,w=map(np.array,zip(*T.edges(data='weight')));a=a.astype(int);b=b.astype(int)
  else:
   a,b,w=tree(A);o=np.lexsort((np.maximum(a,b),np.minimum(a,b)));a,b,w=a[o],b[o],w[o]
  deg=np.bincount(np.r_[a,b],minlength=m);ids.append(j);leaf.append(j[deg==1]);cut=w>w.mean()+3*w.std();cut[np.argmax(w)]=True
  _,lab=connected_components(coo_matrix((np.ones((~cut).sum()),(a[~cut],b[~cut])),shape=(m,m)),directed=False);size=np.bincount(lab)
  means=[w[(~cut)&(lab[a]==v)].mean() if ((~cut)&(lab[a]==v)).any() else 0. for v in range(len(size))]
  inside.append(.5*(np.average(means,weights=size)+np.average(w[cut],weights=size[lab[a[cut]]]*size[lab[b[cut]]])))
 k=len(ids);S=np.full((k,k),np.inf)
 for i in range(k):
  for j in range(k):
   if i==j:continue
   A=D[np.ix_(leaf[i],ids[j])].copy();v=[]
   for _ in range(min(int(np.sqrt(len(leaf[i]))),len(ids[j]))):
    a,b=np.unravel_index(A.argmin(),A.shape);v.append(A[a,b]);A[a,:]=np.inf;A[:,b]=np.inf
   S[i,j]=np.mean(v)
 s=np.min((S+S.T)/2,axis=1);v=np.array(inside);return np.sum(np.array(list(map(len,ids)))*(s-v)/np.maximum(np.maximum(s,v),1e-15))/len(z)

def dcvi_proxy(D,z,core):
 ids=[];diam=[]
 for c in np.unique(z):
  j=np.flatnonzero(z==c);A=D[np.ix_(j,j)];m=len(j)
  if core:
   q=min(5,(m-1)//2);B=A.copy();np.fill_diagonal(B,np.inf);eps=np.median(np.partition(B,2*q-1,axis=1)[:,2*q-1]);j=j[(B<=eps).sum(1)>=q];A=D[np.ix_(j,j)]
  ids.append(j);_,_,w=tree(A);diam.append(max(w,default=0.))
 s=np.full(len(ids),np.inf)
 for i in range(len(ids)):
  for j in range(i):
   v=D[np.ix_(ids[i],ids[j])].min();s[i]=min(s[i],v);s[j]=min(s[j],v)
 return np.mean(np.divide(diam,s,out=np.full(len(s),np.inf),where=s>0))

def evaluate(task):
 folder,X=task;f=pd.read_csv(folder/'scores.csv');Z=np.load(folder/'labels.npz')['labels'];D=cdist(X,X);nn=np.argsort(D,axis=1,kind='stable')[:,1:6];rows=[]
 for idx,z in enumerate(Z):
  sizes=np.bincount(z);comp=D[z[:,None]==z[None,:]].sum()/np.sum(sizes*(sizes-1));sep=max(np.mean((z[nn]!=z[:,None])[z==c]) for c in range(len(sizes)))
  comp2=sum(D[np.ix_(z==c,z==c)].sum() for c in range(len(sizes)))/sum(int(m)*(int(m)-1) for m in sizes)
  sep2=max(sum(np.count_nonzero(z[nn[j]]!=c) for j in np.flatnonzero(z==c))/(5*m) for c,m in enumerate(sizes))
  rows.append(dict(candidate_id=idx,CVNN_fpc_sep=sep,CVNN_fpc_comp=comp,cvnn_comp_delta=abs(comp-comp2),cvnn_sep_delta=abs(sep-sep2),GPVI_code_R=gpvi_code(D,z),GPVI_paper_R=gpvi(D,z),DCVI_all_proxy=dcvi_proxy(D,z,False),DCVI_core_proxy=dcvi_proxy(D,z,True)))
 d=f[['dataset','candidate_id','K','Ktrue','ARI','AMI','MCV','CVNN_L','Silhouette','DB','CH','DBCV_R']].merge(pd.DataFrame(rows),on='candidate_id');d['CVNN_fpc_R']=d.CVNN_fpc_sep/d.CVNN_fpc_sep.max()+d.CVNN_fpc_comp/d.CVNN_fpc_comp.max()
 d['GPVI_networkx_check']=np.nan;d.loc[0,'GPVI_networkx_check']=gpvi_code(D,Z[0],True);return d

def summarize(d,methods):
 rows=[]
 for method in methods:
  for n,g in d.groupby('dataset',sort=True):
   good=g[np.isfinite(g[method])]
   if not len(good):continue
   i=good[method].idxmin() if method.startswith(('CVNN','DCVI')) or method=='DB' else good[method].idxmax();r=good.loc[i];rows.append(dict(dataset=n,method=method,candidate_id=int(r.candidate_id),K=int(r.K),Ktrue=int(r.Ktrue),ARI=r.ARI,AMI=r.AMI,score=r[method],finite=len(good),total=len(g)))
 s=pd.DataFrame(rows);out=[]
 for m,g in s.groupby('method'):
  e=(g.K-g.Ktrue)/g.Ktrue;out.append(dict(method=m,datasets=len(g),exact=int((e==0).sum()),RMSE=np.sqrt(np.mean(e**2)),ARI=g.ARI.mean(),AMI=g.AMI.mean(),finite=g.finite.sum(),total=g.total.sum()))
 return s,pd.DataFrame(out)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--base',type=Path,default=Path('.'));p.add_argument('--out',type=Path,default=Path('results/comparator_audit'));p.add_argument('--workers',type=int,default=4);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);tasks=[]
 for f in sorted((a.base/'results/replay/cases').glob('external__*')):
  name=pd.read_csv(f/'scores.csv',nrows=1).dataset.iloc[0];X=np.loadtxt(a.base/'inputs/external/input_cache'/f'{name}.data.gz');tasks.append((f,X))
 ds=[]
 with ProcessPoolExecutor(max_workers=a.workers) as pool:
  for d in pool.map(evaluate,tasks):ds.append(d);d.to_csv(a.out/(d.dataset.iloc[0].replace('/','_')+'.csv'),index=False);print(d.dataset.iloc[0],len(d),flush=True)
 d=pd.concat(ds,ignore_index=True);s,t=summarize(d,['MCV','CVNN_L','CVNN_fpc_R','GPVI_paper_R','GPVI_code_R','DCVI_all_proxy','DCVI_core_proxy','Silhouette','DB','CH','DBCV_R']);d.to_csv(a.out/'scores.csv',index=False);s.to_csv(a.out/'selections.csv',index=False);t.to_csv(a.out/'summary.csv',index=False);print(t.to_string(index=False),flush=True)
 old=pd.read_csv(a.base/'results/replay/specialized.csv');g=d.merge(old,on=['dataset','candidate_id'],validate='one_to_one');stat={'n':len(d),'cvnn_comp_max_delta':float(d.cvnn_comp_delta.max()),'cvnn_sep_max_delta':float(d.cvnn_sep_delta.max()),'gpvi_paper_archive_max_delta':float(abs(g.GPVI_paper_R-g.GPVI_R).max()),'gpvi_code_networkx_n':int(d.GPVI_networkx_check.notna().sum()),'gpvi_code_networkx_max_delta':float(abs(d.GPVI_code_R-d.GPVI_networkx_check).max())};(a.out/'checks.json').write_text(json.dumps(stat,indent=2));print(stat,flush=True)
