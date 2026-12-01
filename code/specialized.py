"""DCSI reproduction from Gauss et al. eqs 3.1--3.6 and GPVI exploratory reproduction.
All points DCSI is explicitly permitted by definition 3.1. Core variant shrinks MinPts for small clusters.
GPVI uses population SD, 3/2/1 thresholds, zero contribution for empty internal/cut edge groups.
Neither implementation is validated against author code.
"""
import numpy as np,pandas as pd
from scipy.spatial.distance import cdist
from scipy.sparse.csgraph import minimum_spanning_tree,connected_components
from pathlib import Path
from replay import cases
import argparse

def tree(A):
 # Preserve duplicate zero-distance edges in scipy sparse MST using tiny positive distances.
 a=A.copy();a[a==0]=1e-12;np.fill_diagonal(a,0);return minimum_spanning_tree(a).tocoo()

def dcsi(D,z,core=True):
 ids=[];conn=[]
 for c in np.unique(z):
  j=np.flatnonzero(z==c);A=D[np.ix_(j,j)];m=len(j)
  if core:
   mp=min(5,(m-1)//2);a=A.copy();np.fill_diagonal(a,np.inf);eps=np.median(np.partition(a,2*mp-1,axis=1)[:,2*mp-1]);j=j[(a<=eps).sum(1)>=mp];A=D[np.ix_(j,j)]
  ids.append(j);T=tree(A);conn.append(T.data.max() if len(T.data) else 0.)
 s=[]
 for a in range(len(ids)):
  for b in range(a):
   sep=D[np.ix_(ids[a],ids[b])].min();den=sep+max(conn[a],conn[b]);s.append(sep/den if den>0 else 0.)
 return np.mean(s)

def gpvi(D,z):
 # Exploratory independent implementation; conventions for singleton subcomponents documented.
 ids=[];leaves=[];intra=[]
 for c in np.unique(z):
  j=np.flatnonzero(z==c);T=tree(D[np.ix_(j,j)]);m=len(j);w=T.data;degree=np.bincount(np.r_[T.row,T.col],minlength=m);ids.append(j);leaves.append(j[degree==1]);cut=np.zeros(len(w),bool)
  for q in [3,2,1]:
   cut=w>w.mean()+q*w.std()
   if cut.any():break
  if not cut.any():intra.append(w.mean());continue
  from scipy.sparse import coo_matrix
  adj=coo_matrix((w[~cut],(T.row[~cut],T.col[~cut])),shape=(m,m));n,lab=connected_components(adj,directed=False);size=np.bincount(lab);vals=[];weights=[]
  for a in range(n):
   e=(~cut)&(lab[T.row]==a);vals.append(w[e].mean() if e.any() else 0.);weights.append(size[a])
  sub=np.average(vals,weights=weights);cw=size[lab[T.row[cut]]]*size[lab[T.col[cut]]];bridge=np.average(w[cut],weights=cw);intra.append((sub+bridge)/2)
 scores=[]
 for a in range(len(ids)):
  ds=[]
  for b in range(len(ids)):
   if a==b:continue
   A=D[np.ix_(leaves[a],ids[b])].copy();q=min(int(np.sqrt(len(leaves[a]))),len(ids[b]));v=[]
   for _ in range(q):
    i,j=np.unravel_index(A.argmin(),A.shape);v.append(A[i,j]);A[i,:]=np.inf;A[:,j]=np.inf
   ds.append(np.mean(v))
  sep=min(ds);v=intra[a];scores.append(len(ids[a])*(sep-v)/max(sep,v,1e-15))
 return sum(scores)/len(z)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();rows=[]
 for phase,name,seed,X,y in cases(a.source,'external'):
  dest=a.out/'cases'/('external__'+name.replace('/','_')+'__0');df=pd.read_csv(dest/'scores.csv');Z=np.load(dest/'labels.npz')['labels'];D=cdist(X,X)
  for idx,z in enumerate(Z):rows.append(dict(dataset=name,candidate_id=idx,DCSI_all=dcsi(D,z,False),DCSI_adaptive=dcsi(D,z,True),GPVI_R=gpvi(D,z)))
  pd.DataFrame(rows).to_csv(a.out/'specialized.csv',index=False);print(name,len(Z),flush=True)
