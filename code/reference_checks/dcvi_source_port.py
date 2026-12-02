"""Source-inspected Python translation of MST-DCVI (Xie et al., 2020).
Pinned MATLAB: https://github.com/xjnine/DCVI/tree/9f530f877561a37717b1a60f35d5534c7a57b43d
Separate end-to-end baseline, not shared-pool DCVI. Source restricts its MST to two dimensions.
The source's neighbour-cleaning loop references the final ii instead of jj; both literal
and corrected interpretations are reported. Stable ordering and cycle guards are explicit.
No claim of direct MATLAB parity until an independent MATLAB execution is performed.
"""
from pathlib import Path
import argparse,sys
import numpy as np,pandas as pd
from scipy.spatial.distance import cdist
from scipy.sparse import coo_matrix,csr_matrix
from scipy.sparse.csgraph import connected_components,minimum_spanning_tree
from sklearn.metrics import adjusted_rand_score,adjusted_mutual_info_score
from sklearn.neighbors import NearestNeighbors
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from replay import cases

def core_port(X,fix=False):
 n=len(X);D=cdist(X,X);order=np.argsort(D,axis=0,kind='stable');nb=np.zeros(n,int);prev=0;nn=[]
 for r in range(1,n):
  y=order[r,:];nb+=np.bincount(y,minlength=n);nn.append(y);num=int((nb==0).sum())
  if num==prev:break
  prev=num
 NN=np.stack(nn,axis=1);rad=D[np.arange(n)[:,None],NN].max(1);bound=rad.mean()+2*rad.std(ddof=1);noise=(rad>bound)|(rad==0)|(nb<2);nei=[np.flatnonzero(D[:,i]<rad[i]) for i in range(n)]
 for i in range(n) if fix else [n-1]:nei[i]=nei[i][~noise[nei[i]]]
 cpv=np.full(n,-1,int)
 for i,j in enumerate(nei):
  if len(j) and not noise[i]:
   a=j[np.argmin(np.linalg.norm(X[j]-X[j].mean(0),axis=1))];cpv[i]=i if cpv[a]==i else a
  else:cpv[i]=i
 cp=np.arange(n)
 for i in range(n):
  if noise[i]:continue
  seen=set();j=i
  while j!=cpv[j]:
   if j in seen:raise RuntimeError('convergence cycle in source mapping')
   seen.add(j);j=cpv[j]
  cp[i]=j
 peaks=np.flatnonzero((~noise)&(cp==np.arange(n)));return peaks,cp,noise,r

def run(X,fix=False):
 if X.shape[1]!=2:raise ValueError('source MST uses first two columns only; 3D excluded')
 peaks,cp,noise,r=core_port(X,fix);p=len(peaks)
 if p<3:raise RuntimeError('fewer than three density peaks')
 A=cdist(X[peaks],X[peaks]);# MATLAB graph excludes zero weights
 T=minimum_spanning_tree(csr_matrix(np.triu(A,1))).tocoo();a,b,w=T.row,T.col,T.data
 if len(w)!=p-1:raise RuntimeError('disconnected source MST')
 order=np.argsort(-w,kind='stable');a,b,w=a[order],b[order],w[order];best=1.;bestk=None;bestlab=None;curve=[]
 for k in range(2,int(np.ceil(np.sqrt(p)))+1):
  n,lab=connected_components(coo_matrix((np.ones(len(w)-k+1),(a[k-1:],b[k-1:])),shape=(p,p)),directed=False)
  if n!=k:raise RuntimeError('component count mismatch')
  sep=np.full(k,w[0]);inside=np.zeros(k)
  for i,j,t in zip(a[:k-1],b[:k-1],w[:k-1]):sep[lab[i]]=min(sep[lab[i]],t);sep[lab[j]]=min(sep[lab[j]],t)
  for i,t in zip(a[k-1:],w[k-1:]):inside[lab[i]]=max(inside[lab[i]],t)
  if not (inside>0).any():continue
  inside[inside==0]=min(inside[inside>0]);score=np.mean(inside/sep);curve.append((k,score))
  if score<best:best=score;bestk=k;bestlab=lab
 if bestlab is None:raise RuntimeError('source TestCVI has no score strictly below 1')
 labels=np.zeros(len(X),int);labels[noise]=-1;labels[peaks]=bestlab+1
 for i in range(len(X)):
  if labels[i]==0:labels[i]=labels[cp[i]]
 labels[labels==0]=-1
 return labels,bestk,best,p,r,curve

def main():
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,default=Path('inputs'));p.add_argument('--out',type=Path,default=Path('results/dcvi_source_port'));a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);rows=[];curves=[]
 for _,name,_,X,y in cases(a.source,'external'):
  for fix in [False,True]:
   config='source_literal' if not fix else 'corrected_neighbour_cleanup';d=dict(dataset=name,config=config,n=len(y),dim=X.shape[1],Ktrue=len(np.unique(y)))
   try:
    z,k,v,ncores,r,curve=run(X,fix);ok=z>0;full=z.copy();bad=np.flatnonzero(~ok);good=np.flatnonzero(ok)
    if len(bad):full[bad]=z[good[NearestNeighbors(n_neighbors=1).fit(X[good]).kneighbors(X[bad],return_distance=False).ravel()]]
    d.update(status='ok',K=k,DCVI=v,ncores=ncores,neighbor_rank=r,rejected=int((~ok).sum()),ARI_retained=adjusted_rand_score(y[ok],z[ok]),ARI_complete=adjusted_rand_score(y,full),AMI_complete=adjusted_mutual_info_score(y,full));np.savez_compressed(a.out/(name.replace('/','_')+'_'+config+'.npz'),native=z,complete=full)
    curves.extend(dict(dataset=name,config=config,K=k,score=s) for k,s in curve)
   except Exception as e:d.update(status='ineligible_3D' if X.shape[1]!=2 else 'error',reason=str(e))
   rows.append(d)
 d=pd.DataFrame(rows);d.to_csv(a.out/'cases.csv',index=False);pd.DataFrame(curves).to_csv(a.out/'curves.csv',index=False)
 for config,g in d.groupby('config'):
  ok=g[g.status=='ok'];e=(ok.K-ok.Ktrue)/ok.Ktrue;print(config,'eligible',sum(g.dim==2),'successful',len(ok),'exact',sum(e==0),'RMSE',np.sqrt(np.mean(e**2)),'ARI_complete',ok.ARI_complete.mean(),'rejected',ok.rejected.sum(),flush=True)
if __name__=='__main__':main()
