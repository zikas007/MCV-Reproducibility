import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']: os.environ[key]='1'
import numpy as np, pandas as pd
from scipy.spatial.distance import cdist
from sklearn.datasets import make_blobs, make_circles
from sklearn.cluster import KMeans, AgglomerativeClustering, SpectralClustering
from sklearn.metrics import adjusted_rand_score, adjusted_mutual_info_score, silhouette_score, calinski_harabasz_score, davies_bouldin_score
from numba import njit
from pathlib import Path
import warnings
warnings.filterwarnings('ignore',category=UserWarning)
OUT=Path(__file__).parent
FAMILIES=['Gaussiens','Spirales','Anneaux','Densites variables','Allonges','Desequilibres','Chevauchement','Bruit uniforme']
SCALES=[5,10,15,20,30]; SEEDS=list(range(5)); N=360; B=20

def generate(f,seed):
 r=np.random.default_rng(seed); n=N
 if f=='Gaussiens': X,y=make_blobs(n_samples=n,centers=[[-3,0],[3,0],[0,4.8]],cluster_std=.65,random_state=seed)
 elif f=='Spirales':
  y=np.repeat(np.arange(3),n//3); t=r.uniform(.6,2.7*np.pi,n); a=t+y*2*np.pi/3; X=np.c_[t*np.cos(a),t*np.sin(a)]+r.normal(0,.13,(n,2))
 elif f=='Anneaux': X,y=make_circles(n_samples=n,factor=.45,noise=.035,random_state=seed)
 elif f=='Densites variables': X,y=make_blobs(n_samples=n,centers=[[-4,0],[0,0],[4.5,0]],cluster_std=[.23,.6,1.25],random_state=seed)
 elif f=='Allonges':
  X,y=make_blobs(n_samples=n,centers=[[-3,-3],[0,0],[3,3]],cluster_std=1,random_state=seed); X=(X-np.array([[-3,-3],[0,0],[3,3]])[y])@np.diag([1.55,.20])+np.array([[-1,-2],[0,0],[1,2]])[y]
 elif f=='Desequilibres': X,y=make_blobs(n_samples=[270,72,18],centers=[[-3,0],[2,0],[0,4]],cluster_std=[.7,.65,.35],random_state=seed)
 elif f=='Chevauchement': X,y=make_blobs(n_samples=n,centers=[[-1.3,0],[1.3,0],[0,2]],cluster_std=1.1,random_state=seed)
 elif f=='Bruit uniforme':
  X,y=make_blobs(n_samples=324,centers=[[-3,0],[3,0],[0,4.8]],cluster_std=.6,random_state=seed); X=np.vstack([X,r.uniform([-6,-4],[6,8],(36,2))]); y=np.r_[y,np.full(36,-1)]
 p=r.permutation(len(y)); return X[p],y[p]

def graph(D,k):
 n=len(D); d=D.copy(); np.fill_diagonal(d,np.inf); order=np.argsort(d,axis=1)[:,:k]; rad=np.maximum(np.take_along_axis(d,order[:,-1:],axis=1).ravel(),1e-12); a=np.zeros((n,n),bool); a[np.arange(n)[:,None],order]=True; i,j=np.where(np.triu(a|a.T,1)); w=np.exp(-D[i,j]**2/(rad[i]*rad[j])); idx=np.argsort(-w,kind='stable'); return i[idx].astype(np.int64),j[idx].astype(np.int64),w[idx]

@njit
def root(p,i):
 while p[i]!=i:
  p[i]=p[p[i]]; i=p[i]
 return i

@njit
def score(y,K,i,j,w):
 n=len(y); p=np.arange(n); sz=np.ones(n,np.int64); counts=np.zeros(K,np.int64); merges=np.zeros(K,np.int64); bott=np.ones(K); pairs=np.zeros(K); external=np.zeros(K); extp=np.zeros(n)
 for c in y: counts[c]+=1
 for e in range(len(w)):
  a,b=i[e],j[e]; c,d=y[a],y[b]; v=w[e]
  if c==d:
   ra,rb=root(p,a),root(p,b)
   if ra!=rb:
    pairs[c]+=v*sz[ra]*sz[rb]; merges[c]+=1; bott[c]=v
    if sz[ra]<sz[rb]: ra,rb=rb,ra
    p[rb]=ra; sz[ra]+=sz[rb]
  else:
   if v>external[c]: external[c]=v
   if v>external[d]: external[d]=v
   if v>extp[a]: extp[a]=v
   if v>extp[b]: extp[b]=v
 v1=0.;v2=0.
 for c in range(K):
  m=counts[c]
  if m<2: continue
  if merges[c]==m-1: v1+=bott[c]*(1-external[c])
  internal=pairs[c]/(m*(m-1)/2.)
  vals=np.sort(extp[y==c]); top=max(1,int(np.ceil(.1*m))); boundary=np.mean(vals[-top:]); v2+=internal*(1-boundary)
 return v1/K,v2/K

def evaluate(y,graphs):
 y=np.unique(y,return_inverse=True)[1].astype(np.int64); K=len(np.unique(y)); return np.mean(np.array([score(y,K,*g) for g in graphs]),axis=0)

def partitions(X,seed):
 for k in range(2,9):
  for name,model in [('Kmeans',KMeans(n_clusters=k,n_init=10,random_state=seed)),('Average',AgglomerativeClustering(n_clusters=k,linkage='average')),('Complete',AgglomerativeClustering(n_clusters=k,linkage='complete')),('Single',AgglomerativeClustering(n_clusters=k,linkage='single')),('Spectral',SpectralClustering(n_clusters=k,affinity='nearest_neighbors',n_neighbors=12,random_state=seed,assign_labels='kmeans'))]:
   yield name,k,model.fit_predict(X)

def main():
 rows=[]; diagnostics=[]
 for fi,f in enumerate(FAMILIES):
  for seed in SEEDS:
   X,y=generate(f,seed); mask=y>=0; Ktrue=len(np.unique(y[mask])); D=cdist(X,X); graphs=[graph(D,k) for k in SCALES]; rng=np.random.default_rng(10000+fi*100+seed); cache={}
   def scores(z):
    z=np.unique(z,return_inverse=True)[1].astype(np.int64); key=tuple(sorted(np.bincount(z))); v1,v2=evaluate(z,graphs)
    if key not in cache:
     zz=np.repeat(np.arange(len(key)),key).astype(np.int64); cache[key]=np.mean([evaluate(rng.permutation(zz),graphs)[1] for _ in range(B)])
    null=cache[key]; return v1,v2,(v2-null)/(1-null),null
   for name,k,z in partitions(X,seed):
    v1,v2,v3,null=scores(z)
    rows.append(dict(family=f,seed=seed,algorithm=name,K=k,Ktrue=Ktrue,ARI=adjusted_rand_score(y[mask],z[mask]),AMI=adjusted_mutual_info_score(y[mask],z[mask]),MCV1=v1,MCV2=v2,MCV3=v3,null=null,Silhouette=silhouette_score(D,z,metric='precomputed'),DB=davies_bouldin_score(X,z),CH=calinski_harabasz_score(X,z)))
   if mask.all():
    z=y.copy(); corrupted=z.copy(); ix=rng.choice(len(z),size=int(.2*len(z)),replace=False); corrupted[ix]=(corrupted[ix]+rng.integers(1,Ktrue,len(ix)))%Ktrue
    merged=z.copy(); merged[merged==1]=0
    split=z.copy(); ix=np.where(z==0)[0]; ix=ix[np.argsort(X[ix,0])]; split[ix[len(ix)//2:]]=Ktrue
    for case,zz in [('Reference',z),('20% labels changes',corrupted),('Fusion',merged),('Fragmentation',split)]:
     if len(np.unique(zz))<2:continue
     a,b,c,d=scores(zz); diagnostics.append(dict(family=f,seed=seed,case=case,MCV1=a,MCV2=b,MCV3=c,ARI=adjusted_rand_score(z,zz)))
  print('done',f,flush=True)
  pd.DataFrame(rows).to_csv(OUT/'mcv_candidates.csv',index=False); pd.DataFrame(diagnostics).to_csv(OUT/'mcv_diagnostics.csv',index=False)
 df=pd.DataFrame(rows); res=[]
 for (f,s),g in df.groupby(['family','seed'],sort=False):
  oracle=g.ARI.max()
  for metric in ['MCV1','MCV2','MCV3','Silhouette','DB','CH']:
   q=g.loc[g[metric].idxmin() if metric=='DB' else g[metric].idxmax()]; res.append(dict(family=f,seed=s,metric=metric,K=q.K,Ktrue=q.Ktrue,correct=int(q.K==q.Ktrue),Kerror=abs(q.K-q.Ktrue),rel_sq=((q.K-q.Ktrue)/q.Ktrue)**2,ARI=q.ARI,AMI=q.AMI,regret=oracle-q.ARI,oracle=oracle,algorithm=q.algorithm))
 sel=pd.DataFrame(res); sel.to_csv(OUT/'mcv_selections.csv',index=False)
 print('\nARI BY FAMILY\n',sel.pivot_table(index='family',columns='metric',values='ARI').round(3).to_string()); print('\nK EXACT\n',sel.pivot_table(index='family',columns='metric',values='correct',aggfunc='sum').to_string());print('\nGLOBAL\n',sel.groupby('metric')[['ARI','AMI','correct','Kerror','rel_sq','regret']].mean().round(4).to_string());print('\nDIAG\n',pd.DataFrame(diagnostics).groupby('case')[['MCV1','MCV2','MCV3','ARI']].mean().round(4).to_string()); print('null',df['null'].describe().to_string()); print('oracle',sel.groupby('family').oracle.mean().round(3).to_string())
if __name__=='__main__':main()
