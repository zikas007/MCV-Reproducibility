from mcv_pilot import *
from connectivity_core import graphs_for,score4
from scipy.cluster.hierarchy import linkage,cut_tree
from sklearn.cluster import DBSCAN,HDBSCAN
from sklearn.neighbors import NearestNeighbors
from scipy.sparse.csgraph import minimum_spanning_tree
import time
OUT=Path(__file__).parent
FAMS=['Moons','Rings3','Spirals3','Variable-density arcs','Imbalanced arcs','Wavy ribbons','Ring and disk','Linked rings 3D','Close moons','Noisy spirals']
@njit
def score5(y,K,i,j,w):
 n=len(y); p=np.arange(n); sz=np.ones(n,np.int64); strength=np.zeros(n); counts=np.bincount(y,minlength=K); pairs=np.zeros(K); extp=np.zeros(n); ratio=np.ones(K)
 for e in range(len(w)):
  a,b=i[e],j[e]; c,d=y[a],y[b]; v=w[e]
  if c==d:
   ra,rb=root(p,a),root(p,b)
   if ra!=rb:
    sa,sb=sz[ra],sz[rb]; pairs[c]+=v*sa*sb
    if sa>=3 and sb>=3:
     ref=min(strength[ra]/(sa-1),strength[rb]/(sb-1))
     if ref>0: ratio[c]=min(ratio[c],v/ref)
    if sa<sb: ra,rb=rb,ra
    p[rb]=ra; sz[ra]+=sz[rb]; strength[ra]+=strength[rb]+v
  else:
   extp[a]=max(extp[a],v); extp[b]=max(extp[b],v)
 big=np.zeros(K,np.int64)
 for a in range(n):
  if p[a]==a and sz[a]>=3: big[y[a]]+=1
 v2=0.;v4=0.;v5=0.;v5b=0.
 for c in range(K):
  m=counts[c]
  if m<2:continue
  if big[c]>=2:ratio[c]=0.
  Bc=pairs[c]/(m*(m-1)/2.)
  vals=np.sort(extp[y==c]); top=max(1,int(np.ceil(.1*m))); E=np.mean(vals[-top:]); base=Bc*(1-E)
  q=(Bc-E)/max(Bc,E,1e-12)
  v2+=base;v4+=m*base*ratio[c];v5+=m*q*ratio[c];v5b+=m*Bc*(1+q)/2*ratio[c]
 return v2/K,v4/n,v5/n,v5b/n

def dbcv(D,z,dim):
 # Independent implementation; internal MST edges, all-edges fallback.
 K=int(z.max()+1); nodes=[];cores=[];sparse=[];sizes=[]
 for c in range(K):
  ids=np.flatnonzero(z==c); A=D[np.ix_(ids,ids)]; m=len(ids); sizes.append(m)
  non=A>0; near=np.min(np.where(non,A,np.inf),axis=1); scaled=np.divide(near[:,None],A,out=np.zeros_like(A),where=non); mean=np.sum(scaled**dim,axis=1)/(m-1); core=np.where(mean>0,near*np.maximum(mean,1e-300)**(-1/dim),0.)
  R=np.maximum(np.maximum(A,core[:,None]),core[None,:]);R[R==0]=1e-10;np.fill_diagonal(R,0)
  T=minimum_spanning_tree(R).tocoo(); degree=np.bincount(np.r_[T.row,T.col],minlength=m); inner=degree>1; e=inner[T.row]&inner[T.col]; sparse.append(np.max(T.data[e] if e.any() else T.data));nodes.append(ids[inner]);cores.append(core[inner])
 sep=np.full(K,np.inf)
 for a in range(K):
  for b in range(a):
   d=np.min(np.maximum(np.maximum(D[np.ix_(nodes[a],nodes[b])],cores[a][:,None]),cores[b][None,:]));sep[a]=min(sep[a],d);sep[b]=min(sep[b],d)
 sparse=np.array(sparse);return np.sum(np.array(sizes)*(sep-sparse)/np.maximum(np.maximum(sep,sparse),1e-12))/len(z)

def generate4(f,seed):
 r=np.random.default_rng(seed); X=[]; y=[]
 def add(a,c):X.append(a);y.extend([c]*len(a))
 def tvals(n,lo,hi,power=1):return lo+(hi-lo)*((np.arange(n)+r.uniform(.1,.9,n))/n)**power
 def jitter(a,s):return a+r.uniform(-s,s,a.shape)
 if f in ['Moons','Close moons','Variable-density arcs','Imbalanced arcs']:
  sizes=[180,180] if f!='Imbalanced arcs' else [310,50]
  for c,n in enumerate(sizes):
   t=tvals(n,0,np.pi,2.0 if f=='Variable-density arcs' and c==1 else 1); a=np.c_[np.cos(t),np.sin(t)]
   if c:a=np.c_[1-a[:,0],(.35 if f=='Close moons' else .05)-a[:,1]]
   add(jitter(a,.10 if f=='Close moons' else .055),c)
 elif f in ['Spirals3','Noisy spirals']:
  for c in range(3):
   t=tvals(120,.8,2.8*np.pi); th=t+c*2*np.pi/3;add(jitter(np.c_[t*np.cos(th),t*np.sin(th)],.30 if f=='Noisy spirals' else .085),c)
 elif f=='Rings3':
  for c,rad in enumerate([.65,1.3,2.]):
   t=tvals(120,0,2*np.pi);add(jitter(rad*np.c_[np.cos(t),np.sin(t)],.055),c)
 elif f=='Wavy ribbons':
  for c in range(3):
   t=tvals(120,-3,3);add(jitter(np.c_[t,np.sin(1.4*t)+c*.7],.09),c)
 elif f=='Ring and disk':
  t=tvals(220,0,2*np.pi);add(jitter(1.4*np.c_[np.cos(t),np.sin(t)],.06),0);t=r.uniform(0,2*np.pi,140);rad=.75*np.sqrt(r.random(140));add(np.c_[rad*np.cos(t),rad*np.sin(t)],1)
 elif f=='Linked rings 3D':
  for c in range(2):
   t=tvals(180,0,2*np.pi);a=np.c_[np.cos(t),np.sin(t),np.zeros(len(t))] if c==0 else np.c_[1+np.cos(t),np.zeros(len(t)),np.sin(t)];add(jitter(a,.035),c)
 X=np.vstack(X);y=np.array(y);p=r.permutation(len(y));return X[p],y[p]

def candidates(X,seed):
 ks=list(range(2,11)); hier={m:cut_tree(linkage(X,method=m),n_clusters=ks) for m in ['average','complete','single','ward']}
 for ix,k in enumerate(ks):
  yield 'Kmeans',KMeans(n_clusters=k,n_init=10,random_state=seed).fit_predict(X)
  for m,z in hier.items():yield m,z[:,ix]
  for nn in [5,10,20]:yield f'Spectral-{nn}',SpectralClustering(n_clusters=k,affinity='nearest_neighbors',n_neighbors=nn,random_state=seed,assign_labels='cluster_qr').fit_predict(X)
 for ms in [3,5,8]:
  dist=NearestNeighbors(n_neighbors=ms).fit(X).kneighbors(X)[0][:,-1]
  for q in [.5,.65,.8,.9,.97]:
   z=DBSCAN(eps=max(np.quantile(dist,q),1e-12),min_samples=ms).fit_predict(X);yield f'DBSCAN-{ms}-{q}',z
 for ms in [3,5,8]:
  for mcs in [5,10,20,40]:
   for method in ['eom','leaf']:
    z=HDBSCAN(min_cluster_size=mcs,min_samples=ms,cluster_selection_method=method).fit_predict(X);yield f'HDBSCAN-{ms}-{mcs}-{method}',z

def run(name,X,y,seed,public):
 D=cdist(X,X); graphs=graphs_for(D); Ktrue=len(np.unique(y));rows=[];seen=set(); start=time.perf_counter(); n_all=0; n_ex=0
 for alg,z in candidates(X,seed):
  n_all+=1; z=z.copy(); ok=np.flatnonzero(z>=0); no=np.flatnonzero(z<0)
  if len(np.unique(z[ok]))<2: n_ex+=1;continue
  if len(no):z[no]=z[ok[NearestNeighbors(n_neighbors=1).fit(X[ok]).kneighbors(X[no],return_distance=False).ravel()]]
  _,first,inv=np.unique(z,return_index=True,return_inverse=True); z=np.argsort(np.argsort(first))[inv].astype(np.int64); K=len(first)
  if K>10 or np.min(np.bincount(z))<3:n_ex+=1;continue
  key=z.tobytes()
  if key in seen:continue
  seen.add(key)
  a,b,c,d=np.mean(np.array([score5(z,K,*g) for g in graphs]),axis=0)
  rows.append(dict(dataset=name,seed=seed,public=public,n=len(y),dim=X.shape[1],algorithm=alg,K=K,Ktrue=Ktrue,ARI=adjusted_rand_score(y,z),AMI=adjusted_mutual_info_score(y,z),MCV2=a,MCV4=b,MCV5=c,MCV5b=d,DBCV=dbcv(D,z,X.shape[1]),Silhouette=silhouette_score(D,z,metric='precomputed'),DB=davies_bouldin_score(X,z),CH=calinski_harabasz_score(X,z)))
 diag=[]; rng=np.random.default_rng(seed+813); labs=np.unique(y); corrupted=y.copy(); ids=rng.choice(len(y),len(y)//5,replace=False);corrupted[ids]=[rng.choice(labs[labs!=y[i]]) for i in ids]; merged=y.copy(); merged[merged==labs[1]]=labs[0]; split=y.copy();ids=np.flatnonzero(y==labs[0]);ids=ids[np.argsort(X[ids,0])];split[ids[len(ids)//2:]]=labs.max()+1
 for case,z in [('ref',y),('corrupt',corrupted),('merge',merged),('split',split)]:
  z=np.unique(z,return_inverse=True)[1].astype(np.int64);K=len(np.unique(z))
  if K<2:continue
  a,b,c,d=np.mean(np.array([score5(z,K,*g) for g in graphs]),axis=0);diag.append(dict(dataset=name,seed=seed,public=public,case=case,MCV2=a,MCV4=b,MCV5=c,MCV5b=d,DBCV=dbcv(D,z,X.shape[1]),Silhouette=silhouette_score(D,z,metric='precomputed'),DB=davies_bouldin_score(X,z),CH=calinski_harabasz_score(X,z)))
 print(name,seed,len(rows),'generated',n_all,'excluded',n_ex,'seconds',round(time.perf_counter()-start,2),flush=True)
 return rows,diag

def main():
 rows=[]; diag=[]
 cases=[(f,*generate4(f,s),s,False) for f in FAMS for s in range(100,105)]
 for f in sorted((OUT/'data').glob('*.txt')):
  a=np.loadtxt(f);cases.append((f.stem,a[:,:2],a[:,2].astype(int),0,True))
 for name,X,y,seed,public in cases:
  if not public:np.savez_compressed(OUT/'generated'/f'{name}_{seed}.npz',X=X,y=y)
  a,b=run(name,X,y,seed,public);rows+=a;diag+=b
  pd.DataFrame(rows).to_csv(OUT/'candidates.csv',index=False);pd.DataFrame(diag).to_csv(OUT/'diagnostics.csv',index=False)
if __name__=='__main__':main()
