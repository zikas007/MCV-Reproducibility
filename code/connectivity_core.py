from mcv_pilot import *
from scipy.cluster.hierarchy import linkage,cut_tree
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors
import time,sys
@njit
def score4(y,K,i,j,w):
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
 macro=0.; micro=0.; base_micro=0.; meanpen=0.
 for c in range(K):
  m=counts[c]
  if m<2: continue
  if big[c]>=2: ratio[c]=0.
  Bc=pairs[c]/(m*(m-1)/2.)
  vals=np.sort(extp[y==c]); top=max(1,int(np.ceil(.1*m))); E=np.mean(vals[-top:]); base=Bc*(1-E)
  macro+=base*ratio[c]; micro+=m*base*ratio[c]; base_micro+=m*base; meanpen+=m*(1-ratio[c])
 return macro/K,micro/n,base_micro/n,meanpen/n

def eval4(z,graphs):
 z=np.unique(z,return_inverse=True)[1].astype(np.int64); K=len(np.unique(z)); return np.mean(np.array([score4(z,K,*g) for g in graphs]),axis=0)

def graphs_for(D):
 n=len(D); d=D.copy(); np.fill_diagonal(d,np.inf); order=np.argsort(d,axis=1)[:,:max(SCALES)]; out=[]
 for k in SCALES:
  neigh=order[:,:k]; rad=np.maximum(d[np.arange(n),neigh[:,-1]],1e-12); a=np.zeros((n,n),bool); a[np.arange(n)[:,None],neigh]=True; i,j=np.where(np.triu(a|a.T,1)); w=np.exp(-D[i,j]**2/(rad[i]*rad[j])); idx=np.argsort(-w,kind='stable'); out.append((i[idx].astype(np.int64),j[idx].astype(np.int64),w[idx]))
 return out

def cases(X,seed,ks,public):
 if not public: yield from partitions(X,seed)
 else:
  hier={m:cut_tree(linkage(X,method=m),n_clusters=ks) for m in ['average','complete','single']}
  for p,k in enumerate(ks):
   yield 'Kmeans',k,KMeans(n_clusters=k,n_init=10,random_state=seed).fit_predict(X)
   for m,z in hier.items(): yield m,k,z[:,p]
 if len(X)<=1100:
  for k in range(2,9 if not public else 13):
   for nn in [5,10]:
    yield f'Spectral-{nn}',k,SpectralClustering(n_clusters=k,affinity='nearest_neighbors',n_neighbors=nn,random_state=seed,assign_labels='cluster_qr').fit_predict(X)
 for ms in [4,8]:
  dist=NearestNeighbors(n_neighbors=ms).fit(X).kneighbors(X)[0][:,-1]
  for q in [.5,.7,.85,.95]:
   eps=max(np.quantile(dist,q),1e-12); z=DBSCAN(eps=eps,min_samples=ms).fit_predict(X); ix=np.flatnonzero(z>=0); no=np.flatnonzero(z<0)
   if len(np.unique(z[ix]))<2 or len(np.unique(z[ix]))>max(ks): continue
   if len(no): z[no]=z[ix[NearestNeighbors(n_neighbors=1).fit(X[ix]).kneighbors(X[no],return_distance=False).ravel()]]
   yield f'DBSCAN-{ms}-{q}',len(np.unique(z)),z

def work(name,X,y,seed,public):
 rows=[]; diags=[]; mask=y>=0; Ktrue=len(np.unique(y[mask])); ks=np.arange(2,41 if public else 9)
 for norm in ['Raw','Zscore']:
  Z=StandardScaler().fit_transform(X) if norm=='Zscore' else X.copy(); D=cdist(Z,Z); graphs=graphs_for(D)
  for alg,k,z in cases(Z,seed,ks,public):
   k=len(np.unique(z));
   if k<2 or k>=len(Z):continue
   t=time.perf_counter(); _,v2=evaluate(z,graphs); a,b,c,f=eval4(z,graphs); elapsed=time.perf_counter()-t
   rows.append(dict(dataset=name,seed=seed,public=public,norm=norm,algorithm=alg,K=k,Ktrue=Ktrue,ARI=adjusted_rand_score(y[mask],z[mask]),AMI=adjusted_mutual_info_score(y[mask],z[mask]),MCV2=v2,MCV4macro=a,MCV4=b,MCV2micro=c,F=f,Silhouette=silhouette_score(D,z,metric='precomputed'),DB=davies_bouldin_score(Z,z),CH=calinski_harabasz_score(Z,z),score_seconds=elapsed))
  if mask.all():
   rng=np.random.default_rng(seed+456); merge=y.copy(); un=np.unique(y); merge[merge==un[1]]=un[0]; split=y.copy(); idx=np.flatnonzero(y==un[0]); idx=idx[np.argsort(Z[idx,0])]; split[idx[len(idx)//2:]]=un.max()+1; corrupt=y.copy(); ids=rng.choice(len(y),int(.2*len(y)),replace=False); corrupt[ids]=[rng.choice(un[un!=y[i]]) for i in ids]
   for case,z in [('Reference',y),('Merge',merge),('Split',split),('Corrupt20',corrupt)]:
    if len(np.unique(z))<2:continue
    _,v2=evaluate(z,graphs); a,b,c,f=eval4(z,graphs); diags.append(dict(dataset=name,seed=seed,public=public,norm=norm,case=case,MCV2=v2,MCV4macro=a,MCV4=b,MCV2micro=c,F=f))
  print(name,seed,norm,len(rows),flush=True)
 return rows,diags

def main():
 mode=sys.argv[1]; cp=OUT/f'{mode}_candidates.csv'; dp=OUT/f'{mode}_diagnostics.csv'; rows=pd.read_csv(cp).to_dict('records') if cp.exists() else []; diag=pd.read_csv(dp).to_dict('records') if dp.exists() else []; done={(r['dataset'],r['seed']) for r in rows}
 for name in FAMILIES if mode=='synthetic' else []:
  for seed in SEEDS:
   if (name,seed) in done: continue
   a,b=work(name,*generate(name,seed),seed,False); rows+=a;diag+=b
   pd.DataFrame(rows).to_csv(OUT/f'{mode}_candidates.csv',index=False);pd.DataFrame(diag).to_csv(OUT/f'{mode}_diagnostics.csv',index=False)
 for f in sorted((OUT/'data').glob('*.txt')) if mode=='public' else []:
  if (f.stem,0) in done: continue
  a=np.loadtxt(f); r,d=work(f.stem,a[:,:2],a[:,2].astype(int),0,True);rows+=r;diag+=d
  pd.DataFrame(rows).to_csv(OUT/f'{mode}_candidates.csv',index=False);pd.DataFrame(diag).to_csv(OUT/f'{mode}_diagnostics.csv',index=False)
if __name__=='__main__':main()
