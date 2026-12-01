"""Controlled diagnostics and noisy CDC cases; frozen MCV. Run with original replay code on PYTHONPATH."""
from benchmark_audit import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import tracemalloc

def rings(rng, gap, bridge):
    # Three disjoint circular supports; group 2 acts as a control to keep K>=2 after merging.
    X=[];y=[]
    for i,c in enumerate([(0,0),(2+gap,0),(0,5)]):
        t=(np.arange(120)+rng.uniform(.1,.9,120))/120*2*np.pi
        X.append(np.c_[np.cos(t),np.sin(t)]+np.array(c)+rng.uniform(-.015,.015,(120,2)));y.extend([i]*120)
    if bridge:
        t=(np.arange(bridge)+.5)/bridge;X.append(np.c_[1+gap*t,rng.uniform(-.015,.015,bridge)]);y.extend(np.where(t<=.5,0,1))
    return np.vstack(X),np.asarray(y,dtype=np.int64)
def stress(out):
    rows=[]
    for gap in [.10,.25,.5,1.,2.]:
        for b in [0,4,12,24,48]:
            for seed in range(5):
                X,y=rings(np.random.default_rng(7000+seed),gap,b);G=graphs_for(cdist(X,X));merged=y.copy();merged[merged==1]=0
                r=sc(y,G);m=sc(merged,G)
                rows.append(dict(gap=gap,bridge_points=b,seed=seed,reference_MCV=r[0],merged_MCV=m[0],reference_noF=r[1],merged_noF=m[1],reference_F=r[2],merged_F=m[2],margin_MCV=r[0]-m[0],margin_noF=r[1]-m[1]))
    d=pd.DataFrame(rows);d.to_csv(out/'bridge_detail.csv',index=False);d['preferred_MCV']=d.margin_MCV>1e-12;d['preferred_noF']=d.margin_noF>1e-12;d.groupby(['gap','bridge_points'])[['preferred_MCV','preferred_noF','margin_MCV','margin_noF']].mean().to_csv(out/'bridge_summary.csv')
    # Explicit ties: integer lattice, duplicated samples, and untied jitter as control.
    rows=[];X=np.array([(i,j) for i in range(12) for j in range(8)],float);y=(X[:,0]>=6).astype(int)
    for mode in ['lattice','duplicates','jitter']:
        A=X.copy();v=y.copy();rng=np.random.default_rng(114)
        if mode=='duplicates':A=np.repeat(A,2,axis=0);v=np.repeat(v,2)
        if mode=='jitter':A+=rng.uniform(-.002,.002,A.shape)
        s=sc(v,graphs_for(cdist(A,A)))[0]
        for i in range(30):
            ix=rng.permutation(len(A));t=sc(v[ix],graphs_for(cdist(A[ix],A[ix])))[0];rows.append(dict(mode=mode,rep=i,reference=s,score=t,delta=t-s))
    pd.DataFrame(rows).to_csv(out/'tie_stress.csv',index=False)
    # Per-call timings and traced allocation, for the actual dense graph construction.
    rows=[]
    for n in [200,400,800,1600,3200]:
        for rep in range(3):
            rng=np.random.default_rng(303+rep);t=rng.uniform(0,2*np.pi,n);y=np.arange(n)%2;X=(1+y[:,None])*np.c_[np.cos(t),np.sin(t)]+rng.uniform(-.02,.02,(n,2));y=y.astype(np.int64)
            tracemalloc.start();start=time.perf_counter();D=cdist(X,X);G=graphs_for(D);prep=time.perf_counter()-start;_,peak=tracemalloc.get_traced_memory();tracemalloc.stop();start=time.perf_counter();v=np.mean([score5(y,2,*g)[1] for g in G]);s=time.perf_counter()-start
            rows.append(dict(n=n,rep=rep,graph_seconds=prep,score_seconds=s,traced_peak_MiB=peak/2**20,score=v))
    pd.DataFrame(rows).to_csv(out/'scaling.csv',index=False)

def noise(src,out):
    rows=[];selected=[]
    for name in ['DS10','DS11']:
        p=src/'external/input_cache/cdc'/f'{name}.data.gz';X=np.loadtxt(p);y=np.loadtxt(str(p).replace('.data.gz','.labels0.gz')).astype(int);inlier=y!=0;Ktrue=len(np.unique(y[inlier]));D=cdist(X,X);G=graphs_for(D);seen=set();a=[];Z=[]
        for alg,z in candidate_stream(X,0,10):
            # Score complete partitions, as in the main protocol. No reference labels in scoring.
            z=eligible(X,z)
            if z is None or z.tobytes() in seen:continue
            seen.add(z.tobytes());K=z.max()+1;Z.append(z);a.append(dict(dataset=name,candidate_id=len(Z)-1,algorithm=alg,K=K,Ktrue=Ktrue,ARI_inlier=adjusted_rand_score(y[inlier],z[inlier]),AMI_inlier=adjusted_mutual_info_score(y[inlier],z[inlier]),MCV=np.mean([score5(z,K,*g)[1] for g in G]),Dunn=dunn(D,z),Silhouette=silhouette_score(D,z,metric='precomputed'),DB=davies_bouldin_score(X,z),CH=calinski_harabasz_score(X,z)))
        d=pd.DataFrame(a);d.to_csv(out/f'{name}_noise_candidates.csv',index=False);np.savez_compressed(out/f'{name}_noise_labels.npz',labels=np.stack(Z),reference=y);rows.extend(a)
        for m in ['MCV','Dunn','Silhouette','DB','CH']:
            r=d.loc[d[m].idxmin() if m=='DB' else d[m].idxmax()];selected.append(dict(dataset=name,n=len(y),noise=int((~inlier).sum()),candidates=len(d),method=m,Ktrue=Ktrue,K=int(r.K),ARI_inlier=r.ARI_inlier,AMI_inlier=r.AMI_inlier,oracle_ARI=d.ARI_inlier.max(),candidate_id=int(r.candidate_id)))
        print('noise',name,len(d),flush=True)
    pd.DataFrame(selected).to_csv(out/'noise_selections.csv',index=False)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--part',choices=['stress','noise'],required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    components(np.array([0,0,0,1,1,1],dtype=np.int64),2,np.array([0],dtype=np.int64),np.array([1],dtype=np.int64),np.array([.5]));score5(np.array([0,0,0,1,1,1],dtype=np.int64),2,np.array([0],dtype=np.int64),np.array([1],dtype=np.int64),np.array([.5]));dunn(np.array([[0.,1.],[1.,0.]]),np.array([0,1]))
    if a.part=='stress':stress(a.out)
    else:noise(a.source,a.out)
