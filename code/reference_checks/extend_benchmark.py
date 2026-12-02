"""Separate post-validation public dataset extension; frozen MCV and candidate pool.
Data from the pinned GPVI repository, with original authors cited in each ARFF header.
No third-party coordinates are written into the published results directory.
"""
from pathlib import Path
import argparse,sys,urllib.request,hashlib,json
import numpy as np,pandas as pd
from scipy.spatial.distance import cdist
from scipy.io import arff
sys.path.insert(0,str(Path(__file__).resolve().parents[1]));from replay import run_one
from comparator_audit import evaluate,summarize,tree
from specialized import dcsi
from sklearn.metrics import adjusted_rand_score
BASE='https://raw.githubusercontent.com/JinzheLi/GPVI/e51e46ce8944fd7f9314a6380fd6186b853f1f1b/datasets/artificial/'
DEFAULT=['3MC','zelnik1','zelnik2','zelnik3','zelnik5','zelnik6','long1','2sp2glob']
EXPECTED={'3MC':('bfca3e791c35d535a989b7b8accd276efda5d231ea1ee6114ba00fbf603b7711','225801cee6fdec21966f087d7bcf7b3ac4a713d02807aa2322fdb0bb461a2ab0'),'zelnik6':('ba6c837ff11eae061dce0ea7b2c6242cb4e7db53b63b56a10c1a40107e70c553','a35f3709ae66e27dae27e7bef36d9e363ac140acb53e7d1fa426c331c585380f')}
def hash_array(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def load(name,cache):
 p=cache/(name+'.npz')
 if p.exists():
  a=np.load(p);X=a['X'];y=a['y']
 else:
  q=cache/(name+'.arff');cache.mkdir(parents=True,exist_ok=True)
  if not q.exists():
   with urllib.request.urlopen(BASE+name+'.arff',timeout=90) as r:q.write_bytes(r.read())
  a,_=arff.loadarff(q);X=np.column_stack([a[c] for c in a.dtype.names[:-1]]).astype(float);y=np.array([int(v) for v in a[a.dtype.names[-1]]],dtype=np.int64)
 h=(hash_array(X),hash_array(y));assert name not in EXPECTED or h==EXPECTED[name],(name,h,EXPECTED.get(name));return X,y,h

def main():
 p=argparse.ArgumentParser();p.add_argument('--cache',type=Path,default=Path('inputs/additional_cache'));p.add_argument('--out',type=Path,default=Path('results/additional_external'));p.add_argument('--datasets',nargs='+',default=DEFAULT);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);frames=[];reg=[]
 for name in a.datasets:
  X,y,h=load(name,a.cache);assert X.shape[1]==2 and len(np.unique(y))<=10
  ident,_,_=run_one(('additional_external',name,0,X,y,10,a.out));folder=a.out/'cases'/ident;d=evaluate((folder,X));Z=np.load(folder/'labels.npz')['labels'];D=cdist(X,X);spec=[]
  for i,z in enumerate(Z):
   mask=z[:,None]==z[None,:];sep=D[~mask].min();dia=D[mask].max();spec.append({'candidate_id':i,'Dunn':sep/max(dia,1e-15),'DCSI_all':dcsi(D,z,False),'DCSI_adaptive':dcsi(D,z,True)})
  d=d.merge(pd.DataFrame(spec),on='candidate_id');f=pd.read_csv(folder/'scores.csv');
  if 'DBCV_official' in f:d=d.merge(f[['candidate_id','DBCV_official']],on='candidate_id')
  d.to_csv(folder/'comparator_scores.csv',index=False);frames.append(d);reg.append({'dataset':name,'n':len(y),'dim':X.shape[1],'Ktrue':len(np.unique(y)),'candidates':len(Z),'data_sha256':h[0],'reference_sha256':h[1],'source':BASE+name+'.arff'});print(name,len(y),len(Z),flush=True)
 d=pd.concat(frames,ignore_index=True);methods=['MCV','Dunn','CVNN_L','CVNN_fpc_R','GPVI_paper_R','GPVI_code_R','DCVI_all_proxy','DCVI_core_proxy','Silhouette','DB','CH','DCSI_all','DCSI_adaptive','DBCV_R'];
 if 'DBCV_official' in d:methods.append('DBCV_official')
 s,t=summarize(d,methods);d.to_csv(a.out/'scores.csv',index=False);s.to_csv(a.out/'selections.csv',index=False);t.to_csv(a.out/'summary.csv',index=False);pd.DataFrame(reg).to_csv(a.out/'registry.csv',index=False);print(t.to_string(index=False))
if __name__=='__main__':main()
