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
EXPECTED={'3MC': ('bfca3e791c35d535a989b7b8accd276efda5d231ea1ee6114ba00fbf603b7711', '225801cee6fdec21966f087d7bcf7b3ac4a713d02807aa2322fdb0bb461a2ab0'), 'zelnik1': ('1d3ddd67c601a4f9938cbc3ef364f33b42b5c1fc6eedf776d5727346b38a4fb4', 'd78eb31ad7c66af47f4adc2f9d25e3374b746ede3c06f4a707a20ac57a623be8'), 'zelnik2': ('52b74ef5ab06347c31cc3c0830189d81729fc800a9015657c0ede0236570707e', '99d22f483e8b8813685a3cd7d3e1d4ec5a48dc739411d8fcf764afc4788ce7a3'), 'zelnik3': ('869184feffbbe40f8c189f51c1e7a6731be1b28b6cafa1d29dce12465665f6e2', '062a7a541751d9f6783d95ac3e72c5975f72e452737f8013174e781b17818227'), 'zelnik5': ('f7bf53fec546a18d5fd3e563608c38dfeafa9fab9bc5d866b22f541bc3d41764', '4f90d11ffec9a8414fdecc02034bbda210920368cb773d005d76d5623c946334'), 'zelnik6': ('ba6c837ff11eae061dce0ea7b2c6242cb4e7db53b63b56a10c1a40107e70c553', 'a35f3709ae66e27dae27e7bef36d9e363ac140acb53e7d1fa426c331c585380f'), 'long1': ('cb853be2caf5dc164f5641d467db3deeffdba08aab8c12d0f23ff26b5ac16860', 'd4232cf82015742bc86fad9f7039342df970c5e033bb164ccb9d0de60b4201c0'), '2sp2glob': ('06329153acf31f73e9e56606a2041d19484fbb4ae15cd552b9e80279060a1719', '6ea1f1b87dde27352112732896974445b2e4376a7e280f42c3fb232dc5eab606')}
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
