"""Execute the exact GPVI class and timer from the pinned upstream source, without importing unused optional dependencies.
The class definition is extracted using AST without changing its body; no author code is redistributed here.
"""
from pathlib import Path
import argparse,ast,time,itertools,math,statistics,functools
from collections import defaultdict as ddict
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
import numpy as np,pandas as pd,networkx as nx
from scipy.spatial.distance import cdist,euclidean
import matplotlib.pyplot as plt
from typing import Tuple,Dict,List

def get_class(src):
 env=globals().copy()
 for file,kind,name in [('silouette_utils.py',ast.FunctionDef,'time_count'),('my_metric_utils.py',ast.ClassDef,'GPVI')]:
  tree=ast.parse((src/file).read_text(encoding='utf-8-sig'));node=next(n for n in tree.body if isinstance(n,kind) and n.name==name)
  exec(compile(ast.Module(body=[node],type_ignores=[]),str(src/file),'exec'),env)
 return env['GPVI']

def run(task):
 src,folder,X=task;cls=get_class(src);Z=np.load(folder/'labels.npz')['labels'];name=pd.read_csv(folder/'scores.csv',nrows=1).dataset.iloc[0];rows=[]
 import io
 for idx,z in enumerate(Z):
  try:
   ids=[np.flatnonzero(z==c) for c in np.unique(z)]
   with redirect_stdout(io.StringIO()):v,_,_=cls([X[j] for j in ids],[z[j] for j in ids],ids,len(X)).cal_gpvi()
   rows.append(dict(dataset=name,candidate_id=idx,GPVI_author=v,status='ok' if np.isfinite(v) else 'nonfinite'))
  except Exception as e:rows.append(dict(dataset=name,candidate_id=idx,GPVI_author=np.nan,status=repr(e)))
 return pd.DataFrame(rows)

def main():
 p=argparse.ArgumentParser();p.add_argument('--author',type=Path,required=True);p.add_argument('--out',type=Path,default=Path('official_gpvi'));p.add_argument('--workers',type=int,default=2);a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True);tasks=[]
 for f in sorted(Path('results/replay/cases').glob('external__*')):
  name=pd.read_csv(f/'scores.csv',nrows=1).dataset.iloc[0];tasks.append((a.author,f,np.loadtxt(Path('inputs/external/input_cache')/f'{name}.data.gz')))
 rows=[]
 with ProcessPoolExecutor(max_workers=a.workers) as pool:
  for d in pool.map(run,tasks):rows.append(d);pd.concat(rows).to_csv(a.out/'author_scores.csv',index=False);print(d.dataset.iloc[0],len(d),flush=True)
 d=pd.concat(rows);r=pd.read_csv('results/comparator_audit/scores.csv');d=d.merge(r,on=['dataset','candidate_id'],validate='one_to_one');d['abs_delta']=abs(d.GPVI_author-d.GPVI_code_R);d.to_csv(a.out/'comparison.csv',index=False);sel=[]
 for name,g in d.groupby('dataset'):
  f=g[np.isfinite(g.GPVI_author)];
  if len(f):
   x=f.loc[f.GPVI_author.idxmax()];sel.append(dict(dataset=name,finite=len(f),total=len(g),candidate_id=x.candidate_id,same_selection=x.candidate_id==g.loc[g.GPVI_code_R.idxmax()].candidate_id,K=x.K,Ktrue=x.Ktrue,ARI=x.ARI))
 pd.DataFrame(sel).to_csv(a.out/'selections.csv',index=False);print('finite',np.isfinite(d.GPVI_author).sum(),'max delta',d.abs_delta.max(),'same selection',sum(s['same_selection'] for s in sel))
if __name__=='__main__':main()
