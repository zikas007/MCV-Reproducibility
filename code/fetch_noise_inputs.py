"""Retrieve noisy CDC datasets at the original pinned benchmark version and verify numeric hashes."""
import argparse, hashlib, urllib.request
from pathlib import Path
import numpy as np,pandas as pd
p=argparse.ArgumentParser();p.add_argument('--source',type=Path,default=Path('inputs'));p.add_argument('--registry',type=Path,default=Path('results/stress/noise_registry.csv'));a=p.parse_args()
for r in pd.read_csv(a.registry).itertuples():
 for suffix, expected, dtype in [('data',r.X_sha256,np.float64),('labels0',r.y_sha256,np.int64)]:
  path=a.source/'external/input_cache'/f'{r.dataset}.{suffix}.gz';path.parent.mkdir(parents=True,exist_ok=True)
  if not path.exists():
   temp=path.with_suffix('.tmp');urllib.request.urlretrieve(f'{r.source}/{r.dataset}.{suffix}.gz',temp);temp.replace(path)
  v=np.ascontiguousarray(np.loadtxt(path).astype(dtype));assert hashlib.sha256(v.tobytes()).hexdigest()==expected,(path,'hash mismatch')
 print(r.dataset,'verified')
