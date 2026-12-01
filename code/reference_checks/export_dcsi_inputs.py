"""Export exact archived candidates to R; no regeneration or use of reference labels for scoring."""
from pathlib import Path
import argparse, numpy as np, pandas as pd
from scipy.spatial.distance import cdist
p=argparse.ArgumentParser();p.add_argument('--source',type=Path,default=Path('inputs'));p.add_argument('--replay',type=Path,default=Path('results/replay'));p.add_argument('--out',type=Path,default=Path('dcsi_input'));a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
for folder in sorted((a.replay/'cases').glob('external__*')):
 d=pd.read_csv(folder/'scores.csv');name=d.dataset.iloc[0];x=np.loadtxt(a.source/'external/input_cache'/f'{name}.data.gz');z=np.load(folder/'labels.npz')['labels'];assert len(d)==len(z) and z.shape[1]==len(x)
 sub=a.out/folder.name;sub.mkdir(exist_ok=True);np.savetxt(sub/'distance.csv',cdist(x,x),delimiter=',',fmt='%.17g');np.savetxt(sub/'labels.csv',z+1,delimiter=',',fmt='%d');d[['dataset','candidate_id','K','min_size','Ktrue','ARI','AMI']].to_csv(sub/'metadata.csv',index=False)
