from specialized import *
from concurrent.futures import ProcessPoolExecutor
import os

def one(task):
 phase,name,seed,X,y,out=task;dest=out/'cases'/('external__'+name.replace('/','_')+'__0');Z=np.load(dest/'labels.npz')['labels'];D=cdist(X,X);return [dict(dataset=name,candidate_id=idx,DCSI_all=dcsi(D,z,False),DCSI_adaptive=dcsi(D,z,True),GPVI_R=gpvi(D,z)) for idx,z in enumerate(Z)]
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();file=a.out/'specialized.csv';df=pd.read_csv(file) if file.exists() else pd.DataFrame(columns=['dataset','candidate_id','DCSI_all','DCSI_adaptive','GPVI_R']);done=set(df.dataset);tasks=[(*x,a.out) for x in cases(a.source,'external') if x[1] not in done];print('Remaining:',len(tasks),flush=True)
 with ProcessPoolExecutor(max_workers=3) as p:
  for vals in p.map(one,tasks):
   df=pd.concat([df,pd.DataFrame(vals)],ignore_index=True);df.to_csv(file,index=False);print(vals[0]['dataset'],len(vals),flush=True)
