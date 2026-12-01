"""Official DBCV cross-check; not executed in the original revision environment."""
import argparse, json, importlib.metadata as md
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from hdbscan.validity import validity_index
from replay import cases

def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,default=Path('inputs'));p.add_argument('--results',type=Path,default=Path('results/replay'));p.add_argument('--out',type=Path,default=Path('official_dbcv'));a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    rows=[];selected=[]
    for _,name,seed,X,y in cases(a.source,'external'):
        folder=a.results/'cases'/('external__'+name.replace('/','_')+'__0')
        df=pd.read_csv(folder/'scores.csv');Z=np.load(folder/'labels.npz')['labels'];D=cdist(X,X); vals=[]
        for row,z in zip(df.itertuples(),Z):
            try:
                score=float(validity_index(D,z,metric='precomputed',d=X.shape[1]));status='ok' if np.isfinite(score) else 'nonfinite'
            except Exception as e: score=np.nan;status=repr(e)
            vals.append(score);rows.append(dict(dataset=name,candidate_id=row.candidate_id,DBCV_R=row.DBCV_R,DBCV_official=score,abs_delta=abs(row.DBCV_R-score),status=status))
        if np.isfinite(vals).all():
            r=df.iloc[int(np.argmax(vals))];q=df.loc[df.DBCV_R.idxmax()];selected.append(dict(dataset=name,Ktrue=int(r.Ktrue),K=int(r.K),ARI=r.ARI,AMI=r.AMI,official_id=int(r.candidate_id),reimplementation_id=int(q.candidate_id),same_selection=int(r.candidate_id)==int(q.candidate_id)))
        print(name,len(df),flush=True)
    if not rows:raise RuntimeError('No external datasets found')
    out=pd.DataFrame(rows);out.to_csv(a.out/'comparison.csv',index=False);s=pd.DataFrame(selected);s.to_csv(a.out/'selections.csv',index=False)
    report=dict(hdbscan=md.version('hdbscan'),candidates=len(out),finite=int(np.isfinite(out.DBCV_official).sum()),datasets_complete=len(s),max_abs_delta=float(out.abs_delta.max()) if out.abs_delta.notna().any() else None)
    if len(s):report.update(exact=int((s.K==s.Ktrue).sum()),RMSE=float(np.sqrt(np.mean(((s.K-s.Ktrue)/s.Ktrue)**2))),ARI=float(s.ARI.mean()),same_selection=int(s.same_selection.sum()))
    (a.out/'summary.json').write_text(json.dumps(report,indent=2));print(report)
    if report['candidates']!=1807 or report['finite']!=1807 or report['datasets_complete']!=26:raise RuntimeError('Incomplete verification; see comparison.csv')
if __name__=='__main__':main()
