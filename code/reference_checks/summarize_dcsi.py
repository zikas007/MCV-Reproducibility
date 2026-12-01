from pathlib import Path
import argparse,numpy as np,pandas as pd,json
p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=Path('official_dcsi'));p.add_argument('--replay',type=Path,default=Path('results/replay'));a=p.parse_args();d=pd.read_csv(a.out/'author_scores.csv');r=pd.read_csv(a.replay/'specialized.csv');d=d.merge(r,on=['dataset','candidate_id'],validate='one_to_one');assert len(d)==1807
stats=[];sel=[];complete=[]
for original,ref,status in [('DCSI_all','author_pair_all','all_status'),('DCSI_adaptive','author_pair_adapted','adapted_status'),(None,'author_RW_default','default_status')]:
 ok=np.isfinite(d[ref]);delta=abs(d.loc[ok,original]-d.loc[ok,ref]) if original else pd.Series(dtype=float);stats.append(dict(config=ref,finite=int(ok.sum()),max_abs_delta=float(delta.max()) if len(delta) else None,mean_abs_delta=float(delta.mean()) if len(delta) else None))
 for name,g in d.groupby('dataset'):
  eligible=g if original else g[g[status]!='ineligible_min_size_le_10'];matched=eligible[np.isfinite(eligible[ref])]
  if len(matched)!=len(eligible) or not len(matched):continue
  folder=a.replay/'cases'/('external__'+name.replace('/','_')+'__0');scores=pd.read_csv(folder/'scores.csv');p0=matched.loc[matched[ref].idxmax()];s=scores.set_index('candidate_id').loc[int(p0.candidate_id)];other=int(matched.loc[matched[original].idxmax(),'candidate_id']) if original else None
  sel.append(dict(dataset=name,config=ref,candidate_id=int(p0.candidate_id),same_selection=int(p0.candidate_id)==other if other is not None else None,K=int(s.K),Ktrue=int(s.Ktrue),ARI=s.ARI,eligible=len(eligible)))
for t in stats:
 ss=[x for x in sel if x['config']==t['config']];t['complete_datasets']=len(ss);t['same_selection']=sum(x['same_selection'] is True for x in ss) if t['config']!='author_RW_default' else None
pd.DataFrame(sel).to_csv(a.out/'selections.csv',index=False);d.to_csv(a.out/'comparison.csv',index=False);(a.out/'summary.json').write_text(json.dumps(stats,indent=2));print(stats)
