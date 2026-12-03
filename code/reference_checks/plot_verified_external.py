from pathlib import Path
import argparse,hashlib
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

METHODS=['MCV','GPVI_code_R','GPVI_paper_R','DBCV_official','DCSI_adaptive','DCSI_all','Dunn','CVNN_fpc_R','CVNN_L','Silhouette','DB','CH']
NAMES={'GPVI_code_R':'GPVI-code','GPVI_paper_R':'GPVI-paper-R','DBCV_official':'DBCV','DCSI_adaptive':'DCSI-adaptive','DCSI_all':'DCSI-all','CVNN_fpc_R':'CVNN-fpc','CVNN_L':'CVNN-L'}
MINIMIZE={'CVNN_fpc_R','CVNN_L','DB'}
KEYS=['dataset','candidate_id']
def load_scores(base):
 r=base/'results'; d=pd.read_csv(r/'comparator_audit/scores.csv');
 for f,cols in [('official_dbcv_repeat/comparison.csv',['DBCV_official']),('audit/dunn_scores.csv',['Dunn']),('official_dcsi/author_scores.csv',['author_pair_all','author_pair_adapted'])]:
  d=d.merge(pd.read_csv(r/f)[KEYS+cols],on=KEYS,validate='one_to_one')
 d=d.rename(columns={'author_pair_all':'DCSI_all','author_pair_adapted':'DCSI_adaptive'})
 return d,pd.read_csv(r/'additional_external/scores.csv')
def main():
 p=argparse.ArgumentParser();p.add_argument('--base',type=Path,default=Path('.'));p.add_argument('--primary-cache',type=Path,required=True);p.add_argument('--output',type=Path,default=Path('results'));p.add_argument('--curves-only',action='store_true');a=p.parse_args();r=a.base/'results';a.output.mkdir(exist_ok=True,parents=True);primary,ext=load_scores(a.base);sel=pd.read_csv(r/'validation_summary/external_selections.csv');registry=pd.read_csv(r/'run_registry.csv');
 with PdfPages(a.output/'External_12_Indices_Curves.pdf') as pdf:
  for phase,d in [('primary',primary),('additional',ext)]:
   for name,g in d.groupby('dataset',sort=True):
    fig,axs=plt.subplots(3,4,figsize=(11.7,8.3));fig.suptitle(f'{name} | {phase} pool | {len(g)} candidates | reference K = {g.Ktrue.iloc[0]}',fontsize=14)
    for ax,m in zip(axs.flat,METHODS):
     u=g.groupby('K')[m].min() if m in MINIMIZE else g.groupby('K')[m].max();s=sel[(sel.phase==phase)&(sel.dataset==name)&(sel.method==m)].iloc[0];ax.plot(u.index,u.values,'o-',lw=1.2,ms=3);ax.axvline(g.Ktrue.iloc[0],color='#666666',ls='--',lw=1);ax.scatter([s.K],[u.loc[s.K]],color='#c75529',zorder=3,s=35);ax.set_title(f'{NAMES.get(m,m)} | selected K={s.K}',fontsize=9);ax.set_xticks(range(2,11,2));ax.set_xlabel('K',fontsize=8);ax.tick_params(labelsize=8);ax.grid(alpha=.2)
    fig.tight_layout(rect=[0,0,1,.95]);pdf.savefig(fig);plt.close(fig)
 if a.curves_only:return
 with PdfPages(a.output/'Primary_12_Indices_Partitions.pdf') as pdf:
  for name,g in sel[sel.phase=='primary'].groupby('dataset'):
   X=np.loadtxt(a.primary_cache/f'{name}.data.gz');h=hashlib.sha256(np.ascontiguousarray(X).tobytes()).hexdigest();assert h==registry[(registry.phase=='external')&(registry.dataset==name)].data_sha256.iloc[0]
   z=np.load(r/'replay/cases'/('external__'+name.replace('/','_')+'__0')/'labels.npz');fig=plt.figure(figsize=(11.7,9.2));fig.suptitle(name+' | reference and 12 selected partitions'+(' (first two coordinates)' if X.shape[1]>3 else ''),fontsize=14)
   for i,m in enumerate(['Reference']+METHODS):
    ax=fig.add_subplot(4,4,i+1,projection='3d' if X.shape[1]==3 else None)
    if m=='Reference':v=z['reference'];t=f'Reference | K={len(np.unique(v))}'
    else:s=g[g.method==m].iloc[0];v=z['labels'][int(s.candidate_id)];t=f'{NAMES.get(m,m)} | K={s.K} | ARI={s.ARI:.3f}'
    if X.shape[1]==3:ax.scatter(*X.T,c=v,cmap='tab20',s=3,alpha=.8,linewidths=0);ax.set_zticks([])
    else:ax.scatter(X[:,0],X[:,1],c=v,cmap='tab20',s=3,alpha=.8,linewidths=0);ax.set_aspect('equal',adjustable='datalim')
    ax.set_title(t,fontsize=9);ax.set_xticks([]);ax.set_yticks([])
   fig.tight_layout(rect=[0,0,1,.95]);pdf.savefig(fig);plt.close(fig)
if __name__=='__main__':main()
