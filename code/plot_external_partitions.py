"""Plot each external reference and ten selected partitions from the archived labels."""
from pathlib import Path
import argparse,numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--source',type=Path,required=True);p.add_argument('--audit',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();d=pd.read_csv(a.audit/'pool_selections.csv');d=d[d.pool=='All'];order=['MCV','DBCV_official','Dunn','Silhouette','DB','CH','CVNN_L','DCSI_adaptive','DCSI_all','GPVI_R'];names={'DBCV_official':'DBCV (official)','CVNN_L':'CVNN-L','DCSI_adaptive':'DCSI-adaptive','DCSI_all':'DCSI-all','GPVI_R':'GPVI-R'}
with PdfPages(a.out) as pdf:
 for name,g in d.groupby('dataset'):
  X=np.loadtxt(a.source/'external/input_cache'/f'{name}.data.gz');z=np.load(a.base/'results/replay/cases'/('external__'+name.replace('/','_')+'__0')/'labels.npz');fig=plt.figure(figsize=(11.7,8.3));
  for j,m in enumerate(['Reference']+order):
   ax=fig.add_subplot(3,4,j+1,projection='3d' if X.shape[1]==3 else None)
   if m=='Reference':v=z['reference'];t=f'Reference | K={len(np.unique(v))}'
   else:r=g[g.method==m].iloc[0];v=z['labels'][int(r.candidate_id)];t=f'{names.get(m,m)} | K={r.K} | ARI={r.ARI:.3f}'
   if X.shape[1]==3:ax.scatter(*X.T,c=v,cmap='tab20',s=3,alpha=.8,linewidths=0);ax.set_zticks([])
   else:ax.scatter(X[:,0],X[:,1],c=v,cmap='tab20',s=3,alpha=.8,linewidths=0);ax.set_aspect('equal',adjustable='datalim')
   ax.set_title(t,fontsize=9);ax.set_xticks([]);ax.set_yticks([])
  fig.suptitle(name+' — reference and selected partitions'+(' (first two coordinates)' if X.shape[1]>3 else ''),fontsize=13);fig.tight_layout();pdf.savefig(fig);plt.close(fig)
