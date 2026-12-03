"""Render selected partitions for coordinate sets available and hash-verified."""
import argparse,hashlib
from pathlib import Path
import numpy as np,pandas as pd
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--cache',type=Path,required=True);p.add_argument('--additional-cache',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();r=a.base/'results';s=pd.read_csv(r/'validation_summary/external_selections.csv');reg=pd.read_csv(r/'run_registry.csv');extra=pd.read_csv(r/'additional_external/registry.csv');methods=['MCV','GPVI_code_R','GPVI_paper_R','DBCV_official','DCSI_adaptive','DCSI_all','Dunn','CVNN_fpc_R','CVNN_L','Silhouette','DB','CH'];names={'GPVI_code_R':'GPVI-code','GPVI_paper_R':'GPVI-paper-R','DBCV_official':'DBCV','DCSI_adaptive':'DCSI-adaptive','DCSI_all':'DCSI-all','CVNN_fpc_R':'CVNN-fpc','CVNN_L':'CVNN-L'};n=0
with PdfPages(a.output) as pdf:
 for phase in ['primary','additional']:
  for name,g in s[s.phase==phase].groupby('dataset'):
   if phase=='primary':
    X=np.loadtxt(a.cache/f'{name}.data.gz');h=reg[(reg.phase=='external')&(reg.dataset==name)].data_sha256.iloc[0];f=r/'replay/cases'/('external__'+name.replace('/','_')+'__0')
   else:
    q=a.additional_cache/(name+'.npz')
    if not q.exists():continue
    X=np.load(q)['X'];h=extra[extra.dataset==name].data_sha256.iloc[0];f=r/'additional_external/cases'/('additional_external__'+name+'__0')
   assert hashlib.sha256(np.ascontiguousarray(X).tobytes()).hexdigest()==h
   z=np.load(f/'labels.npz');fig=plt.figure(figsize=(11.7,8.3));fig.suptitle(f'{name} | {phase} pool | reference and 12 selected partitions'+(' | first two coordinates' if X.shape[1]>3 else ''),fontsize=14,y=.97)
   for i,m in enumerate(['Reference']+methods):
    ax=fig.add_subplot(4,4,i+1,projection='3d' if X.shape[1]==3 else None)
    if m=='Reference':v=z['reference'];title=f'Reference | K={len(np.unique(v))}'
    else:t=g[g.method==m].iloc[0];v=z['labels'][int(t.candidate_id)];title=f'{names.get(m,m)} | K={t.K} | ARI={t.ARI:.3f}'
    if X.shape[1]==3:ax.scatter(*X.T,c=v,cmap='tab20',s=4,alpha=.82,linewidths=0);ax.set_zticks([])
    else:ax.scatter(X[:,0],X[:,1],c=v,cmap='tab20',s=4,alpha=.82,linewidths=0);ax.set_aspect('equal',adjustable='datalim')
    ax.set_title(title,fontsize=9);ax.set_xticks([]);ax.set_yticks([])
   fig.text(.98,.018,'Colours encode cluster membership independently in each panel.',ha='right',fontsize=8,color='#555555');fig.tight_layout(rect=[0,.025,1,.94]);pdf.savefig(fig);plt.close(fig);n+=1
print('Rendered',n,'coordinate-verified datasets')
