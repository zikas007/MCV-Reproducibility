"""Hash the staged Git blobs, independent of checkout line-ending conversion."""
from pathlib import Path
import hashlib, subprocess
rows=[]
for item in subprocess.check_output(['git','ls-files','--stage','-z']).split(b'\0'):
    if not item: continue
    meta,name=item.split(b'\t',1); mode,oid,stage=meta.split(); name=name.decode('utf-8')
    if stage!=b'0': raise RuntimeError('Unmerged path: '+name)
    if name=='SHA256SUMS.txt': continue
    data=subprocess.check_output(['git','cat-file','blob',oid.decode()]); rows.append((name,hashlib.sha256(data).hexdigest()))
Path('SHA256SUMS.txt').write_bytes(''.join(f'{h}  {n}\n' for n,h in sorted(rows)).encode('utf-8'))
print(len(rows),'staged files hashed')
