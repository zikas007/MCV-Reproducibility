"""Rebuild the integrity manifest from staged/tracked Git files only."""
from pathlib import Path
import hashlib,subprocess
paths=subprocess.check_output(['git','ls-files','-z']).decode().split('\0');rows=[]
for name in sorted(set(paths)-{'','SHA256SUMS.txt'}):
 p=Path(name)
 if p.is_file():rows.append(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.as_posix()}')
Path('SHA256SUMS.txt').write_text('\n'.join(rows)+'\n')
print(len(rows),'files hashed')
