"""Fetch public benchmark inputs and verify the numeric hashes in the replay registry.
Public coordinates are fetched from their original sources, not redistributed here.
Run from the repository root. No hashes are silently replaced.
"""
import argparse, hashlib, urllib.request
from pathlib import Path
import numpy as np
import pandas as pd

SIPU = 'https://cs.joensuu.fi/sipu/datasets/'
GAG = 'https://raw.githubusercontent.com/gagolews/clustering-data-v1/v1.2.0/'

def fetch(url, path):
    if path.exists(): return
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    try:
        with urllib.request.urlopen(url, timeout=60) as response: temp.write_bytes(response.read())
        temp.replace(path)
    finally:
        if temp.exists(): temp.unlink()

def sha(a): return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--source', type=Path, default=Path('inputs'))
    p.add_argument('--registry', type=Path, default=Path('results/run_registry.csv'))
    p.add_argument('--phase', choices=['all','external','development'], default='all')
    a = p.parse_args(); r = pd.read_csv(a.registry)
    for row in r.itertuples():
        if row.phase == 'external' and a.phase in ['all','external']:
            path = a.source/'external/input_cache'/f'{row.dataset}.data.gz'
            labels = a.source/'external/input_cache'/f'{row.dataset}.labels0.gz'
            fetch(GAG + row.dataset + '.data.gz', path)
            fetch(GAG + row.dataset + '.labels0.gz', labels)
            X = np.loadtxt(path); y = np.loadtxt(labels).astype(int)
        elif row.phase == 'development' and row.seed == 0 and a.phase in ['all','development']:
            path = a.source/'development/data'/f'{row.dataset}.txt'
            stem = 'spiral' if row.dataset == '3-spiral' else row.dataset
            fetch(SIPU + stem + '.txt', path)
            arr = np.loadtxt(path); X=arr[:,:2]; y=arr[:,2].astype(int)
        else: continue
        if sha(X) != row.data_sha256 or sha(y) != row.reference_sha256:
            raise RuntimeError(f'Numeric hash mismatch: {row.dataset}. Inspect source/version; do not replace expected hash.')
        print('Verified',row.dataset,flush=True)
if __name__ == '__main__': main()
