# Multiscale Connectivity Validity (MCV) — revision artifact

**Review-stage snapshot, not a published release.** The proposed index is frozen. Historical function names in code and columns in archived scores refer to earlier development nomenclature; the manuscript calls the retained method MCV. The benchmark comprises 124 synthetic instances, 3 exploratory real datasets, and a separately archived, unverified Glass case. All 9,389 historical synthetic candidates were replayed; 205 additional real-data candidates were computed. Exact reproduction was observed on the archived MCV/ARI scores (see `results/archive_comparison.csv`). The candidate vectors, including reference labels, are saved in `results/replay/cases/*/labels.npz`; rows of `scores.csv` are indexed by `candidate_id`.

## Status and limitations

The official DBCV check has **not been run**; the local environment could not install HDBSCAN. CVNN-L, DBCV-R, GPVI-R and DCSI variants are independent research implementations, not certified reference implementations. Glass remains provisional. DCVI, alternative reference annotations, and explicit reference noise cases are outside this experiment. The extended K search covers four targeted datasets, not all external datasets. Runtime and RSS are process-level measurements, not isolated comparative benchmarks. All publication metadata and third-party reuse permissions must be confirmed before making the repository public. Original third-party coordinates are not bundled in this review-stage repository. Derived outputs (including labels and plots) also require a provenance/rights review before release. No license is asserted on third-party material.

## Contents

- `code/`: frozen MCV and candidate generation, replay, comparator implementations, data retrieval, official DBCV cross-check and statistical aggregation.
- `inputs/`: generated datasets and historical candidate scores used for replay comparison. Public data must be fetched separately.
- `results/replay/`: 127 case folders, candidate assignments and scores; specialized comparisons; exact execution environment.
- `results/extended/`: four expanded-search experiments.
- `results/plots/`: 127 diagnostic panels (reference, six selected partitions and score curves).
- `results/`: summaries, all index-by-K score envelopes, ablation, sensitivities, statistics, failure-case analyses and provenance registry.
- `results/provisional_glass/`: prior archived scores only; not a verified replay.
- `.github/workflows/verify-dbcv.yml`: optional, manually triggered workflow; not yet executed.

## Reproduction (Linux, Python 3.13)

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python code/fetch_inputs.py
mkdir -p rerun
python code/replay.py --source inputs --out rerun/replay --phase development selection external real --workers 4
python code/replay.py --source inputs --out rerun/extended --phase external --kmax 30 --only cdc/DS1 wut/mk2 wut/twosplashes graves/parabolic --workers 4
python code/complete_specialized.py --source inputs --out rerun/replay
python code/fast_summary.py --source inputs --root rerun --plots
```

Download URLs and hashes are checked by `fetch_inputs.py`. If an upstream URL or content hash differs, stop and examine the source version. The network retrieval was not tested remotely in the revision environment; local cached files were used for the replay. Official DBCV optional command (run in the same environment):

```bash
python -m pip install hdbscan==0.8.44
python code/verify_dbcv.py --source inputs --results results/replay --out official_dbcv
```

The script reports numerical differences, errors, completeness and selected partitions. It does not overwrite archived scores. The GitHub Actions workflow performs the same check when manually run; its outputs must be inspected before reporting results as verified.

## Data sources

SIPU benchmark collection: https://cs.joensuu.fi/sipu/datasets/ (see individual dataset references). Gagolewski clustering-data-v1: https://github.com/gagolews/clustering-data-v1 (version v1.2.0; primary annotation `labels0`). Iris, Wine, Wisconsin Diagnostic Breast Cancer: scikit-learn datasets, exact version in the registry. Glass: https://archive.ics.uci.edu/dataset/42/glass+identification (unverified archived experiment, excluded from the confirmed replay). Consult original dataset citations and applicable licenses. Numeric hashes use contiguous NumPy array bytes, including the dtype (float64 coordinates, platform int64 labels). `results/run_registry.csv` records hashes, dimensions and sample sizes.

For a publication release, obtain coauthor approval of citation metadata, software license, and data/derived-output redistribution conditions. This artifact contains neither an assigned DOI nor a claim of public deposition.
