# Multiscale Connectivity Validity (MCV)

**Source code, experimental data provenance and reproducibility materials for cluster number estimation in complex and non-convex data structures.**

The nominal MCV formulation and parameters are fixed. This research artifact includes 124 synthetic instances (92 generated and 32 public), three exploratory real-data cases and two separate noisy CDC stress cases. The primary external comparison uses 26 public synthetic datasets. Glass is a separately archived, unverified case and is excluded from confirmed totals. The 9,389 archived synthetic candidate partitions were reproduced without differences in the recorded MCV and ARI scores; the corresponding comparison is in `results/archive_comparison.csv`. The 205 additional real-data candidates and noisy-case experiments are also archived. Candidate vectors and reference labels are stored in `results/replay/cases/*/labels.npz`; score rows are indexed by `candidate_id`.

## Contents

- `code/`: MCV implementation, candidate generation, replay, comparator implementations, statistical analysis, controlled stress experiments and verification scripts.
- `inputs/development/`, `inputs/selection/`, `inputs/external/`: generated data and archived candidate scores; external coordinates are fetched separately.
- `results/replay/`: 127 case folders, saved assignments and scores, specialized comparisons and software environment.
- `results/extended/`: four targeted expanded-search experiments.
- `results/plots/`: diagnostic panels for the 127 replay cases.
- `results/audit/`: external-pool ablations, balanced selection, component perturbations, sensitivity, rank analysis, timings and statistical comparisons.
- `results/stress/`: controlled bridge experiments, memory scaling, tie tests and two noisy CDC cases.
- `results/official_dbcv/`: official HDBSCAN comparison outputs, numerical discrepancies and selection agreement.
- `results/External_All_Indices_Curves.pdf` and `results/External_Selected_Partitions.pdf`: supplementary scientific figures for all 26 primary external cases.
- `results/provisional_glass/`: archived, unverified data scores, not part of confirmed results.
- `.github/workflows/verify-dbcv.yml` and `.github/workflows/verify-dcsi.yml`: manually triggered numerical checks.
- `SHA256SUMS.txt`: integrity manifest for the distributed files.

Historical numerical column names and function names are retained where necessary to reproduce the archived experiments; the proposed nominal method is called MCV.

## Reproduction (Linux, Python 3.13)

From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python code/fetch_inputs.py
python code/fetch_noise_inputs.py --source inputs
mkdir -p rerun
python code/replay.py --source inputs --out rerun/replay --phase development selection external real --workers 4
python code/replay.py --source inputs --out rerun/extended --phase external --kmax 30 --only cdc/DS1 wut/mk2 wut/twosplashes graves/parabolic --workers 4
python code/complete_specialized.py --source inputs --out rerun/replay
python code/fast_summary.py --source inputs --root rerun --plots
python code/benchmark_audit.py --base . --source inputs --official results/official_dbcv/comparison.csv --out rerun/audit --workers 4
python code/check_dunn.py --base . --source inputs --audit rerun/audit
python code/stress_tests.py --source inputs --out rerun/stress --part stress
python code/stress_tests.py --source inputs --out rerun/stress --part noise
python code/plot_external_partitions.py --base . --source inputs --audit rerun/audit --out rerun/External_Selected_Partitions.pdf
```

The audit and plotting commands above use the distributed archived candidate assignments. To audit freshly regenerated assignments, use `--base rerun_artifact` with a directory arranged in the same structure as this artifact (`results/replay`, `results/run_registry.csv`, etc.). The upstream fetch scripts verify numeric data and reference hashes. If a hash differs, stop and investigate the source version; do not silently replace the expected hash. Historical replays used cached public data; retrieval of all sources in a new environment has not been independently confirmed. Timings depend on hardware and execution conditions.

## Reference implementation checks

DBCV was checked with HDBSCAN 0.8.44 on the 1,807 external candidates: all scores were finite, all 26 selected candidates agreed, and ten score differences exceeded 1e-12 (maximum absolute difference 0.033063). This establishes empirical selection agreement on the tested pool, not mathematical identity. To repeat:

```bash
python -m pip install hdbscan==0.8.44
python code/verify_dbcv.py --source inputs --results results/replay --out official_dbcv
```

The DCSI workflow uses the pinned author R repository and is available for manual execution in GitHub Actions. Its output must be inspected for finite-score coverage, errors, differences and selection agreement before making any validation claim. The DCSI workflow has not yet been executed or validated here. CVNN-L, GPVI-R and DCSI variants are independent research implementations, not certified reference implementations. The timed DBCV-R implementation is distinct from the official HDBSCAN implementation. DCVI has not been experimentally compared.

## Scope and limitations

MCV selects among available candidate partitions; its results depend on the candidate pool and graph parameters. The extended count search covers four targeted datasets. Exact-count performance and relative RMSE can disagree, especially in the presence of severe overfragmentation. No universal superiority is claimed. The noisy cases use a separate exploratory protocol, not a dedicated noise-rejection mechanism. The real-data class labels are not assumed to define naturally separated clusters. Alternative reference annotations are not evaluated. Runtime and memory results are conditional on the measured environment and do not establish a general speed advantage.

## Data provenance and reuse

- SIPU: https://cs.joensuu.fi/sipu/datasets/
- Gagolewski clustering-data-v1, version v1.2.0, primary annotation `labels0`: https://github.com/gagolews/clustering-data-v1
- Iris, Wine and Wisconsin Diagnostic Breast Cancer: scikit-learn datasets, version documented in the environment registry.
- Glass (unverified archive only): https://archive.ics.uci.edu/dataset/42/glass+identification

Public source coordinates are not redistributed in this package. Consult the original dataset citations and applicable licences. Numeric hashes use contiguous NumPy array bytes, including dtype (float64 coordinates and int64 reference labels). `results/run_registry.csv` and `results/stress/noise_registry.csv` provide the provenance and checksums.

Before public distribution or archival, confirm the rights to reuse and redistribute third-party-derived outputs, including labels and plots, and approve authorship, citation metadata and the software licence. No licence is asserted on third-party material. No DOI is claimed until an archival record is actually published.

## Integrity verification

```bash
sha256sum -c SHA256SUMS.txt
```

After deliberately updating files, stage the intended files and run `python code/refresh_manifest.py` to regenerate the manifest, then stage the manifest itself.
