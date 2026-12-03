# Multiscale Connectivity Validity (MCV)

**Source code, experimental data provenance and reproducibility materials for cluster-number estimation in complex non-Gaussian data, with emphasis on non-convex cluster geometry.**

The nominal MCV formulation and parameters are fixed. The locally scaled affinity is adopted from Zelnik-Manor and Perona (2004), Self-Tuning Spectral Clustering: https://papers.neurips.cc/paper_files/paper/2004/hash/40173ea48d9567f1f393b20c855bb40b-Abstract.html. The MCV contribution is the combined partition-validity criterion, not the affinity itself. This research artifact includes 124 synthetic instances (92 generated and 32 public), three exploratory real-data cases and two separate noisy CDC stress cases. The primary external comparison uses 26 public synthetic datasets. A separate eight-case public extension contains 5,018 observations and 616 candidates. Across all evaluated phases (excluding the unverified Glass case and auxiliary stress perturbations), there are 137 instances, 61,242 observations and 10,340 candidate assignments. Glass is a separately archived, unverified case and is excluded from confirmed totals. The 9,389 archived synthetic candidate partitions were reproduced without differences in the recorded MCV and ARI scores; the corresponding comparison is in `results/archive_comparison.csv`. The 205 additional real-data candidates and noisy-case experiments are also archived. Candidate vectors and reference labels are stored in `results/replay/cases/*/labels.npz`; score rows are indexed by `candidate_id`.

## Contents

- `code/`: MCV implementation, candidate generation, replay, comparator implementations, statistical analysis, controlled stress experiments and verification scripts.
- `inputs/development/`, `inputs/selection/`, `inputs/external/`: generated data and archived candidate scores; external coordinates are fetched separately.
- `results/replay/`: 127 case folders, saved assignments and scores, specialized comparisons and software environment.
- `results/extended/`: four targeted expanded-search experiments.
- `results/plots/`: diagnostic panels for the 127 replay cases.
- `results/audit/`: external-pool ablations, balanced selection, component perturbations, sensitivity, rank analysis, timings and statistical comparisons.
- `results/stress/`: controlled bridge experiments, memory scaling, tie tests and two noisy CDC cases.
- `results/official_dcsi/`: author-function comparisons, default eligibility and matched-pool results.
- `results/official_dbcv/`: official HDBSCAN comparison outputs, numerical discrepancies and selection agreement.
- `results/External_All_Indices_Curves.pdf` and `results/External_Selected_Partitions.pdf`: supplementary scientific figures for all 26 primary external cases.
- `results/provisional_glass/`: archived, unverified data scores, not part of confirmed results.
- `.github/workflows/verify-dbcv.yml` and `.github/workflows/verify-dcsi.yml`: manually triggered numerical checks.
- `results/comparator_audit/`: expanded scores, selections, rankings and paired tests on the 1,807 external candidates.
- `results/dcvi_source_port/`: separate end-to-end comparison on 20 two-dimensional datasets.
- `results/additional_external/`: eight external cases, 616 candidates, and numeric source hashes. The earlier two-case execution is archived separately in `results/additional_external_local/`.
- `.github/workflows/verify-cvnn-gpvi.yml` and `.github/workflows/extend-external.yml`: completed direct reference execution and broader external evaluation.
- `results/official_cvnn/`, `results/official_gpvi/`, `results/official_dbcv_repeat/`: reference-code workflow outputs.
- `results/validation_summary/`: agreement, extension pool overlap, and descriptive aggregated results.
- `results/External_12_Indices_Curves.pdf`: score envelopes for 12 configurations on all 34 external cases. The older partition panels cover ten configurations on the 26 primary cases. `results/External_12_Indices_Partitions.pdf` covers all twelve configurations on the 28 external cases with locally verified coordinates.
- `code/reference_checks/check_archived_validation.py`: independent checks of archived reference results, extension label hashes, ARI, AMI and selected candidates.
- `results/assignment_validation/`: assignment-based metrics, paired tests, oracle diagnostics, fixed-assignment score replay and the two pilot pool comparisons.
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

The DCSI workflow uses the author R repository pinned at commit `15ba6f7bd89151e64b009dc4329f678f416ddc6c`. Both research configurations (all-point and adaptive-core pairwise aggregation) agree with the author functions on all 1,807 external candidates (maximum absolute score difference 6.67e-16; identical selected candidates on 26/26 datasets). These checks use wrappers implementing the stated research conventions, not the default author routine. The default real-world routine with minPts=5 and mean pairwise aggregation is evaluated on 1,560 candidates with minimum cluster size greater than ten; the 247 ineligible candidates are explicitly recorded. All eligible scores are finite. The matched-pool comparison is a post-hoc sensitivity analysis with unchanged MCV settings. Results and the R session are archived in `results/official_dcsi/`. Reproduce the matched-pool summary with `python code/reference_checks/compare_dcsi_eligible.py`. CVNN-L and GPVI-paper-R remain independent research implementations. CVNN-fpc-R and GPVI-code-R were compared directly with the pinned R routine and extracted, unmodified GPVI class and timer. Each run produced 1,807 finite scores, agreement within 1e-12 for all candidates, and the same selected candidate on 26/26 datasets. Maximum absolute differences were approximately 5.11e-15 and 4.58e-16, respectively. The repeated HDBSCAN run changed scores by at most 2.23e-16 relative to the first run, with the same selections. These checks apply to the original 26 external cases, not to all possible data. The timed DBCV-R implementation is distinct from official HDBSCAN. DCVI proxies and the end-to-end MST-DCVI source translation are separately evaluated; MATLAB execution parity is not established.

## Expanded comparator and external evaluation

After retrieving the primary coordinates, run from the repository root:

```bash
python code/reference_checks/comparator_audit.py --workers 4
python code/reference_checks/expanded_statistics.py
python code/reference_checks/dcvi_source_port.py
python code/reference_checks/extend_benchmark.py --out additional_external
python code/reference_checks/check_archived_validation.py
```

CVNN corrected routine: https://github.com/cran/fpc/blob/6079348570e793d7e437cb872e3dae6d9b000d43/R/clusterindexes.R. GPVI: https://github.com/JinzheLi/GPVI/tree/e51e46ce8944fd7f9314a6380fd6186b853f1f1b. DCVI: https://github.com/xjnine/DCVI/tree/9f530f877561a37717b1a60f35d5534c7a57b43d. The eight additional cases are evaluated separately from the main 26. In the remote extension MCV recovers six counts exactly (mean ARI 0.9467, relative RMSE 1.1667). The other two cases (Zelnik2 and Zelnik6) select K=10 instead of 3. The two archived pilot cases have identical coordinate and reference hashes to the remote run; 3MC has 71 versus 72 unique candidates, with 57 common canonical vectors, while Zelnik6 has 92/92 common vectors. The different candidate vectors are associated with Spectral Clustering and HDBSCAN leaf extraction; the underlying cause of the variation is unresolved. The 57 shared vectors agree in MCV within 1.12e-16, and the selected vector is identical. Both pools are retained, and the eight-case remote pool defines the extension results. All extension ARI/AMI values and selections were checked from archived labels and scores. Fixed-assignment MCV replay using independently checked coordinates covers 1,971 candidates on 28 external datasets, including two of the eight additional cases. Six additional cases have assignment-level rather than coordinate-level checks. See `results/assignment_validation/`. Direct CVNN and GPVI checks were completed on the primary pool only. A descriptive pooled comparison of 34 cases is archived separately; this is not a pre-registered independent confirmatory test. GPVI-code-R ties MCV at 16/26 exact counts and has lower relative RMSE, while MCV has higher mean ARI. The DCVI proxies are not the original DCVI and the end-to-end port is not a shared-pool comparator.

## Scope and limitations

MCV targets complex non-Gaussian cluster geometries, particularly curved, nested, elongated and non-convex supports. The benchmark includes some compact convex controls; these do not constitute a systematic Gaussian-mixture experiment. The accuracy and comparative advantage of MCV on Gaussian clusters have not been established. The score is mathematically applicable to such data, but this is outside the empirical scope. MCV selects among available candidate partitions; its results depend on the candidate pool and graph parameters. The extended count search covers four targeted datasets. Exact-count performance and relative RMSE can disagree, especially in the presence of severe overfragmentation. No universal superiority is claimed. The noisy cases use a separate exploratory protocol, not a dedicated noise-rejection mechanism. The real-data class labels are not assumed to define naturally separated clusters. Alternative reference annotations are not evaluated. Runtime and memory results are conditional on the measured environment and do not establish a general speed advantage.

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

After deliberately updating files, stage the intended files and run `python code/refresh_manifest.py` to regenerate the manifest from staged Git blob bytes, then stage the manifest itself. To validate a committed snapshot independently of Windows line endings, run:

```bash
python code/verify_manifest.py HEAD
```

To verify the remote snapshot after pushing:

```bash
git fetch origin main
python code/verify_manifest.py origin/main
git rev-parse HEAD origin/main
```

The verifier checks the complete tracked-file list and SHA-256 hashes using committed Git blobs. The two commit IDs must agree for local and remote snapshots to be identical.
