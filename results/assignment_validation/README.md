# External assignment validation

The archived external pools (26 primary and 8 additional cases) contain 2,423 candidate vectors. The accompanying scripts recompute K, ARI and AMI from the stored assignments, validate the reference hashes, compare the five-scale means and archived MCV scores, and compute count-constrained oracle diagnostics and tolerance-aware paired statistics. The fixed-assignment coordinate replay covers 1,971 candidates from 28 datasets; the remaining six additional coordinate sets were not locally available for replay or spatial plotting. The additional and combined statistics are descriptive. The 3MC pilot pool discrepancy is localized to candidate generation; its underlying cause is unresolved. No index parameters or candidate vectors are changed.

From the repository root (with the previously archived results present):

```
python code/reference_checks/validate_external_assignments.py --base . --out results/assignment_validation
python code/reference_checks/replay_fixed_assignments.py --base . --cache inputs/external/input_cache --additional-cache inputs/additional_cache --out results/assignment_validation/fixed_assignment_score_replay.csv
python code/reference_checks/plot_selected_external.py --base . --cache inputs/external/input_cache --additional-cache inputs/additional_cache --output results/External_12_Indices_Partitions.pdf
```
The coordinate replay and plots require the original coordinate caches with matching hashes. Additional coordinates must be supplied as the X array in dataset-named NPZ files; absent additional files are skipped and coverage is reported. The distributed PDF contains 28 pages. Historical result files are retained; this directory contains the current tolerance-aware calculations.
