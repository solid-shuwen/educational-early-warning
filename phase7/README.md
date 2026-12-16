# Phase 7 — Major revision (16 December 2026)

This supplement evaluates allocation policies on saved out-of-fold predictions from the actual phase 2 and phase 4 analyses. It does not refit the prediction models. The comparison is exploratory: no independent policy-selection or policy-test cohort is available.

## Reproduction
Use the phase 2 dependencies (`numpy==2.3.5`, `pandas==2.2.3`, `scikit-learn==1.8.0`, `xgboost==3.1.3`, `matplotlib==3.10.8`). Extract the earlier phase 2 and phase 4 research packages to an input root with the paths `phase2/results/main_predictions.csv` and `phase4/results/predictions.csv`. Run:

```
python phase7/allocation.py /path/to/input_root
```

The script writes the four aggregate CSVs next to itself in `results/`. Main comparison: 2 datasets x 2 models x 4 capacities x 9 policies = 144 configurations. Training-fold risk weights are calculated from labels outside the evaluation fold; no evaluation labels enter the allocation. The person-presentation diagnostic defines risk by maximum enrolment risk and observed outcome by any withdrawal during the presentation, and uses the maximum-risk module for quota assignment. It is not a prospective or unique-person-across-all-periods evaluation.

- `policy_comparison.csv`: overall TP, recall, precision, unique people, unserved groups, and minimum/macro recall at minimum-positive thresholds 1, 10, 20, 50.
- `group_diagnostics.csv`: counts and selection rate, precision, recall, FPR by academic group, gender and age at nominal 10% capacity. Empty ratios indicate undefined metrics.
- `presentation_diagnostic.csv`: retrospective regrouping of saved OULAD scores by presentation.
- `person_presentation_diagnostic.csv`: one record per student-presentation diagnostic.
- `run.log`: observed results of execution.
- `build_revised.py`: manuscript builder; assumes preceding research folders and `/mnt/data/paper_work` figures, as in the original working environment. Not a standalone full replication script.

## Revision record
The revised manuscript cites Shaikhanova et al. (2026), Yu et al. (2021), Gardner et al. (2019), Lakkaraju et al. (2015), and the UCI dictionary. The central contribution is the empirical policy comparison, not a claim of new algorithms or first capacity-aware research. Prior phase 6 conditional gender-gap bootstrap contrasts are included. No external validation of a selected policy, model-refitting bootstrap, multiplicity-adjusted inference, or prospective intervention evaluation is claimed.

The named author has supplied name, affiliation and contact details, but independent human review, substantive scholarly contribution, author eligibility and ethics/funding/conflict declarations remain to be verified before submission. No row-level predictions or raw student data are included in this supplemental ZIP.
