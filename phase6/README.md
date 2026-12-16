# Phase 6: simulated peer review — numerical audit supplements

Date: 2026-12-16. These scripts independently recompute metrics and allocations from stored out-of-fold predictions. They do not refit models. The input root must contain the original two ZIPs and extracted phase2/phase4 results directories with their original names. Use dependencies pinned in phase2/requirements.txt.

```
python verify_predictions.py /path/to/input_root
python gender_gap_bootstrap.py /path/to/input_root
```

`verification.log`: SHA-256 matches; label/fold checks; mean per-fold discrimination and Brier errors; budget and hybrid allocation counts; number of distinct OULAD selected students; supplementary presentation-specific allocation using previously computed out-of-fold scores. The latter is a retrospective diagnostic, not temporally independent prediction. No individual-level predictions are distributed in this audit bundle.

`gender_gap.log`: absolute gender recall-gap change (without gender minus full LR, as proportions), 1,000 paired percentile bootstrap draws within each fold, seed 1606; OULAD clusters by student ID and Portugal clusters by row ID. Original tie policies preserved. Conditional on fitted predictions; no model refitting or multiplicity adjustment. Exploratory, not confirmatory inference or a causal comparison. Convert to percentage points by multiplying by 100.

Major revision recommended: strengthen literature positioning (Shaikhanova et al. 2026, DOI 10.3390/educsci16111816; Yu et al. 2021, DOI 10.1145/3430895.3460139); clarify enrolment-level vs unique-person budgets, presentation-specific vs fold-specific allocations, group recall vs broader fairness, conditional uncertainty; provide strong policy comparators, cohort and data dictionaries, full reproducibility and author verification. No independent review by a human author is claimed.
