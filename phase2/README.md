# Phase 2 — Resource-constrained university dropout screening

## Source and reproduction
Use the original UCI ZIP provided by the user (dataset 697, https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success; source paper DOI 10.3390/data7110146). SHA-256 of uncompressed CSV and exact feature list are in results/audit.json. Normalized Git blob matches Phase 1 mirror a340cdcccb85a5dafbaf201580c756b52c23ef3e. Original data is not repackaged. The dataset is CC BY 4.0; cite the original creators.

Install requirements, then execute in the same directory:

```bash
pip install -r requirements.txt
python research.py /path/to/original.zip main
python research.py /path/to/original.zip repeat
python research.py /path/to/original.zip resolved
python research.py /path/to/original.zip lopo
python summarize.py
```

## Design
Main: stratified outer 5 folds, seed 42; inner 3 folds, average precision grid search, train-only preprocessing. 18 conservative enrollment-time features, 4 models and 3 LR ablations. Binary outcome = recorded dropout vs all other outcomes. 5%, 10%, 20%, 30% capacity enforced separately in each validation fold (round half up). Programme baseline uses training-fold historical dropout rate shrunk toward training-fold prevalence with 10 pseudo-observations. Constant score is used for ROC-AUC and AP; actual random selection is represented by expected counts, not arbitrary constant-score tie order. Primary ties use original row ID only as a deterministic secondary ordering; sensitivity randomizes ties 500 times. 

Hybrid quotas: reserve round(alpha*K) slots proportional to observed programme sizes (largest remainder rounding), select by risk within programme, then fill remaining slots globally. Evaluate alpha=0, .25, .5, .75, 1 at nominal 10% capacity. Minimum programme recall calculated among programmes with at least 10 dropout records (16 of 17). Age split at 23 is exploratory; not a legal or clinical threshold. Gender codes preserved. Group coverage is not proof of discrimination or intervention efficacy.

Repeat: seed 2026, fixed middle grid values. Resolved: exclude enrolled records (3630 records), seed 42, fixed middle grid values. Both are sensitivity experiments, not repeated nested tuning or independent validation. LOPO uses fixed LR C=1 and holds out one programme at a time; rank separately in each held-out programme. 

## Main findings
- XGB mean AUC 0.7525; LR 0.7475; RF 0.7458; DT 0.6941. Grade 0.5612, programme risk 0.6499. Fold SD is descriptive, not a confidence interval. No claim that model differences are statistically significant.
- At 444 slots across folds, XGB identifies 331/1421 recorded dropouts, versus grade 210, programme 229, random expected 142.6. LR identifies 316.
- LR alpha .50 identifies 320 vs 316 globally; minimum programme recall 12.20% vs 2.54%. XGB alpha .75 identifies 323 vs 331; minimum recall 13.41% vs 8.54%. These are exploratory observed trade-offs, not optimized or externally validated policies.
- LR gender-group recall gaps (percentage points): full 19.18, no age 20.16, no gender 10.16, no both 6.91. Removing age alone barely changes age disparity; proxies and risk distribution may remain relevant.
- Fixed-parameter repeat and resolved-label sensitivity preserve broad model-vs-baseline ranking. LOPO LR macro AUC 0.7172 (17 programmes); one tiny programme has 12 records. No external or temporal validation.

## Limitations
The same dataset was explored in Phase 1; this is internal exploratory validation. A single institution and historical records limit generalizability. Unknown intervention effectiveness: prediction and allocation simulations do not measure avoided dropout. The observed 'enrolled' label may later change; excluding these students changes the population and prevalence. Timing of excluded variables is not established. Programme quotas are a policy assumption, not fairness in all dimensions. No independent statistical test of superiority, no preregistration, no actual implementation or new external data. Originality and ethics/submission eligibility remain to be independently confirmed.

## Outputs
CSV tables: fold-level metrics, selected hyperparameters, budget counts, group and allocation counts, summary tables, out-of-fold predictions by row index, held-out programme results and tie sensitivity. PNGs: AUC, resource coverage and allocation trade-off. Predictions are included for reproducibility on this public dataset; do not use them for real-world decisions. The scripts ran on the uploaded original data.
