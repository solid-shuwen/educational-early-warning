# Capacity-Constrained Educational Early Warning — reproduction materials

Companion repository for the working paper by Solid Ni (SHUWEN), December 2026. The study evaluates academic-group allocation and risk coverage across the Portuguese UCI Dropout and Open University Learning Analytics datasets.

## Data and environment

Obtain original public archives directly from UCI (CC BY 4.0; cite the dataset creators):

- [Dataset 697](https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success), DOI 10.24432/C5MC89; source paper DOI 10.3390/data7110146.
- [Dataset 349](https://archive.ics.uci.edu/dataset/349/open+university+learning+analytics+dataset); source paper DOI 10.1038/sdata.2017.171.

Place archives at repository root under the exact filenames below. Hashes are in input_hashes.json. Python 3.13.5 was used. Install pinned dependencies in a virtual environment.

## Run order (from the repository root)

```bash
python -m pip install -r requirements.txt
python phase2/research.py 'predict+students+dropout+and+academic+success.zip' main
python phase2/research.py 'predict+students+dropout+and+academic+success.zip' repeat
python phase2/research.py 'predict+students+dropout+and+academic+success.zip' resolved
python phase2/research.py 'predict+students+dropout+and+academic+success.zip' lopo
python phase2/summarize.py
python phase3/analyze.py 'predict+students+dropout+and+academic+success.zip' phase2/results
python phase3/explain.py 'predict+students+dropout+and+academic+success.zip' phase2/results
python phase3/figures.py
python phase4/replicate.py 'open+university+learning+analytics+dataset.zip' --out phase4/results
python phase4/bootstrap.py --results phase4/results --reps 500
python phase4/strict_temporal.py 'open+university+learning+analytics+dataset.zip' --out phase4/results
python phase6/verify_predictions.py .
python phase6/gender_gap_bootstrap.py .
python phase7/allocation.py .
```

Consult the phase-specific README files for methodological details. Scripts generate local results directories; the repository includes selected aggregate reference results, not every output in the original 50-file reproduction bundle. The original phase 3 application-mode cross-tab was produced separately as documented in its README. Manuscript construction scripts are not included. Some scripts have default working paths; use the explicit arguments above.

## Privacy and scope

Do not publish the regenerated student-level predictions, IDs, or per-record SHAP values without appropriate privacy and rights review. No original student records or individual-level predictions are included. The study is retrospective and exploratory, with fixed-score conditional bootstrap intervals and no causal intervention estimate or independently selected optimal policy.

The final audit checked stored-prediction metrics and selected manuscript table cells against aggregate results; it did not refit every model. The author reports having run the reproduction materials and approved the research for finalisation. This is not a third-party replication certificate.
