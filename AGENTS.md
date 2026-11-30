# Repository guidance

## Current scope

Data cleaning, EDA, ingredient features, baselines and LightGBM ablations are implemented; README.md lists the pipeline order and owners. The graded notebook is submission/final_workbook.ipynb and the final slides are in presentation/. Do not present individual choices, roles or dates as group decisions.

Read README.md, docs/advanced_modeling.md and notebooks/DATA_DICTIONARY.md before proposing changes. The plans under docs/ were written before implementation; where they differ from the code, the code is current. Verify official requirements against the assignment brief and Gradescope before preparing submission artifacts.

## Working rules

- Keep personal notes, private conversations and individual implementation roadmaps outside tracked files
- Only implement functionality when the user explicitly requests it
- Do not invent data audits, model results, tests or completed milestones
- Use small, readable modules and reviewed pull requests
- The six source CSVs are tracked as compressed files in data/ at the user’s request. Do not commit extracted duplicates, credentials, model artifacts or generated local outputs
- Preserve other contributors' work and discuss shared interfaces before changing them

## Research safeguards

- Predict reported non-recommendation, without clinical or causal claims
- Map explicit recommendation labels only; audit missing and invalid values
- Exclude a review's own rating, text and post-review feedback from predictors
- Keep known-product and new-product evaluations separate; both are chronological
- Fit transforms on training data only; history and reviewer features use only training reviews from strictly earlier days
- Freeze comparable evaluation rows and select model settings using validation only
- Report average precision first, with the base rate, ROC-AUC, Brier score, calibration and skin-type subgroups

Run `python -m pytest -q` from the repository root before proposing changes.
