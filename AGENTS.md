# Repository guidance

## Current scope

Data cleaning, EDA, ingredient features, baselines and LightGBM ablations are implemented; README.md lists the pipeline order and owners. Do not present individual choices, roles or dates as group decisions.

Read README.md and the three plans under docs/ before proposing changes. The original assignment brief is pending; verify official requirements before preparing submission artifacts.

## Working rules

- Keep personal notes, private conversations and individual implementation roadmaps outside tracked files
- Only implement functionality when the user explicitly requests it
- Do not invent data audits, model results, tests or completed milestones
- Use small, readable modules and reviewed pull requests when implementation starts
- The six source CSVs are tracked as compressed files in data/ at the user’s request. Do not commit extracted duplicates, credentials, model artifacts or generated local outputs
- Preserve other contributors' work and discuss shared interfaces before changing them

## Proposed research safeguards

- Predict reported non-recommendation, without clinical or causal claims
- Map explicit recommendation labels only; audit missing and invalid values
- Exclude a review's own rating, text and post-review feedback from predictors
- Keep chronological known-product and product-group cold-start evaluations separate
- Fit transforms on training data only; history and reviewer features use only training reviews from strictly earlier days
- Freeze comparable evaluation rows and select model settings using validation only
- Prioritize average precision, calibration and subgroup reporting, subject to group agreement

Run `python -m pytest -q` from the repository root before proposing changes.
