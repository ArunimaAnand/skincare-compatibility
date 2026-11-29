# Contributing

1. Create a focused branch from `main`, for example `feature/data-audit`.
2. Keep changes within your workstream and coordinate shared interfaces before implementation.
3. Open a pull request describing the change, evidence checked and open questions. Request a teammate review before merging.
4. Add tests alongside new code and run `python -m pytest -q` before opening a pull request. No CI is configured.

The six source datasets are tracked as compressed CSVs in `data/`. Do not add extracted copies, credentials, conversation exports, generated model files or personal notes. Processed data and results remain ignored. Keep private notes in ignored `private_context/`.

Labels and split manifests are frozen (see `notebooks/DATA_DICTIONARY.md`). Use training-only transformations, history features built from earlier training reviews only, validation-only model selection and identical evaluation rows for comparisons. Report known-product and unseen-product results separately.

Record decisions in the pull request and update affected documentation when the team agrees on changes.
