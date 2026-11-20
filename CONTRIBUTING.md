# Contributing

1. Create a focused branch from `main`, for example `feature/data-audit`.
2. Keep changes within your workstream and coordinate shared interfaces before implementation.
3. Open a pull request describing the change, evidence checked and open questions. Request a teammate review before merging.
4. Once code exists, add meaningful tests alongside it. No test suite or CI is configured yet.

Never commit raw reviews, credentials, conversation exports, generated model files or personal data. Use `data/` and `results/` locally; both are ignored except their README files. Keep private notes in ignored `private_context/`.

Before modeling, agree on labels and fixed split manifests. Use training-only transformations and historical features, validation-only model selection and identical evaluation rows for comparisons. Report known-product and unseen-product results separately.

The supplied planning documents describe future work, not completed functionality. Record decisions in the pull request and update affected documentation when the team agrees on changes.
