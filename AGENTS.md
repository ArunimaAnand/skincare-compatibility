# Current scope — repository setup only

This repository currently contains documentation and placeholders only. Do not start implementation unless the user requests it. No audit script, dependency setup or tests exist yet, so the startup commands below apply only after those files are implemented. Several referenced supporting documents and the original assignment PDF are pending; ask for them when needed to change experimental design. Do not invent their contents.

The supplied project guidance follows for future implementation.

---

# Codex/agent instructions: skincare-compatibility-cse258

Read README.md, docs/01_one_page_plan.md, docs/02_two_page_implementation_plan.md, docs/03_full_technical_spec.md, docs/04_team_roles_and_schedule.md, docs/06_project_history_and_decisions.md, docs/08_your_implementation_guide.md, and source_materials/CSE258_Assignment_2_2026.pdf before changing the experimental design. The documents summarize team decisions versus proposals; the original assignment wins on submission requirements, and actual Gradescope settings win on dates.

## Non-negotiable rules

1. This is an academic prediction study, not a medical ingredient-safety recommendation system. Never infer causal ingredient effects from observational reviews.
2. Primary target proposal: `y_negative = 1` for an explicit `is_recommended == 0` and `0` for an explicit `is_recommended == 1`; missing labels must be audited, not silently mapped to zero.
3. Only pre-review features are permitted for primary predictions: self-reported skin type, static product details and strictly training-derived history. Do NOT use the current row's review rating/text/title/helpfulness, or snapshot product aggregate ratings/review counts, or any feature derived from labels outside the training split.
4. Maintain two **separate** protocols: A) chronological known-product evaluation, B) group-split completely unseen product IDs. Report results separately; never pool test splits or mislabel one as the other.
5. Every comparable model must score identical test row IDs; never adjust test split after inspecting results. Split writers use deterministic seeds and save row-level manifest files.
6. For product historical target encodings, use training data only for validation/test; derive training-row encodings from out-of-fold or past-only information to prevent the row's own target leaking into its predictors.
7. Fit preprocessing, vocabulary, encoders, scalers, feature selection, hyperparameter tuning and calibration on training/validation only, never held-out test information. For cold start, all reviews for an unseen product remain outside model fitting.
8. Imbalanced positive class (negative recommendation): prioritize PR-AUC; supplement with ROC-AUC, Brier score, calibration, top-decile recall, skin-type subgroup checks, and uncertainty intervals grouped by product for cold start. Validate label prevalence before assumptions about balance.
9. Standard logistic regression and historical rates are required baseline candidates. LightGBM/ingredients are principal extensions. Matrix factorization is **optional / conditional**: user identities and interaction density must support it; it cannot score unseen products without fallback. If implemented, evaluate only on observed review outcomes and describe train/unknown handling.
10. Code should be small, readable, reproducible, with CLI arguments, type hints where helpful, tests for joins/labels/leakage, and no hard-coded local file paths or dataset download credentials.
11. Never fabricate dataset counts, model scores, visualizations, comparisons, completed milestones, or papers. Use clearly labeled placeholders until data have actually been audited.
12. Do not commit raw review data, Kaggle credentials, conversation exports, API keys, model artifacts or large files. Check .gitignore before commits; private_context/ is local only.
13. All four students own actual implementation work. Team roles: Edith (data/EDA), Hannah (baselines), the project lead (ML architecture/LightGBM/ablations), Brianna (ingredient features/shared evaluation/related work).
14. Deliver a self-contained, executed final notebook export as `submission/workbook.html` (must start with `<!DOCTYPE html>`), and `submission/video_url.txt` containing one accessible MP4 Drive or YouTube URL. Plan for the later peer-grading `responses.txt` submission. Do not present optional dashboard or deployment as required.
15. Before major implementation, describe the intended files/changes and acceptance tests; preserve team authorship. Do not silently change a decided task or claim a suggestion from Claude is a final team decision.

## How to begin

1. Run the repository tests (`pytest -q`) and `python -m src.audit_data --help`.
2. Ask for the raw Kaggle files if unavailable; until then, implement/test functions on tiny **synthetic** data with obvious fake rows.
3. First build: schema audit, cleaned feature table, fixed split manifests, small training-only baseline; then evaluate with shared `evaluate()`; only then LightGBM/ingredient ablations.
4. Maintain docs/06_project_history_and_decisions.md as questions are resolved at meetings.
