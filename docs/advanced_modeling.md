# Advanced Modeling

Five LightGBM configurations compare product metadata (P), skin type (S), historical features (H), and ingredients (I): P, PS, PSH, PSHI, PSI. Split A evaluates known products chronologically; frozen Split B v1 holds out product families. Settings are selected on validation AP. Frozen test predictions are retained without retuning.

## Run the review notebook

Install `requirements-modeling.txt` in a virtual environment and set `CSE258_BASE` to the shared CSE258 artifact folder. Run `notebooks/advanced_modeling.ipynb` from the repository or notebooks directory. It reads existing outputs and performs no model fitting. Outputs are embedded for readers without data access.

Required input layout:

- `data/clean/`: reviews_clean.parquet, products_clean.parquet, features_A.parquet, features_B.parquet, split_A.csv, split_B.csv, split_B_products.csv
- `results/`: ingredients_protocolA.csv, ingredients_protocolB.csv, baseline prediction CSVs named pred_MODEL_PROTOCOL.csv
- `validation/`: A/B JSON choices for all five feature configurations
- `candidate_final/`: all ten LightGBM prediction CSVs, original arunima_test_metrics.csv and arunima_cluster_bootstrap.csv, figures/calibration_A/B.png and figures/skin_type_A/B.png
- `followup/`: followup_metrics.csv, followup_skin_types.csv, ingredient_similarity_validation_B.csv, pr_curve_A/B.png, risk_deciles_A/B.png, history_learning_curves_A.png

Original artifact filenames remain unchanged to preserve provenance. `advanced_modeling_artifacts.json` records SHA256 hashes. Data and generated prediction files stay outside Git. The executed notebook embeds result tables and plots.

## Code and checks

- modeling_data.py validates frozen counts, joins, partitions, and family separation; fits feature transformations on training rows
- advanced_modeling.py defines the existing validation search and frozen refit
- modeling_experiments.py runs explicitly requested training stages and aligns predictions by row ID
- modeling_evaluation.py reads verified baseline predictions separately for A/B, joins cluster IDs through frozen row IDs, and writes new comparison outputs; it never overwrites original reports
- baseline_comparison.py distinguishes reported AP from artifact-verified AP and retains discrepancies
- modeling_followup.py computes validation-threshold metrics, PR/risk-decile plots and subgroup uncertainty
- modeling_diagnostics.py records training/validation learning curves, history drift, ingredient sparsity and descriptive family effects
- ingredient_similarity.py implements an exploratory ingredient-neighbor baseline evaluated only on validation

Run `python -m pytest -q tests/test_advanced_modeling.py tests/test_modeling_followup.py tests/test_ingredient_similarity.py tests/test_baseline_comparison.py`.

## Findings and dependencies

Validation selects PSI for A (test AP 0.2484) and PS for B (0.2103). Improvements over Hannah's strongest baselines have paired intervals including zero. Highest-risk 10% precision is 27.39% for A and 25.46% for B. History models peak at five trees; later training improves while validation deteriorates. Ingredients do not reliably improve unseen-family prediction. Ingredient similarity reaches validation AP 0.1988; no test evaluation was run.

MF_author and MF_skin apply to A only. Their reported AP values are 0.2269 and 0.2444, respectively. Prediction artifacts are still required to verify these scores and calculate paired MF uncertainty. No MF implementation is duplicated here. Existing baseline replay differences remain unresolved; saved baseline predictions are retained.

A historical features are random out-of-fold rather than strictly past-only. Catalog metadata are snapshots. Review rows repeat product information; cluster uncertainty is essential. Skin-group intervals use 100 bootstrap repetitions and are descriptive. No clinical, causal or significant-superiority claim is made.
