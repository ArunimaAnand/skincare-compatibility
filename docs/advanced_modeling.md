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

## Exploratory model-family study (local, awaiting review)

`modeling_study.py` compares CatBoost P+S with eight fixed LightGBM configurations on both protocols. Two additional CatBoost settings are depth/L2 (4,10) and (6,30). All use seed 42, learning rate 0.05 and a 200-tree ceiling. Tree counts are selected by sklearn average precision over staged predictions (CatBoost every 20 trees; LightGBM every five). This keeps the definition of AP consistent across libraries. It is a limited-budget study, not exhaustive optimization; the unequal tree-count resolution is disclosed.

Two inner folds use whole product families in B and expanding time cutoffs in A, with equal timestamps kept together. Each candidate also receives the original external validation rows. Inner chronological folds can include products newly appearing within training; the external A validation remains the original known-product subset. All preprocessing is fit within each training partition. CatBoost uses the same P+S values as LightGBM with native categorical inputs. Product/reviewer identifiers are excluded.

A second eight-setting PSH sensitivity analysis uses full A training/validation only. Edith's supplied historical training encodings were built over the original training partition; reusing them within smaller folds would permit inner-fold label leakage. No inner-fold evidence is claimed for PSH. The existing five-tree diagnostic remains preserved.

Commands from the repository root (set BASE to the artifact folder):

```sh
python -m src.modeling_study --base "$BASE" --output "$BASE/development_study_v1"
python -m src.modeling_study_report --base "$BASE" --output "$BASE/development_study_v1"
python -m pytest -q tests/test_modeling_study.py
```

The study refuses to overwrite an existing output directory. It writes the fixed plan before fitting, row-ID prediction CSVs for every fold and external validation candidate, and progressive metrics. Reporting loads protocols independently. Comparison intervals resample products for A and families for B, with 100 repetitions. They are exploratory and do not correct for candidate selection. Full subgroup counts and AP/Brier diagnostics accompany top-10% metrics.

Hannah's validation baseline summary is reported separately; her MF validation AP values (0.2541 author, 0.2609 skin) come from the executed small-grid notebook, not reproduced prediction files. Missing timing and MF ROC/Brier fields remain missing. No teammate implementation is copied. There is no new test evaluation or test-based tuning. Raw ingredient/SVD extensions are deferred to keep the study focused.

CatBoost reference: https://catboost.ai/docs/en/concepts/loss-functions-classification (native PRAUC is not assumed identical to sklearn AP).

Study outcome (validation only): CatBoost PS reaches AP 0.2677 on A and 0.2107 on B; tuned LightGBM PS reaches 0.2566 on A and 0.2137 on B. Original PS reaches 0.2649 on A and 0.2168 on B. Original PSI remains best overall on A at 0.2707. The best tuned A PSH is 0.2638 versus original PSH 0.2630; it still selects five trees. These comparisons do not establish a new best overall model or justify replacing the frozen test results. All 68 planned development fits completed. No additional ingredient or SVD study was added.

## Consistent history features (update)

Edith's saved history gives evaluation rows rates from earlier training reviews. Training rows get out-of-fold rates that, on Split A, also include later reviews and, on both splits, use smaller counts. `--history-mode consistent` rebuilds Split A training-row history from strictly earlier days and drops the `n_*` counts for Split B. Runs are saved as `*_v2` in `validation_v2/` and `candidate_final_v2/`; original frozen results are unchanged.

```
python -m src.modeling_experiments --base "$CSE258_BASE" --protocol A --features PSH PSHI --stage validation --history-mode consistent --output "$CSE258_BASE/validation_v2"
python -m src.modeling_experiments --base "$CSE258_BASE" --protocol A --features PSH PSHI --stage final --history-mode consistent --choices "$CSE258_BASE/validation_v2" --output "$CSE258_BASE/candidate_final_v2"
python -m src.history_fix_report --base "$CSE258_BASE"
```
(repeat the first two for `--protocol B`)

Test AP, scored once: Split A fixed PSH **0.2748**, significantly above M1_hist (+0.027) and the previous best LightGBM PSI (+0.026). Split B fixed PSH is 0.2025, not significantly different from PS (0.2103) or LR_base. Headline models: A `LGBM_PSH_v2`, B `LGBM_PS`.
