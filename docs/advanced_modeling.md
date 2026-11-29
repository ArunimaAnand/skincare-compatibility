# Advanced Modeling

Seven LightGBM configurations compare product metadata (P), skin type (S), history features (H), ingredients (I) and reviewer history (U): P, PS, PSH, PSHI, PSI, PSU, PSHU. Split A evaluates known products chronologically; frozen Split B v1 holds out product families. Settings and the headline model are selected on validation AP. Test is scored only after settings are frozen (see Test-set use below).

## History features

History features are smoothed past dissatisfaction rates (`hist_*`) and the number of reviews behind each rate (`n_*`), with Edith's hierarchy and smoothing (K = 20). Training rows must be built the same way as the validation/test rows the model scores. `load_split` enforces this (`make_history_consistent` in `modeling_data.py`):

- **Split A:** validation/test rows use rates from training reviews, all earlier in time. Each training row uses only reviews from strictly earlier days. Edith's saved training-row values are random out-of-fold rates that include later reviews of the same product, so they are rebuilt. Validation/test values are unchanged.
- **Split B:** families are held out regardless of time, so Edith's saved rates can include training reviews written after the review being predicted. Every Split B row (training, validation, test) is rebuilt from training reviews on strictly earlier days; training rows also exclude their own product family (`past_only_history_b`). Counting all training reviews, the rebuild reproduces Edith's saved evaluation values exactly. Product-level rates equal their category rates (no product reviews on Split B), as in Edith's features. Counts are not used on Split B.

**Reviewer history (U):** each review gets the reviewer's smoothed past non-recommend rate (`rev_rate`, smoothing 5 reviews toward the training rate) and number of earlier training reviews (`rev_n`), from `author_id` (`reviewer_history` in `modeling_data.py`). Every row, on both splits, uses only the reviewer's training reviews from strictly earlier days. Split B training rows also exclude their own product family, because evaluation families never appear in training.

Rows with no earlier reviews at all get the overall training rate, one shared constant (on Split B, 86 first-day rows for history).

`tests/test_history_features.py` checks that training rows never read their own or later labels, that Split B drops the counts, that Split A evaluation rows come after training, and that Split B history and reviewer history never use a label from the same or a later day or (for training rows) the row's own family, including randomized flip tests. On the real data, flipping every label dated on/after a cutoff leaves all earlier rows' history and reviewer features unchanged (apart from the constant fallback), and models trained on shuffled labels, with features rebuilt from them, score about the base rate on validation.

**Test-set use.** Split A test was scored once per model. Split B test was scored more than once while features were corrected, each time after re-selecting on validation: with Edith's original history; with a reviewer history that could see later reviews (PSU 0.286, withdrawn); after making reviewer history past-only (PSU 0.240); and after making product/brand/category history past-only (current results). Each correction applied the same rule (features use only earlier reviews) and came from reviewing how features were built, not from test scores. Superseded outputs are kept outside Git.

## Run the review notebook

Install `requirements-modeling.txt` in a virtual environment and set `CSE258_BASE` to the shared CSE258 artifact folder. Run `notebooks/advanced_modeling.ipynb` from the repository or notebooks directory. It reads existing outputs and performs no model fitting. Outputs are embedded for readers without data access.

Required input layout:

- `data/clean/`: reviews_clean.parquet, products_clean.parquet, features_A.parquet, features_B.parquet, split_A.csv, split_B.csv, split_B_products.csv
- `results/`: ingredients_protocolA.csv, ingredients_protocolB.csv, baseline prediction CSVs named pred_MODEL_PROTOCOL.csv
- `validation/`: A/B JSON choices for all seven feature configurations
- `candidate_final/`: all fourteen LightGBM prediction CSVs; `report/` with test_metrics.csv, cluster_bootstrap.csv and figures/calibration_A/B.png, figures/skin_type_A/B.png
- `followup/`: followup_metrics.csv, followup_skin_types.csv, ingredient_similarity_validation_B.csv, pr_curve_A/B.png, risk_deciles_A/B.png, history_learning_curves_A.png
- `development_study/`: outputs of the exploratory study below

`advanced_modeling_artifacts.json` records SHA256 hashes. Data and generated prediction files stay outside Git.

Commands from the repository root:

```sh
python -m src.modeling_experiments --base "$CSE258_BASE" --protocol A --features P PS PSH PSHI PSI PSU PSHU --stage validation --output "$CSE258_BASE/validation"
python -m src.modeling_experiments --base "$CSE258_BASE" --protocol A --features P PS PSH PSHI PSI PSU PSHU --stage final --choices "$CSE258_BASE/validation" --output "$CSE258_BASE/candidate_final"
# repeat both for --protocol B
python -m src.modeling_evaluation --base "$CSE258_BASE" --runs "$CSE258_BASE/candidate_final" --repeats 500
python -m src.modeling_followup --base "$CSE258_BASE" --output "$CSE258_BASE/followup"
python -m src.modeling_diagnostics --base "$CSE258_BASE" --output "$CSE258_BASE/followup"
```

## Code and checks

- modeling_data.py validates frozen counts, joins, partitions, and family separation; builds consistent history and reviewer-history features; fits feature transformations on training rows
- advanced_modeling.py defines the validation search and the refit at the chosen tree count
- modeling_experiments.py runs explicitly requested training stages, picks the validation-best feature set, and aligns predictions by row ID
- modeling_evaluation.py scores saved test predictions, runs paired cluster bootstraps and draws calibration/skin-type figures; it never overwrites an existing report
- baseline_comparison.py distinguishes reported AP from artifact-verified AP and retains discrepancies
- modeling_followup.py computes validation-threshold metrics, PR/risk-decile plots and subgroup uncertainty
- modeling_diagnostics.py records training/validation learning curves, history train/validation distributions, ingredient sparsity and descriptive family effects
- ingredient_similarity.py implements an exploratory ingredient-neighbor baseline evaluated only on validation

Run `python -m pytest -q`.

## Findings

Test AP (base rates 0.187 on A, 0.154 on B):

| Model | Split A | Split B |
|---|---|---|
| LGBM_P | 0.2390 | 0.2077 |
| LGBM_PS | 0.2427 | 0.2103 |
| LGBM_PSH | 0.2748 | 0.2094 |
| LGBM_PSHI | 0.2699 | 0.2066 |
| LGBM_PSI | 0.2484 | 0.2014 |
| LGBM_PSU | 0.2805 | 0.2403 |
| LGBM_PSHU | **0.2966** (validation-selected) | **0.2486** (validation-selected) |
| M1_hist (Hannah) | 0.2478 | n/a |
| LR_base (Hannah) | 0.2409 | 0.2021 |

- **Split A:** PSHU (ROC-AUC 0.651) is significantly better than PSH (+0.022, 95% CI [+0.016, +0.029]), M1_hist (+0.049, [+0.039, +0.058]) and LR_base (+0.056, [+0.040, +0.071]). Top-10% precision is 35.9% (lift 1.91). Product history (PSH − PS = +0.032) and reviewer history (PSU − PS = +0.038) each help significantly. Adding ingredients to PSH lowers AP slightly (−0.005). Skin type adds a small significant gain over metadata (+0.004).
- **Split B:** PSHU (ROC-AUC 0.638) is significantly better than PSH (+0.039, [+0.026, +0.056]) and LR_base (+0.046, [+0.031, +0.067]); top-10% precision 30.2% (lift 1.97). Reviewer history is the main gain (PSU − PS = +0.030, [+0.017, +0.050]); brand/category history adds nothing on its own (PSH − PS = −0.001) but helps first-time reviewers together with reviewer history (0.227 vs 0.215 for PSU).
- **Reviewer gain:** comes entirely from returning reviewers (about a third of test reviews), where AP rises by about +0.09 on both splits; first-time reviewers gain nothing from it.
- **Interpretation:** the reviewer's own tendency and the product's track record drive dissatisfaction; skin-type match and ingredients add little.
- **Learning curves:** Split A PSH and PSHI keep improving on validation until 131 and 86 trees.
- Ingredient similarity reaches validation AP 0.1988; no test evaluation was run.

MF_author and MF_skin apply to A only. Their reported AP values are 0.2269 and 0.2444. LR_base uses Edith's saved history features; a like-for-like comparison needs it refit with the history construction above. Split B holds out families regardless of time; its features use only earlier reviews, but the model is still trained on reviews that can postdate evaluated ones. Catalog metadata are snapshots. Review rows repeat product information, so intervals resample products (A) or families (B). No clinical or causal claim is made.

## Exploratory model-family study

`modeling_study.py` compares CatBoost P+S with eight fixed LightGBM configurations on both protocols. Two CatBoost settings are depth/L2 (4,10) and (6,30). All use seed 42, learning rate 0.05 and a 200-tree ceiling. Tree counts are selected by sklearn average precision over staged predictions (CatBoost every 20 trees; LightGBM every five). It is a limited-budget study, not exhaustive optimization; the unequal tree-count resolution is disclosed.

Two inner folds use whole product families in B and expanding time cutoffs in A, with equal timestamps kept together. Each candidate also receives the external validation rows. All preprocessing is fit within each training partition. CatBoost uses the same P+S values as LightGBM with native categorical inputs. Product/reviewer identifiers are excluded. A second eight-setting PSH sensitivity analysis uses full A training/validation only.

```sh
python -m src.modeling_study --base "$CSE258_BASE" --output "$CSE258_BASE/development_study"
python -m src.modeling_study_report --base "$CSE258_BASE" --output "$CSE258_BASE/development_study"
```

The study refuses to overwrite an existing output directory, writes its plan before fitting, and never scores test. Comparison intervals resample products for A and families for B, with 100 repetitions; they are exploratory and do not correct for candidate selection. Hannah's MF validation AP values (0.2541 author, 0.2609 skin) come from her executed notebook.

CatBoost reference: https://catboost.ai/docs/en/concepts/loss-functions-classification (native PRAUC is not assumed identical to sklearn AP).

**Study outcome (validation only):**

The validation-selected ablation models remain the best options. CatBoost PS reaches validation AP 0.2677 on A and 0.2107 on B; the best tuned LightGBM PS reaches 0.2566 and 0.2137. Against the ablation PS model, CatBoost differs by +0.0028 on A (paired product-bootstrap interval about [−0.011, +0.019]) and −0.0061 on B ([−0.024, +0.009]). Neither establishes an improvement.

With past-only history, the eight regularized Split A PSH settings reach validation AP 0.2784–0.2851. The best is +0.0018 above the ablation PSH model (0.2834), with interval [−0.003, +0.007], so stronger regularization does not change the conclusion. Most of these settings use 190–200 trees, at or near the 200-tree ceiling.

All 68 planned development fits completed. The ablation PS (A and B) and PSH (A) validation predictions were reconstructed from their saved settings and matched the stored AP within 1e-8 before paired comparisons. These exploratory intervals use 100 cluster-bootstrap repetitions and do not account for candidate selection. Two folds provide limited stability evidence; no exhaustive model-optimality claim is made.
