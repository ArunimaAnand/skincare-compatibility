# Advanced Modeling

Seven LightGBM configurations compare product metadata (P), skin type (S), history features (H), ingredients (I) and reviewer history (U): P, PS, PSH, PSHI, PSI, PSU, PSHU. Both splits are chronological with the same dates: Split A scores products with training reviews, Split B product families with no training reviews (new launches). Settings and the headline model are selected on validation AP. Test results are reported only after settings are frozen and are never used for any choice.

## History features

History features are smoothed past dissatisfaction rates (`hist_*`) and the number of reviews behind each rate (`n_*`), with Edith's hierarchy and smoothing (K = 20). They are built in data cleaning (`src/history_features.py`) by one rule for every row, training, validation and test alike: count only **training** reviews from **strictly earlier days**, which is what was known when the review was written. On Split B, training rows also skip their own product family, the situation of a new product, so product-level rates are the category rates. The loader checks that every evaluation row comes after all training rows. Both splits use the rates and the counts.

**Reviewer history (U):** each review gets the reviewer's smoothed past non-recommend rate (`rev_rate`, smoothing 5 reviews toward the training rate) and number of earlier training reviews (`rev_n`), from `author_id` (`reviewer_history` in `modeling_data.py`, same counting code as the history features). Every row, on both splits, uses only the reviewer's training reviews from strictly earlier days. Split B training rows also exclude their own product family, because evaluation families never appear in training.

Rows with no earlier reviews at all get the overall training rate, one shared constant.

`tests/test_history_rates.py` and `tests/test_history_features.py` check that training rows never read their own or later labels, that Split B drops the counts, that Split A evaluation rows come after training, and that Split B history and reviewer history never use a label from the same or a later day or (for training rows) the row's own family, including randomized flip tests. On the real data, flipping every label dated on/after a cutoff leaves all earlier rows' history and reviewer features unchanged (apart from the constant fallback), and models trained on shuffled labels, with features rebuilt from them, score about the base rate on validation.


## Run the review notebook

Install `requirements-modeling.txt` in a virtual environment and set `CSE258_BASE` to the shared `CSE258/final` folder. Run `notebooks/advanced_modeling.ipynb` from the repository or notebooks directory. It reads existing outputs and performs no model fitting. Outputs are embedded for readers without data access.

Required input layout:

- `data/clean/`: reviews_clean.parquet, products_clean.parquet, features_A.parquet, features_B.parquet, split_A.csv, split_B.csv, split_B_products.csv
- `results/`: ingredients_protocolA.csv, ingredients_protocolB.csv, Hannah's baselines_results.csv and baseline prediction CSVs named pred_MODEL_PROTOCOL.csv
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
python -m src.ingredient_similarity --base "$CSE258_BASE" --output "$CSE258_BASE/followup"
```

## Code and checks

- history_features.py builds the past-only history features (used by data cleaning) and the shared earlier-days counting
- modeling_data.py validates frozen counts, joins, partitions, family separation and Split A time order; adds reviewer history; fits feature transformations on training rows
- advanced_modeling.py defines the validation search and the refit at the chosen tree count
- modeling_experiments.py runs explicitly requested training stages, picks the validation-best feature set, and aligns predictions by row ID
- modeling_evaluation.py scores saved test predictions, runs paired cluster bootstraps and draws calibration/skin-type figures; it never overwrites an existing report
- baseline_comparison.py reads Hannah's results table, picks her strongest baseline on validation, and checks her reported test AP against her saved predictions
- modeling_followup.py computes validation-threshold metrics, PR/risk-decile plots and subgroup uncertainty
- modeling_diagnostics.py records training/validation learning curves, history train/validation distributions, ingredient sparsity and descriptive family effects
- ingredient_similarity.py implements an exploratory ingredient-neighbor baseline evaluated only on validation

Run `python -m pytest -q`.

## Findings

Test AP (base rates 0.187 on A, 0.101 on B), after removing the leaky "Community Favorite" tag (Nov 29; see `notebooks/DATA_DICTIONARY.md`):

| Model | Split A | Split B |
|---|---|---|
| LGBM_P | 0.2422 | 0.1324 |
| LGBM_PS | 0.2421 | 0.1251 |
| LGBM_PSH | 0.2716 | 0.1384 |
| LGBM_PSHI | 0.2702 | 0.1361 |
| LGBM_PSI | 0.2592 | 0.1272 |
| LGBM_PSU | 0.2794 | 0.1813 |
| LGBM_PSHU | **0.2955** (validation-selected) | **0.1822** (validation-selected) |
| M1_hist (Hannah) | 0.2478 | 0.1193 |
| LR_base (Hannah) | 0.2605 | 0.1264 |
| LR_ingr (Hannah) | 0.2648 | 0.1232 |
| MF_author (Hannah) | 0.2611 | n/a |
| MF_skin (Hannah) | 0.2528 | n/a |

Hannah's baselines use the same past-only history features; her strongest baseline on validation is MF_author on A (0.2782, just above LR_base at 0.2779) and LR_ingr on B. On B, LR_ingr's validation choice is C = 1.0, and its test AP falls below LR_base; logistic regression picks C on a 200,000-row sample and refits on all training rows with the same C, which weakens regularization about 3× (disclosed, not retuned).

- **Split A:** PSHU (ROC-AUC 0.651) is significantly better than PSH (+0.024, 95% CI [+0.017, +0.031]) and every baseline: LR_base (+0.035, [+0.026, +0.044]), MF_author (+0.034, [+0.021, +0.048]), LR_ingr (+0.031), MF_skin (+0.043), M1_hist (+0.048). Top-10% precision is 35.3% (lift 1.88). Product history (PSH − PS = +0.030) and reviewer history (PSU − PS = +0.037) each help significantly. Skin type adds nothing (PS − P = −0.000, not significant). Ingredients help without history (PSI − PS = +0.017, significant) but not on top of it (PSHI − PSH = −0.001, not significant).
- **Split B (new products):** PSHU (ROC-AUC 0.671) is significantly better than PSH (+0.044, [+0.020, +0.056]) and every baseline: LR_base (+0.056, [+0.043, +0.076]), LR_ingr (+0.059), M1_hist (+0.063); top-10% precision 23.7% (lift 2.34). Reviewer history is the main gain (PSU − PS = +0.056, [+0.041, +0.068]); metadata, brand/category history, skin type and ingredients add nothing significant for a new product.
- **Reviewer gain:** measured as PSHU − PSH (overall +0.024 on A, +0.044 on B), it comes entirely from returning reviewers (32.5% of Split A and 44.6% of Split B test reviews), where AP rises by +0.087 (A) and +0.118 (B); first-time reviewers gain nothing from it (−0.002 and −0.005). This breakdown was not run for PSU − PS, so it should not be quoted with those numbers.
- **Interpretation:** the reviewer's own tendency and the product's track record drive dissatisfaction; skin type adds nothing, and ingredients act only as a stand-in for product identity.
- **Learning curves:** Split A PSH and PSHI keep improving on validation until 129 and 128 trees.
- **Run-to-run noise:** LightGBM samples 80% of columns per tree, so removing one column changes every fit; validation differences of about 0.01 between Split B feature sets partly reflect that.
- Ingredient similarity reaches Split B validation AP 0.1201 (base rate 0.086); no test evaluation was run.

MF_author and MF_skin apply to A only (no vectors for unseen products). New products are reviewed more kindly than established ones, so Split B's base rate is lower; models are not recalibrated for new launches. Catalog metadata are snapshots. Review rows repeat product information, so intervals resample products (A) or families (B). No clinical or causal claim is made.

## Exploratory model-family study

`modeling_study.py` compares CatBoost P+S with eight fixed LightGBM configurations on both protocols. Two CatBoost settings are depth/L2 (4,10) and (6,30). All use seed 42, learning rate 0.05 and a 200-tree ceiling. Tree counts are selected by sklearn average precision over staged predictions (CatBoost every 20 trees; LightGBM every five). It is a limited-budget study, not exhaustive optimization, and the two model families are checked at different tree-count steps.

Two inner folds use whole product families within the training period in B and expanding time cutoffs in A, with equal timestamps kept together. Each candidate also receives the external validation rows. All preprocessing is fit within each training partition. CatBoost uses the same P+S values as LightGBM with native categorical inputs. Product/reviewer identifiers are excluded. A second eight-setting PSH sensitivity analysis uses full A training/validation only.

```sh
python -m src.modeling_study --base "$CSE258_BASE" --output "$CSE258_BASE/development_study"
python -m src.modeling_study_report --base "$CSE258_BASE" --output "$CSE258_BASE/development_study"
```

The study refuses to overwrite an existing output directory, writes its plan before fitting, and never scores test. Comparison intervals resample products for A and families for B, with 100 repetitions; they are exploratory and do not correct for candidate selection.

CatBoost reference: https://catboost.ai/docs/en/concepts/loss-functions-classification (native PRAUC is not assumed identical to sklearn AP).

**Study outcome (validation only):**

The validation-selected ablation models remain the best options. In the workbook run (Section 4.9 of `submission/final_workbook.ipynb`), CatBoost PS reaches validation AP 0.2585 on A and 0.1120 on B; the best tuned LightGBM PS reaches 0.2602 and 0.1098. Against the ablation PS model (0.2686 and 0.1051), CatBoost differs by −0.0101 on A (paired product-bootstrap interval [−0.022, +0.006]) and +0.0069 on B ([−0.005, +0.021]). Neither establishes an improvement. CatBoost is not bit-reproducible across CPUs: an earlier run of the same code on another machine gave 0.2610 and 0.1161 (−0.0076 and +0.0110 against the ablation model, also not significant). The LightGBM numbers are identical across machines, and the conclusion (no reliable gain from switching booster) does not change.

With past-only history, the eight regularized Split A PSH settings reach validation AP 0.2778–0.2851. The best is +0.0029 above the ablation PSH model (0.2822), with interval [−0.002, +0.008], so stronger regularization does not change the conclusion. These settings use 110–200 trees, several at or near the 200-tree ceiling.

All 68 planned development fits completed. The ablation PS (A and B) and PSH (A) validation predictions were reconstructed from their saved settings and matched the stored AP within 1e-8 before paired comparisons. These exploratory intervals use 100 cluster-bootstrap repetitions and do not account for candidate selection. Two folds provide limited stability evidence; no exhaustive model-optimality claim is made.
