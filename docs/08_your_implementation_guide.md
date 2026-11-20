# YOUR PERSONAL IMPLEMENTATION PLAYBOOK — THE ML/EXPERIMENTS LEAD

This guide is written for the project lead who owns experimental design, LightGBM, ingredient ablations and model integration. It assumes you are starting from zero. You're responsible for making experiments **scientifically comparable**, not for doing all four teammates' implementation work.

## First, understand the end product you personally need

At the end you should be able to show a table with test metrics, based on **actual experiments** (no invented values):

| Scenario | Feature group | Model | Validation PR-AUC | Test PR-AUC | Brier |
|---|---|---|---|---|---|
| Known product | Metadata, no skin type | LightGBM | TBD | TBD | TBD |
| Known product | Metadata + skin type | LightGBM | TBD | TBD | TBD |
| Known product | Metadata + skin type + ingredients | LightGBM | TBD | TBD | TBD |
| Cold start | Metadata, no skin type | LightGBM | TBD | TBD | TBD |
| Cold start | Metadata + skin type | LightGBM | TBD | TBD | TBD |
| Cold start | Metadata + skin type + ingredients | LightGBM | TBD | TBD | TBD |

A separate table should compare Hannah's constant/historical/logistic baselines. Cold-start product-history baselines need fallback. You will explain where the gains do/don't exist and why.

## STEP A — create one-page experiment contract (Friday)

Make `docs/experiment_contract.md` after team sign-off with these exact fields:

- Target encoding: `1` negative recommendation, `0` positive recommendation; missing excluded/documented.
- Unit: a review observation with immutable `row_id`.
- Inclusions: primary category skincare / agreed eligible products; self-reported skin type present or Unknown; transparent handling of repeats.
- Feature blacklist: no row's own rating, review text, title, recommendation status, post-review feedback or full-snapshot popularity.
- Protocol A: known-product chronological split, with chosen cutoffs and filtering rule.
- Protocol B: held-out product IDs, no overlap; chosen seed and proportions.
- Primary metric PR-AUC on `y_negative=1`. Secondary ROC-AUC, Brier, top-decile recall, calibration, subgroup metrics.
- Controlled model ablation: metadata → +skin type → +ingredients, with matched model family, train budget and split.
- Test policy: run test only after validation-based choices are frozen.

**Your checkpoint:** ask Edith to confirm data counts and date parse coverage before the team ratifies split proportions. Check whether there is a sufficient number of unique products to hold out.

## STEP B — approve Edith's data contract

Edith should hand you a small metadata-only table and two split manifests. Check these questions:

1. Does every row have unique `row_id` and usable `product_id`?
2. Are there any duplicates of (`author_id`, `product_id`) and what policy was used?
3. Is `is_recommended` mapped correctly, with negative = 1? Have you spot-checked raw positives and negatives?
4. Are all model inputs determined without reading the review's actual outcome?
5. Is the known-product split chronological and are date cutoffs recorded?
6. Does cold start have **zero** product-ID overlap train/val/test?
7. Do you have consistent train/validation/test row IDs shared with Hannah and Brianna?

If any answer is no, **stop before training**. A model score from leaked or mismatched data is not useful.

## STEP C — train your first LightGBM, intentionally simple

You need **features X**, **labels y**, and a consistent **split**. Start without ingredients or personal identity. Keep primary metadata simple: category, brand, numeric price, and skin type.

- `X_train` = only feature columns, training rows.
- `y_train` = 0/1 negative label for those rows.
- `X_val`, `y_val` = held-out validation rows.
- `X_test`, `y_test` = held-out test rows, **not used for choosing the model**.

Fit imputers and categorical encoders on `X_train`, then transform validation/test. To avoid spending hours on preprocessing compatibility, agree early whether everyone will use pandas category support or a shared one-hot design. Check that train/validation/test have the same output feature columns.

Illustrative minimal pattern (NOT drop-in code; adapt to real schema and split):

```python
from lightgbm import LGBMClassifier
from sklearn.metrics import average_precision_score

model = LGBMClassifier(
    n_estimators=300,
    learning_rate=0.05,
    num_leaves=31,
    random_state=42,
    verbose=-1,
)
model.fit(X_train, y_train)
p_val = model.predict_proba(X_val)[:, 1]
validation_ap = average_precision_score(y_val, p_val)
```

Remember: the `[:, 1]` column must correspond to **non-recommendation**, because `y=1` is the negative recommendation class. After tuning based on validation, obtain one test prediction file.

**Sanity checks:** predicted probability between 0 and 1; negative prevalence consistent; no missing feature columns; no identifiers/row labels in X; results at least logically consistent (no promise of outperformance).

## STEP D — experimental ablations (where YOU provide the biggest value)

An ablation measures whether one group of features matters. Use the same model family, same split manifest and same scoring function:

- **A / metadata only:** price, brand, product categories.
- **B / + skin type:** same inputs plus reported skin type. Difference `AP(B) − AP(A)` answers RQ1.
- **C / + ingredients:** B plus the ingredient matrix Brianna created. Difference `AP(C) − AP(B)` answers RQ2.

Run all A/B/C on the known-product protocol and **again** on product cold start. The difference across scenarios motivates RQ3. Do not include `product_id` as a categorical feature in cold start; it is a new ID. Avoid unlimited hyperparameter searching for one variant that gives it an unfair advantage.

**Ingredient matrix questions for Brianna:** How are ingredient names parsed? What is vocabulary size? What % of products has no usable list? Does the transformation call `.fit()` on training products ONLY? Are sparse features aligned with `row_id` and the product metadata? Is the same product's ingredient vector repeated for each reviewer paired with that product?

If LightGBM with high-dimensional sparse text is difficult, run matched sparse logistic regression `B` vs `C` first and treat this as the ingredient ablation, then use compact ingredient indicators/top-K terms for LightGBM. **Don't assume more complexity wins.**

## STEP E — ensure fair model comparisons

- Use a single `evaluate()` API from Brianna.
- For each (protocol, split), compare prediction files via `row_id`. Confirm each model saw exactly the same test observations.
- For RQ1 compare identical model structures except inclusion of skin type; for RQ2 compare identical structure except ingredients.
- Split and aggregate before feature engineering. Train-only group means. Never include test labels in any category/product historical average.
- Use validation to select hyperparameters and an operating threshold (if reporting confusion matrix). Use held-out test only for final metrics.
- Report uncertainty and class prevalence. An AP difference of 0.005 may not be meaningful without uncertainty/adequate sample size.
- If stratified results have very few negatives, state "insufficient examples" rather than claiming one skin type gets worse recommendations.

## STEP F — what you actually code / likely file structure

Suggested ownership of files (negotiate with teammates):

```
src/
  experiment_config.py     # you: seeds, protocol names, feature ablation definitions
  train_lightgbm.py        # you: fit, validation, prediction output
  run_ablations.py         # you: A/B/C x known/cold-start, results table
  split_data.py            # Edith writes, you review tests and protocol
  ingredient_features.py   # Brianna writes; you consume fit/transform API
  baselines.py             # Hannah writes; you compare results
  evaluation.py            # Brianna writes; you use API
notebooks/
  01_eda.ipynb             # Edith
  02_baselines.ipynb       # Hannah
  03_lightgbm.ipynb        # you
  04_ingredient_eval.ipynb # Brianna + you
submission/
  workbook.ipynb          # integrated final notebook
  workbook.html           # generated final file
```

**First PR you personally should open:** `yourname/experiment-contract` with the agreed experiment contract, split invariants and readme updates; no training yet. **Second PR:** `yourname/lightgbm-baseline` once split files are available. **Third PR:** `yourname/ingredient-ablation` after the ingredient parser is stable.

## STEP G — what belongs in your notebook and slides

In your presentation section, you should explain:

1. Why predicting a *negative recommendation* is not the same as regressing the public average rating.
2. What features exist at prediction time and which were excluded (leakage).
3. Why logistic regression is an interpretable baseline and LightGBM is a stronger nonlinear model.
4. Why ingredient features could help an unseen product and why they might *not* help.
5. Why chronological and product-group splits test different situations.
6. How to read PR-AUC and its prevalence baseline, calibration, and per-skin type results.
7. Your controlled ablation, actual test deltas and uncertainty; no medical or causal overclaims.

**Definition of done for YOUR contribution:** the tested split design is documented; your LightGBM code runs on the cleaned dataset; A/B/C experiments use matching row IDs; known/cold-start tables exist; model plots and limitations are integrated into the final notebook; your slides match the numerical outputs.

## STEP H — what to ask Codex to do first for YOUR work

```
Read AGENTS.md, the experiment contract and the real data audit. I own the ML architecture, LightGBM and ablation experiments. Do not implement or assume any dataset-specific code without checking actual cleaned columns and split manifests. Propose exact input/output interfaces for src/train_lightgbm.py and src/run_ablations.py. Write small tests that check same-row comparison, target polarity, leak-free feature blacklist and zero cold-start product overlap. Once I approve, implement a baseline LightGBM script that trains from the existing split files and writes row-aligned probabilities. Do not tune on test or invent results.
```
