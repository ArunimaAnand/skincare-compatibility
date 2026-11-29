# IMPLEMENTATION PLAN — Condensed, ~2-page handoff

> Original project plan. The implemented pipeline, owners and how to run it are in the README; where this plan and the code differ, the code and its documentation are current.

## Implementation sequence

```mermaid
flowchart LR
    A["Data preparation<br/>Audit + cleaned table"] --> B["Protocol review<br/>Review and freeze splits"]
    B --> C["Baselines<br/>Baseline models"]
    B --> D["Shared features<br/>Ingredients + evaluation API"]
    C --> E["Model comparison<br/>LightGBM + matched ablations"]
    D --> E
    E --> F["Team<br/>Results + notebook + presentation"]
    classDef default fill:#F9EFF2,stroke:#BE99A5,color:#49343D,stroke-width:1px;
    linkStyle default stroke:#BE99A5,stroke-width:1.5px;
```

*Planned workflow; implementation and evaluation are pending.*

## A. Scope and success criteria

**Working title:** Beyond Star Ratings: Skin-Type-Aware Skincare Dissatisfaction Prediction.  
**Objective:** Predict a negative recommendation on an observed Sephora review using only information available prior to that review. The core contribution is a comparison of product metadata, skin type and ingredient representations under ordinary known-product versus **unseen-product cold-start** evaluation. This is NOT a medical suitability classifier.

**Primary label:** `y_negative = 1 - is_recommended` only when the original flag is explicitly valid (0/1 or true/false). Unknown recommendation values stay missing and must be counted. Each row represents a review event, not an independent random customer. Decide policy for repeated author/product events and suspicious duplicates after auditing.

**Hypotheses to test rather than assume:** (H1) skin-type information adds signal beyond product metadata; (H2) ingredients add signal beyond metadata + skin type; (H3) ingredient features help more under product cold start than known-product setting. Strong negative findings with explanations are acceptable.

## B. Data audit and feature table

1. Use the six versioned `data/*.csv.gz` files. Read them directly or extract unchanged CSVs into ignored `data/raw/`. Verify file hashes against `docs/dataset_manifest.json`.
2. Inspect schema/dtypes: `product_id`, `author_id`, `skin_type`, `is_recommended`, `submission_time`, optional `rating` and `review_text`; catalog `product_id`, `brand_name`, categories, `price_usd`, `ingredients`. Report missing labels, unknown skin types, product join coverage, unique product/reviewer counts, class rate by skin type, ingredient availability, duplicates.
3. Restrict to skincare (verify category values rather than assume). Convert labels explicitly; normalize skin-type strings. Do not make review text or rating a predictor of its own outcome. Keep product attributes stable and note dataset snapshot limitations.
4. Generate one `row_id` per observation and write data dictionary plus a data quality table. Save cleaned, minimal `data/processed/*.parquet` locally (Git-ignored). Keep extracted CSV duplicates out of Git; the compressed source files are already tracked.

**Acceptance criterion:** no duplicate `row_id`, known join coverage, valid label mapping, documented exclusions and missingness; audit plots plus a CSV or JSON audit report.

## C. Design and freeze two split manifests

**Protocol A / known products (chronological):** Sort by `submission_time`; roughly 70% train, 15% val, 15% test by time, recording cutoffs. For *known-product* headline results, restrict test observations to products appearing in training; show how many are excluded. Train-only product averages/target encodings. Product-level target encodings use only training reviews from strictly earlier days, for every row. No future information from validation or test.

**Protocol B / product cold start (group holdout):** Split **product IDs** approximately 70/15/15 into train/val/test, ideally stratifying by product category where practical. Every review for a product follows its product. Assert zero product ID overlap across sets. Fit text vocabulary/encoders using training products only. No product-history rates are available for test products; historical baselines must use a global/category fallback.

Use deterministic random seeds, saved manifests (`row_id, split`) and tests. **Do not** tune on either test set. The two protocols answer different research questions and must never be pooled.

## D. Implement models in comparable stages

- **M0** global training-set negative rate (both protocols).
- **M1** training-derived category rate and smoothed product/product×skin-type rate (mostly Protocol A, explicit fallback under B). Choose smoothing strength by validation.
- **M2** logistic regression using one-hot skin type, brand, category and scaled/numeric price. Compare without/with skin type as RQ1.
- **M3** LightGBM on the same features. Explain what nonlinear interactions add; tune only a small, documented validation grid.
- **M4** LightGBM with ingredient indicators or sparse TF-IDF ingredient text constructed from a robust parser. If LightGBM sparsity is awkward, use a regularized linear model on sparse features as the main ingredient comparison; the fair ablation must hold model family and split constant.
- **Optional:** matrix factorization on observed explicit recommendations, **only if** reviewer × product density makes it meaningful; treat unknown identities/products with fallback and never use it as the primary cold-start model.

Everyone writes prediction tables with `row_id, y_true, y_prob, model, protocol, split`. Shared evaluation code validates identical row IDs.

## E. Evaluate and report

**Primary:** average precision / PR-AUC for dissatisfied (`y=1`); show the positive-class prevalence and constant baseline. **Secondary:** ROC-AUC, Brier score, reliability plots, top-10%-risk recall, skin-type-group comparisons with denominators. Report test performance **separately** for Protocol A and B. For key ablations, report test deltas with uncertainty via product-level bootstrap for cold start; choose all modeling decisions using validation only. Avoid overclaiming ingredient mechanisms or generalization to shoppers who did not post reviews.

**Four key figures:** dissatisfaction prevalence by skin type/category (EDA, not a causal conclusion); PR curve/summary table by model; calibration curve; cold-start ingredient ablation with uncertainty. Add one concise error/limitations slide.

## F. Collaboration and integration

Workstream ownership and shared interfaces are pending group agreement. Proposed workstreams are data preparation, baseline models, ingredient features, evaluation and comparative experiments. Changes should use focused branches and reviewed pull requests.

## G. Dates, submission and risk control

The group will agree on milestones after reviewing scope and data availability. Verify the official course deadline before setting dates.

**Deliver exactly what assignment asks:** self-contained Jupyter notebook exported as `workbook.html`; ~20-minute MP4 linked in `video_url.txt` (Drive anyone-with-link access or public YouTube); later `responses.txt` peer grading. Five assessed components: task, EDA, modeling, evaluation, related work. You do not need an LLM, webapp or clinical claims. No fabricated results; report why negative findings might occur.

## H. Immediate next action

Review the proposed scope together. The audit script and tests do not exist yet; agree on their interfaces and acceptance checks before implementation. Data auditing and split review precede modeling.
