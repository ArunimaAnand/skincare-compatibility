# IMPLEMENTATION PLAN — Condensed, ~2-page handoff

## Implementation sequence

```mermaid
flowchart LR
    A["Edith<br/>Audit + cleaned table"] --> B["Arunima + Edith<br/>Review and freeze splits"]
    B --> C["Hannah<br/>Baseline models"]
    B --> D["Brianna<br/>Ingredients + evaluation API"]
    C --> E["Arunima<br/>LightGBM + matched ablations"]
    D --> E
    E --> F["Team<br/>Results + notebook + presentation"]
    classDef default fill:#EEF2F6,stroke:#71849A,color:#243447,stroke-width:1px;
    linkStyle default stroke:#71849A,stroke-width:1.5px;
```

*Planned workflow; implementation and evaluation are pending.*

## A. Scope and success criteria

**Working title:** Beyond Star Ratings: Skin-Type-Aware Skincare Dissatisfaction Prediction.  
**Objective:** Predict a negative recommendation on an observed Sephora review using only information available prior to that review. The core contribution is a comparison of product metadata, skin type and ingredient representations under ordinary known-product versus **unseen-product cold-start** evaluation. This is NOT a medical suitability classifier.

**Primary label:** `y_negative = 1 - is_recommended` only when the original flag is explicitly valid (0/1 or true/false). Unknown recommendation values stay missing and must be counted. Each row represents a review event, not an independent random customer. Decide policy for repeated author/product events and suspicious duplicates after auditing.

**Hypotheses to test rather than assume:** (H1) skin-type information adds signal beyond product metadata; (H2) ingredients add signal beyond metadata + skin type; (H3) ingredient features help more under product cold start than known-product setting. Strong negative findings with explanations are acceptable.

## B. Data audit and feature table — Edith lead; Brianna on ingredients

1. Download the Kaggle dataset into Git-ignored `data/raw/` and keep the original files unchanged. Verify `product_info.csv` and all `reviews_*.csv` are present; log their exact names and sizes.
2. Inspect schema/dtypes: `product_id`, `author_id`, `skin_type`, `is_recommended`, `submission_time`, optional `rating` and `review_text`; catalog `product_id`, `brand_name`, categories, `price_usd`, `ingredients`. Report missing labels, unknown skin types, product join coverage, unique product/reviewer counts, class rate by skin type, ingredient availability, duplicates.
3. Restrict to skincare (verify category values rather than assume). Convert labels explicitly; normalize skin-type strings. Do not make review text or rating a predictor of its own outcome. Keep product attributes stable and note dataset snapshot limitations.
4. Generate one `row_id` per observation and write data dictionary plus a data quality table. Save cleaned, minimal `data/processed/*.parquet` locally (Git-ignored). Keep no raw CSV in the repository.

**Acceptance criterion:** no duplicate `row_id`, known join coverage, valid label mapping, documented exclusions and missingness; audit plots plus a CSV or JSON audit report.

## C. Design and freeze two split manifests — Arunima design, Edith implementation

**Protocol A / known products (chronological):** Sort by `submission_time`; roughly 70% train, 15% val, 15% test by time, recording cutoffs. For *known-product* headline results, restrict test observations to products appearing in training; show how many are excluded. Train-only product averages/target encodings. If training examples use product-level target encodings, make them out-of-fold or past-only. No future information from validation or test.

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

## E. Evaluate and report — Brianna lead; Arunima owns comparative interpretation

**Primary:** average precision / PR-AUC for dissatisfied (`y=1`); show the positive-class prevalence and constant baseline. **Secondary:** ROC-AUC, Brier score, reliability plots, top-10%-risk recall, skin-type-group comparisons with denominators. Report test performance **separately** for Protocol A and B. For key ablations, report test deltas with uncertainty via product-level bootstrap for cold start; choose all modeling decisions using validation only. Avoid overclaiming ingredient mechanisms or generalization to shoppers who did not post reviews.

**Four key figures:** dissatisfaction prevalence by skin type/category (EDA, not a causal conclusion); PR curve/summary table by model; calibration curve; cold-start ingredient ablation with uncertainty. Add one concise error/limitations slide.

## F. Ownership and integration

- **Edith:** ingest/join/clean, data dictionary and EDA, implement split manifests under agreed spec.
- **Hannah:** M0/M1/logistic and optional MF if density audit supports it; baseline documentation.
- **Arunima:** final hypotheses and protocols, code review for leakage, LightGBM, ablation experiments, master results tables, integration.
- **Brianna:** ingredient parser/vocabulary and feature API, shared evaluation functions, calibration/subgroup results, related work.

Schedule shared function signatures by Nov 21: `load_data()` / `load_splits()` / `transform_ingredients(train_products, held_out_products)` / `evaluate(y_true,y_prob,group)`. Run one tiny end-to-end demonstration with simple baseline before parallel feature development. Each member adds work via branch + reviewed pull request.

## G. Dates, submission and risk control

**Nov 20** (Friday): confirm target, roles, exact Gradescope date and data source. **Nov 21–22:** complete audit, locked split files and baseline/evaluator interfaces. **Nov 23–25:** all primary models and initial experiments. **Nov 26–28:** feature ablation, uncertainty, error analysis; take Thanksgiving availability into account. **Nov 29:** freeze notebook results and slides. **Nov 30:** record/rehearse/export/test final artifacts. **Tentative Dec 1:** submit; actual Gradescope cutoff overrides. Later, perform peer grading.

**Deliver exactly what assignment asks:** self-contained Jupyter notebook exported as `workbook.html`; ~20-minute MP4 linked in `video_url.txt` (Drive anyone-with-link access or public YouTube); later `responses.txt` peer grading. Five assessed components: task, EDA, modeling, evaluation, related work. You do not need an LLM, webapp or clinical claims. No fabricated results; report why negative findings might occur.

## H. Immediate next action

Edith runs the supplied `python -m src.audit_data --data-dir data/raw` after downloading files. Everyone reviews the generated audit report. **Do not choose MF, final feature encodings or hyperparameters until actual sample sizes and missingness are known.** Then lock the manifests and get M0 + evaluator to run end to end. All other modeling follows that foundation.
