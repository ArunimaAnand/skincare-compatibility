# ONE-PAGE PLAN — Skincare Compatibility (CSE 258, Fall 2026)

## Study at a glance

```mermaid
flowchart LR
    A["Review outcome<br/>Recommend or not"] --> B["Compare features<br/>Metadata + skin type + ingredients"]
    B --> C["Two settings<br/>Known and unseen products"]
    C --> D["Evidence<br/>Average precision + calibration"]
    classDef default fill:#EEF2F6,stroke:#71849A,color:#243447,stroke-width:1px;
    linkStyle default stroke:#71849A,stroke-width:1.5px;
```

*Planned workflow; implementation and evaluation are pending.*

**Problem.** Product star averages hide customer heterogeneity. Can we predict **non-recommendation** for a skincare product given a reviewer's self-reported skin type and the product's brand, category, price and ingredient list? Can ingredients improve generalization to completely unseen products?

**Primary unit and label.** One *observed review row* (reviewer × product event); `y=1` if `is_recommended=0`, `y=0` if `is_recommended=1`. Do not equate negative review with clinical skin incompatibility. Exclude or explicitly analyze missing labels. Baselines must reflect that most labels may be positive.

**Dataset.** Kaggle's `nadyinky/sephora-products-and-skincare-reviews`: `product_info.csv` joined via `product_id` to `reviews_*.csv`. Audit exact schema, row counts, unique authors/products, join coverage, skin-type completeness, recommendation-label completeness, negative prevalence, ingredient availability and duplicates before committing to modeling. Source: https://www.kaggle.com/datasets/nadyinky/sephora-products-and-skincare-reviews

**Research questions.** RQ1: Does skin type improve on product/category information? RQ2: Do ingredient features add value beyond skin type and ordinary metadata? RQ3: Does that value persist when **entire products** are unseen during training?

**Valid predictors.** Skin type; product price, brand, categories, standardized ingredients; for known-product setting only, training-derived historical product and product×skin-type rates. **Do not use** a review's own rating/text/title, its recommendation status, post-review helpfulness or snapshot catalog aggregates (`rating`, `reviews`, `loves_count`) as inputs.

**Evaluation protocols.** A: chronological train/validation/test split, then restrict known-product headline metrics to test products with training history; historical rates are constructed from training labels only. B: distinct product-ID group split train/validation/test, with 0 product overlap; compare only methods that can score new products (other models use clearly specified fallback). Build and freeze one manifest per protocol and share exact test-row IDs.

**Model progression.** M0 training global negative rate; M1 smoothed category and product×skin-type rates (known products only); M2 logistic regression using structured metadata; M3 LightGBM same features; M4 LightGBM + sparse ingredient indicators/TF-IDF. Ablate `metadata only` vs `+ skin type` vs `+ ingredients`. An MF/class-relevant recommender baseline is optional after data density audit, not a prerequisite for ingredient cold start.

**Metrics.** PR-AUC on `y=1` (primary), ROC-AUC, Brier score + reliability plot, recall among top 10% predicted risk, subgroup metrics with denominators, confidence intervals for key comparisons (resample products for cold start). State class prevalence and compare with a constant baseline.

**Ownership (confirmed).** **Edith**: download, joins, cleaning, EDA, deterministic split manifests (with Arunima's protocol). **Hannah**: M0/M1/logistic regression; optional MF if warranted. **Arunima**: problem definition, split review, architecture, LightGBM, ablations, model-comparison integration. **Brianna**: ingredient parser/featurizer, `evaluate()` API, figures, calibration, literature. Each codes, reviews and presents.

**Timing (working plan, not Gradescope facts).** Fri Nov 20: agree on target/protocol. Nov 20–22: audited data and split manifests; baseline and evaluation API. Nov 23–25: logistic/LightGBM, ingredients, two protocols, first ablations. Nov 26–28: error analysis, uncertainty, freeze figures/results. Nov 29–30: merge executed notebook, slides, ~20-min MP4, verify download, export HTML and rehearse. Assignment PDF says tentatively Tue of week 10 (Dec 1); **verify Gradescope exact cutoff**. Later complete peer grading.

**Submission.** `workbook.html` (fully executed, readable without running), `video_url.txt` (one accessible Google Drive MP4 or YouTube link), and later `responses.txt` for peer grading. Five 5-mark sections: task, data/EDA, modeling, evaluation, related work; 4 extra marks for peer grading. Avoid unnecessary chatbot/LLM, live deployment and unsupported clinical claims.
