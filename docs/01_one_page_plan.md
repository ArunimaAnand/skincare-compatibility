# ONE-PAGE PLAN — Skincare Compatibility (CSE 258, Fall 2026)

> Original project plan. The implemented pipeline, owners and how to run it are in the README; where this plan and the code differ, the code and its documentation are current.

## Study at a glance

```mermaid
flowchart LR
    A["Review outcome<br/>Recommend or not"] --> B["Compare features<br/>Metadata + skin type + ingredients"]
    B --> C["Two settings<br/>Known and new products"]
    C --> D["Evidence<br/>Average precision + calibration"]
    classDef default fill:#F9EFF2,stroke:#BE99A5,color:#49343D,stroke-width:1px;
    linkStyle default stroke:#BE99A5,stroke-width:1.5px;
```

*Planned workflow; implementation and evaluation are pending.*

**Problem.** Product star averages hide customer heterogeneity. Can we predict **non-recommendation** for a skincare product given a reviewer's self-reported skin type and the product's brand, category, price and ingredient list? Can ingredients improve generalization to completely unseen products?

**Primary unit and label.** One *observed review row* (reviewer × product event); `y=1` if `is_recommended=0`, `y=0` if `is_recommended=1`. Do not equate negative review with clinical skin incompatibility. Exclude or explicitly analyze missing labels. Baselines must reflect that most labels may be positive.

**Dataset.** Kaggle's `nadyinky/sephora-products-and-skincare-reviews`: `product_info.csv` joined via `product_id` to `reviews_*.csv`. Audit exact schema, row counts, unique authors/products, join coverage, skin-type completeness, recommendation-label completeness, negative prevalence, ingredient availability and duplicates before committing to modeling. Source: https://www.kaggle.com/datasets/nadyinky/sephora-products-and-skincare-reviews

**Research questions.** RQ1: Does skin type improve on product/category information? RQ2: Do ingredient features add value beyond skin type and ordinary metadata? RQ3: Does that value persist for **new products** launched after the training period?

**Valid predictors.** Skin type; product price, brand, categories, standardized ingredients; for known-product setting only, training-derived historical product and product×skin-type rates. **Do not use** a review's own rating/text/title, its recommendation status, post-review helpfulness or snapshot catalog aggregates (`rating`, `reviews`, `loves_count`) as inputs.

**Evaluation protocols.** A: chronological train/validation/test split, then restrict known-product headline metrics to test products with training history; historical rates are constructed from training labels only. B: distinct product-ID group split train/validation/test, with 0 product overlap; compare only methods that can score new products (other models use clearly specified fallback). Build and freeze one manifest per protocol and share exact test-row IDs.

**Model progression.** M0 training global negative rate; M1 smoothed category and product×skin-type rates (known products only); M2 logistic regression using structured metadata; M3 LightGBM same features; M4 LightGBM + sparse ingredient indicators/TF-IDF. Ablate `metadata only` vs `+ skin type` vs `+ ingredients`. An MF/class-relevant recommender baseline is optional after data density audit, not a prerequisite for ingredient cold start.

**Metrics.** PR-AUC on `y=1` (primary), ROC-AUC, Brier score + reliability plot, recall among top 10% predicted risk, subgroup metrics with denominators, confidence intervals for key comparisons (resample products for cold start). State class prevalence and compare with a constant baseline.

**Collaboration.** Workstream ownership will be agreed by the group.

**Timing.** Agree on scope first, then audit data, review splits, implement baselines and compare models. Dates remain to be confirmed by the group and official course requirements.

**Submission.** `workbook.html` (fully executed, readable without running), `video_url.txt` (one accessible Google Drive MP4 or YouTube link), and later `responses.txt` for peer grading. Five 5-mark sections: task, data/EDA, modeling, evaluation, related work; 4 extra marks for peer grading. Avoid unnecessary chatbot/LLM, live deployment and unsupported clinical claims.
