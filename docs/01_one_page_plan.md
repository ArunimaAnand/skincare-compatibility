# ONE-PAGE PLAN — Skincare Compatibility (CSE 258, Fall 2026)

> Project plan, written before implementation. Everything below is now implemented: the README has the pipeline, owners and results, and [advanced_modeling.md](advanced_modeling.md) has the full tables. Where this plan and the code differ, the code and its documentation are current.

## Study at a glance

```mermaid
flowchart LR
    A["Review outcome<br/>Recommend or not"] --> B["Compare features<br/>Metadata · skin type · ingredients<br/>Product history · reviewer history"]
    B --> C["Two settings<br/>Known and new products"]
    C --> D["Evidence<br/>Average precision + calibration"]
    classDef default fill:#F9EFF2,stroke:#BE99A5,color:#49343D,stroke-width:1px;
    linkStyle default stroke:#BE99A5,stroke-width:1.5px;
```

*Implemented. Results: README and [advanced_modeling.md](advanced_modeling.md).*

**Problem.** Product star averages hide customer heterogeneity. Can we predict **non-recommendation** for a skincare product given a reviewer's self-reported skin type and the product's brand, category, price and ingredient list? Can ingredients improve generalization to completely unseen products?

**Primary unit and label.** One *observed review row* (reviewer × product event); `y=1` if `is_recommended=0`, `y=0` if `is_recommended=1`. Do not equate negative review with clinical skin incompatibility. Exclude or explicitly analyze missing labels. Baselines must reflect that most labels may be positive.

**Dataset.** Kaggle's `nadyinky/sephora-products-and-skincare-reviews`: `product_info.csv` joined via `product_id` to `reviews_*.csv`. Audit exact schema, row counts, unique authors/products, join coverage, skin-type completeness, recommendation-label completeness, negative prevalence, ingredient availability and duplicates before committing to modeling. Source: https://www.kaggle.com/datasets/nadyinky/sephora-products-and-skincare-reviews

**Research questions.** RQ1: Does skin type improve on product/category information? RQ2: Do ingredient features add value beyond skin type and ordinary metadata? RQ3: Does that value persist for **new products** launched after the training period?

**Valid predictors.** Skin type; product price, brand, categories, standardized ingredients; for known-product setting only, training-derived historical product and product×skin-type rates. **Do not use** a review's own rating/text/title, its recommendation status, post-review helpfulness or snapshot catalog aggregates (`rating`, `reviews`, `loves_count`) as inputs.

**Evaluation protocols.** A: chronological train/validation/test split, then restrict known-product headline metrics to test products with training history; historical rates are constructed from training labels only. B: same dates as A, scoring only product families with no training reviews (new products launched after the training period), with 0 family overlap; compare only methods that can score new products (other models use clearly specified fallback). Build and freeze one manifest per protocol and share exact test-row IDs.

**Model progression.** M0 training global negative rate; M1 smoothed category and product×skin-type rates (known products only); M2 logistic regression using structured metadata; M3 LightGBM same features; M4 LightGBM + sparse ingredient indicators/TF-IDF. Ablate `metadata only` vs `+ skin type` vs `+ ingredients` vs `+ product history` vs `+ reviewer history`. Matrix factorization (reviewer × product, skin type × product) is the course recommender baseline on known products.

**Metrics.** PR-AUC on `y=1` (primary), ROC-AUC, Brier score + reliability plot, recall among top 10% predicted risk, subgroup metrics with denominators, confidence intervals for key comparisons (resample products for cold start). State class prevalence and compare with a constant baseline.

**Collaboration.** Data cleaning and EDA: Edith. Baselines: Hannah. Ingredients and shared evaluation code: Brianna. Advanced modeling: Arunima.

**Order of work.** Audit data, freeze splits, build history and ingredient features, run baselines, then compare models. Check deadlines on Gradescope.

**Submission.** `workbook.html` (fully executed, readable without running), `video_url.txt` (one accessible Google Drive MP4 or YouTube link), and later `responses.txt` for peer grading. Five 5-mark sections: task, data/EDA, modeling, evaluation, related work; 4 extra marks for peer grading. Avoid unnecessary chatbot/LLM, live deployment and unsupported clinical claims.
