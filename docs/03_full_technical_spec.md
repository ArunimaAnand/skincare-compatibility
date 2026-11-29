# FULL TECHNICAL SPECIFICATION — research, data, models, tests, evaluation and delivery

> Project plan, written before implementation. Everything below is now implemented: the README has the pipeline, owners and results, and [advanced_modeling.md](advanced_modeling.md) has the full tables. Where this plan and the code differ, the code and its documentation are current.

## Evaluation architecture

```mermaid
flowchart LR
    A["Clean review table<br/>Stable row_id + explicit labels"] --> B["A · Chronological split<br/>Known-product test subset"]
    A --> C["B · New products, by time<br/>No family overlap"]
    B --> D["Fit within protocol A<br/>Train-only transforms"]
    C --> E["Fit within protocol B<br/>Train-only transforms"]
    D --> F["Validation selection<br/>Then fixed test evaluation"]
    E --> G["Validation selection<br/>Then fixed test evaluation"]
    F --> H["Report A and B separately<br/>AP + calibration + uncertainty"]
    G --> H
    classDef default fill:#F9EFF2,stroke:#BE99A5,color:#49343D,stroke-width:1px;
    linkStyle default stroke:#BE99A5,stroke-width:1.5px;
```

*Implemented. Results: README and [advanced_modeling.md](advanced_modeling.md).*

This document expands the short plan. Assignment source: the course's Assignment 2 brief (not stored in this repository). Last updated 2026-11-29. Follow Gradescope for exact deadlines and the dataset audit for empirical facts.

## 1. Scientific statement

**Problem:** High aggregate star ratings can conceal variation in recommendations across reviewer subgroups. Predict the probability that a reviewer self-identifying with a particular skin type will not recommend a skincare product using pre-review product characteristics and valid historical information.

**Observation:** one review event. Multiple reviews from the same author or product may be correlated; do not state they are independent. Use a stable `row_id` generated from raw-file identity and row number or another collision-free approach; audit duplicate events separately.

**Primary label:** `negative_recommendation=1` when raw `is_recommended` explicitly encodes false/0, and `0` when true/1. Rows with null/unparseable values have unknown labels. Never infer missing labels from rating or text. Consider reporting 1–2-star dissatisfaction only as a secondary *separate* target.

**Research questions / estimands:**

- RQ1 — Does adding self-reported skin type improve held-out PR-AUC vs identical model without it?
- RQ2 — Does adding ingredients improve held-out PR-AUC vs identical model with basic metadata and skin type?
- RQ3 — On products completely absent from model training, does the ingredient model retain/improve ranking and calibration quality?

Metrics describe performance **among people who wrote observed reviews**. Neither a recommendation flag nor an ingredient coefficient proves skin compatibility or ingredient causality. The dataset is an observational snapshot, with reviewer selection bias and possible formulation changes over time.

## 2. Dataset and schema validation

Source: https://www.kaggle.com/datasets/nadyinky/sephora-products-and-skincare-reviews. A public repo documenting this dataset's schema: https://github.com/nadyanvl/sephora-products-recommender-system. Use **real CSV headers** as the source of truth.

Anticipated review columns: `author_id`, `product_id`, `skin_type`, `is_recommended`, `rating`, `review_text`, `review_title`, `submission_time`. Anticipated product columns: `product_id`, `brand_name`, `price_usd`, `primary_category`, `secondary_category`, `tertiary_category`, `ingredients`. Fields may be absent, malformed, named differently, or missing; audit rather than assume.

**Initial QC report must include:** raw file list/bytes and row counts; review duplicate count; exact labels and nulls; negative prevalence overall/by skin type; skin type values and missingness; unique reviewer/product IDs; join success rate; missing ingredient rate overall and by category; distribution of reviews per product; time range and parseability; category taxonomy and skincare-filter coverage; top 20 ingredient token frequencies after tentative parsing; whether negative class is present in all main subgroups. Make plots for label imbalance, review-count long tail, category×skin type, and missingness.

**Cleaning contract:** retain row IDs; treat unknown skin types either as a distinct group or as exclusion for primary subgroup analyses, documenting the choice; normalize case/whitespace and categories; numeric price parsing; choose strategy for duplicate author×product events after inspecting frequency; avoid imputing unknown labels. Match product IDs as strings if necessary to avoid accidental ID coercion. `product_info.csv` has only a catalog snapshot, not necessarily historical formula/price at review time.

## 3. Feature design (no leakage)

**Allowed:** product category, brand, numeric price, ingredient list as written in catalog, self-reported skin type; the reviewer's own history (author ID used only to look up that reviewer's earlier training reviews) and the MF baseline on known products; historical training-only aggregate rates.

**Banned for predicting the same review:** own rating, own text/title, own `is_recommended`, helpfulness, post-review feedback, catalog-wide `rating`/`reviews`/`loves_count` and similar full-snapshot popularity metrics. Historical aggregates (product, brand, category and reviewer rates) use *training labels from strictly earlier days only*, for training, validation and test rows alike, so every row is built the same way and nothing written on or after the review's day is used. On the product-family split, training rows also exclude their own family.

**Ingredients:** do not naïvely split every comma (e.g., embedded names/formulation sections). Begin by inspecting raw formatting and documenting simple parser behavior and parse failures. Baseline representation: `CountVectorizer`/`MultiLabelBinarizer` on normalized ingredient tokens or TF-IDF of cleaned ingredient strings, with vocabulary fitted on train only. Add ingredient missingness indicator. Avoid an unvalidated medical safety/irritation label dictionary. Preserve raw ingredient strings locally for traceability.

## 4. Two independent evaluation protocols

### A. Chronological, with training-history known products

Sort by parsed review submission time; create a prospective chronological train/validation/test partition (~70/15/15 by rows/time; choose actual cutoff timestamps). Primary known-product test subset requires each test product to have at least one training review; **also report the full chronological test coverage**. Snapshot product metadata may not be historical; disclose this limitation. For aggregate historical features, compute training-only aggregates (do not incorporate validation labels into testing) unless an explicit sequential-update simulation is scientifically justified and reproducible.

Potential risk: sorting all reviews may leave too few negative labels or known products in one interval. Do the audit before fixing proportions and report the decision.

### B. New-product cold start (by time)

Use the same dates as protocol A: train on the oldest 70% of reviews; validate and test on the next periods, scoring only **product families with no training reviews** (products launched after the training period). Families, not products, are the unit, so a mini never sits on the other side of its full size, and no training review is written after an evaluated one. Saved as `split_B.csv` (`row_id`, `split`, `family_in_train`) and `split_B_products.csv`. Reviewers may overlap across groups; the reviewer-history features (U) use only each reviewer's earlier training reviews. Learn ingredients and all other preprocessing from TRAIN products only. Cold-test has no product historical outcomes, so use global/category fallback for history-based methods and document coverage. Compare ingredient ablations across identical rows, fitting on same product groups.

**Critical:** don't compute category×skin type target means across all reviews then join; that is label leakage. Use training labels only.

**Implementation tests:** train/validation/test disjoint row sets, stable seeds, no product overlap in B, no test samples used in feature transforms, no label-derived values injected from validation/test.

## 5. Models and controlled comparisons

- **M0:** constant train-prevalence risk; a check that scores/calibration code works. Its PR-AUC corresponds to class prevalence (when all probabilities tie; check implementation behavior).
- **M1:** smoothed historical baseline: `p_hat=(n_negative + alpha * p0)/(n + alpha)` with p0 from training only; try category, product, skin type and product×skin type groupings as sample sizes permit. Validate alpha. For unseen products use a declared global/category fallback.
- **M2:** logistic regression, with one-hot categorical attributes, numeric price transformation/standardization and class imbalance treatment checked for calibration. Use no label leakage. An explicit `+skin_type` feature group ablation answers RQ1.
- **M3:** LightGBM with similar structured attributes, tuned over a small predeclared search grid; compare apples-to-apples with M2 where possible.
- **M4:** ingredient-enhanced version of a *matched* M3 (or matched sparse linear model), same splits and tuning budget. Compare model without ingredients vs with ingredients to answer RQ2 and RQ3.
- **Optional MF:** if `author_id` has enough repeated users and products to make factorization worthwhile, implement an **explicit observed-review recommendation** baseline; do not treat all unobserved user×item pairs as negative observations. A standard MF model needs learned latent vectors, so it cannot provide learned item scores for cold-start products; use transparent fallback. Not a blocking requirement.

**Hyperparameter tuning:** Validation only. Keep a small experiment registry (seed, protocol, feature groups, model family, params, validation PR-AUC). After selecting parameters, make exactly one frozen test evaluation for each predeclared comparison.

## 6. Evaluation function contract

`evaluate(y_true, y_prob, *, groups=None, row_ids=None, model_name, protocol, split)` returns a dict with:

- `n`, `positive_n`, `positive_rate`;
- PR-AUC (`average_precision_score`) primary; ROC-AUC if both classes present;
- Brier score (probability reliability) plus calibration plot;
- recall of actual dissatisfied examples inside the top 10% predicted risk group (ties and k policy documented);
- optional subgroup metrics by `skin_type` with sample size and negative count; suppress or flag unstable subgroups instead of creating false certainty;
- product-cluster bootstrap confidence intervals for important B-protocol differences; report number of independent test products.

Validate `0<=y_prob<=1`, no NaNs, same row IDs and label alignment across model tables. PR-AUC can be sensitive to prevalence, so report the positive-class rate per evaluation partition. Don't optimize test thresholds; select any classification threshold on validation only. Report comparisons with consistent scoring orientation (higher risk = more negative recommendations).

**Main result table:** rows = M0/M1/M2/M3/M4, columns = Protocol A vs B PR-AUC/ROC-AUC/Brier; plus per-skin type and key ablation deltas. Do not put placeholder numbers in a document without marking them hypothetical.

## 7. Collaboration interface and suggested APIs

Workstreams: data preparation (Edith), ingredient transformation and shared evaluation (Brianna), baseline training (Hannah), comparative modeling (Arunima). Each implementation should preserve stable row IDs and use the same agreed split manifest for a given protocol.

**Saved prediction format:** `row_id, y_true, y_prob, protocol, split_name, model_name` plus `skin_type`, `product_id` for diagnostics. One model per file is fine. Lock `row_id` uniqueness. Final notebook should present executed code/figures and not rely on graders re-running code.

**Pull requests:** one meaningful branch/PR per workstream, require one teammate to review key scientific assumptions, especially leakage. Run unit tests on synthetic CSVs. Use the versioned compressed source files in data/; never include private Kaggle keys.

## 8. Project-specific risks and mitigations

1. **Missingness or class imbalance:** audit true negative rate and coverage; consider weighted losses carefully and report calibration after weighting.
2. **Unbalanced reviews per product:** use smoothing and grouped uncertainty; compare across product popularity strata without making unfair conclusions.
3. **Leakage from product snapshot aggregates:** blacklist current popularity, catalog ratings and review counts.
4. **Sparse MF interactions:** optionalize MF and justify an alternate course baseline if weak user connectivity.
5. **Ingredient parser ambiguity:** version parser, audit parse failures, avoid claims about chemistry.
6. **Cold-start impossible for history-only baselines:** use documented fallback; compare ingredient models to feature-only baselines fairly.
7. **Dataset snapshot:** don't overstate that attributes were available at historical review timestamp. RQ3 is retrospective product holdout, not necessarily a genuine future product launch experiment.
8. **Group imbalance:** keep enough unique held-out products for useful uncertainty intervals; report sample sizes.
9. **Presentation/code mismatch:** link plots to notebook code cells and describe exact protocols.
10. **Time limit:** prioritize reproducibility, core two protocols, baselines, ingredient ablation, and narrative over a webapp or neural network.

## 9. GitHub repository and submission files

Use `README.md` as accessible project overview and `AGENTS.md` as instructions for coding agents. `.gitignore` excludes `data/raw`, `data/processed`, results large artifacts, `.venv`, caches, downloaded account exports and local `private_context/`. The six original source files are tracked as data/*.csv.gz. Apart from these versioned inputs, commit only code, small figures, summaries and supplied course materials.

**Assignment source requires:** `workbook.html` begins with `<!DOCTYPE html>` and opens in browser; `video_url.txt` contains one link to an accessible MP4 (Google Drive with anyone-with-link, or YouTube); later peer-grade using `responses.txt`. The video must be playable/downloadable; the assignment autograder checks download, >1MB and video/mp4 for Drive links. Presentation five sections: predictive task; EDA/collection/preprocessing; modeling; evaluation; related work. Rubric lists 5 marks each + 4 for peer grading = 29. Deadline tentatively Tue Week 10, final exact time on Gradescope. No ordinary late submissions.

## 10. Acceptance checklist for final submission

- [x] Audit summary included (counts and missingness from actual dataset).
- [x] Target polarity clear; all unknown labels handled explicitly.
- [x] Banned/leaky features demonstrably excluded from feature matrices.
- [x] Known-product and cold-start split files versioned reproducibly; zero family overlap in cold start.
- [x] Simple baseline and a course-relevant model implemented correctly.
- [x] LightGBM/ingredient experiment uses matched model family/data split.
- [x] Test results contain main metrics and subgroup/calibration diagnostics.
- [x] Methods, uncertainty and limitations stated without unsupported clinical claims.
- [ ] Clear related-work comparison and original contributions.
- [ ] Final executed notebook exported to HTML, checked starts with DOCTYPE and opens correctly.
- [ ] ~20-minute presentation has corresponding code/plots and accessible MP4 link.
- [ ] Gradescope exact deadline checked and separate peer-grade task completed later.
