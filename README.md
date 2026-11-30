# Beyond Star Ratings

### Why do highly rated skincare products still disappoint some reviewers?

A product's average rating combines experiences from many different people. A moisturizer that works well for one reviewer may disappoint another. This project asks what predicts **non-recommendation**: product information (brand, category, price), the reviewer's skin type, the product's ingredients, the product's track record, and the reviewer's own history.

This is a CSE 258 group project. Data cleaning, EDA, ingredient features, baselines and the LightGBM ablations are implemented and tested, and the pipeline below reproduces every result from the raw files. **The graded notebook is [`submission/final_workbook.ipynb`](submission/final_workbook.ipynb)** (executed end to end, with `workbook.html` as its readable export); the slides are in [`presentation/`](presentation/). **Main finding:** the reviewer's own past reviews and the product's track record carry most of the signal; skin type and ingredients add little.

## What we predict

Each observation is a reviewer–product review event. The output is the probability that the reviewer does **not recommend** the product.

| Component | Definition |
| --- | --- |
| Inputs | Brand, category, price and catalog flags; self-reported skin type; ingredients; product, brand and category history; the reviewer's history |
| Target | `1` for an explicit non-recommendation; `0` for a recommendation |
| Missing labels | Rows without an explicit label are dropped; a missing label is never treated as a recommendation |
| Interpretation | Patterns in reported satisfaction, without clinical or causal claims |

A review's own rating, text and helpfulness would reveal information unavailable before the review. Those fields, along with catalog-wide rating and review-count aggregates, are excluded from predictors. History features count only training reviews from strictly earlier days.

## Research questions

1. **Does skin type help?** Compare product metadata alone with the same model including skin type
2. **Do ingredients help?** Add ingredient features while holding the model family and evaluation rows fixed
3. **Do history features help?** Add the product's track record (H) and the reviewer's own past reviews (U)
4. **Does the approach work for new products?** Test on product families launched after the training period

```mermaid
flowchart LR
    A["P · Product metadata<br/>Brand · category · price"] --> B["S · Skin type<br/>Reviewer context"]
    B --> C["I · Ingredients<br/>Formulation"]
    B --> D["H · Product history<br/>Earlier reviews of the product, brand, category"]
    B --> E["U · Reviewer history<br/>The reviewer's earlier reviews"]
    C --> F["Compare on validation<br/>Known and new products"]
    D --> F
    E --> F
    classDef default fill:#F9EFF2,stroke:#BE99A5,color:#49343D,stroke-width:1px;
    linkStyle default stroke:#BE99A5,stroke-width:1.5px;
```

## Study design

There are two evaluation protocols, both chronological (training before 2021-10-03, validation until 2022-06-24, then test). **Known-product evaluation** uses chronological splits and evaluates products with training history. **New-product evaluation** uses the same dates and scores product families with no training reviews, i.e. products launched after the training period. Both protocols train only on reviews written before everything they are scored on.

```mermaid
flowchart LR
    A["Catalog + reviews"] --> B["Audit and join<br/>Labels · missingness · duplicates"]
    B --> C["Freeze splits<br/>Known / new products, by time"]
    C --> D["Fit and compare<br/>Baselines + feature ablations"]
    D --> E["Evaluate separately<br/>Accuracy of probabilities + ranking"]
    classDef default fill:#F9EFF2,stroke:#BE99A5,color:#49343D,stroke-width:1px;
    linkStyle default stroke:#BE99A5,stroke-width:1.5px;
```

- **Baselines.** Training non-recommend rate (M0), best single smoothed history rate (M1), logistic regression with and without ingredients, and matrix factorization (reviewer × product and skin type × product, Split A only)
- **Models.** LightGBM on seven feature sets: P, PS, PSH, PSHI, PSI, PSU, PSHU. A CatBoost study (validation only) gave no gain
- **Evaluation.** Average precision for non-recommendation is primary, alongside ROC-AUC, Brier score, calibration, top-10% precision and skin-type subgroups. Differences use paired bootstraps that resample products (A) or families (B)
- **Fair comparison.** Transformations are fit on training data only, settings are chosen on validation only, and all models are scored on identical test rows

## Results

Test average precision (base rates: 0.187 on Split A, 0.101 on Split B). Every choice was made on validation.

| Model | Split A (known products) | Split B (new products) |
| --- | --- | --- |
| M0 (training rate) | 0.187 | 0.101 |
| Logistic regression (LR_base) | 0.260 | 0.126 |
| Matrix factorization (reviewer × product) | 0.261 | n/a |
| LightGBM PSH (product history) | 0.272 | 0.138 |
| **LightGBM PSHU (selected)** | **0.295** | **0.182** |

- PSHU beats every baseline significantly on both splits (Split A: +0.035 over logistic regression; Split B: +0.056)
- Reviewer history is the largest gain, and it comes from returning reviewers
- Skin type adds nothing significant; ingredients help known products only when product history is absent, and add nothing for new products
- The "Community Favorite" highlight is excluded: Sephora awards it from community reception after launch, so it would leak later reviews
- A CatBoost study (validation only, Section 4.9 of the workbook) did not beat LightGBM on either split, so the booster is not the bottleneck
- Logistic regression with ingredients is unstable on Split B: its validation choice between C = 0.01 and C = 1.0 is within 0.001 AP, and the submitted run picks C = 1.0 (test AP 0.123). Other machines can pick C = 0.01 (test AP 0.130). Apart from this and the validation-only CatBoost study, every result reproduces exactly across machines

Full tables: [docs/advanced_modeling.md](docs/advanced_modeling.md). New products fall back to category-level history. The study is limited to people who wrote reviews, product metadata is a catalog snapshot, and no clinical or causal claim is made.

## Dataset

The six original files are stored in [`data/`](data/) as **compressed CSVs (`.csv.gz`)**. Compression preserves their contents and keeps each file below GitHub's file limit. Clone the repository to get them together, or open an individual file on GitHub and download it.

| Files | Contents |
| --- | --- |
| `product_info.csv.gz` | Product catalog, including metadata and ingredients |
| Five `reviews_*.csv.gz` files | Review records; use all five partitions |

Pandas reads these files directly without manual extraction:

```python
import pandas as pd
products = pd.read_csv("data/product_info.csv.gz")
```

The `.gz` files can also be decompressed locally to ordinary CSVs. Keep generated tables, split files and model outputs out of Git.

**Source:** [Sephora Products and Skincare Reviews](https://www.kaggle.com/datasets/nadyinky/sephora-products-and-skincare-reviews), version 2, by Nadya (`nadyinky`). Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The CSV contents are unchanged; only compression was added. [File checksums and provenance](docs/dataset_manifest.json) are recorded for reproducibility.

## Pipeline and structure

Run in this order. Notebooks read and write the shared Google Drive folder `CSE258/final` (layout below; set `CSE258_BASE` to it when running outside Colab). Generated data and predictions stay out of Git.

| Step | Owner | Code | Produces |
| --- | --- | --- | --- |
| 1. Clean data, splits, history features | Edith | [`notebooks/data_cleaning.ipynb`](notebooks/data_cleaning.ipynb), [data dictionary](notebooks/DATA_DICTIONARY.md) | `data/clean/`: reviews, products, Split A/B, `features_A/B` |
| 2. Ingredient features | Brianna | [`notebooks/ingredient_features.ipynb`](notebooks/ingredient_features.ipynb), `src/ingredients.py` | `results/ingredients_protocolA/B.csv` |
| 3. EDA | Edith | [`notebooks/eda.ipynb`](notebooks/eda.ipynb) | figures and key numbers |
| 4. Baselines (M0, M1, logistic regression, MF) | Hannah | [`notebooks/baselines_hannah.ipynb`](notebooks/baselines_hannah.ipynb), [`notebooks/mf_baseline_hannah.ipynb`](notebooks/mf_baseline_hannah.ipynb), `src/mf_baseline.py` | `results/baselines_results.csv`, baseline predictions |
| 5. LightGBM ablations and evaluation | Arunima | [`notebooks/advanced_modeling.ipynb`](notebooks/advanced_modeling.ipynb), `src/modeling_*.py`, [docs](docs/advanced_modeling.md) | validation choices, test predictions, report |
| 6. Final workbook (everything above in one run) | Hannah (with the team) | [`submission/final_workbook.ipynb`](submission/final_workbook.ipynb) | the graded notebook and `workbook.html` |

Shared code: `src/evaluation.py` and `src/evaluation_plots.py` (Brianna) score and plot every model the same way. History and reviewer features use only training reviews from strictly earlier days, for every row. Settings are chosen on validation only.

Tests: `python -m pytest -q` from the repository root.

| Location | Purpose |
| --- | --- |
| [One-page plan](docs/01_one_page_plan.md) | Problem and research questions (original plan) |
| [Implementation plan](docs/02_two_page_implementation_plan.md) | Build sequence (original plan) |
| [Technical specification](docs/03_full_technical_spec.md) | Data contracts, evaluation design and leakage rules |
| [`submission/`](submission/) | Graded notebook (`final_workbook.ipynb`, `workbook.html`) |
| [`presentation/`](presentation/) | Final slides |

Use focused branches and reviewed pull requests; see [CONTRIBUTING.md](CONTRIBUTING.md).

## Shared Google Drive folder

Generated data and results live in the team Drive folder `CSE258`, not in Git:

| Folder | Contents |
| --- | --- |
| `Submission/` | The submitted notebook and its HTML export |
| `final/` | Outputs of the final run, laid out as `CSE258_BASE` expects: `data/clean/`, `results/` (baselines), `validation/`, `candidate_final/` (LightGBM predictions and `report/`), `followup/`, `development_study/` (CatBoost summaries), `figures/`. The code is this repository |
| `data/` | The six raw `.csv.gz` files (the same files as `data/` here) |
| `Presentation/` | Final slides |
| `Archive/` | Earlier drafts and results from before the Community Favorite fix, kept for reference |
