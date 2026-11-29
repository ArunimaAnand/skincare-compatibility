# Beyond Star Ratings

### Why do highly rated skincare products still disappoint some reviewers?

A product's average rating combines experiences from many different people. A moisturizer that works well for one reviewer may disappoint another. This project asks whether **skin type and product ingredients help predict non-recommendation**, beyond basic information such as brand, category and price.

This is a CSE 258 group project. Data cleaning, EDA, ingredient features, baselines and the LightGBM ablations are implemented and tested; the pipeline below reproduces every result from the raw files.

## What we want to predict

Each observation is a reviewer–product review event. The proposed output is the probability that the reviewer does **not recommend** the product.

| Component | Proposed definition |
| --- | --- |
| Inputs | Self-reported skin type, brand, category, price and ingredients |
| Target | `1` for an explicit non-recommendation; `0` for a recommendation |
| Missing labels | Audit and document them; never assume a missing label means recommendation |
| Interpretation | Patterns in reported satisfaction, without clinical or causal claims |

A review's own rating, text and helpfulness would reveal information unavailable before the review. Those fields, along with catalog-wide rating and review-count aggregates, will be excluded from predictors.

## Research questions

1. **Does skin type help?** Compare product metadata alone with the same model including skin type
2. **Do ingredients help?** Add ingredient features while holding the model family and evaluation rows fixed
3. **Does the approach work for new products?** Test on product families launched after the training period

```mermaid
flowchart LR
    A["Product metadata<br/>Brand · category · price"] --> B["Add skin type<br/>Does reviewer context help?"]
    B --> C["Add ingredients<br/>Does formulation information help?"]
    C --> D["Compare predictions<br/>Known and new products"]
    classDef default fill:#F9EFF2,stroke:#BE99A5,color:#49343D,stroke-width:1px;
    linkStyle default stroke:#BE99A5,stroke-width:1.5px;
```

## Study design

The data audit is done, and there are two separate evaluation protocols. **Known-product evaluation** uses chronological splits and evaluates products with training history. **New-product evaluation** uses the same dates and scores product families with no training reviews, i.e. products launched after the training period. Both protocols train only on reviews written before everything they are scored on.

```mermaid
flowchart LR
    A["Catalog + reviews"] --> B["Audit and join<br/>Labels · missingness · duplicates"]
    B --> C["Freeze splits<br/>Known / new products, by time"]
    C --> D["Fit and compare<br/>Baselines + feature ablations"]
    D --> E["Evaluate separately<br/>Accuracy of probabilities + ranking"]
    classDef default fill:#F9EFF2,stroke:#BE99A5,color:#49343D,stroke-width:1px;
    linkStyle default stroke:#BE99A5,stroke-width:1.5px;
```

- **Baselines.** Start with constant and smoothed historical rates, then logistic regression
- **Extensions.** Compare LightGBM and ingredient features through matched ablations; final choices depend on the audit
- **Evaluation.** Prioritize average precision for non-recommendation, alongside ROC-AUC, Brier score, calibration and skin-type subgroup results
- **Fair comparison.** Fit transformations using training data only, select settings using validation, and evaluate all comparable models on identical test rows

History features for new products fall back to category-level rates. The study is limited to people who wrote reviews, and product metadata is a catalog snapshot. Any results will need to acknowledge these limitations.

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

Run in this order. Notebooks read and write the shared `CSE258` folder (`CSE258_BASE`); generated data and predictions stay out of Git.

| Step | Owner | Code | Produces |
| --- | --- | --- | --- |
| 1. Clean data, splits, history features | Edith | [`notebooks/data_cleaning.ipynb`](notebooks/data_cleaning.ipynb), [data dictionary](notebooks/DATA_DICTIONARY.md) | `data/clean/`: reviews, products, Split A/B, `features_A/B` |
| 2. Ingredient features | Brianna | [`notebooks/ingredient_features.ipynb`](notebooks/ingredient_features.ipynb), `src/ingredients.py` | `results/ingredients_protocolA/B.csv` |
| 3. EDA | Edith | [`notebooks/eda.ipynb`](notebooks/eda.ipynb) | figures and key numbers |
| 4. Baselines (M0, M1, logistic regression, MF) | Hannah | [`notebooks/baselines_hannah.ipynb`](notebooks/baselines_hannah.ipynb), [`notebooks/mf_baseline_hannah.ipynb`](notebooks/mf_baseline_hannah.ipynb), `src/mf_baseline.py` | `results/baselines_results.csv`, baseline predictions |
| 5. LightGBM ablations and evaluation | Arunima | [`notebooks/advanced_modeling.ipynb`](notebooks/advanced_modeling.ipynb), `src/modeling_*.py`, [docs](docs/advanced_modeling.md) | validation choices, test predictions, report |

Shared code: `src/evaluation.py` and `src/evaluation_plots.py` (Brianna) score and plot every model the same way. History and reviewer features use only training reviews from strictly earlier days, for every row. Settings are chosen on validation only.

Tests: `python -m pytest -q` from the repository root.

| Location | Purpose |
| --- | --- |
| [One-page plan](docs/01_one_page_plan.md) | Problem and research questions |
| [Implementation plan](docs/02_two_page_implementation_plan.md) | Build sequence |
| [Technical specification](docs/03_full_technical_spec.md) | Data contracts, evaluation design and leakage rules |
| `presentation/` · `submission/` | Course deliverables |

Use focused branches and reviewed pull requests; see [CONTRIBUTING.md](CONTRIBUTING.md).
