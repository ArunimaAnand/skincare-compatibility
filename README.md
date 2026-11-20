# Beyond Star Ratings

**Skin-type-aware skincare dissatisfaction prediction · CSE 258 · Fall 2026**

Can skin type and ingredients help predict whether a reviewer will recommend a skincare product, including products unseen during training?

**Status — repository setup only.** The folders and planning documents are ready for team review. Data ingestion, models, tests and experiments are not implemented. No performance results are available.

## Proposed study

Use the [Sephora products and skincare reviews dataset](https://www.kaggle.com/datasets/nadyinky/sephora-products-and-skincare-reviews). Each observation is a review. The proposed target is `1` for an explicit non-recommendation and `0` for a recommendation; missing labels require a documented policy.

Compare metadata alone, metadata plus skin type, and metadata plus skin type and ingredients. Begin with constant/historical baselines and logistic regression; add LightGBM and ingredient ablations after the data audit and split review. This study concerns reported satisfaction, with no clinical or causal claims.

**1. Data and evaluation splits**

```mermaid
flowchart LR
    A[("Sephora data<br/>Product catalog + reviews")] --> B["Audit and join<br/>product_id · stable row_id<br/>Explicit recommendation labels"]
    B --> C["Protocol A · Known products<br/>Chronological train / val / test<br/>Test products have training history"]
    B --> D["Protocol B · Unseen products<br/>Group split by product_id<br/>Zero product overlap across splits"]

    classDef source fill:#DBEAFE,stroke:#2563EB,color:#172554,stroke-width:2px;
    classDef process fill:#EFF6FF,stroke:#60A5FA,color:#172554,stroke-width:2px;
    classDef protocol fill:#1E40AF,stroke:#1E3A8A,color:#FFFFFF,stroke-width:2px;
    class A source;
    class B process;
    class C,D protocol;
    linkStyle default stroke:#3B82F6,stroke-width:2px;
```

**2. Modeling and comparison — run independently for each protocol**

```mermaid
flowchart LR
    A["Train-only preprocessing<br/>Encode brand, category and skin type<br/>Transform price · fit ingredient vocabulary"] --> B["Matched feature ablations<br/>Metadata<br/>+ skin type<br/>+ ingredients"]
    B --> C["Model comparison<br/>Constant and historical baselines<br/>Logistic regression · LightGBM<br/>Select settings on validation"]
    C --> D["Held-out evaluation<br/>Average precision · ROC-AUC<br/>Brier score · calibration<br/>Subgroups · uncertainty"]

    classDef process fill:#EFF6FF,stroke:#60A5FA,color:#172554,stroke-width:2px;
    classDef features fill:#DBEAFE,stroke:#2563EB,color:#172554,stroke-width:2px;
    classDef model fill:#BFDBFE,stroke:#1D4ED8,color:#172554,stroke-width:2px;
    classDef output fill:#1E40AF,stroke:#1E3A8A,color:#FFFFFF,stroke-width:2px;
    class A process;
    class B features;
    class C model;
    class D output;
    linkStyle default stroke:#3B82F6,stroke-width:2px;
```

*Both diagrams describe planned work.* Predict the probability of non-recommendation (`y = 1`). Compare feature ablations within the same model family using identical evaluation rows. Report the two protocols separately; history-based baselines need a fallback for unseen products.

Review text, own ratings, helpfulness and catalog-wide outcome aggregates are excluded from predictors. Fit preprocessing and historical features using training data only, with out-of-fold or past-only encodings for training rows. Freeze modeling choices after validation and before test evaluation.

## Data setup

**Data is not included yet.** Download the Kaggle source files and place `product_info.csv` and all `reviews_*.csv` files in your local `data/raw/` folder. Git ignores the dataset, processed tables and split manifests. See the [data setup guide](data/README.md) for team versioning, audit responsibilities and the two split protocols. Modeling starts after the audit and split review.

## Repository map

| Path | Purpose |
| --- | --- |
| `docs/` | Supplied plans and proposed technical design |
| `src/` | Future data, feature, model and evaluation modules |
| `tests/` | Future synthetic tests for data contracts and leakage |
| `data/` | Local raw data, processed tables and split manifests; ignored by Git |
| `notebooks/` | Future EDA and experiment notebooks |
| `results/` | Local experiment outputs; ignored by Git |
| `presentation/` | Future slides and presentation outline |
| `submission/` | Future final deliverables |
| `source_materials/` | Original assignment brief, pending upload |

## Team

| Member | Planned ownership |
| --- | --- |
| Edith Gu | Data ingestion, cleaning, EDA and split implementation |
| Hannah Pham | Constant/historical baselines and logistic regression |
| Arunima Anand | Experimental design, LightGBM, ablations and integration |
| Brianna Nelson | Ingredient features, shared evaluation and related work |

Repository access is being set up for Hannah and Edith. Team ownership does not imply an invitation has been sent to every member.

## Start here

Read the [one-page plan](docs/01_one_page_plan.md), [implementation plan](docs/02_two_page_implementation_plan.md) and [technical specification](docs/03_full_technical_spec.md). Arunima's [implementation guide](docs/08_your_implementation_guide.md) covers later modeling work.

These are planning references. References inside them to starter scripts, passed tests, other documents or an assignment PDF do not mean those files or checks exist here. The original assignment brief and complete starter package have not been supplied to this repository. Confirm course requirements and deadlines against official sources before implementation.

Clone the repository, create a branch such as `edith/data-audit`, and make focused pull requests with a teammate review. See [CONTRIBUTING.md](CONTRIBUTING.md). No environment installation or training command is needed at this stage.

Next milestone is team agreement on scope and a real data audit, followed by a reviewed experiment contract. Dependencies and shared function interfaces will be added with the first implementation PR.
