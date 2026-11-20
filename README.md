# Beyond Star Ratings

**Skin-type-aware skincare dissatisfaction prediction · CSE 258 · Fall 2026**

Can skin type and ingredients help predict whether a reviewer will recommend a skincare product, including products unseen during training?

**Status — repository setup only.** The folders and planning documents are ready for team review. Data ingestion, models, tests and experiments are not implemented. No performance results are available.

## Proposed study

Use the [Sephora products and skincare reviews dataset](https://www.kaggle.com/datasets/nadyinky/sephora-products-and-skincare-reviews). Each observation is a review. The proposed target is `1` for an explicit non-recommendation and `0` for a recommendation; missing labels require a documented policy.

Compare metadata alone, metadata plus skin type, and metadata plus skin type and ingredients. Begin with constant/historical baselines and logistic regression; add LightGBM and ingredient ablations after the data audit and split review. This study concerns reported satisfaction, with no clinical or causal claims.

```mermaid
flowchart TD
    A[Product catalog and reviews] --> B[Audit, clean and join]
    B --> C[Freeze split manifests]
    C --> D[Chronological known products]
    C --> E[Entirely unseen products]
    D --> F[Train-only feature processing]
    E --> F
    F --> G[Baselines and matched feature ablations]
    G --> H[Evaluate each protocol separately]
```

*The diagram describes the planned pipeline.* Primary evaluation will use average precision for non-recommendation, with calibration, subgroup checks and uncertainty. Review text, own ratings, helpfulness and catalog-wide outcome aggregates are excluded from predictors. Fit preprocessing on training data and select settings using validation only.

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
