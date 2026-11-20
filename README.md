# Beyond Star Ratings

**Predicting skincare non-recommendation · CSE 258 · Fall 2026**

Can skin type and ingredients explain why a reviewer does not recommend a product?

## Project status

- Initial repository structure is ready for group review
- Dataset v2 is available in [Releases](https://github.com/ArunimaAnand/skincare-compatibility/releases/tag/data-sephora-v2)
- Scope, responsibilities and technical choices are still being discussed
- Data audit, model implementation and experiments have not started

## Planned process

```mermaid
flowchart LR
    A["Data<br/>Catalog + reviews"] --> B["Prepare<br/>Audit + join"]
    B --> C["Split<br/>Known / unseen products"]
    C --> D["Model<br/>Baselines + feature ablations"]
    D --> E["Evaluate<br/>Metrics + final report"]
    classDef default fill:#EEF2F6,stroke:#71849A,color:#243447,stroke-width:1px;
    linkStyle default stroke:#71849A,stroke-width:1.5px;
```

1. **Prepare the data.** Join products and reviews, check missing values, and define valid labels
2. **Freeze two evaluations.** Chronological splits for known products; separate product groups for unseen products
3. **Compare models.** Baselines and logistic regression, followed by LightGBM with matched feature ablations
4. **Measure results.** Average precision, calibration and subgroup performance, reported separately for each protocol

**Target:** probability of non-recommendation. **Feature comparison:** metadata → add skin type → add ingredients. This is a study of reported satisfaction, without clinical or causal claims.

## Get started

- **Data:** download the versioned archive from Releases and follow the [data guide](data/README.md)
- **Scope:** read the [one-page plan](docs/01_one_page_plan.md)
- **Build order:** see the [implementation plan](docs/02_two_page_implementation_plan.md)
- **Technical design:** see the [specification](docs/03_full_technical_spec.md)
- **Contribute:** use a branch and a reviewed pull request — [workflow](CONTRIBUTING.md)

## Collaboration

This is a shared project skeleton. The plans describe options for group discussion; individual assignments, implementation choices and dates will be agreed together.

<details>
<summary>Repository layout and research safeguards</summary>

`docs/` holds the plans; `src/` and `tests/` are implementation placeholders. `data/` and `results/` hold ignored local files. `notebooks/`, `presentation/` and `submission/` are reserved for later deliverables.

Fit preprocessing on training data only. Exclude the review's own rating, text and post-review feedback from predictors. Select settings on validation, then evaluate on fixed test rows. Historical models need a fallback for unseen products.

The supplied plans describe future work. Referenced starter scripts, tests and the original assignment PDF are still pending. Confirm official submission requirements before preparing deliverables.

</details>
