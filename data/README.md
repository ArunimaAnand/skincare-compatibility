# Data setup

**Current status:** dataset version 2 has been downloaded and extracted locally. The original archive is also available as a private GitHub Release asset. The data has not yet been audited or used for modeling. Cloning the repository does not download release assets.

## 1. Get the source files

Download `sephora-v2.zip` from the [dataset release](https://github.com/ArunimaAnand/skincare-compatibility/releases/tag/data-sephora-v2), or obtain version 2 from the [original Kaggle source](https://www.kaggle.com/datasets/nadyinky/sephora-products-and-skincare-reviews). Extract it locally. Keep the original filenames and contents.

Source attribution: Nadya (`nadyinky`), *Sephora Products and Skincare Reviews*, version 2, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The archive and extracted CSVs are unchanged. Source, file sizes and SHA-256 hashes are recorded in [the dataset manifest](../docs/dataset_manifest.json).

Place `product_info.csv` and **all** `reviews_*.csv` files directly in `data/raw/` inside your local repository. Avoid an extra nested archive folder. The expected names come from the project plan; confirm the actual files and schema during the audit.

```text
data/
├── README.md       # Tracked setup guide
├── raw/            # Original product_info.csv and reviews_*.csv files
├── processed/      # Future cleaned review-level feature tables
└── splits/         # Future fixed row-level split manifests
```

Create these folders if they do not exist after cloning. On Arunima's machine, the repository is in `Documents/Codex/skincare-compatibility-cse258/`.

## 2. Keep team inputs consistent

Edith owns ingestion, cleaning and EDA under the agreed plan. Before analysis, record the source URL, dataset version or download date, exact filenames, sizes and SHA-256 checksums in a small tracked document under `docs/`. The initial record is available in `docs/dataset_manifest.json`; update it deliberately if the team changes versions.

Each teammate should obtain the same source version and compare checksums. Commit the future cleaning and split-generation code plus its seed, cutoff and input-version configuration so the team can reproduce identical row IDs and split manifests. If the team exchanges processed files and manifests through a restricted shared folder, agree on that location separately and respect the dataset's redistribution terms. The private GitHub dataset release is the shared location for the original archive. Processed outputs and manifests are not available yet.

The current `.gitignore` keeps everything in `data/` except this README out of Git, including raw CSVs, processed tables and manifests. It also excludes Kaggle credentials and local results. Keep these exclusions in place; do not force-add dataset files. Git history contains code, documentation and the small dataset manifest. The original data is shared separately as a Release asset and extracted locally.

## 3. Audit before modeling

The data audit is future work; `src.audit_data` is not implemented yet. Do not run the audit command mentioned in the supplied planning documents until that module is added.

Edith's first implementation should verify:

- Actual headers, row counts, unique product/reviewer counts, join coverage and ingredient availability
- Missing labels and skin types, duplicates, date parsing and the skincare category filter
- Explicit label mapping: `y_negative = 1` for `is_recommended = 0`, and `0` for `is_recommended = 1`; missing or invalid values stay unknown
- Stable unique `row_id` values and documented exclusions

Preserve the original files. Write cleaned outputs to `data/processed/` and a reviewed aggregate audit summary and data dictionary under `docs/`.

## 4. Agree on and freeze evaluation splits

Arunima reviews the protocols; Edith implements deterministic manifests in `data/splits/`.

- **Protocol A:** chronological train/validation/test partitions; known-product headline test rows must have product history in training
- **Protocol B:** split entire product IDs, with no product overlap across train, validation and test

The plans propose approximately 70/15/15 fractions, subject to the audit and team agreement. Save the actual cutoffs, seed and row assignments. All models use the same manifest for a given protocol. Reproduce or share the exact manifests; do not let each teammate generate a different split.

After the audit and split review, Hannah builds the baselines, Brianna builds ingredient features and shared evaluation, and Arunima builds LightGBM and matched ablations. Fit transforms and historical rates using training data only, and keep test data out of model selection.
