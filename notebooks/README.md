# Notebooks

Run in pipeline order (see the main README): `data_cleaning` → `ingredient_features` → `eda` → `baselines_hannah` and `mf_baseline_hannah` → `advanced_modeling`. Each reads the shared Drive folder `CSE258/final` (mounted on Colab, or set `CSE258_BASE` elsewhere) and imports shared code from `src/`. The graded notebook, which runs all of these steps end to end from the raw files, is [`submission/final_workbook.ipynb`](../submission/final_workbook.ipynb).
