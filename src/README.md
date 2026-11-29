# Source code

| Module | Used by |
| --- | --- |
| `ingredients.py` | ingredient parsing and TF-IDF features (data cleaning, ingredient notebook) |
| `evaluation.py`, `evaluation_plots.py`, `ingredient_plots.py` | shared scoring and plots for every model |
| `mf_baseline.py` | matrix factorization baseline |
| `modeling_data.py` | loads the frozen splits; builds history, reviewer-history and feature matrices |
| `advanced_modeling.py`, `modeling_experiments.py` | LightGBM validation search and final refit |
| `modeling_evaluation.py`, `modeling_followup.py`, `modeling_diagnostics.py` | test report, follow-up metrics and diagnostics |
| `baseline_comparison.py` | reads the baseline results and picks the strongest baseline on validation |
| `modeling_study.py`, `modeling_study_report.py`, `ingredient_similarity.py` | exploratory development studies (validation only) |
