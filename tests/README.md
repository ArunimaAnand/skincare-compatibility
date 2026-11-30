# Tests

Run `python -m pytest -q` from the repository root. The tests use small synthetic data and cover leakage rules (history and reviewer features use only earlier reviews), split and join checks, aligned predictions, evaluation, the MF gradient and the baseline comparison.

GitHub Actions runs the same command on every push to `main` and on every pull request (`.github/workflows/tests.yml`), with the versions pinned in `requirements-modeling.txt`.
