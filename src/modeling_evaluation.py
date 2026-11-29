"""Check saved predictions and make the final comparison tables and figures."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.modeling_data import load_split
from src.modeling_experiments import (FEATURE_SETS, align_predictions, family_bootstrap,
                                      selected_feature_set)
from src.evaluation import evaluate
from src.evaluation_plots import plot_calibration, plot_pr_auc_by_skin_type


# Each pair isolates one addition, or compares LightGBM with Hannah's strongest baselines
PAIRS = {"A": [("LGBM_PS", "LGBM_P"), ("LGBM_PSH", "LGBM_PS"), ("LGBM_PSU", "LGBM_PS"),
               ("LGBM_PSHU", "LGBM_PSH"), ("LGBM_PSHI", "LGBM_PSH"), ("LGBM_PSI", "LGBM_PS"),
               ("LGBM_PSHU", "M1_hist"), ("LGBM_PSHU", "LR_base")],
         "B": [("LGBM_PS", "LGBM_P"), ("LGBM_PSH", "LGBM_PS"), ("LGBM_PSU", "LGBM_PS"),
               ("LGBM_PSHU", "LGBM_PSH"), ("LGBM_PSHI", "LGBM_PSH"), ("LGBM_PSI", "LGBM_PS"),
               ("LGBM_PSU", "LR_base"), ("LGBM_PSHU", "LR_base")]}


def make_report(base, runs, repeats=300, output=None, choices=None):
    runs = Path(runs)
    choices = Path(choices) if choices else Path(base) / "validation"
    output = Path(output) if output else runs / "report"
    if output.exists():
        raise FileExistsError(f"Use a new output directory: {output}")
    figure_dir = output / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    metric_rows, comparisons = [], []
    for protocol in ("A", "B"):
        data = load_split(base, protocol)
        truth = pd.DataFrame({"row_id": data.test["row_id"].to_numpy(),
                              "y_true": data.test["y_negative"].to_numpy(dtype=int),
                              "y_prob": 0.5})
        predictions = {}
        for features in FEATURE_SETS:
            name = f"LGBM_{features}"
            path = runs / f"pred_{name}_{protocol}.csv"
            pred = pd.read_csv(path)
            align_predictions(truth, pred)
            predictions[name] = pred
        baseline = "M1_hist" if protocol == "A" else "LR_base"
        baseline_names = ["M0_global", "M1_hist", "LR_base", "LR_ingr"]
        if protocol == "A":
            baseline_names += ["MF_author", "MF_skin"]
        for name in baseline_names:
            path = Path(base) / "results" / f"pred_{name}_{protocol}.csv"
            if not path.exists():
                if name == baseline:
                    raise FileNotFoundError(path)
                continue
            pred = pd.read_csv(path)
            if not pred["model"].eq(name).all() or not pred["protocol"].eq(protocol).all() or not pred["split"].eq("test").all():
                raise ValueError(f"Prediction metadata mismatch: {path}")
            align_predictions(truth, pred)
            predictions[name] = pred

        scored = {}
        for name, pred in predictions.items():
            pair = align_predictions(truth, pred)
            result = evaluate(pair["y_true_left"], pair["y_prob_right"],
                              groups=data.test["skin_type_clean"],
                              model_name=name, protocol=protocol, split="test")
            metric_rows.append({k: result[k] for k in
                                ("model", "protocol", "split", "n", "dissatisfied_rate",
                                 "pr_auc", "roc_auc", "brier")})
            scored[name] = result

        pairs = PAIRS[protocol]
        group_col = "product_id" if protocol == "A" else "product_family_id"
        group_by_row = pd.Series(data.test[group_col].to_numpy(),
                                 index=data.test["row_id"].to_numpy())
        for left, right in pairs:
            pair = align_predictions(predictions[left], predictions[right])
            boot = family_bootstrap(pair, group_by_row, repeats=repeats)
            low, high = boot["interval_95"]
            comparisons.append({"protocol": protocol, "left": left, "right": right,
                                "cluster": group_col, "n_clusters": boot["n_families"],
                                "delta_ap": boot["delta_ap"], "ci_low": low, "ci_high": high,
                                "significant": bool(low > 0 or high < 0)})

        best = "LGBM_" + selected_feature_set(choices, protocol)
        chosen = {baseline: predictions[baseline], best: predictions[best]}
        fig = plot_calibration({name: (p["y_true"], p["y_prob"])
                                for name, p in chosen.items()},
                               save=figure_dir / f"calibration_{protocol}.png")
        plt.close(fig)
        fig = plot_pr_auc_by_skin_type([scored[baseline], scored[best]],
                                       save=figure_dir / f"skin_type_{protocol}.png")
        plt.close(fig)

    metrics = pd.DataFrame(metric_rows)
    deltas = pd.DataFrame(comparisons)
    metrics.to_csv(output / "test_metrics.csv", index=False)
    deltas.to_csv(output / "cluster_bootstrap.csv", index=False)
    return metrics, deltas


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=300)
    parser.add_argument("--choices", type=Path, help="validation JSON folder (default BASE/validation)")
    parser.add_argument("--output", type=Path, help="new report folder (default RUNS/report)")
    args = parser.parse_args()
    metrics, deltas = make_report(args.base, args.runs, args.repeats, args.output, args.choices)
    print(metrics.to_string(index=False))
    print(deltas.to_string(index=False))
