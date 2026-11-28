"""Compare models trained with consistent history features against the originals and baselines.

Reads saved predictions only, so no model is refit. Writes three tables to
candidate_final_v2/ and refuses to overwrite them:
  history_fix_diagnostic.csv  how well each history rate separates labels on train vs val rows
  history_fix_metrics.csv     test metrics for the fixed models, originals and baselines
  history_fix_bootstrap.csv   paired cluster-bootstrap AP differences
"""

import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import roc_auc_score

from src.evaluation import evaluate
from src.modeling_data import load_split
from src.modeling_experiments import align_predictions, family_bootstrap

PAIRS = {
    "A": [("LGBM_PSH_v2", "LGBM_PSH"), ("LGBM_PSH_v2", "M1_hist"), ("LGBM_PSH_v2", "LR_base"),
          ("LGBM_PSH_v2", "LGBM_PSI"), ("LGBM_PSH_v2", "LGBM_PS"), ("LGBM_PSHI_v2", "LGBM_PSH_v2")],
    "B": [("LGBM_PSH_v2", "LGBM_PSH"), ("LGBM_PSH_v2", "LGBM_PS"), ("LGBM_PSH_v2", "LR_base"),
          ("LGBM_PSHI_v2", "LGBM_PSH_v2")],
}
MODELS = ["LGBM_PS", "LGBM_PSI", "LGBM_PSH", "LGBM_PSHI", "LGBM_PSH_v2", "LGBM_PSHI_v2",
          "M0_global", "M1_hist", "LR_base", "LR_ingr", "MF_author", "MF_skin"]


def _prediction(base, name, protocol):
    """Fixed runs live in candidate_final_v2, original LightGBM in candidate_final, baselines in results."""
    for folder in ("candidate_final_v2", "candidate_final", "results"):
        path = base / folder / f"pred_{name}_{protocol}.csv"
        if path.exists():
            return pd.read_csv(path)
    return None


def history_fix_report(base, repeats=500):
    base = Path(base)
    out = base / "candidate_final_v2"
    targets = [out / f for f in ("history_fix_diagnostic.csv", "history_fix_metrics.csv",
                                 "history_fix_bootstrap.csv")]
    if any(t.exists() for t in targets):
        raise FileExistsError("history-fix tables already exist; remove them deliberately to rebuild")
    diagnostic, metrics, deltas = [], [], []
    for protocol in ("A", "B"):
        modes = {m: load_split(base, protocol, history_mode=m) for m in ("original", "consistent")}
        for mode, data in modes.items():
            for column in ("hist_prod_skin", "hist_brand"):
                diagnostic.append({"protocol": protocol, "history_mode": mode, "feature": column,
                                   "train_auc": roc_auc_score(data.train.y_negative, data.train[column]),
                                   "val_auc": roc_auc_score(data.val.y_negative, data.val[column])})
        data = modes["original"]          # validation/test rows are identical in both modes
        truth = pd.DataFrame({"row_id": data.test.row_id.to_numpy(),
                              "y_true": data.test.y_negative.to_numpy(dtype=int), "y_prob": 0.5})
        preds = {}
        for name in MODELS:
            pred = _prediction(base, name, protocol)
            if pred is None:
                continue
            pair = align_predictions(truth, pred)
            preds[name] = pred
            r = evaluate(pair.y_true_left, pair.y_prob_right, model_name=name, protocol=protocol)
            metrics.append({k: r[k] for k in ("model", "protocol", "n", "dissatisfied_rate",
                                              "pr_auc", "roc_auc", "brier")})
        cluster = "product_id" if protocol == "A" else "product_family_id"
        groups = pd.Series(data.test[cluster].to_numpy(), index=data.test.row_id.to_numpy())
        for left, right in PAIRS[protocol]:
            if left not in preds or right not in preds:
                continue
            b = family_bootstrap(align_predictions(preds[left], preds[right]), groups, repeats=repeats)
            low, high = b["interval_95"]
            deltas.append({"protocol": protocol, "left": left, "right": right, "cluster": cluster,
                           "n_clusters": b["n_families"], "delta_ap": b["delta_ap"],
                           "ci_low": low, "ci_high": high, "significant": low > 0 or high < 0})
    tables = [pd.DataFrame(diagnostic), pd.DataFrame(metrics), pd.DataFrame(deltas)]
    for table, target in zip(tables, targets):
        table.to_csv(target, index=False)
    return tables


def validation_choices(base):
    """Validation results behind the fixed runs (chosen before test was scored)."""
    rows = []
    for path in sorted((Path(base) / "validation_v2").glob("*_v2.json")):
        run = json.loads(path.read_text())
        s = run["selected"]
        rows.append({"protocol": run["protocol"], "features": run["features"] + "_v2",
                     "history_mode": run["history_mode"], "val_AP": s["metrics"]["pr_auc"],
                     "val_Brier": s["metrics"]["brier"], "trees": s["best_iteration"],
                     "n_features": s["n_features"]})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=500)
    args = parser.parse_args()
    for table in history_fix_report(args.base, args.repeats):
        print(table.round(4).to_string(index=False), "\n")
