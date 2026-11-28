"""Exploratory train/validation diagnostics for history and ingredients."""

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.metrics import average_precision_score

from src.modeling_data import COUNTS, HISTORY, Design, load_split
from src.modeling_experiments import align_predictions
from src.advanced_modeling import make_model


def history_drift(data):
    rows = []
    for name in HISTORY + COUNTS:
        train = data.train[name].to_numpy(dtype=float)
        val = data.val[name].to_numpy(dtype=float)
        rows.append({"feature": name, "train_mean": train.mean(), "val_mean": val.mean(),
                     "train_zero_pct": (train == 0).mean(), "val_zero_pct": (val == 0).mean(),
                     "train_p90": np.quantile(train, .9), "val_p90": np.quantile(val, .9),
                     "ks_statistic": ks_2samp(train[::max(1, len(train) // 50000)],
                                                val[::max(1, len(val) // 50000)]).statistic})
    return pd.DataFrame(rows)


def learning_curve(data, feature_set, choice, trees=70):
    design = Design(data, feature_set).fit(data.train)
    x_train = design.transform(data.train)
    x_val = design.transform(data.val)
    model = make_model(choice["params"], n_estimators=trees)
    record = {}
    model.fit(x_train, data.train["y_negative"].to_numpy(dtype=int),
              eval_set=[(x_train, data.train["y_negative"].to_numpy(dtype=int)),
                        (x_val, data.val["y_negative"].to_numpy(dtype=int))],
              eval_names=["train", "val"], callbacks=[lgb.record_evaluation(record)])
    metric = "average_precision"
    if metric not in record["val"]:
        raise ValueError(f"expected LightGBM AP metric; got {list(record['val'])}")
    return pd.DataFrame({"tree": np.arange(1, trees + 1),
                         "train_ap": record["train"][metric],
                         "val_ap": record["val"][metric],
                         "feature_set": feature_set})


def ingredient_drift(data):
    table = data.ingredients.set_index("product_id")
    cols = [c for c in table if c.startswith("ingr_")]
    rows = []
    for name, frame in (("train", data.train), ("val", data.val), ("test", data.test)):
        ids = frame["product_id"].drop_duplicates()
        vec = table.loc[ids, cols].to_numpy(dtype=float)
        rows.append({"split": name, "n_products": len(ids),
                     "ingredient_columns": len(cols), "nonzero_fraction": (vec != 0).mean(),
                     "mean_nonzero_per_product": (vec != 0).sum(axis=1).mean(),
                     "zero_ingredient_products": int(((vec != 0).sum(axis=1) == 0).sum())})
    return pd.DataFrame(rows)


def family_effects(base, data):
    plain = pd.read_csv(base / "candidate_final" / "pred_LGBM_PS_B.csv")
    ingredient = pd.read_csv(base / "candidate_final" / "pred_LGBM_PSI_B.csv")
    pair = align_predictions(ingredient, plain)
    family = data.test.set_index("row_id")["product_family_id"]
    pair["family"] = pair["row_id"].map(family)
    rows = []
    for name, frame in pair.groupby("family"):
        y = frame["y_true_left"].to_numpy(dtype=int)
        if len(frame) < 100 or y.sum() < 5 or y.sum() == len(y):
            continue
        rows.append({"family": name, "n": len(frame), "negative_n": int(y.sum()),
                     "ap_ps": average_precision_score(y, frame["y_prob_right"]),
                     "ap_psi": average_precision_score(y, frame["y_prob_left"])})
    result = pd.DataFrame(rows)
    result["delta_ap"] = result["ap_psi"] - result["ap_ps"]
    return result


def diagnose(base, output):
    output.mkdir(parents=True, exist_ok=True)
    a = load_split(base, "A", with_ingredients=True)
    history_drift(a).to_csv(output / "history_train_val_drift_A.csv", index=False)
    curves = []
    for features in ("PSH", "PSHI"):
        selected = json.loads((base / "validation" / f"A_{features}.json").read_text())["selected"]
        curves.append(learning_curve(a, features, selected))
    curves = pd.concat(curves)
    curves.to_csv(output / "history_learning_curves_A.csv", index=False)
    fig, ax = plt.subplots(figsize=(7, 4))
    for name, frame in curves.groupby("feature_set"):
        ax.plot(frame["tree"], frame["val_ap"], label=f"{name} validation")
        ax.plot(frame["tree"], frame["train_ap"], linestyle="--", alpha=.6,
                label=f"{name} training")
    ax.set(xlabel="Boosting trees", ylabel="Average precision",
           title="Split A history models, exploratory learning curves")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output / "history_learning_curves_A.png", dpi=160)
    plt.close(fig)
    b = load_split(base, "B", with_ingredients=True)
    ingredient_drift(b).to_csv(output / "ingredient_sparsity_B.csv", index=False)
    family_effects(base, b).to_csv(output / "ingredient_family_effects_B.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    diagnose(args.base, args.output)
