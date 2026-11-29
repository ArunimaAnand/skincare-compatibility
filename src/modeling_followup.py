"""Local follow-up analysis of the frozen skincare predictions."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score,
                             balanced_accuracy_score, brier_score_loss,
                             f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_curve)

from src.modeling_data import Design, load_split
from src.modeling_experiments import align_predictions, selected_feature_set
from src.advanced_modeling import make_model
from src.baseline_comparison import strongest_baseline


def top_fraction(y, probability, fraction=0.1, row_ids=None):
    """Flag ceil(fraction * n), breaking risk ties by row ID."""
    y = np.asarray(y, dtype=int)
    p = np.asarray(probability, dtype=float)
    k = max(1, int(np.ceil(fraction * len(y))))
    if np.all(p == p[0]):
        return {"precision_at_10pct": float("nan"),
                "recall_at_10pct": float("nan"), "lift_at_10pct": float("nan")}
    tie_key = np.arange(len(y)) if row_ids is None else np.asarray(row_ids)
    order = np.lexsort((tie_key, -p))
    top = order[:k]
    precision = float(y[top].mean())
    recall = float(y[top].sum() / y.sum()) if y.sum() else float("nan")
    prevalence = float(y.mean())
    return {"precision_at_10pct": precision, "recall_at_10pct": recall,
            "lift_at_10pct": precision / prevalence if prevalence else float("nan")}


def choose_threshold(y, probability):
    """Maximize validation balanced accuracy, with no test-label input."""
    fpr, tpr, thresholds = roc_curve(y, probability)
    finite = np.isfinite(thresholds)
    gain = tpr - fpr
    gain[~finite] = -np.inf
    return float(thresholds[np.argmax(gain)])


def binary_metrics(y, probability, threshold):
    predicted = np.asarray(probability) >= threshold
    return {"accuracy": accuracy_score(y, predicted),
            "balanced_accuracy": balanced_accuracy_score(y, predicted),
            "precision": precision_score(y, predicted, zero_division=0),
            "recall": recall_score(y, predicted, zero_division=0),
            "f1": f1_score(y, predicted, zero_division=0)}


def cluster_ap_interval(y, probability, cluster, repeats=100, seed=42):
    """Resample products in A or product families in B."""
    y = np.asarray(y, dtype=int)
    probability = np.asarray(probability, dtype=float)
    _, group = np.unique(np.asarray(cluster), return_inverse=True)
    indices = [np.flatnonzero(group == i) for i in range(group.max() + 1)]
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(repeats):
        chosen = rng.integers(len(indices), size=len(indices))
        idx = np.concatenate([indices[i] for i in chosen])
        if np.unique(y[idx]).size == 2:
            values.append(average_precision_score(y[idx], probability[idx]))
    return np.quantile(values, [.025, .975]) if values else [np.nan, np.nan]


def load_checked(path, reference):
    frame = pd.read_csv(path)
    align_predictions(reference, frame)
    return frame.set_index("row_id").loc[reference["row_id"]].reset_index()


def validation_threshold(data, features, choice):
    design = Design(data, features).fit(data.train)
    model = make_model(choice["params"], n_estimators=choice["best_iteration"])
    model.fit(design.transform(data.train), data.train["y_negative"].to_numpy(dtype=int))
    probability = model.predict_proba(design.transform(data.val))[:, 1]
    return choose_threshold(data.val["y_negative"], probability), probability


def analyze(base, output):
    output.mkdir(parents=True, exist_ok=True)
    summary = []
    subgroup = []
    thresholds = {}
    for protocol in ("A", "B"):
        features = selected_feature_set(base / "validation", protocol)
        data = load_split(base, protocol, with_ingredients="I" in features)
        choice = json.loads((base / "validation" / f"{protocol}_{features}.json").read_text())["selected"]
        threshold, val_probability = validation_threshold(data, features, choice)
        thresholds[protocol] = {"threshold": threshold, "validation_ap":
                                average_precision_score(data.val["y_negative"], val_probability)}
        model_name = f"LGBM_{features}"
        reference = pd.read_csv(base / "candidate_final" / f"pred_{model_name}_{protocol}.csv")
        expected = data.test[["row_id", "y_negative"]].rename(columns={"y_negative": "y_true"})
        expected = expected.merge(reference[["row_id", "y_prob"]], on="row_id",
                                  validate="one_to_one")
        expected["y_true"] = expected["y_true"].astype(int)
        align_predictions(reference, expected)
        other_name = strongest_baseline(base, protocol)
        other = load_checked(base / "results" / f"pred_{other_name}_{protocol}.csv", reference)
        p0 = float(data.train["y_negative"].mean())
        models = [("M0_global", np.full(len(reference), p0)),
                  (other_name, other["y_prob"].to_numpy()),
                  (model_name, reference["y_prob"].to_numpy())]
        y = reference["y_true"].to_numpy(dtype=int)
        fig, ax = plt.subplots(figsize=(6, 4))
        for name, probability in models:
            row = {"protocol": protocol, "model": name, "n": len(y),
                   "prevalence": y.mean(), "ap": average_precision_score(y, probability),
                   "brier": brier_score_loss(y, probability),
                   **top_fraction(y, probability, row_ids=reference["row_id"])}
            row.update({f"{key}_at_0_5": value for key, value in
                        binary_metrics(y, probability, .5).items()})
            if name == model_name:
                row.update(binary_metrics(y, probability, threshold))
                row["validation_threshold"] = threshold
            summary.append(row)
            precision, recall, _ = precision_recall_curve(y, probability)
            ax.plot(recall, precision, label=f"{name} (AP {row['ap']:.3f})")
        ax.set(xlabel="Recall of non-recommendations", ylabel="Precision",
               title=f"Split {protocol} test", xlim=(0, 1), ylim=(0, 1))
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(output / f"pr_curve_{protocol}.png", dpi=160)
        plt.close(fig)

        # Equal-sized groups avoid unstable quantile cuts when predictions tie
        ordered = np.lexsort((reference["row_id"].to_numpy(),
                              -reference["y_prob"].to_numpy()))
        decile = np.empty(len(y), dtype=int)
        decile[ordered] = 10 - (np.arange(len(y)) * 10 // len(y))
        risk = pd.DataFrame({"decile": decile, "y": y,
                             "probability": reference["y_prob"].to_numpy()})
        risk_table = risk.groupby("decile").agg(n=("y", "size"), observed=("y", "mean"),
                                                predicted=("probability", "mean"))
        risk_table.to_csv(output / f"risk_deciles_{protocol}.csv")
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(risk_table.index, risk_table["observed"], "o-", label="Observed")
        ax.plot(risk_table.index, risk_table["predicted"], "s--", label="Predicted")
        ax.axhline(y.mean(), color="grey", linestyle=":", label="Overall prevalence")
        ax.set(xlabel="Risk decile (10 = highest risk)", ylabel="Non-recommendation rate",
               title=f"Split {protocol} test, {model_name}", xticks=range(1, 11))
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(output / f"risk_deciles_{protocol}.png", dpi=160)
        plt.close(fig)
        for skin, group in reference.groupby("skin_type", dropna=False):
            yy = group["y_true"].to_numpy(dtype=int)
            pp = group["y_prob"].to_numpy(dtype=float)
            cluster_col = "product_id" if protocol == "A" else "product_family_id"
            clusters = group["row_id"].map(data.test.set_index("row_id")[cluster_col])
            ci_low, ci_high = cluster_ap_interval(yy, pp, clusters)
            subgroup.append({"protocol": protocol, "skin_type": str(skin),
                             "n": len(group), "negative_n": int(yy.sum()),
                             "n_clusters": clusters.nunique(),
                             "prevalence": yy.mean(),
                             "ap": average_precision_score(yy, pp) if yy.sum() else np.nan,
                             "ap_ci_low": ci_low, "ap_ci_high": ci_high,
                             **top_fraction(yy, pp, row_ids=group["row_id"])})
    pd.DataFrame(summary).to_csv(output / "followup_metrics.csv", index=False)
    pd.DataFrame(subgroup).to_csv(output / "followup_skin_types.csv", index=False)
    (output / "validation_thresholds.json").write_text(json.dumps(thresholds, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    analyze(args.base, args.output)
