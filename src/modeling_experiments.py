"""Run matched ablations and compare row-aligned predictions."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src.modeling_data import HISTORY_MODES, load_split
from src.advanced_modeling import fit_final, fit_validation
from src.evaluation import evaluate


FEATURE_SETS = ("P", "PS", "PSH", "PSHI", "PSI")


def prediction_frame(df, probabilities, model, protocol):
    p = np.asarray(probabilities, dtype=float)
    if len(df) != len(p) or not df["row_id"].is_unique:
        raise ValueError("prediction rows are missing or duplicated")
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("predictions must be finite probabilities")
    return pd.DataFrame({"row_id": df["row_id"].to_numpy(),
                         "y_true": df["y_negative"].to_numpy(dtype=int),
                         "y_prob": p, "model": model, "protocol": protocol,
                         "split": "test", "skin_type": df["skin_type_clean"].to_numpy()})


def align_predictions(left, right):
    """Never compare models by file order or unverified row-ID sets."""
    for name, frame in (("left", left), ("right", right)):
        if frame["row_id"].isna().any() or not frame["row_id"].is_unique:
            raise ValueError(f"{name} row_id is missing or duplicated")
        if frame["y_true"].isna().any() or not frame["y_true"].isin([0, 1]).all():
            raise ValueError(f"{name} labels are invalid")
        p = frame["y_prob"].to_numpy(dtype=float)
        if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
            raise ValueError(f"{name} probabilities are invalid")
    pair = left[["row_id", "y_true", "y_prob"]].merge(
        right[["row_id", "y_true", "y_prob"]], on="row_id", how="inner",
        validate="one_to_one", suffixes=("_left", "_right"), sort=False)
    if len(pair) != len(left) or len(pair) != len(right):
        raise ValueError("models do not cover identical row IDs")
    if not pair["y_true_left"].equals(pair["y_true_right"]):
        raise ValueError("labels differ for the same row ID")
    return pair


def family_bootstrap(pair, family_by_row, repeats=300, seed=42):
    """Paired AP difference; resample Split B families, not individual reviews."""
    family = pair["row_id"].map(family_by_row)
    if family.isna().any():
        raise ValueError("missing family for comparison row")
    groups = pd.Series(np.arange(len(pair))).groupby(family.to_numpy()).apply(np.asarray)
    arrays = list(groups)
    rng = np.random.default_rng(seed)
    y = pair["y_true_left"].to_numpy(dtype=int)
    p_left = pair["y_prob_left"].to_numpy(dtype=float)
    p_right = pair["y_prob_right"].to_numpy(dtype=float)
    delta = []
    for _ in range(repeats):
        chosen = rng.integers(len(arrays), size=len(arrays))
        idx = np.concatenate([arrays[i] for i in chosen])
        if len(np.unique(y[idx])) < 2:
            continue
        delta.append(average_precision_score(y[idx], p_left[idx]) -
                     average_precision_score(y[idx], p_right[idx]))
    return {"n_families": len(arrays), "repeats": len(delta),
            "delta_ap": average_precision_score(y, p_left) - average_precision_score(y, p_right),
            "interval_95": np.quantile(delta, [0.025, 0.975]).tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True, help="CSE258 folder with data/clean and results")
    parser.add_argument("--protocol", choices=("A", "B"), required=True)
    parser.add_argument("--features", choices=FEATURE_SETS, nargs="+", required=True)
    parser.add_argument("--stage", choices=("validation", "final"), required=True)
    parser.add_argument("--output", type=Path, required=True, help="local untracked output folder")
    parser.add_argument("--choices", type=Path, help="folder of validation JSON choices for final stage")
    parser.add_argument("--history-mode", choices=HISTORY_MODES, default="original",
                        help="consistent = same history construction for train and evaluation rows")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    data = load_split(args.base, args.protocol, with_ingredients=any("I" in f for f in args.features),
                      history_mode=args.history_mode)
    for feature_set in args.features:
        # History runs with consistent history get their own name so they never replace frozen files
        v2 = args.history_mode == "consistent" and "H" in feature_set
        name = f"LGBM_{feature_set}" + ("_v2" if v2 else "")
        choice_file = (args.choices or args.output) / f"{args.protocol}_{feature_set}{'_v2' if v2 else ''}.json"
        if args.stage == "validation":
            if choice_file.exists():
                raise FileExistsError(f"refusing to overwrite an existing validation choice: {choice_file}")
            run = fit_validation(data, feature_set)
            run["history_mode"] = args.history_mode
            choice_file.write_text(json.dumps(run, indent=2))
            print(args.protocol, feature_set, "validation", run["selected"], flush=True)
        else:
            if not choice_file.exists():
                raise FileNotFoundError(f"validate before final evaluation: {choice_file}")
            choice = json.loads(choice_file.read_text())
            if choice.get("history_mode", "original") != args.history_mode:
                raise ValueError("validation choice was made with a different history mode")
            selected = choice["selected"]
            p, _, _ = fit_final(data, feature_set, selected)
            result = evaluate(data.test["y_negative"], p,
                              groups=data.test["skin_type_clean"], model_name=name,
                              protocol=args.protocol, split="test")
            pred = prediction_frame(data.test, p, name, args.protocol)
            path = args.output / f"pred_{name}_{args.protocol}.csv"
            pred.to_csv(path, index=False)
            summary = {k: result[k] for k in ("model", "protocol", "split", "n",
                                             "dissatisfied_rate", "pr_auc", "roc_auc", "brier")}
            (args.output / f"test_{name}_{args.protocol}.json").write_text(json.dumps(summary, indent=2))
            print(path, summary, flush=True)


if __name__ == "__main__":
    main()
