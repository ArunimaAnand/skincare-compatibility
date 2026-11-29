"""Small, matched LightGBM search for the skincare ablations."""

import time

import lightgbm as lgb
import numpy as np

from src.evaluation import evaluate
from src.modeling_data import Design


PARAMS = [
    {"num_leaves": 15, "min_child_samples": 300, "reg_lambda": 10.0},
    {"num_leaves": 31, "min_child_samples": 100, "reg_lambda": 1.0},
]


def make_model(params, n_estimators=800):
    return lgb.LGBMClassifier(
        objective="binary", random_state=42, n_jobs=4,
        learning_rate=0.05, n_estimators=n_estimators, metric="average_precision",
        colsample_bytree=0.8, subsample=0.8, subsample_freq=1,
        verbosity=-1, **params)


def fit_validation(data, feature_set, train_limit=None, search=True):
    """Fit on train, select settings on validation AP, and never read test labels."""
    design = Design(data, feature_set).fit(data.train)
    train = data.train
    if train_limit is not None and len(train) > train_limit:
        train = train.sample(n=train_limit, random_state=42).sort_index()
    x_train, x_val = design.transform(train), design.transform(data.val)
    y_train = train["y_negative"].to_numpy(dtype=int)
    y_val = data.val["y_negative"].to_numpy(dtype=int)
    trials = []
    grid = PARAMS if search else PARAMS[:1]
    for params in grid:
        start = time.perf_counter()
        model = make_model(params)
        model.fit(x_train, y_train, eval_X=x_val, eval_y=y_val,
                  callbacks=[lgb.early_stopping(50, first_metric_only=True, verbose=False)])
        prob = model.predict_proba(x_val)[:, 1]
        result = evaluate(y_val, prob, groups=data.val["skin_type_clean"],
                          model_name=f"LGBM_{feature_set}", protocol=data.protocol, split="val")
        train_result = evaluate(y_train, model.predict_proba(x_train)[:, 1],
                                model_name=f"LGBM_{feature_set}", protocol=data.protocol, split="train")
        trials.append({"params": params, "best_iteration": model.best_iteration_,
                       "n_features": x_train.shape[1], "train_rows": len(train),
                       "seconds": round(time.perf_counter() - start, 2),
                       "metrics": {k: result[k] for k in ("n", "dissatisfied_rate", "pr_auc", "roc_auc", "brier")},
                       "train_metrics": {k: train_result[k] for k in ("pr_auc", "brier")}})
    best = max(trials, key=lambda t: t["metrics"]["pr_auc"])
    return {"protocol": data.protocol, "features": feature_set,
            "feature_names": design.names, "trials": trials, "selected": best}


def fit_final(data, feature_set, selected):
    """Refit on training rows at validation-chosen tree count, then score test."""
    design = Design(data, feature_set).fit(data.train)
    x_train = design.transform(data.train)
    model = make_model(selected["params"], n_estimators=selected["best_iteration"])
    model.fit(x_train, data.train["y_negative"].to_numpy(dtype=int))
    prob = model.predict_proba(design.transform(data.test))[:, 1]
    if not np.isfinite(prob).all() or (prob < 0).any() or (prob > 1).any():
        raise ValueError("model returned invalid probabilities")
    return prob, model, design
