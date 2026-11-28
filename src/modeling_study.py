"""Prespecified exploratory CatBoost and LightGBM development study. No test scoring."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupKFold

from src.modeling_data import Design, load_split
from src.advanced_modeling import make_model
from src.evaluation import evaluate
from src.modeling_followup import top_fraction

# Fixed before the study. Each tuple is leaves, depth, minimum leaf size, L2.
LGB_GRID = [(7, 3, 300, 10), (7, 3, 1000, 30), (15, 4, 300, 10),
            (15, 4, 1000, 30), (15, 5, 100, 30), (31, 5, 300, 10),
            (31, 7, 1000, 30), (7, 3, 300, 30)]
CAT_GRID = [{'depth': 4, 'l2_leaf_reg': 10}, {'depth': 6, 'l2_leaf_reg': 30}]
TREES = 200


class NativeDesign:
    """Use the existing P+S values and training-only numeric medians."""
    def __init__(self, data):
        self.design = Design(data, 'PS')

    def fit(self, train):
        cat, num = self.design._values(train)
        self.categorical = list(cat.columns)
        self.median = num.median().fillna(0)
        self.names = self.categorical + list(num.columns)
        return self

    def transform(self, frame):
        cat, num = self.design._values(frame)
        return pd.concat([cat.reset_index(drop=True),
                          num.fillna(self.median).reset_index(drop=True)], axis=1)


def development_folds(train, protocol, times=None):
    if protocol == 'B':
        folds = list(GroupKFold(n_splits=2).split(train, groups=train.product_family_id))
        for a, b in folds:
            assert not set(train.iloc[a].product_family_id) & set(train.iloc[b].product_family_id)
        return folds
    t = pd.to_datetime(train.row_id.map(times), utc=True)
    if t.isna().any():
        raise ValueError('Missing training timestamp')
    order = np.argsort(t.to_numpy(), kind='stable')
    folds = []
    for fraction in (.6, .8):
        cutoff = t.iloc[order[int(len(order) * fraction)]]
        end = t.iloc[order[min(int(len(order) * (fraction + .2)), len(order)) - 1]]
        a = np.flatnonzero((t < cutoff).to_numpy())
        b = np.flatnonzero(((t >= cutoff) & (t <= end)).to_numpy())
        assert t.iloc[a].max() < t.iloc[b].min()
        folds.append((a, b))
    return folds


def fit_candidate(data, train, val, family, params, features):
    design = (NativeDesign(data) if family == 'CatBoost' else Design(data, features)).fit(train)
    x, xv = design.transform(train), design.transform(val)
    y, yv = train.y_negative.to_numpy(dtype=int), val.y_negative.to_numpy(dtype=int)
    start = time.perf_counter()
    if family == 'CatBoost':
        model = CatBoostClassifier(iterations=TREES, learning_rate=.05, loss_function='Logloss',
                                   random_seed=42, thread_count=4, verbose=False,
                                   allow_writing_files=False, **params)
        model.fit(x, y, cat_features=design.categorical)
        # Use sklearn AP consistently for both libraries; native PR-AUC need not match AP.
        stages = range(20, TREES + 1, 20)
        probabilities = [model.predict_proba(xv, ntree_end=n)[:, 1] for n in stages]
    else:
        model = make_model(params, n_estimators=TREES)
        model.fit(x, y)
        stages = range(5, TREES + 1, 5)
        probabilities = [model.predict_proba(xv, num_iteration=n)[:, 1] for n in stages]
    scores = [average_precision_score(yv, p) for p in probabilities]
    best = int(np.argmax(scores))
    p = probabilities[best]
    result = evaluate(yv, p)
    metrics = {key: result[key] for key in ('n', 'dissatisfied_rate', 'pr_auc', 'roc_auc', 'brier')}
    metrics.update(top_fraction(yv, p, row_ids=val.row_id))
    metrics.update(seconds=time.perf_counter() - start, trees=list(stages)[best])
    return p, metrics


def run(base, output):
    output.mkdir(parents=True, exist_ok=False)
    plan = {'seed': 42, 'max_trees': TREES, 'lightgbm_grid': LGB_GRID,
            'catboost_grid': CAT_GRID, 'test_evaluations': 0,
            'protocols': ['B', 'A'], 'folds': 2,
            'history_note': 'A PSH evaluated on full train/validation only; supplied OOF histories cannot be reused within inner folds'}
    (output / 'plan.json').write_text(json.dumps(plan, indent=2))
    records = []
    for protocol in ('B', 'A'):
        data = load_split(base, protocol)
        # Study functions receive no test rows.
        data.test = None
        times = None
        if protocol == 'A':
            times = pd.read_parquet(base / 'data/clean/reviews_clean.parquet',
                                    columns=['row_id', 'submission_time']).set_index('row_id').submission_time
        folds = development_folds(data.train, protocol, times)
        configs = [('CatBoost', 'PS', i, p) for i, p in enumerate(CAT_GRID)]
        configs += [('LightGBM', 'PS', i, dict(num_leaves=l, max_depth=d,
                    min_child_samples=n, reg_lambda=r)) for i, (l,d,n,r) in enumerate(LGB_GRID)]
        if protocol == 'A':
            configs += [('LightGBM', 'PSH', i, dict(num_leaves=l, max_depth=d,
                         min_child_samples=n, reg_lambda=r)) for i,(l,d,n,r) in enumerate(LGB_GRID)]
        for family, features, index, params in configs:
            splits = [] if features == 'PSH' else [(f'fold{j}', data.train.iloc[a], data.train.iloc[b])
                                                  for j,(a,b) in enumerate(folds)]
            splits.append(('val', data.train, data.val))
            for split, train, val in splits:
                name = f'{family}_{features}_{index}'
                p, metrics = fit_candidate(data, train, val, family, params, features)
                row = dict(protocol=protocol, model=name, family=family, features=features,
                           partition=split, params=json.dumps(params, sort_keys=True), **metrics)
                records.append(row)
                pred = pd.DataFrame({'row_id': val.row_id.to_numpy(), 'y_true': val.y_negative.to_numpy(dtype=int),
                                     'y_prob': p, 'model': name, 'protocol': protocol,
                                     'split': split, 'skin_type': val.skin_type_clean.to_numpy()})
                pred.to_csv(output / f'pred_{name}_{protocol}_{split}.csv', index=False)
                pd.DataFrame(records).to_csv(output / 'study_metrics.csv', index=False)
                print(protocol, name, split, 'AP', round(metrics['pr_auc'],5),
                      'trees',metrics['trees'],'sec',round(metrics['seconds']),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args.base, args.output)
