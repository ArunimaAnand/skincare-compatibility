import numpy as np
import pandas as pd
from scipy.optimize import check_grad
from sklearn.metrics import average_precision_score

from src.mf_baseline import LatentFactorModel, density_report


def _toy(n=6000, n_users=300, n_items=60, k=3, seed=0):
    """Reviews with a planted user x item interaction."""
    rng = np.random.default_rng(seed)
    P, Q = rng.normal(0, 1, (n_users, k)), rng.normal(0, 1, (n_items, k))
    u, i = rng.integers(0, n_users, n), rng.integers(0, n_items, n)
    z = -1.8 + (P[u] * Q[i]).sum(1)
    y = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
    return pd.DataFrame({"author_id": [f"a{x}" for x in u], "product_id": [f"p{x}" for x in i],
                         "y_negative": y})


def test_gradient_matches_finite_differences():
    df = _toy(n=400, n_users=30, n_items=10)
    m = LatentFactorModel(k=2, lam=0.5)
    m.fit(df, df["y_negative"])          # sets up indices
    u, i = m._index(df)
    y = df["y_negative"].to_numpy(float)
    theta = np.random.default_rng(1).normal(0, 0.1, m.theta_.shape)
    # unknown rows are frozen, so compare with them at zero
    a, bu, bi, P, Q = m._unpack(theta)
    bu[-1] = bi[-1] = 0; P[-1] = 0; Q[-1] = 0
    err = check_grad(lambda t: m._loss_grad(t, u, i, y)[0],
                     lambda t: m._loss_grad(t, u, i, y)[1], theta)
    assert err < 1e-5


def test_unseen_reviewer_falls_back_to_product_terms():
    df = _toy(n=2000)
    m = LatentFactorModel(k=2, lam=1.0).fit(df, df["y_negative"])
    new = pd.DataFrame({"author_id": ["never_seen"], "product_id": ["p3"]})
    a, bu, bi, P, Q = m._unpack(m.theta_)
    j = list(m.items_).index("p3")
    expected = 1 / (1 + np.exp(-(a + bi[j])))
    assert np.isclose(m.predict_proba(new)[0], expected)
    assert not m.seen_user(new)[0]
    unseen_both = pd.DataFrame({"author_id": ["x"], "product_id": ["y"]})
    assert np.isclose(m.predict_proba(unseen_both)[0], 1 / (1 + np.exp(-a)))


def test_learns_planted_interaction_better_than_biases_only():
    df = _toy(n=30000, seed=3)
    tr, te = df.iloc[:24000], df.iloc[24000:]
    mf = LatentFactorModel(k=3, lam=1.0).fit(tr, tr["y_negative"])
    bias = LatentFactorModel(k=1, lam=1e6).fit(tr, tr["y_negative"])  # factors shrunk to ~0
    ap_mf = average_precision_score(te["y_negative"], mf.predict_proba(te))
    ap_bias = average_precision_score(te["y_negative"], bias.predict_proba(te))
    assert ap_mf > ap_bias + 0.02


def test_density_report_counts_seen_reviewers():
    tr = pd.DataFrame({"author_id": ["a", "a", "b"], "product_id": ["p", "q", "p"]})
    te = pd.DataFrame({"author_id": ["a", "c"], "product_id": ["p", "p"]})
    rep = density_report(tr, {"test": te}).set_index("statistic")["value"]
    assert rep["training reviewers"] == 2
    assert rep["test: share of rows whose reviewer is in training"] == 0.5
