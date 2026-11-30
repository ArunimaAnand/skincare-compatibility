"""
Matrix factorization (latent factor) baseline for the skincare dissatisfaction task.

Model (logistic latent factor model, fit on observed training reviews only):

    P(y_negative = 1 | user u, product i) = sigmoid(alpha + b_u + b_i + p_u . q_i)

* "user" is either the reviewer (``author_id``) or the reviewer's skin type
  (``skin_type_clean``), so the same code gives two models:
    - MF_author: reviewer x product, the classic course latent factor model
    - MF_skin:   skin type x product, a product x skin-type interaction model
* Only observed reviews are used. Unobserved user x product pairs are NOT treated
  as negatives (technical spec, "Optional MF").
* Users or products never seen in training get b = 0 and p/q = 0, so their
  prediction falls back to the remaining terms (e.g. alpha + b_i for a new
  reviewer). Learned product vectors do not exist for unseen products, so this
  model is meant for Split A (known products) only.

Loss (averaged over N training reviews):

    [ sum BCE(y, z) + lam * (sum b_u^2 + sum b_i^2 + sum |p_u|^2 + sum |q_i|^2) ] / N

minimised with L-BFGS (scipy), full batch, with an analytic gradient.

Because the penalty is a sum over all parameters and the loss is divided by N, lam is on the
scale of N: with ~636k training reviews, lam = 1 is almost no regularization. Tune lam over
values above 1 (e.g. 1 to 1,000) on validation.
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


class LatentFactorModel:
    """Logistic MF: sigmoid(alpha + b_u + b_i + p_u . q_i)."""

    def __init__(self, user_col="author_id", item_col="product_id", k=8, lam=1.0,
                 maxiter=300, seed=42):
        self.user_col, self.item_col = user_col, item_col
        self.k, self.lam, self.maxiter, self.seed = int(k), float(lam), int(maxiter), seed

    # ----- index helpers -------------------------------------------------
    def _index(self, df):
        """Map IDs to integer positions; unseen IDs map to the last ('unknown') row."""
        u = pd.Index(self.users_).get_indexer(df[self.user_col].astype(str))
        i = pd.Index(self.items_).get_indexer(df[self.item_col].astype(str))
        u[u < 0] = self.n_u   # unknown user row (kept at zero)
        i[i < 0] = self.n_i   # unknown item row (kept at zero)
        return u, i

    def _unpack(self, theta):
        nu, ni, k = self.n_u + 1, self.n_i + 1, self.k
        a = theta[0]
        o = 1
        bu = theta[o:o + nu]; o += nu
        bi = theta[o:o + ni]; o += ni
        P = theta[o:o + nu * k].reshape(nu, k); o += nu * k
        Q = theta[o:o + ni * k].reshape(ni, k)
        return a, bu, bi, P, Q

    # ----- loss and gradient --------------------------------------------
    def _loss_grad(self, theta, u, i, y):
        a, bu, bi, P, Q = self._unpack(theta)
        n, lam = len(y), self.lam
        Pu, Qi = P[u], Q[i]
        z = a + bu[u] + bi[i] + np.einsum("nk,nk->n", Pu, Qi)
        bce = np.logaddexp(0.0, z) - y * z
        reg = (bu ** 2).sum() + (bi ** 2).sum() + (P ** 2).sum() + (Q ** 2).sum()
        loss = (bce.sum() + lam * reg) / n

        d = _sigmoid(z) - y                              # dBCE/dz
        g_a = d.sum()
        g_bu = np.bincount(u, weights=d, minlength=len(bu)) + 2 * lam * bu
        g_bi = np.bincount(i, weights=d, minlength=len(bi)) + 2 * lam * bi
        g_P = np.empty_like(P)
        g_Q = np.empty_like(Q)
        for f in range(self.k):
            g_P[:, f] = np.bincount(u, weights=d * Qi[:, f], minlength=len(P))
            g_Q[:, f] = np.bincount(i, weights=d * Pu[:, f], minlength=len(Q))
        g_P += 2 * lam * P
        g_Q += 2 * lam * Q
        # unknown rows never move
        g_bu[-1] = g_bi[-1] = 0.0
        g_P[-1] = g_Q[-1] = 0.0
        grad = np.concatenate([[g_a], g_bu, g_bi, g_P.ravel(), g_Q.ravel()]) / n
        return loss, grad

    # ----- public API ---------------------------------------------------
    def fit(self, train, y):
        y = np.asarray(y, dtype=float)
        self.users_ = np.unique(train[self.user_col].astype(str))
        self.items_ = np.unique(train[self.item_col].astype(str))
        self.n_u, self.n_i = len(self.users_), len(self.items_)
        u, i = self._index(train)

        rng = np.random.default_rng(self.seed)
        rate = np.clip(y.mean(), 1e-4, 1 - 1e-4)
        P0 = rng.normal(0, 0.01, (self.n_u + 1, self.k)); P0[-1] = 0
        Q0 = rng.normal(0, 0.01, (self.n_i + 1, self.k)); Q0[-1] = 0
        theta0 = np.concatenate([[np.log(rate / (1 - rate))],
                                 np.zeros(self.n_u + 1), np.zeros(self.n_i + 1),
                                 P0.ravel(), Q0.ravel()])
        res = minimize(self._loss_grad, theta0, args=(u, i, y), jac=True,
                       method="L-BFGS-B", options={"maxiter": self.maxiter})
        res.hess_inv = None   # L-BFGS history (~1 GB at k=16); not used for predictions, frees memory on 8 GB machines
        self.theta_, self.opt_ = res.x, res
        self.train_loss_ = res.fun
        return self

    def decision_function(self, df):
        a, bu, bi, P, Q = self._unpack(self.theta_)
        u, i = self._index(df)
        return a + bu[u] + bi[i] + np.einsum("nk,nk->n", P[u], Q[i])

    def predict_proba(self, df):
        """Probability that y_negative = 1 (a 1-D array, unlike sklearn)."""
        return _sigmoid(self.decision_function(df))

    def seen_user(self, df):
        return pd.Index(self.users_).get_indexer(df[self.user_col].astype(str)) >= 0

    # ----- inspection ---------------------------------------------------
    def item_table(self):
        a, bu, bi, P, Q = self._unpack(self.theta_)
        return pd.DataFrame({self.item_col: self.items_, "item_bias": bi[:-1]})

    def user_table(self):
        a, bu, bi, P, Q = self._unpack(self.theta_)
        return pd.DataFrame({self.user_col: self.users_, "user_bias": bu[:-1]})

    def interaction(self, df):
        """p_u . q_i for each row (the part MF adds beyond the two biases)."""
        a, bu, bi, P, Q = self._unpack(self.theta_)
        u, i = self._index(df)
        return np.einsum("nk,nk->n", P[u], Q[i])


def density_report(train, scored, user_col="author_id", item_col="product_id"):
    """
    How much repeat-reviewer signal MF has to work with.

    train  : training reviews
    scored : dict name -> DataFrame of rows that will be scored (e.g. {'val': va, 'test': te})
    """
    per_user = train.groupby(user_col).size()
    n_users, n_items = per_user.size, train[item_col].nunique()
    rows = [
        ("training reviews", len(train)),
        ("training reviewers", n_users),
        ("training products", n_items),
        ("density (reviews / users x products)", len(train) / (n_users * n_items)),
        ("median reviews per reviewer", float(per_user.median())),
        ("share of reviewers with 1 review", float((per_user == 1).mean())),
        ("share of training reviews from reviewers with >= 5 reviews",
         float(per_user[per_user >= 5].sum() / len(train))),
    ]
    seen = set(per_user.index.astype(str))
    for name, df in scored.items():
        rows.append((f"{name}: share of rows whose reviewer is in training",
                     float(df[user_col].astype(str).isin(seen).mean())))
    return pd.DataFrame(rows, columns=["statistic", "value"])
