"""Past-only history features: smoothed non-recommendation rates from earlier training reviews.

Rule used for every row (training, validation and test): count only TRAINING reviews from strictly
earlier days, which is what was known when the review was written. On the product-family split
(Split B) training rows also skip their own family, because evaluation families never appear in
training. The same counting is used for product/brand/category history (data cleaning, Step 5b)
and for reviewer history (Advanced Modeling).
"""

import numpy as np
import pandas as pd

HIST_K = 20       # smoothing strength, in pseudo-reviews
HIST_LEVELS = [   # (name, grouping columns, parent rate)
    ("cat", ["secondary_category"], "global"),
    ("cat_skin", ["secondary_category", "skin_type_clean"], "cat"),
    ("brand", ["brand_id"], "cat"),
    ("prod", ["product_id"], "cat"),
    ("prod_skin", ["product_id", "skin_type_clean"], "cat_skin"),
]


def earlier_counts(rows, train, keys, exclude=None):
    """Negatives and review counts, per row of `rows`, from `train` reviews on strictly earlier days.

    rows, train: DataFrames with a datetime 'day' column, the `keys` columns and (train) 'y_negative'.
    exclude: a column (e.g. 'product_family_id'); rows that are themselves training rows (column
    'is_train' True) do not count training reviews that share their value of it.
    Returns two float arrays aligned with `rows`."""
    def running(ks):
        g = train.groupby(ks + ["day"], sort=True)["y_negative"].agg(neg="sum", n="size").reset_index()
        g["cum_neg"] = g.groupby(ks)["neg"].cumsum()
        g["cum_n"] = g.groupby(ks)["n"].cumsum()
        query = rows[ks + ["day"]].assign(_pos=np.arange(len(rows))).sort_values("day")
        m = pd.merge_asof(query, g.sort_values("day")[ks + ["day", "cum_neg", "cum_n"]],
                          on="day", by=ks, allow_exact_matches=False).sort_values("_pos")
        return m["cum_neg"].fillna(0).to_numpy(), m["cum_n"].fillna(0).to_numpy()

    if rows["day"].isna().any() or train["day"].isna().any():
        raise ValueError("missing review date")
    neg, n = running(keys)
    if exclude:
        own_neg, own_n = running(keys + [exclude])
        is_train = rows["is_train"].to_numpy(dtype=bool)
        neg, n = neg - is_train * own_neg, n - is_train * own_n
    return neg, n


def history_features(base, split_df, exclude=None, k=HIST_K):
    """hist_* and n_* for every review in split_df (columns row_id, split).

    base: one row per review with row_id, y_negative, day, product_id, skin_type_clean,
    secondary_category, brand_id and (for exclude) product_family_id."""
    d = base.merge(split_df[["row_id", "split"]], on="row_id").reset_index(drop=True)
    d["is_train"] = d["split"].eq("train")
    d["_all"] = 0   # lets hist_global use the same counting
    train = d[d["is_train"]]
    res = pd.DataFrame({"row_id": d["row_id"].to_numpy()})
    neg, n = earlier_counts(d, train, ["_all"], exclude)
    # a row with no earlier training review at all (the first training day) gets the training rate
    res["hist_global"] = np.where(n > 0, neg / np.maximum(n, 1), train["y_negative"].mean())
    for name, keys, parent in HIST_LEVELS:
        neg, n = earlier_counts(d, train, keys, exclude)
        res[f"hist_{name}"] = (neg + k * res[f"hist_{parent}"].to_numpy()) / (n + k)
        res[f"n_{name}"] = np.rint(n).astype(int)
    return res.sort_values("row_id").reset_index(drop=True)
