"""Load the frozen splits and build train-fitted LightGBM feature matrices."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import OneHotEncoder


FLAGS = ["limited_edition", "online_only", "sephora_exclusive", "is_kit",
         "has_highlights", "has_skin_claim"]
SKIN_CLAIMS = [f"best_for_{s}" for s in ("dry", "oily", "combination", "normal")]
HISTORY = ["hist_global", "hist_cat", "hist_cat_skin", "hist_brand",
           "hist_prod", "hist_prod_skin"]
COUNTS = ["n_cat", "n_cat_skin", "n_brand", "n_prod", "n_prod_skin"]
EXPECTED = {"A": {"train": 636462, "val": 83461, "test": 65890},
            "B": {"train": 644186, "val": 127641, "test": 137714}}
INGREDIENT_COLUMNS = {"A": 483, "B": 504}
FEATURE_SETS = ("P", "PS", "PSH", "PSHI", "PSI", "PSU", "PSHU")
REVIEWER = ["rev_rate", "rev_n"]
REVIEWER_K = 5      # smoothing toward the training non-recommend rate, in reviews

# Same smoothing strength and hierarchy as Edith's features_A/B (data_cleaning.ipynb, Step 5b)
HISTORY_K = 20
HISTORY_LEVELS = [("cat", ["secondary_category"], "global"),
                  ("cat_skin", ["secondary_category", "skin_type_clean"], "cat"),
                  ("brand", ["brand_id"], "cat"),
                  ("prod", ["product_id"], "cat"),
                  ("prod_skin", ["product_id", "skin_type_clean"], "cat_skin")]


@dataclass
class SplitData:
    protocol: str
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    products: pd.DataFrame
    ingredients: pd.DataFrame | None
    metadata_categories: list[str]
    metadata_numeric: list[str]
    use_history_counts: bool = True
    use_reviewer_count: bool = True


def past_only_history(train, days, k=HISTORY_K):
    """Build Split A training-row history from reviews on strictly earlier days.

    Validation/test rows get rates from training reviews, all of which are earlier in time.
    Training rows must be built the same way, so each one only sees labels from earlier days
    (same-day reviews excluded). Edith's saved training-row values are random out-of-fold
    rates that include later reviews of the same product, so they are replaced here.
    """
    df = train[["row_id", "y_negative", "secondary_category", "skin_type_clean",
                "brand_id", "product_id"]].copy()
    df["day"] = df["row_id"].map(days)
    if df["day"].isna().any():
        raise ValueError("missing review date for a training row")
    df["y_negative"] = df["y_negative"].astype(float)

    def prior(keys):
        # labels and counts from earlier days only, per group
        g = df.groupby(keys + ["day"], sort=True)["y_negative"].agg(neg="sum", n="size").reset_index()
        if keys:
            g["neg_prior"] = g.groupby(keys)["neg"].cumsum() - g["neg"]
            g["n_prior"] = g.groupby(keys)["n"].cumsum() - g["n"]
        else:
            g["neg_prior"] = g["neg"].cumsum() - g["neg"]
            g["n_prior"] = g["n"].cumsum() - g["n"]
        m = df[keys + ["day"]].merge(g[keys + ["day", "neg_prior", "n_prior"]],
                                     on=keys + ["day"], how="left", validate="many_to_one")
        return m["neg_prior"].to_numpy(float), m["n_prior"].to_numpy(float)

    out = pd.DataFrame({"row_id": df["row_id"].to_numpy()})
    neg, n = prior([])
    # The first training day has no earlier reviews, so it falls back to one constant: the
    # overall training rate. Only first-day rows (a few hundred of ~636k) get this value.
    # Every later row uses strictly earlier labels only.
    out["hist_global"] = np.where(n > 0, neg / np.maximum(n, 1), df["y_negative"].mean())
    for name, keys, parent in HISTORY_LEVELS:
        neg, n = prior(keys)
        out[f"hist_{name}"] = (neg + k * out[f"hist_{parent}"].to_numpy()) / (n + k)
        out[f"n_{name}"] = n.astype(int)
    rebuilt = train.drop(columns=HISTORY + COUNTS).reset_index(drop=True)
    return rebuilt.merge(out, on="row_id", how="left", validate="one_to_one")[train.columns]


def make_history_consistent(data, days=None):
    """Build history features the same way for training and evaluation rows.

    Split A: training rows use past-only history (needs review dates).
    Split B: the n_* count columns are not used. Training rows' counts come from 4/5 of the
    training data (family folds), evaluation rows' from all of it, so their scales differ.
    Validation and test rows are never changed."""
    if data.protocol == "A":
        if days is None:
            raise ValueError("Split A consistent history needs review dates")
        last_train_day = data.train["row_id"].map(days).max()
        for part in (data.val, data.test):
            if part is not None and len(part) and part["row_id"].map(days).min() <= last_train_day:
                raise ValueError("Split A evaluation rows must come after all training rows")
        data.train = past_only_history(data.train, days)
    else:
        data.use_history_counts = False
    return data


def reviewer_history(data, authors, days=None, k=REVIEWER_K):
    """Add each reviewer's smoothed past non-recommend rate (rev_rate) and review count (rev_n).

    Evaluation rows use all of the reviewer's training reviews. Training rows are built the same
    way as the history features, so they never see their own label:
      Split A: only the reviewer's reviews from strictly earlier days.
      Split B: only the reviewer's reviews in other product-family folds (5 folds); the count
      is not used because its scale differs from evaluation rows.
    Reviewers with no usable reviews get the training rate."""
    train = data.train
    author = train["row_id"].map(authors)
    if author.isna().any():
        raise ValueError("missing reviewer for a training row")
    y = train["y_negative"].to_numpy(dtype=float)
    prior = y.mean()
    if data.protocol == "A":
        if days is None:
            raise ValueError("Split A reviewer history needs review dates")
        frame = pd.DataFrame({"author": author.to_numpy(), "day": train["row_id"].map(days).to_numpy(), "y": y})
        g = frame.groupby(["author", "day"], sort=True)["y"].agg(neg="sum", n="size").reset_index()
        g["neg_prior"] = g.groupby("author")["neg"].cumsum() - g["neg"]
        g["n_prior"] = g.groupby("author")["n"].cumsum() - g["n"]
        m = frame.merge(g, on=["author", "day"], how="left", validate="many_to_one")
        neg, n = m["neg_prior"].to_numpy(float), m["n_prior"].to_numpy(float)
    else:
        neg, n = np.zeros(len(train)), np.zeros(len(train))
        folds = GroupKFold(n_splits=5).split(train, groups=train["product_family_id"])
        for fit_idx, score_idx in folds:
            stats = pd.DataFrame({"author": author.iloc[fit_idx].to_numpy(), "y": y[fit_idx]}
                                 ).groupby("author")["y"].agg(["sum", "size"])
            a = author.iloc[score_idx]
            neg[score_idx] = a.map(stats["sum"]).fillna(0).to_numpy()
            n[score_idx] = a.map(stats["size"]).fillna(0).to_numpy()
        data.use_reviewer_count = False
    data.train = train.assign(rev_rate=(neg + k * prior) / (n + k), rev_n=n)
    totals = pd.DataFrame({"author": author.to_numpy(), "y": y}).groupby("author")["y"].agg(["sum", "size"])
    for part in ("val", "test"):
        frame = getattr(data, part)
        if frame is None or not len(frame):
            continue
        a = frame["row_id"].map(authors)
        if a.isna().any():
            raise ValueError(f"missing reviewer for a {part} row")
        s, c = a.map(totals["sum"]).fillna(0).to_numpy(), a.map(totals["size"]).fillna(0).to_numpy()
        setattr(data, part, frame.assign(rev_rate=(s + k * prior) / (c + k), rev_n=c))
    return data


def _unique_key(df, key, name):
    if key not in df or df[key].isna().any() or not df[key].is_unique:
        raise ValueError(f"{name} needs a unique, nonmissing {key}")


def _same_keys(left, right, name):
    if len(left) != len(right) or not left.equals(right):
        raise ValueError(f"{name} row_id values do not match reviews")


def assemble(reviews, products, split, history, protocol, ingredients=None,
             split_products=None, check_counts=False):
    """Join the shared files without changing Edith's rows or split assignments."""
    if protocol not in EXPECTED:
        raise ValueError("protocol must be A or B")
    for name, frame, key in [("reviews", reviews, "row_id"),
                             ("products", products, "product_id"),
                             ("split", split, "row_id"),
                             ("history", history, "row_id")]:
        _unique_key(frame, key, name)
    if set(split["split"].dropna()) != {"train", "val", "test"} or split["split"].isna().any():
        raise ValueError("split must assign every row to train, val or test")
    review_keys = pd.Index(reviews["row_id"]).sort_values()
    _same_keys(review_keys, pd.Index(split["row_id"]).sort_values(), "split")
    _same_keys(review_keys, pd.Index(history["row_id"]).sort_values(), "history")
    if reviews["y_negative"].isna().any() or not reviews["y_negative"].isin([0, 1]).all():
        raise ValueError("y_negative must contain explicit 0/1 labels")
    if products["product_id"].isna().any():
        raise ValueError("missing product_id")
    if ingredients is not None:
        _unique_key(ingredients, "product_id", "ingredients")
        cols = [c for c in ingredients if c.startswith("ingr_")]
        if check_counts and len(cols) != INGREDIENT_COLUMNS[protocol]:
            raise ValueError("ingredient vocabulary does not match this protocol")
        if set(ingredients["product_id"]) != set(products["product_id"]):
            raise ValueError("ingredient table must cover the catalog exactly")
        if ingredients.drop(columns="product_id").isna().any().any():
            raise ValueError("missing ingredient values")

    product_cols = ["product_id", "product_family_id", "brand_id",
                    "secondary_category", "tertiary_category", "price_usd",
                    "price_band"] + FLAGS + SKIN_CLAIMS
    product_cols += sorted(c for c in products if c.startswith("hl_"))
    missing = set(product_cols + HISTORY + COUNTS) - set(products.columns).union(history.columns)
    if missing:
        raise ValueError(f"missing required fields: {sorted(missing)}")
    df = reviews[["row_id", "product_id", "skin_type_clean", "y_negative"]].merge(
        split, on="row_id", validate="one_to_one", sort=False).merge(
        history[["row_id"] + HISTORY + COUNTS], on="row_id", validate="one_to_one", sort=False).merge(
        products[product_cols], on="product_id", how="left", validate="many_to_one", sort=False)
    if len(df) != len(reviews) or not df["row_id"].is_unique or df["product_family_id"].isna().any():
        raise ValueError("review/product join changed rows or left products unmatched")
    if df[HISTORY + COUNTS].isna().any().any():
        raise ValueError("missing history features")
    if not df[HISTORY].apply(lambda s: s.between(0, 1)).all().all() or (df[COUNTS] < 0).any().any():
        raise ValueError("history rates or counts out of range")

    if protocol == "A":
        if "product_in_train" not in df or df["product_in_train"].isna().any():
            raise ValueError("Split A needs product_in_train")
        known = df["product_id"].isin(df.loc[df["split"] == "train", "product_id"])
        if not known.equals(df["product_in_train"].astype(bool)):
            raise ValueError("Split A known-product flag disagrees with train products")
        df = df.loc[df["split"].eq("train") | known].copy()
    else:
        if split_products is None:
            raise ValueError("Split B needs frozen split_B_products.csv")
        _unique_key(split_products, "product_id", "Split B products")
        assignment = df[["product_id", "product_family_id", "split"]].drop_duplicates()
        check = assignment.merge(split_products, on="product_id", how="left",
                                 validate="one_to_one", suffixes=("", "_frozen"))
        if check["split_frozen"].isna().any() or not check["split"].equals(check["split_frozen"]) or not check["product_family_id"].equals(check["product_family_id_frozen"]):
            raise ValueError("Split B disagrees with frozen product assignments")
        if assignment.groupby("product_family_id")["split"].nunique().gt(1).any():
            raise ValueError("Split B product family crosses partitions")
        if check_counts:
            product_counts = split_products.groupby("split").size().to_dict()
            family_counts = split_products.groupby("split")["product_family_id"].nunique().to_dict()
            if product_counts != {"train": 1547, "val": 332, "test": 329}:
                raise ValueError("Split B product counts differ from frozen v1")
            if family_counts != {"train": 1398, "val": 297, "test": 297}:
                raise ValueError("Split B family counts differ from frozen v1")

    parts = {s: df.loc[df["split"].eq(s)].reset_index(drop=True)
             for s in ("train", "val", "test")}
    if check_counts:
        if len(reviews) != 909541 or len(products) != 2261:
            raise ValueError("clean file row counts differ from frozen handoff")
        if {s: len(d) for s, d in parts.items()} != EXPECTED[protocol]:
            raise ValueError("partition counts differ from frozen handoff")
    cats = ["brand_id", "secondary_category", "tertiary_category", "price_band"]
    nums = ["price_usd"] + FLAGS + SKIN_CLAIMS + sorted(c for c in products if c.startswith("hl_"))
    return SplitData(protocol, parts["train"], parts["val"], parts["test"],
                     products, ingredients, cats, nums)


def load_split(base, protocol, with_ingredients=False, check_counts=True):
    """Read only the necessary columns from CSE258/data/clean and CSE258/results.
    History features are made consistent between training and evaluation rows."""
    data = _load_split(base, protocol, with_ingredients, check_counts)
    reviews = pd.read_parquet(Path(base) / "data" / "clean" / "reviews_clean.parquet",
                              columns=["row_id", "author_id", "submission_time"]).set_index("row_id")
    days = reviews["submission_time"].dt.normalize() if protocol == "A" else None
    data = make_history_consistent(data, days)
    return reviewer_history(data, reviews["author_id"], days)


def _load_split(base, protocol, with_ingredients=False, check_counts=True):
    base = Path(base)
    clean = base / "data" / "clean"
    reviews = pd.read_parquet(clean / "reviews_clean.parquet",
                              columns=["row_id", "product_id", "skin_type_clean", "y_negative"])
    products = pd.read_parquet(clean / "products_clean.parquet")
    split = pd.read_csv(clean / f"split_{protocol}.csv")
    history = pd.read_parquet(clean / f"features_{protocol}.parquet")
    ingredients = (pd.read_csv(base / "results" / f"ingredients_protocol{protocol}.csv")
                   if with_ingredients else None)
    split_products = (pd.read_csv(clean / "split_B_products.csv")
                      if protocol == "B" else None)
    return assemble(reviews, products, split, history, protocol, ingredients,
                    split_products, check_counts)


class Design:
    """Sparse feature builder. Fit category and numeric fills on train rows only."""

    def __init__(self, data, features):
        if features not in FEATURE_SETS:
            raise ValueError("unknown ablation")
        if "I" in features and data.ingredients is None:
            raise ValueError("ingredient table required")
        self.data, self.features = data, features
        self.cats = data.metadata_categories + (["skin_type_clean"] if "S" in features else [])
        self.nums = data.metadata_numeric.copy()
        if "S" in features:
            self.nums += ["skin_claim_match", "skin_claim_mismatch"]
        self.counts = COUNTS if getattr(data, "use_history_counts", True) else []
        if "H" in features:
            self.nums += HISTORY + ["log1p_" + c for c in self.counts]
        self.reviewer = ["rev_rate"] + (["log1p_rev_n"] if getattr(data, "use_reviewer_count", True) else [])
        if "U" in features:
            self.nums += self.reviewer

    def _values(self, df):
        num = df[self.data.metadata_numeric].astype(float).copy()
        num["price_usd"] = np.log1p(num["price_usd"].clip(lower=0))
        if "S" in self.features:
            skin = df["skin_type_clean"].fillna("unknown").astype(str)
            match = np.zeros(len(df), dtype=np.float32)
            for s in ("dry", "oily", "combination", "normal"):
                match = np.where(skin.eq(s), df[f"best_for_{s}"].fillna(0), match)
            num["skin_claim_match"] = match
            num["skin_claim_mismatch"] = (df["has_skin_claim"].eq(1) &
                                           skin.isin(["dry", "oily", "combination", "normal"]) &
                                           (match == 0)).astype(float)
        if "H" in self.features:
            num[HISTORY] = df[HISTORY].astype(float)
            for c in self.counts:
                num["log1p_" + c] = np.log1p(df[c].astype(float))
        if "U" in self.features:
            num["rev_rate"] = df["rev_rate"].astype(float)
            num["log1p_rev_n"] = np.log1p(df["rev_n"].astype(float))
        cat = df[self.cats].fillna("unknown").astype(str)
        return cat, num[self.nums]

    def fit(self, train):
        cat, num = self._values(train)
        self.encoder = OneHotEncoder(handle_unknown="ignore", dtype=np.float32)
        self.encoder.fit(cat)
        self.imputer = SimpleImputer(strategy="median", keep_empty_features=True)
        self.imputer.fit(num)
        self.names = list(self.encoder.get_feature_names_out(self.cats)) + self.nums
        if "I" in self.features:
            table = self.data.ingredients
            self.ingredient_names = [c for c in table if c != "product_id"]
            self.product_index = pd.Series(np.arange(len(table)), index=table["product_id"])
            self.ingredient_matrix = sparse.csr_matrix(
                table[self.ingredient_names].to_numpy(dtype=np.float32))
            self.names += self.ingredient_names
        return self

    def transform(self, df):
        cat, num = self._values(df)
        blocks = [self.encoder.transform(cat),
                  sparse.csr_matrix(self.imputer.transform(num).astype(np.float32))]
        if "I" in self.features:
            idx = df["product_id"].map(self.product_index)
            if idx.isna().any():
                raise ValueError("ingredient lookup missing product")
            blocks.append(self.ingredient_matrix[idx.to_numpy(dtype=int)])
        return sparse.hstack(blocks, format="csr", dtype=np.float32)
