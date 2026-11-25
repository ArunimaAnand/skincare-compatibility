"""Load the frozen splits and build train-fitted LightGBM feature matrices."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.impute import SimpleImputer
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
    """Read only the necessary columns from CSE258/data/clean and CSE258/results."""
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
        if features not in {"P", "PS", "PSH", "PSHI", "PSI"}:
            raise ValueError("unknown ablation")
        if "I" in features and data.ingredients is None:
            raise ValueError("ingredient table required")
        self.data, self.features = data, features
        self.cats = data.metadata_categories + (["skin_type_clean"] if "S" in features else [])
        self.nums = data.metadata_numeric.copy()
        if "S" in features:
            self.nums += ["skin_claim_match", "skin_claim_mismatch"]
        if "H" in features:
            self.nums += HISTORY + ["log1p_" + c for c in COUNTS]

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
            for c in COUNTS:
                num["log1p_" + c] = np.log1p(df[c].astype(float))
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
