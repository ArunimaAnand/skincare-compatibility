"""Exploratory cold-start ingredient-neighbor baseline, evaluated on validation only."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.metrics.pairwise import cosine_similarity

from src.modeling_data import load_split


def neighbor_risk(train_products, val_products, ingredients, k, alpha=20):
    """Use only training product labels and the frozen train-fitted ingredient table."""
    p0 = train_products["negative_n"].sum() / train_products["n"].sum()
    table = ingredients.set_index("product_id")
    columns = [c for c in table if c.startswith("ingr_")]
    train_ids = train_products.index
    val_ids = pd.Index(val_products)
    if len(train_ids.intersection(val_ids)):
        raise ValueError("validation products must be unseen")
    sim = cosine_similarity(table.loc[val_ids, columns], table.loc[train_ids, columns])
    rate = ((train_products["negative_n"] + alpha * p0) /
            (train_products["n"] + alpha)).to_numpy(dtype=float)
    scores = []
    for row in sim:
        nearest = np.argsort(-row, kind="stable")[:k]
        weights = row[nearest]
        scores.append(np.dot(weights, rate[nearest]) / weights.sum() if weights.sum() else p0)
    return pd.Series(scores, index=val_ids, name="y_prob")


def run(base, output):
    output.mkdir(parents=True, exist_ok=True)
    data = load_split(base, "B", with_ingredients=True)
    train_products = data.train.groupby("product_id")["y_negative"].agg(
        negative_n="sum", n="size")
    val_ids = data.val["product_id"].drop_duplicates()
    rows = []
    for k in (5, 20, 50):
        by_product = neighbor_risk(train_products, val_ids, data.ingredients, k)
        probability = data.val["product_id"].map(by_product).to_numpy(dtype=float)
        y = data.val["y_negative"].to_numpy(dtype=int)
        rows.append({"k": k, "alpha": 20, "val_ap": average_precision_score(y, probability),
                     "val_brier": brier_score_loss(y, probability)})
    pd.DataFrame(rows).to_csv(output / "ingredient_similarity_validation_B.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.base, args.output)
