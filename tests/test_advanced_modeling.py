import numpy as np
import pandas as pd
import pytest

from src.modeling_data import COUNTS, FLAGS, HISTORY, SKIN_CLAIMS, Design, assemble
from src.modeling_experiments import align_predictions, family_bootstrap, prediction_frame
from src.advanced_modeling import make_model


def sample(protocol="A"):
    reviews = pd.DataFrame({
        "row_id": [f"r{i}" for i in range(6)],
        "product_id": ["p0", "p0", "p1", "p2", "p1", "p2"],
        "skin_type_clean": ["dry", "oily", "dry", "oily", "normal", "unknown"],
        "y_negative": [0, 1, 0, 1, 1, 0],
        "rating": [5, 1, 5, 1, 2, 5],
        "review_text": ["not a feature"] * 6,
    })
    products = pd.DataFrame({
        "product_id": ["p0", "p1", "p2"],
        "product_family_id": ["f0", "f1", "f2"],
        "brand_id": [1, 2, 3],
        "secondary_category": ["cream", "serum", "cream"],
        "tertiary_category": ["face", "face", "body"],
        "price_usd": [20, 40, 60],
        "price_band": [1, 2, 3],
        **{c: [0, 1, 0] for c in FLAGS + SKIN_CLAIMS},
        "hl_hydrating": [1, 0, 0],
    })
    history = pd.DataFrame({"row_id": reviews.row_id,
                            **{c: [0.2] * 6 for c in HISTORY},
                            **{c: [1] * 6 for c in COUNTS}})
    split = pd.DataFrame({"row_id": reviews.row_id,
                          "split": ["train", "train", "val", "test", "val", "test"]})
    if protocol == "A":
        split["product_in_train"] = [True, True, False, False, False, False]
        # One known-product validation row and one unseen-product test row
        reviews.loc[2, "product_id"] = "p0"
        split.loc[2, "product_in_train"] = True
        manifest = None
    else:
        # Split B: f0 has training reviews; f1 and f2 are new families
        split["family_in_train"] = [True, True, False, False, False, False]
        manifest = pd.DataFrame({"product_id": products.product_id,
                                 "product_family_id": products.product_family_id,
                                 "family_in_train": [True, False, False]})
    ingredients = pd.DataFrame({"product_id": products.product_id,
                                "ingredients_missing": [0, 0, 1],
                                "ingr_water": [1.0, 0.5, 0.0]})
    return reviews, products, split, history, ingredients, manifest


def test_a_keeps_train_and_only_known_holdout():
    reviews, products, split, history, ingredients, _ = sample()
    data = assemble(reviews, products, split, history, "A", ingredients)
    assert data.train.row_id.tolist() == ["r0", "r1"]
    assert data.val.row_id.tolist() == ["r2"]
    assert data.test.empty
    design = Design(data, "PSHI").fit(data.train)
    x = design.transform(data.val)
    assert x.shape == (1, len(design.names))
    assert not any(n in design.names for n in ["rating", "review_text", "row_id", "product_id", "y_negative"])


def test_b_scores_only_new_families_and_rejects_mismatches():
    reviews, products, split, history, ingredients, manifest = sample("B")
    data = assemble(reviews, products, split, history, "B", ingredients, manifest)
    assert data.train.row_id.tolist() == ["r0", "r1"]
    assert data.val.row_id.tolist() == ["r2", "r4"] and len(data.test) == 2
    # an evaluation row of a family that has training reviews belongs to Split A, not Split B
    known = reviews.copy()
    known.loc[2, "product_id"] = "p0"
    flags = split.copy()
    flags.loc[2, "family_in_train"] = True
    data = assemble(known, products, flags, history, "B", ingredients, manifest)
    assert data.val.row_id.tolist() == ["r4"]
    # a family flag that disagrees with the training rows fails
    with pytest.raises(ValueError, match="family flag"):
        assemble(known, products, split, history, "B", ingredients, manifest)
    bad = manifest.copy()
    bad.loc[1, "family_in_train"] = True
    with pytest.raises(ValueError, match="split_B_products"):
        assemble(reviews, products, split, history, "B", ingredients, bad)


def test_joins_and_labels_fail_closed():
    reviews, products, split, history, ingredients, _ = sample()
    with pytest.raises(ValueError, match="row_id values do not match"):
        assemble(reviews, products, split.iloc[:-1], history, "A")
    reviews.loc[0, "y_negative"] = np.nan
    with pytest.raises(ValueError, match="explicit 0/1"):
        assemble(reviews, products, split, history, "A")


def test_encoder_and_imputer_fit_train_only():
    reviews, products, split, history, ingredients, manifest = sample("B")
    data = assemble(reviews, products, split, history, "B", ingredients, manifest)
    design = Design(data, "PSI").fit(data.train)
    assert "brand_id_2" not in design.names
    assert "brand_id_3" not in design.names
    assert "ingr_water" in design.names
    assert np.isfinite(design.transform(data.test).data).all()
    assert design.transform(data.test).dtype == np.float32


def test_predictions_align_by_id_and_check_labels():
    reviews, products, split, history, ingredients, manifest = sample("B")
    data = assemble(reviews, products, split, history, "B", ingredients, manifest)
    first = prediction_frame(data.test, [0.3, 0.8], "first", "B")
    second = prediction_frame(data.test.iloc[::-1], [0.8, 0.3], "second", "B")
    pair = align_predictions(first, second)
    assert pair.row_id.tolist() == first.row_id.tolist()
    assert np.allclose(pair.y_prob_left, pair.y_prob_right)
    second.iloc[0, second.columns.get_loc("y_true")] = 1 - second.iloc[0]["y_true"]
    with pytest.raises(ValueError, match="labels differ"):
        align_predictions(first, second)


def test_lightgbm_probability_smoke():
    reviews, products, split, history, ingredients, manifest = sample("B")
    data = assemble(reviews, products, split, history, "B", ingredients, manifest)
    design = Design(data, "PSI").fit(data.train)
    # Tiny fake data only checks the estimator accepts the sparse matrix
    x = design.transform(pd.concat([data.train, data.val, data.test]))
    y = pd.concat([data.train, data.val, data.test]).y_negative.to_numpy(dtype=int)
    model = make_model({"num_leaves": 3, "min_child_samples": 1, "reg_lambda": 1}, n_estimators=3)
    model.fit(x, y)
    p = model.predict_proba(x)[:, 1]
    assert np.isfinite(p).all() and ((0 <= p) & (p <= 1)).all()


def test_family_bootstrap_uses_aligned_rows():
    left = pd.DataFrame({"row_id": ["r1", "r2", "r3", "r4"],
                         "y_true": [1, 0, 1, 0], "y_prob": [0.9, 0.1, 0.8, 0.2]})
    right = left.assign(y_prob=[0.4, 0.6, 0.3, 0.7])
    pair = align_predictions(left, right)
    families = pd.Series({"r1": "f1", "r2": "f1", "r3": "f2", "r4": "f2"})
    result = family_bootstrap(pair, families, repeats=20)
    assert result["n_families"] == 2
    assert result["delta_ap"] > 0
    assert result["repeats"] == 20


def test_leaky_community_favorite_column_is_refused():
    reviews, products, split, history, ingredients, _ = sample()
    products["hl_community_favorite"] = [0, 1, 0]
    with pytest.raises(ValueError, match="leaky"):
        assemble(reviews, products, split, history, "A", ingredients)
