import numpy as np
import pandas as pd
import pytest

from src.modeling_data import (COUNTS, HISTORY, HISTORY_K, Design, apply_history_mode,
                               assemble, past_only_history)
from tests.test_advanced_modeling import sample


def train_frame():
    # p0: days 1, 1, 2, 3 ; p1: day 2 (all dry, same brand and category)
    return pd.DataFrame({
        "row_id": ["a", "b", "c", "d", "e"],
        "product_id": ["p0", "p0", "p0", "p0", "p1"],
        "skin_type_clean": ["dry"] * 5,
        "secondary_category": ["cream"] * 5,
        "brand_id": [1] * 5,
        "y_negative": [1, 0, 1, 0, 1],
        **{c: [0.5] * 5 for c in HISTORY},
        **{c: [99] * 5 for c in COUNTS},
    })


def days():
    return pd.Series(pd.to_datetime(["2020-01-01", "2020-01-01", "2020-01-02",
                                     "2020-01-03", "2020-01-02"]), index=list("abcde"))


def test_past_only_uses_strictly_earlier_days():
    out = past_only_history(train_frame(), days()).set_index("row_id")
    # day 1 rows see nothing, not even each other
    assert out.loc["a", "n_prod"] == 0 and out.loc["b", "n_prod"] == 0
    assert out.loc["a", "hist_prod"] == pytest.approx(out.loc["a", "hist_cat"])
    # day 2 row of p0 sees the two day-1 reviews (1 negative), not p1's same-day review
    assert out.loc["c", "n_prod"] == 2 and out.loc["c", "n_cat"] == 2
    # day 3 row sees days 1-2 of p0: labels 1, 0, 1
    parent = out.loc["d", "hist_cat"]
    assert out.loc["d", "n_prod"] == 3
    assert out.loc["d", "hist_prod"] == pytest.approx((2 + HISTORY_K * parent) / (3 + HISTORY_K))
    # global rate on day 3 = earlier days' labels (1, 0, 1, 1) -> 0.75
    assert out.loc["d", "hist_global"] == pytest.approx(0.75)


def test_past_only_never_reads_own_or_later_labels():
    base = past_only_history(train_frame(), days()).set_index("row_id")
    flipped = train_frame()
    flipped.loc[flipped.row_id == "d", "y_negative"] = 1   # change the latest label
    after = past_only_history(flipped, days()).set_index("row_id")
    # Rows after the first day never see a later label. First-day rows (a, b) use the documented
    # constant fallback (overall training rate), so they are excluded here.
    later = ["c", "d", "e"]
    pd.testing.assert_frame_equal(base.loc[later].drop(columns="y_negative"),
                                  after.loc[later].drop(columns="y_negative"))


def test_original_mode_leaves_features_untouched():
    reviews, products, split, history, ingredients, _ = sample("A")
    data = assemble(reviews, products, split, history, "A", ingredients)
    before = data.train.copy()
    apply_history_mode(data, "original")
    pd.testing.assert_frame_equal(before, data.train)
    assert data.use_history_counts


def test_split_b_consistent_drops_count_features():
    reviews, products, split, history, ingredients, manifest = sample("B")
    data = assemble(reviews, products, split, history, "B", ingredients, manifest)
    apply_history_mode(data, "consistent")
    names = Design(data, "PSH").fit(data.train).names
    assert not any(n.startswith("log1p_n_") for n in names)
    assert all(h in names for h in HISTORY)


def test_split_a_consistent_rejects_evaluation_rows_before_training():
    reviews, products, split, history, ingredients, _ = sample("A")
    data = assemble(reviews, products, split, history, "A", ingredients)
    d = pd.Series(pd.to_datetime(["2020-01-05", "2020-01-06", "2020-01-01",
                                  "2020-01-07", "2020-01-08", "2020-01-09"]),
                  index=[f"r{i}" for i in range(6)])
    with pytest.raises(ValueError, match="after all training rows"):
        apply_history_mode(data, "consistent", d)
