import numpy as np
import pandas as pd
import pytest

from src.modeling_data import (COUNTS, HISTORY, HISTORY_K, Design, assemble,
                               make_history_consistent, past_only_history)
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


def test_split_b_drops_count_features():
    reviews, products, split, history, ingredients, manifest = sample("B")
    data = assemble(reviews, products, split, history, "B", ingredients, manifest)
    make_history_consistent(data)
    names = Design(data, "PSH").fit(data.train).names
    assert not any(n.startswith("log1p_n_") for n in names)
    assert all(h in names for h in HISTORY)


def test_split_a_rejects_evaluation_rows_before_training():
    reviews, products, split, history, ingredients, _ = sample("A")
    data = assemble(reviews, products, split, history, "A", ingredients)
    d = pd.Series(pd.to_datetime(["2020-01-05", "2020-01-06", "2020-01-01",
                                  "2020-01-07", "2020-01-08", "2020-01-09"]),
                  index=[f"r{i}" for i in range(6)])
    with pytest.raises(ValueError, match="after all training rows"):
        make_history_consistent(data, d)


def reviewer_data(protocol):
    from types import SimpleNamespace
    train = pd.DataFrame({"row_id": ["a", "b", "c", "d", "e"],
                          "product_family_id": ["f0", "f1", "f2", "f3", "f4"],
                          "y_negative": [1, 0, 1, 0, 1]})
    val = pd.DataFrame({"row_id": ["v"], "product_family_id": ["f9"], "y_negative": [0]})
    return SimpleNamespace(protocol=protocol, train=train, val=val, test=None,
                           use_reviewer_count=True)


AUTHORS = pd.Series(["u1", "u1", "u1", "u2", "u1", "u1"], index=list("abcdev"))


def test_reviewer_history_split_a_uses_only_earlier_days():
    from src.modeling_data import REVIEWER_K, reviewer_history
    d = days()                                 # a, b on day 1; c, e on day 2; d on day 3
    out = reviewer_history(reviewer_data("A"), AUTHORS, d).train.set_index("row_id")
    prior = 3 / 5
    assert out.loc["a", "rev_n"] == 0 and out.loc["b", "rev_n"] == 0
    # c and e (u1, day 2) see a and b only: one negative out of two
    assert out.loc["c", "rev_n"] == 2
    assert out.loc["c", "rev_rate"] == pytest.approx((1 + REVIEWER_K * prior) / (2 + REVIEWER_K))
    assert out.loc["d", "rev_n"] == 0          # u2 has no earlier review
    flipped = reviewer_data("A")
    flipped.train.loc[flipped.train.row_id == "e", "y_negative"] = 0
    again = reviewer_history(flipped, AUTHORS, d).train.set_index("row_id")
    assert again.loc["c", "rev_n"] == out.loc["c", "rev_n"]   # same-day label is never read


def test_reviewer_history_split_b_excludes_own_family_and_count():
    from src.modeling_data import reviewer_history
    data = reviewer_history(reviewer_data("B"), AUTHORS)
    out = data.train.set_index("row_id")
    # each family is its own fold here, so a u1 row sees the other three u1 reviews
    assert out.loc["a", "rev_n"] == 3 and out.loc["d", "rev_n"] == 0
    assert not data.use_reviewer_count
    # evaluation rows use every training review of the reviewer
    assert data.val.loc[0, "rev_n"] == 4
