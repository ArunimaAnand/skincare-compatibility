import numpy as np
import pandas as pd
import pytest

from src.modeling_data import (COUNTS, HISTORY, HISTORY_K, Design, assemble,
                               make_history_consistent, past_only_history, past_only_history_b)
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
    d = pd.Series(pd.to_datetime([f"2020-01-0{i + 1}" for i in range(6)]), index=[f"r{i}" for i in range(6)])
    make_history_consistent(data, d)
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
    # a, b day 1; c, e day 2; d day 3 (see days()). Families: a and c share f0.
    train = pd.DataFrame({"row_id": ["a", "b", "c", "d", "e"],
                          "product_family_id": ["f0", "f1", "f0", "f3", "f4"],
                          "y_negative": [1, 0, 1, 0, 1]})
    val = pd.DataFrame({"row_id": ["v", "w"], "product_family_id": ["f9", "f9"], "y_negative": [0, 1]})
    return SimpleNamespace(protocol=protocol, train=train, val=val, test=None)


AUTHORS = pd.Series(["u1", "u1", "u1", "u2", "u1", "u1", "u1"], index=list("abcdevw"))


def all_days():
    d = days()
    return pd.concat([d, pd.Series(pd.to_datetime(["2020-01-02", "2020-01-09"]), index=["v", "w"])])


def implied_negatives(frame, prior):
    from src.modeling_data import REVIEWER_K
    return frame["rev_rate"] * (frame["rev_n"] + REVIEWER_K) - REVIEWER_K * prior


def test_reviewer_history_split_a_uses_only_earlier_days():
    from src.modeling_data import REVIEWER_K, reviewer_history
    out = reviewer_history(reviewer_data("A"), AUTHORS, all_days()).train.set_index("row_id")
    prior = 3 / 5
    assert out.loc["a", "rev_n"] == 0 and out.loc["b", "rev_n"] == 0
    # c and e (u1, day 2) see a and b only: one negative out of two, never each other
    assert out.loc["c", "rev_n"] == 2 and out.loc["e", "rev_n"] == 2
    assert out.loc["c", "rev_rate"] == pytest.approx((1 + REVIEWER_K * prior) / (2 + REVIEWER_K))
    assert out.loc["d", "rev_n"] == 0


def test_reviewer_history_split_b_excludes_own_family_and_later_days():
    from src.modeling_data import reviewer_history
    out = reviewer_history(reviewer_data("B"), AUTHORS, all_days()).train.set_index("row_id")
    # c (family f0, day 2) sees b only: a is in its own family, e is the same day
    assert out.loc["c", "rev_n"] == 1
    assert implied_negatives(out.loc[["c"]], 3 / 5).iloc[0] == pytest.approx(0)
    assert out.loc["e", "rev_n"] == 2          # a and b, both earlier, other families


def test_evaluation_rows_only_see_earlier_training_reviews():
    from src.modeling_data import reviewer_history
    for protocol in "AB":
        val = reviewer_history(reviewer_data(protocol), AUTHORS, all_days()).val.set_index("row_id")
        assert val.loc["v", "rev_n"] == 2      # day 2: sees a, b (day 1), not c, e (same day)
        assert val.loc["w", "rev_n"] == 4      # day 9: sees all four u1 training reviews


def test_reviewer_history_ignores_labels_from_the_same_or_later_days():
    """Flip every label dated on/after a cutoff: features of rows before the cutoff must not move."""
    from types import SimpleNamespace
    from src.modeling_data import reviewer_history
    rng = np.random.default_rng(0)
    n = 400
    ids = [f"r{i}" for i in range(n)]
    d = pd.Series(pd.to_datetime("2020-01-01") + pd.to_timedelta(rng.integers(0, 30, n), unit="D"), index=ids)
    authors = pd.Series(rng.integers(0, 25, n).astype(str), index=ids)
    y = rng.integers(0, 2, n)
    frame = pd.DataFrame({"row_id": ids, "product_family_id": rng.integers(0, 40, n).astype(str),
                          "y_negative": y})
    cutoff = pd.Timestamp("2020-01-15")
    for protocol in "AB":
        def build(labels):
            f = frame.assign(y_negative=labels)
            return reviewer_history(SimpleNamespace(protocol=protocol, train=f.iloc[:300].reset_index(drop=True),
                                                    val=f.iloc[300:].reset_index(drop=True), test=None),
                                    authors, d)
        later = d.loc[frame.row_id].to_numpy() >= cutoff.to_datetime64()
        base = build(y)
        flipped = build(np.where(later, 1 - y, y))
        for part, prior_b, prior_f in (("train", y[:300].mean(), np.where(later, 1 - y, y)[:300].mean()),
                                       ("val", y[:300].mean(), np.where(later, 1 - y, y)[:300].mean())):
            b, f = getattr(base, part), getattr(flipped, part)
            early = b["row_id"].map(d) < cutoff
            assert early.sum() > 20
            pd.testing.assert_series_equal(b.loc[early, "rev_n"], f.loc[early, "rev_n"])
            np.testing.assert_allclose(implied_negatives(b[early], prior_b),
                                       implied_negatives(f[early], prior_f), atol=1e-9)


def history_b_data():
    from types import SimpleNamespace
    # one category/skin type/brand; families: a, c in f0. Days: a, b 1; c, e 2; d 3 (days()).
    cols = {"secondary_category": "cream", "skin_type_clean": "dry", "brand_id": 1}
    train = pd.DataFrame({"row_id": list("abcde"), "product_family_id": ["f0", "f1", "f0", "f3", "f4"],
                          "y_negative": [1, 0, 1, 0, 1], **cols})
    val = pd.DataFrame({"row_id": ["v", "w"], "product_family_id": ["f9", "f9"], "y_negative": [0, 1], **cols})
    return SimpleNamespace(protocol="B", train=train, val=val, test=None)


def test_split_b_history_uses_earlier_days_and_other_families():
    data = past_only_history_b(history_b_data(), all_days())
    tr = data.train.set_index("row_id")
    assert tr.loc["a", "n_brand"] == 0 and tr.loc["b", "n_brand"] == 0   # day 1 sees nothing
    assert tr.loc["c", "n_brand"] == 1        # day 2, family f0: b only (a is own family, e same day)
    assert tr.loc["e", "n_brand"] == 2        # a and b
    assert tr.loc["d", "n_brand"] == 4        # a, b, c, e
    # c's only visible review (b) is positive-recommend: rate pulled below the parent
    assert tr.loc["c", "hist_brand"] == pytest.approx((0 + HISTORY_K * tr.loc["c", "hist_cat"]) / (1 + HISTORY_K))
    assert (tr["hist_prod"] == tr["hist_cat"]).all() and (tr["n_prod"] == 0).all()
    val = data.val.set_index("row_id")
    assert val.loc["v", "n_brand"] == 2       # day 2: a, b only
    assert val.loc["w", "n_brand"] == 5       # day 9: all training reviews
    assert val.loc["w", "hist_global"] == pytest.approx(3 / 5)


def test_split_b_history_ignores_labels_from_the_same_or_later_days():
    """Flip every label dated on/after a cutoff: history of rows before the cutoff must not move."""
    from types import SimpleNamespace
    rng = np.random.default_rng(1)
    n = 500
    ids = [f"r{i}" for i in range(n)]
    d = pd.Series(pd.to_datetime("2020-01-01") + pd.to_timedelta(rng.integers(0, 30, n), unit="D"), index=ids)
    frame = pd.DataFrame({"row_id": ids, "product_family_id": rng.integers(0, 40, n).astype(str),
                          "secondary_category": rng.choice(["cream", "serum"], n),
                          "skin_type_clean": rng.choice(["dry", "oily"], n),
                          "brand_id": rng.integers(0, 6, n), "y_negative": rng.integers(0, 2, n)})
    cutoff = pd.Timestamp("2020-01-15")
    later = d.loc[frame.row_id].to_numpy() >= cutoff.to_datetime64()
    cols = ["hist_cat", "hist_cat_skin", "hist_brand", "n_cat", "n_cat_skin", "n_brand"]

    def build(labels):
        f = frame.assign(y_negative=labels)
        return past_only_history_b(SimpleNamespace(protocol="B", train=f.iloc[:400].reset_index(drop=True),
                                                   val=f.iloc[400:].reset_index(drop=True), test=None), d)
    y = frame["y_negative"].to_numpy()
    base, flipped = build(y), build(np.where(later, 1 - y, y))
    for part in ("train", "val"):
        b, f = getattr(base, part), getattr(flipped, part)
        early = (b["row_id"].map(d) < cutoff).to_numpy()
        assert early.sum() > 20
        # hist_global falls back to the overall training rate only when nothing is earlier;
        # compare rows that have earlier reviews (all early rows after day 1)
        has_past = early & (b["row_id"].map(d) > d.min()).to_numpy()
        np.testing.assert_allclose(b.loc[has_past, cols].to_numpy(float),
                                   f.loc[has_past, cols].to_numpy(float), atol=1e-12)
