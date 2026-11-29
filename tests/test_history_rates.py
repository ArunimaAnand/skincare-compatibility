import numpy as np
import pandas as pd
import pytest

from src.history_features import HIST_K, history_features


def base_frame():
    # one category, skin type and brand. Days: a, b day 1; c, e day 2; d day 3; v day 2; w day 9.
    # Products: a, b, c, d are p0 (family f0 except d, f3); e is p1 (f4). v, w are p9 (f9).
    return pd.DataFrame({
        "row_id": list("abcdevw"),
        "product_id": ["p0", "p0", "p0", "p0", "p1", "p9", "p9"],
        "product_family_id": ["f0", "f1", "f0", "f3", "f4", "f9", "f9"],
        "skin_type_clean": ["dry"] * 7, "secondary_category": ["cream"] * 7, "brand_id": [1] * 7,
        "y_negative": [1, 0, 1, 0, 1, 0, 1],
        "day": pd.to_datetime(["2020-01-01", "2020-01-01", "2020-01-02", "2020-01-03",
                               "2020-01-02", "2020-01-02", "2020-01-09"]),
    })


SPLIT = pd.DataFrame({"row_id": list("abcdevw"), "split": ["train"] * 5 + ["val", "val"]})


def test_rows_use_only_strictly_earlier_days():
    out = history_features(base_frame(), SPLIT).set_index("row_id")
    assert out.loc["a", "n_prod"] == 0 and out.loc["b", "n_prod"] == 0   # day 1 sees nothing
    assert out.loc["c", "n_prod"] == 2          # p0 on day 1, not e (same day)
    assert out.loc["d", "n_prod"] == 3          # p0 on days 1-2
    parent = out.loc["d", "hist_cat"]
    assert out.loc["d", "hist_prod"] == pytest.approx((2 + HIST_K * parent) / (3 + HIST_K))
    assert out.loc["d", "hist_global"] == pytest.approx(3 / 4)            # a, b, c, e
    assert out.loc["v", "n_brand"] == 2 and out.loc["w", "n_brand"] == 5  # validation: earlier training only


def test_family_exclusion_applies_to_training_rows_only():
    out = history_features(base_frame(), SPLIT, exclude="product_family_id").set_index("row_id")
    assert out.loc["c", "n_brand"] == 1         # b only: a is c's own family, e is the same day
    assert out.loc["c", "n_prod"] == 1          # b is the same product, another family
    assert out.loc["w", "n_brand"] == 5         # validation rows are not affected


def test_labels_from_the_same_or_later_days_never_count():
    rng = np.random.default_rng(0)
    n = 500
    frame = pd.DataFrame({
        "row_id": [f"r{i:03d}" for i in range(n)],
        "product_id": rng.integers(0, 30, n).astype(str),
        "product_family_id": rng.integers(0, 40, n).astype(str),
        "skin_type_clean": rng.choice(["dry", "oily"], n),
        "secondary_category": rng.choice(["cream", "serum"], n),
        "brand_id": rng.integers(0, 6, n),
        "y_negative": rng.integers(0, 2, n),
        "day": pd.to_datetime("2020-01-01") + pd.to_timedelta(rng.integers(0, 30, n), unit="D"),
    })
    split = pd.DataFrame({"row_id": frame.row_id, "split": ["train"] * 400 + ["val"] * 100})
    cutoff = pd.Timestamp("2020-01-15")
    later = (frame.day >= cutoff).to_numpy()
    flipped = frame.assign(y_negative=np.where(later, 1 - frame.y_negative, frame.y_negative))
    for exclude in (None, "product_family_id"):
        a = history_features(frame, split, exclude).set_index("row_id")
        b = history_features(flipped, split, exclude).set_index("row_id")
        day = frame.set_index("row_id").loc[a.index, "day"]
        keep = (day < cutoff) & (day > frame.day.min())   # first-day rows use the overall training rate
        assert keep.sum() > 100
        pd.testing.assert_frame_equal(a.loc[keep], b.loc[keep])
