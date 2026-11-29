import numpy as np
import pandas as pd
import pytest

from src.modeling_followup import (binary_metrics, choose_threshold, cluster_ap_interval,
                                  load_checked, top_fraction)


def test_top_fraction_flags_exactly_ten_percent_and_omits_constant_ranking():
    y = np.array([1, 0, 1, 0, 1, 0, 0, 0, 0, 0])
    p = np.array([.9, .2, .2, .2, .2, .2, .2, .2, .2, .2])
    result = top_fraction(y, p)
    assert result["precision_at_10pct"] == 1
    assert result["recall_at_10pct"] == pytest.approx(1 / 3)
    assert result["lift_at_10pct"] == pytest.approx(10 / 3)
    assert np.isnan(top_fraction(y, np.ones(10) * .2)["precision_at_10pct"])


def test_validation_threshold_and_binary_metrics():
    y = np.array([0, 0, 1, 1])
    p = np.array([.1, .4, .6, .9])
    threshold = choose_threshold(y, p)
    assert threshold == pytest.approx(.6)
    assert binary_metrics(y, p, threshold)["balanced_accuracy"] == 1


def test_saved_predictions_align_by_row_id(tmp_path):
    reference = pd.DataFrame({"row_id": ["a", "b"], "y_true": [0, 1],
                              "y_prob": [.2, .8]})
    swapped = pd.DataFrame({"row_id": ["b", "a"], "y_true": [1, 0],
                            "y_prob": [.7, .3]})
    path = tmp_path / "pred.csv"
    swapped.to_csv(path, index=False)
    aligned = load_checked(path, reference)
    assert aligned["row_id"].tolist() == ["a", "b"]
    assert aligned["y_prob"].tolist() == [.3, .7]
    swapped.loc[0, "y_true"] = 0
    swapped.to_csv(path, index=False)
    with pytest.raises(ValueError, match="labels differ"):
        load_checked(path, reference)


def test_cluster_ap_interval_is_reproducible():
    y = [0, 1, 0, 1, 0, 1]
    p = [.1, .8, .2, .7, .3, .9]
    clusters = ["a", "a", "b", "b", "c", "c"]
    left = cluster_ap_interval(y, p, clusters, repeats=20, seed=3)
    right = cluster_ap_interval(y, p, clusters, repeats=20, seed=3)
    assert np.array_equal(left, right)
    assert 0 <= left[0] <= left[1] <= 1
