import pandas as pd
import pytest

from src.ingredient_similarity import neighbor_risk


def test_ingredient_neighbors_use_training_rates_only():
    train = pd.DataFrame({"negative_n": [8, 1], "n": [10, 10]},
                         index=pd.Index(["a", "b"], name="product_id"))
    ingredients = pd.DataFrame({"product_id": ["a", "b", "c", "d"],
                                "ingr_x": [1, 0, 1, 0],
                                "ingr_y": [0, 1, 0, 0]})
    score = neighbor_risk(train, ["c", "d"], ingredients, k=1, alpha=0)
    assert score["c"] == pytest.approx(.8)
    assert score["d"] == pytest.approx(.45)
    with pytest.raises(ValueError, match="unseen"):
        neighbor_risk(train, ["a"], ingredients, k=1)
