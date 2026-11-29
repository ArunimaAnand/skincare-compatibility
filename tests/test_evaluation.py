import pandas as pd
import pytest

from src.evaluation import evaluate, load_predictions


def test_saved_predictions_keep_review_ids_and_labels(tmp_path):
    path = tmp_path / "pred_lr_A.csv"
    result = evaluate([1, 0, 1], [0.8, 0.1, 0.6],
                      groups=["dry", "oily", "dry"], row_ids=["r3", "r1", "r2"],
                      model_name="LR", protocol="A", save_to=path)
    saved = pd.read_csv(path)
    assert result["n"] == 3
    assert saved["row_id"].tolist() == ["r3", "r1", "r2"]
    assert saved["y_true"].tolist() == [1, 0, 1]
    assert saved["skin_type"].tolist() == ["dry", "oily", "dry"]
    with pytest.raises(ValueError, match="row_ids"):
        evaluate([1, 0], [0.8, 0.1], row_ids=["r1", "r1"], save_to=path)


def test_prediction_loader_checks_labels_by_id(tmp_path):
    first = pd.DataFrame({"row_id": ["r1", "r2"], "y_true": [0, 1],
                          "y_prob": [0.2, 0.8], "model": ["A", "A"]})
    second = pd.DataFrame({"row_id": ["r2", "r1"], "y_true": [1, 0],
                           "y_prob": [0.7, 0.3], "model": ["B", "B"]})
    first.to_csv(tmp_path / "pred_A.csv", index=False)
    second.to_csv(tmp_path / "pred_B.csv", index=False)
    assert set(load_predictions(str(tmp_path / "pred_*.csv"))) == {"A", "B"}
    second.loc[0, "y_true"] = 0
    second.to_csv(tmp_path / "pred_B.csv", index=False)
    with pytest.raises(ValueError, match="Different row IDs or labels"):
        load_predictions(str(tmp_path / "pred_*.csv"))
