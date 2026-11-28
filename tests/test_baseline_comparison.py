import pandas as pd
import pytest
from src.baseline_comparison import baseline_comparison


def test_missing_artifacts_and_protocol_mismatch(tmp_path):
    (tmp_path / 'candidate_final').mkdir()
    (tmp_path / 'results').mkdir()
    frame = pd.DataFrame({'row_id': ['r1', 'r2'], 'y_true': [0, 1], 'y_prob': [.1, .8]})
    for protocol in 'AB':
        frame.to_csv(tmp_path / 'candidate_final' / f'pred_LGBM_PS_{protocol}.csv', index=False)
    result = baseline_comparison(tmp_path)
    assert len(result) == 10
    assert result.verified_ap.isna().all()
    frame.assign(model='MF_skin', protocol='B', split='test').to_csv(
        tmp_path / 'results' / 'pred_MF_skin_A.csv', index=False)
    with pytest.raises(ValueError, match='protocol'):
        baseline_comparison(tmp_path)
