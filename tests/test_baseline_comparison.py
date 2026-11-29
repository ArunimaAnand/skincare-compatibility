import pandas as pd
import pytest
from src.baseline_comparison import baseline_comparison, baseline_names, strongest_baseline


def results_table(tmp_path):
    rows = []
    for protocol, models in {'A': ['M0_global', 'M1_hist', 'LR_base', 'MF_skin'], 'B': ['M0_global', 'LR_base']}.items():
        for i, model in enumerate(models):
            for split, ap in (('val', .2 + i / 100), ('test', .5)):
                rows.append({'model': model, 'protocol': protocol, 'split': split, 'pr_auc': ap})
    rows[2]['pr_auc'] = .9          # M1_hist on A validation: best
    pd.DataFrame(rows).to_csv(tmp_path / 'results' / 'baselines_results.csv', index=False)


def test_missing_artifacts_and_protocol_mismatch(tmp_path):
    (tmp_path / 'candidate_final').mkdir()
    (tmp_path / 'results').mkdir()
    with pytest.raises(FileNotFoundError):
        baseline_comparison(tmp_path)
    results_table(tmp_path)
    frame = pd.DataFrame({'row_id': ['r1', 'r2'], 'y_true': [0, 1], 'y_prob': [.1, .8]})
    for protocol in 'AB':
        frame.to_csv(tmp_path / 'candidate_final' / f'pred_LGBM_PS_{protocol}.csv', index=False)
    result = baseline_comparison(tmp_path)
    assert len(result) == 6
    assert result.verified_ap.isna().all()
    frame.assign(model='MF_skin', protocol='B', split='test').to_csv(
        tmp_path / 'results' / 'pred_MF_skin_A.csv', index=False)
    with pytest.raises(ValueError, match='protocol'):
        baseline_comparison(tmp_path)


def test_baselines_come_from_the_results_table(tmp_path):
    (tmp_path / 'results').mkdir()
    results_table(tmp_path)
    assert baseline_names(tmp_path, 'A') == ['M0_global', 'M1_hist', 'LR_base', 'MF_skin']
    assert baseline_names(tmp_path, 'B') == ['M0_global', 'LR_base']
    assert strongest_baseline(tmp_path, 'A') == 'M1_hist'     # validation, never M0_global or test
    assert strongest_baseline(tmp_path, 'B') == 'LR_base'
