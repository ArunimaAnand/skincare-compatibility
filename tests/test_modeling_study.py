import numpy as np
import pandas as pd
from src.modeling_study import development_folds, LGB_GRID, NativeDesign
from types import SimpleNamespace


def test_b_folds_keep_families_separate():
    frame = pd.DataFrame({'product_family_id': ['a','a','b','b','c','d']})
    for train, val in development_folds(frame, 'B'):
        assert not set(frame.iloc[train].product_family_id) & set(frame.iloc[val].product_family_id)


def test_a_folds_keep_equal_timestamps_together():
    frame = pd.DataFrame({'row_id': [f'r{i}' for i in range(20)]})
    times = pd.Series(pd.date_range('2020-01-01', periods=10).repeat(2),index=frame.row_id)
    for train, val in development_folds(frame, 'A', times):
        assert times.iloc[train].max() < times.iloc[val].min()
        assert not set(train) & set(val)


def test_eight_fixed_configs():
    assert len(LGB_GRID) == len(set(LGB_GRID)) == 8


def test_native_design_train_medians_and_forbidden_fields():
    data = SimpleNamespace(metadata_categories=['brand_id'], metadata_numeric=['price_usd'])
    train = pd.DataFrame({'brand_id': ['a','b'], 'price_usd': [10.,30.],
                          'skin_type_clean': ['dry','oily'], 'has_skin_claim': [0,0],
                          **{f'best_for_{s}': [0,0] for s in ['dry','oily','normal','combination']}})
    design = NativeDesign(data).fit(train)
    val = train.iloc[:1].copy()
    val['price_usd'] = np.nan
    val['brand_id'] = 'unseen'
    val['rating'] = 5
    val['product_id'] = 'forbidden'
    transformed = design.transform(val)
    assert transformed.price_usd.iloc[0] == np.median(np.log1p([10.,30.]))
    assert 'rating' not in transformed and 'product_id' not in transformed
    assert transformed.brand_id.iloc[0] == 'unseen'


def test_study_refuses_to_overwrite_existing_outputs(tmp_path):
    import pytest
    from src.modeling_study import run
    sentinel = tmp_path / 'existing.csv'
    sentinel.write_text('keep me')
    with pytest.raises(FileExistsError):
        run(tmp_path / 'absent_inputs', tmp_path)
    assert sentinel.read_text() == 'keep me'
