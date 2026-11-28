"""Compare reported baseline AP with available frozen predictions without fitting models."""
from pathlib import Path
import pandas as pd
from sklearn.metrics import average_precision_score
from src.modeling_experiments import align_predictions

REPORTED_AP = {
    'A': {'M0_global': .1872, 'M1_hist': .2478, 'LR_base': .2409,
          'LR_ingr': .2411, 'MF_author': .2269, 'MF_skin': .2444},
    'B': {'M0_global': .1536, 'M1_hist': .1779, 'LR_base': .2021, 'LR_ingr': .1981}}


def baseline_comparison(base):
    base = Path(base)
    rows = []
    for protocol, models in REPORTED_AP.items():
        reference = pd.read_csv(base / 'candidate_final' / f'pred_LGBM_PS_{protocol}.csv')
        for name, reported in models.items():
            path = base / 'results' / f'pred_{name}_{protocol}.csv'
            actual = None
            status = 'Reported; prediction artifact missing'
            if path.exists():
                pred = pd.read_csv(path)
                for column, value in [('model', name), ('protocol', protocol), ('split', 'test')]:
                    if column not in pred or not pred[column].eq(value).all():
                        raise ValueError(f'Invalid {column} metadata: {path}')
                align_predictions(reference, pred)
                actual = average_precision_score(pred.y_true, pred.y_prob)
                status = ('Verified from saved predictions' if abs(actual - reported) < .0001
                          else 'Discrepancy; retain both values')
            rows.append({'protocol': protocol, 'model': name, 'reported_ap': reported,
                         'verified_ap': actual, 'status': status})
    return pd.DataFrame(rows)
