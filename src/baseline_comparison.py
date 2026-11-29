"""Check Hannah's saved baseline results against her saved test predictions, without fitting models."""
from pathlib import Path
import pandas as pd
from sklearn.metrics import average_precision_score
from src.modeling_experiments import align_predictions


def _results_table(base):
    path = Path(base) / 'results' / 'baselines_results.csv'
    if not path.exists():
        raise FileNotFoundError(f"Hannah's results table is missing: {path}")
    return pd.read_csv(path)


def baseline_names(base, protocol):
    """Baselines Hannah ran on this split, in her table's order."""
    table = _results_table(base)
    return list(dict.fromkeys(table.loc[table['protocol'].eq(protocol), 'model']))


def reported_ap(base):
    """Test AP from Hannah's results table."""
    table = _results_table(base)
    table = table.loc[table['split'].eq('test')]
    return {(r.protocol, r.model): r.pr_auc for r in table.itertuples()}


def strongest_baseline(base, protocol):
    """Hannah's baseline with the highest validation PR-AUC (M0_global excluded)."""
    table = _results_table(base)
    val = table.loc[table['split'].eq('val') & table['protocol'].eq(protocol) & ~table['model'].eq('M0_global')]
    if val.empty:
        raise ValueError(f'no validation baselines for Split {protocol}')
    return val.loc[val['pr_auc'].idxmax(), 'model']


def baseline_comparison(base):
    base = Path(base)
    reported_table = reported_ap(base)
    rows = []
    for protocol in ('A', 'B'):
        models = baseline_names(base, protocol)
        reference = pd.read_csv(base / 'candidate_final' / f'pred_LGBM_PS_{protocol}.csv')
        for name in models:
            reported = reported_table.get((protocol, name))
            path = base / 'results' / f'pred_{name}_{protocol}.csv'
            actual = None
            status = 'Prediction artifact missing'
            if path.exists():
                pred = pd.read_csv(path)
                for column, value in [('model', name), ('protocol', protocol), ('split', 'test')]:
                    if column not in pred or not pred[column].eq(value).all():
                        raise ValueError(f'Invalid {column} metadata: {path}')
                align_predictions(reference, pred)
                actual = average_precision_score(pred.y_true, pred.y_prob)
                status = ('Verified from saved predictions' if reported is not None and abs(actual - reported) < .0001
                          else 'Saved predictions do not match the results table')
            rows.append({'protocol': protocol, 'model': name, 'reported_ap': reported,
                         'verified_ap': actual, 'status': status})
    return pd.DataFrame(rows)
