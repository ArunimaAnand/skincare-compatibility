"""Read development study artifacts and report exploratory comparisons."""
import argparse
import json
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import precision_recall_curve, average_precision_score
from src.modeling_data import load_split, Design
from src.advanced_modeling import make_model
from src.modeling_experiments import align_predictions, family_bootstrap
from src.modeling_followup import top_fraction
from src.evaluation import evaluate


def report(base, output):
    metrics = pd.read_csv(output / 'study_metrics.csv')
    val = metrics.loc[metrics.partition.eq('val')].copy()
    cv = metrics.loc[~metrics.partition.eq('val')].groupby(['protocol','model']).pr_auc.agg(['mean','min','max'])
    val = val.merge(cv, on=['protocol','model'], how='left').rename(
        columns={'mean':'cv_ap_mean','min':'cv_ap_min','max':'cv_ap_max'})
    original = []
    for protocol in 'AB':
        for features in ['P','PS','PSH','PSHI','PSI']:
            choice = json.loads((base / 'validation' / f'{protocol}_{features}.json').read_text())['selected']
            original.append(dict(protocol=protocol,model='Original_LGBM_'+features,
                                 partition='val',family='Original LightGBM',features=features,
                                 seconds=choice['seconds'],trees=choice['best_iteration'],
                                 **choice['metrics']))
    baseline = pd.read_csv(base / 'results/baselines_results.csv')
    baseline = baseline.loc[baseline.split.eq('val')].copy()
    baseline['family'] = 'Hannah reported baseline'
    baseline['partition'] = 'val'
    # Source: Hannah's executed small-grid notebook; prediction artifacts still needed.
    mf = pd.DataFrame([dict(protocol='A',model='MF_author',pr_auc=.2541,family='Hannah reported MF'),
                       dict(protocol='A',model='MF_skin',pr_auc=.2609,family='Hannah reported MF')])
    combined = pd.concat([val,pd.DataFrame(original),baseline,mf],ignore_index=True)
    combined.to_csv(output / 'validation_comparison.csv',index=False)
    subgroup, intervals = [], []
    for protocol in 'AB':
        data = load_split(base,protocol)
        eligible = val.loc[val.protocol.eq(protocol) & val.features.eq('PS')]
        selected = {}
        for family in ['CatBoost','LightGBM']:
            choices = eligible.loc[eligible.family.eq(family)]
            winner = choices.loc[choices.pr_auc.idxmax(),'model']
            p = pd.read_csv(output / f'pred_{winner}_{protocol}_val.csv')
            truth = data.val[['row_id','y_negative']].rename(columns={'y_negative':'y_true'})
            truth['y_true'] = truth.y_true.astype(int)
            truth['y_prob'] = .5
            align_predictions(truth,p)
            selected[family] = p
            for skin,g in p.groupby('skin_type'):
                r = evaluate(g.y_true,g.y_prob)
                subgroup.append(dict(protocol=protocol,model=winner,skin_type=skin,
                                     **{k:r[k] for k in ['n','n_dissatisfied','pr_auc','brier']},
                                     **top_fraction(g.y_true,g.y_prob,row_ids=g.row_id)))
        fig, ax = plt.subplots(figsize=(6,4))
        for family, pred in selected.items():
            precision, recall, _ = precision_recall_curve(pred.y_true, pred.y_prob)
            ax.plot(recall, precision, label=family)
        ax.set(xlabel='Recall', ylabel='Precision', title=f'Split {protocol}: exploratory validation')
        ax.legend();fig.tight_layout()
        fig.savefig(output/f'validation_pr_{protocol}.png',dpi=160);plt.close(fig)
        choice = json.loads((base/'validation'/f'{protocol}_PS.json').read_text())['selected']
        design = Design(data,'PS').fit(data.train)
        original_model = make_model(choice['params'],n_estimators=choice['best_iteration'])
        original_model.fit(design.transform(data.train),data.train.y_negative.to_numpy(dtype=int))
        original_p = original_model.predict_proba(design.transform(data.val))[:,1]
        original_ap = average_precision_score(data.val.y_negative,original_p)
        if abs(original_ap - choice['metrics']['pr_auc']) > 1e-8:
            raise ValueError(f'Original PS validation reconstruction differs: {protocol} {original_ap}')
        selected['Original LightGBM PS'] = pd.DataFrame({'row_id':data.val.row_id,
            'y_true':data.val.y_negative.astype(int),'y_prob':original_p})
        if protocol == 'A':
            history_choices = val.loc[val.protocol.eq('A') & val.features.eq('PSH')]
            winner = history_choices.loc[history_choices.pr_auc.idxmax(),'model']
            selected['Tuned history PSH'] = pd.read_csv(output/f'pred_{winner}_A_val.csv')
            hchoice = json.loads((base/'validation'/'A_PSH.json').read_text())['selected']
            hdesign = Design(data,'PSH').fit(data.train)
            hmodel = make_model(hchoice['params'],n_estimators=hchoice['best_iteration'])
            hmodel.fit(hdesign.transform(data.train),data.train.y_negative.to_numpy(dtype=int))
            hp = hmodel.predict_proba(hdesign.transform(data.val))[:,1]
            if abs(average_precision_score(data.val.y_negative,hp)-hchoice['metrics']['pr_auc']) > 1e-8:
                raise ValueError('Original PSH validation reconstruction differs')
            selected['Original history PSH'] = pd.DataFrame({'row_id':data.val.row_id,
                'y_true':data.val.y_negative.astype(int),'y_prob':hp})
        cluster = 'product_id' if protocol=='A' else 'product_family_id'
        by_row = data.val.set_index('row_id')[cluster]
        pairs = [('CatBoost','LightGBM'),('CatBoost','Original LightGBM PS'),
                 ('LightGBM','Original LightGBM PS')]
        if protocol == 'A':
            pairs.append(('Tuned history PSH','Original history PSH'))
        for left,right in pairs:
            pair = align_predictions(selected[left],selected[right])
            interval = family_bootstrap(pair,by_row,repeats=100)
            intervals.append(dict(protocol=protocol,comparison=f'{left} minus {right}',
                                  note='Exploratory; intervals do not account for model selection',**interval))
    pd.DataFrame(subgroup).to_csv(output/'validation_subgroups.csv',index=False)
    (output/'validation_cluster_intervals.json').write_text(json.dumps(intervals,indent=2))
    fig,axes=plt.subplots(1,2,figsize=(12,5))
    for ax,protocol in zip(axes,'AB'):
        rows=combined.loc[combined.protocol.eq(protocol),['model','pr_auc']].dropna().sort_values('pr_auc')
        ax.barh(rows.model,rows.pr_auc,color='#7397b5')
        ax.set(title=f'Split {protocol}: exploratory validation AP',xlabel='Average precision')
        ax.tick_params(axis='y',labelsize=7)
    fig.tight_layout();fig.savefig(output/'validation_comparison.png',dpi=160);plt.close(fig)
    print(val[['protocol','model','pr_auc','brier','cv_ap_mean','trees']].round(5).to_string(index=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();report(args.base,args.output)
