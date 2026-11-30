"""Explicit-fold descriptive statistics and verified paired exploratory tests."""
import argparse
import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path
import numpy as np
from scipy.stats import t,ttest_rel


def summarize(root, render=True, validation_selected=False):
    groups={};runs={};issues=[]
    for file in sorted(root.glob('*/*/fold*/result.json')):
        run=file.parent;result=json.loads(file.read_text());config=json.loads((run/'config.json').read_text())
        if result.get('result_type')!='EXPERIMENT':continue
        variant,scene=run.parts[-3:-1];fold=config['fold'];key=(variant,scene)
        signature={k:config.get(k) for k in ('source_sha256','training_script_sha256','seed','epochs','patience','pooling','depth','alpha','lambda_link','lambda_entropy','lr','weight_decay','data_sha256')}
        if validation_selected:
            if config.get('validation_search_space') != [1e-4,5e-5,2e-5] or config.get('confirmation_epoch_cap') != 100:
                raise ValueError('Missing common validation search policy')
            if not result.get('selection_sha256') or not result.get('checkpoint_sha256'):
                raise ValueError('Missing frozen selection provenance')
            # Realized LR may differ between folds under one common selection procedure.
            signature.pop('lr');signature.pop('epochs')
            # Independent shards have different frozen ledgers but one common selection policy.
            signature.update(validation_search_space=config['validation_search_space'],epoch_cap=100)
        groups.setdefault(key,[]).append((fold,result,signature));runs[(variant,scene,fold)]=run
        analysis=run/'analysis/pu_sensitivity.json'
        if not analysis.exists():
            subprocess.run([sys.executable,str(Path(__file__).with_name('analyze_run.py')),'--run',str(run)],check=True)
    summaries=[];fold_rows=[]
    for (variant,scene),rows in groups.items():
        folds=[x[0] for x in rows]
        if len(set(folds))!=len(folds):raise ValueError('Duplicate fold IDs')
        if any(x[2]!=rows[0][2] for x in rows):raise ValueError(f'Mixed configs in {variant}/{scene}')
        complete=set(folds)==set(range(10))
        if not complete:issues.append({'variant':variant,'scene':scene,'missing_folds':sorted(set(range(10))-set(folds))})
        for fold,result,_ in rows:
            fold_rows.append({'variant':variant,'scene':scene,'fold':fold,**result['test']})
        for metric in rows[0][1]['test']:
            values=[r[1]['test'][metric] for r in rows]
            if any(v is None for v in values):continue
            a=np.array(values,dtype=float)
            if not np.isfinite(a).all():continue
            sd=float(a.std(ddof=1)) if len(a)>1 else None
            summaries.append({'variant':variant,'scene':scene,'metric':metric,'n_folds':len(a),'complete_10fold':complete,
                              'mean':float(a.mean()),'sample_sd':sd,'descriptive_t95_half_width':float(t.ppf(.975,len(a)-1)*sd/np.sqrt(len(a))) if sd is not None else None})
    comparisons=[]
    for (variant,scene),rows in groups.items():
        if variant=='main' or ("main",scene) not in groups:continue
        common=sorted(set(x[0] for x in rows)&set(x[0] for x in groups[('main',scene)]))
        verified=[]
        for fold in common:
            first=runs[('main',scene,fold)];second=runs[(variant,scene,fold)]
            a=np.load(first/'split_masks.npz');b=np.load(second/'split_masks.npz')
            if not all(np.array_equal(a[k],b[k]) for k in ('train','validation','test')):raise ValueError('Paired comparison split mismatch')
            ca=json.loads((first/'config.json').read_text());cb=json.loads((second/'config.json').read_text())
            if ca['seed']!=cb['seed'] or ca.get('data_sha256')!=cb.get('data_sha256'):raise ValueError('Paired comparison provenance mismatch')
            verified.append(fold)
        for metric in ('rmse','mae','spearman','pu_macro_map'):
            first=[json.loads((runs[('main',scene,f)]/'result.json').read_text())['test'][metric] for f in verified]
            second=[json.loads((runs[(variant,scene,f)]/'result.json').read_text())['test'][metric] for f in verified]
            if len(verified)>1 and all(x is not None for x in first+second):
                p=float(ttest_rel(first,second).pvalue)
                comparisons.append({'variant':variant,'scene':scene,'metric':metric,'folds':verified,'main_minus_control_mean':float(np.mean(np.array(first)-second)),
                                    'paired_t_p_unadjusted':p if np.isfinite(p) else None})
    # Holm family correction across reported comparisons; folds remain statistically dependent.
    ordered=sorted([x for x in comparisons if x['paired_t_p_unadjusted'] is not None],key=lambda x:x['paired_t_p_unadjusted'])
    running=0.
    for i,row in enumerate(ordered):
        running=max(running,min(1.,(len(ordered)-i)*row['paired_t_p_unadjusted']));row['holm_adjusted_p']=running
    out=root/'summary';out.mkdir(exist_ok=True)
    for name,records in [('fold_metrics',fold_rows),('mean_sd',summaries)]:
        if records:
            with (out/(name+'.csv')).open('w',newline='') as stream:
                writer=csv.DictWriter(stream,fieldnames=records[0].keys());writer.writeheader();writer.writerows(records)
    (out/'paired_tests.json').write_text(json.dumps({'comparisons':comparisons,'caveat':'Exploratory paired-fold t tests with Holm correction. CV training folds overlap; neither t intervals nor tests establish independent-sample inference.'},indent=2))
    (out/'completeness.json').write_text(json.dumps({'incomplete_groups':issues,'complete':bool(groups) and not issues,
                                                   'observed_groups':[list(k) for k in groups],'missing_entire_groups':'Use suite_status.json and configs/suite.json; completeness here concerns observed groups only.'},indent=2))
    if render and summaries:
        subprocess.run([sys.executable,str(Path(__file__).with_name('plot_results.py')),'--summary',str(out/'mean_sd.csv')],check=True)
    return out


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,required=True);parser.add_argument('--no-figures',action='store_true')
    parser.add_argument('--validation-selected',action='store_true',help='Require a common frozen per-fold LR search policy instead of identical realized LR')
    args=parser.parse_args();print(summarize(args.root,not args.no_figures,args.validation_selected))
