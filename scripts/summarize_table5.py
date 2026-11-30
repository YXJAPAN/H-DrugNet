"""Traceable Table5, with pending cells until each declared ten-fold row completes."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
from scipy.stats import t, ttest_rel

ROOT=Path(__file__).resolve().parents[1]
METRICS=['pu_macro_map','pu_micro_auc','pu_macro_ndcg10','pu_macro_precision15','pu_macro_recall15','spearman','rmse','mae']


def write_csv(path,records):
    if not records:return
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)


def summarize(output,figures=False):
    plan=json.loads((ROOT/'configs/table5_suite.json').read_text())
    summary=output/'summary';summary.mkdir(parents=True,exist_ok=True)
    all_folds=[];means=[];states=[];lines=[];panel=None
    for row in plan['table_rows']:
        records=[];missing=[]
        for fold in plan['folds']:
            run=(ROOT/row['reuse'] if 'reuse' in row else output/row['id']/'warm')/f'fold{fold}'
            result=run/'result.json'
            if not result.exists():missing.append(fold);continue
            r=json.loads(result.read_text());c=json.loads((run/'config.json').read_text())
            if r.get('result_type')!='EXPERIMENT':missing.append(fold);continue
            if c['scene']!='warm' or c['fold']!=fold or c['seed']!=plan['seed'] or c['lr']!=plan['lr']:
                raise ValueError(f'Protocol mismatch: {run}')
            ref=ROOT/'experiments/revision_suite/main/warm'/f'fold{fold}'
            rc=json.loads((ref/'config.json').read_text())
            if c['data_sha256']!=rc['data_sha256'] or c['source_sha256']!=rc['source_sha256']:
                raise ValueError(f'Data/backbone mismatch: {run}')
            with np.load(ref/'split_masks.npz') as a,np.load(run/'split_masks.npz') as b:
                if not all(np.array_equal(a[k],b[k]) for k in ['train','validation','test']):
                    raise ValueError(f'Fold masks differ: {run}')
            if 'reuse' not in row:
                if c['model_version']!='table5_v1':raise ValueError('Incorrect ablation version')
                expected=json.loads((ROOT/row['config']).read_text())
                if any(c.get(k)!=v for k,v in expected.items()):raise ValueError(f'Wrong row configuration: {run}')
                for key,file in [('training_script_sha256','train_table5.py'),('ablation_model_sha256','table5_models.py')]:
                    if c[key]!=hashlib.sha256((ROOT/'scripts'/file).read_bytes()).hexdigest():raise ValueError('Ablation code changed since training')
                if row['id'] in ['frozen_encoder','finetune_encoder']:
                    if c['pretraining_checkpoint_sha256']!=hashlib.sha256((ref/'best.pt').read_bytes()).hexdigest():raise ValueError('Wrong pretrained source')
            record={'variant':row['id'],'scene':'warm','fold':fold,'source_run':str(run),
                    'source_kind':'REUSED' if 'reuse' in row else 'NEW','selected_epoch':r['selected_epoch'],**r['test']}
            if not all(np.isfinite(record[m]) for m in METRICS):raise ValueError('Missing/nonfinite required metrics')
            records.append(record);all_folds.append(record)
        complete=len(records)==10 and not missing
        states.append({'id':row['id'],'label':row['label'],'completed_folds':len(records),'missing_folds':missing,
                       'complete_10fold':complete,'definition':row['definition'],'reused':'reuse' in row})
        if panel!=row['panel']:
            titles={'A':'Model components','B':'Molecular input and encoder training','C':'Cluster capacity'}
            lines.append(r'\multicolumn{9}{l}{\textit{'+row['panel']+'. '+titles[row['panel']]+r'}} \\')
            panel=row['panel']
        cells=[]
        for m in METRICS:
            if complete:
                values=np.array([r[m] for r in records]);mean=float(values.mean());sd=float(values.std(ddof=1))
                means.append({'variant':row['id'],'scene':'warm','metric':m,'n_folds':10,'complete_10fold':True,'mean':mean,'sample_sd':sd,
                              'descriptive_t95_half_width':float(t.ppf(.975,9)*sd/np.sqrt(10))})
                cells.append(f'${mean:.3f} \\pm {sd:.3f}$')
            else:cells.append(r'$\mathrm{PENDING}$')
        label=row['label'].replace('alpha',r'$\alpha$')
        lines.append(label+' & '+' & '.join(cells)+r' \\')
    write_csv(summary/'fold_metrics.csv',all_folds);write_csv(summary/'mean_sd.csv',means)
    complete=all(s['complete_10fold'] for s in states)
    status={'complete':complete,'rows':states,'planned_new_runs':70,'planned_reused_runs':20,
            'completed_new_runs':sum(s['completed_folds'] for s in states if not s['reused']),
            'completed_reused_runs':sum(s['completed_folds'] for s in states if s['reused']),
            'rule':'No partial row is published as a ten-fold mean. Fixed configuration; pretrained pair has shared extra pretraining.'}
    (summary/'completeness.json').write_text(json.dumps(status,indent=2))
    families=[]
    if complete:
        lookup={(r['variant'],r['fold']):r for r in all_folds}
        specs=[('fixed_from_scratch_controls','main',['no_cam','no_hslm','topology_only','clusters16','clusters64','clusters128']),
               ('matched_pretraining_freeze_control','finetune_encoder',['frozen_encoder'])]
        for family,reference,controls in specs:
            tests=[]
            for control in controls:
                for metric in ['rmse','mae','spearman','pu_macro_map']:
                    a=np.array([lookup[reference,f][metric] for f in range(10)])
                    b=np.array([lookup[control,f][metric] for f in range(10)])
                    pvalue=float(ttest_rel(a,b).pvalue)
                    tests.append({'reference':reference,'control':control,'metric':metric,'n_folds':10,
                                  'reference_minus_control_mean':float((a-b).mean()),
                                  'paired_t_p_unadjusted':pvalue if np.isfinite(pvalue) else None})
            ordered=sorted([r for r in tests if r['paired_t_p_unadjusted'] is not None],key=lambda r:r['paired_t_p_unadjusted'])
            adjusted=0
            for i,r in enumerate(ordered):
                adjusted=max(adjusted,min(1,(len(ordered)-i)*r['paired_t_p_unadjusted']));r['holm_adjusted_p']=adjusted
            families.append({'family':family,'comparisons':tests})
    (summary/'paired_tests.json').write_text(json.dumps({'status':'COMPLETE' if complete else 'PENDING_ALL_TEN_FOLD_ROWS',
        'families':families,'caveat':'Exploratory paired-fold t tests. CV training sets overlap. Pretrained controls have shared additional pretraining and their own declared four-metric family. No significance-based result selection.'},indent=2))
    tex=r'''% Generated from verified per-fold results. PENDING is not a numerical result.
\begin{table*}[!t]
\centering\scriptsize
\caption{Warm-start ablation study under the corrected protocol. Values are ten-fold means $\pm$ sample SD. The frozen and trainable pretrained encoders share the same-fold pretrained initialization and its additional pretraining cost. Other controls use the fixed from-scratch configuration.}
\label{tab:table5_revision}
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lcccccccc@{}}
\toprule
Variant / Setting & mAP & AUC & NDCG@10 & Precision@15 & Recall@15 & SCC & RMSE & MAE \\
\midrule
'''+ '\n'.join(lines)+r'''
\bottomrule
\end{tabular*}
\end{table*}
'''
    (summary/'table5.tex').write_text(tex)
    if figures and complete:
        subprocess.run([sys.executable,str(ROOT/'scripts/plot_results.py'),'--summary',str(summary/'mean_sd.csv')],check=True)
    return status


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=ROOT/'experiments/table5_ablation');p.add_argument('--figures',action='store_true')
    a=p.parse_args();print(json.dumps(summarize(a.output,a.figures),indent=2))
