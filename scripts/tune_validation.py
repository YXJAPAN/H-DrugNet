"""Bounded validation-only learning-rate screen; never reads test scores.

Default: reuse completed fixed-protocol baseline validation histories, screen two
lower LRs on fold0, then audit both settings on folds1/2. No
main/ablation code is changed and no automatic test evaluation is launched.
"""
import argparse
import concurrent.futures
import fcntl
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
RATES={'baseline':1e-4,'lr_5e-5':5e-5,'lr_2e-5':2e-5}


def validation_best(run, cap=100):
    """Use only validation entries in the saved epoch log."""
    rows=[json.loads(line) for line in (run/'history.jsonl').read_text().splitlines()]
    rows=[row for row in rows if row['epoch']<=cap]
    if not rows:raise ValueError(f'No validation epochs: {run}')
    best=min(rows,key=lambda row:row['validation']['rmse'])
    score=float(best['validation']['rmse'])
    if not math.isfinite(score):raise ValueError('Nonfinite validation score')
    return {'rmse':score,'epoch':best['epoch'],'epochs_observed':len(rows),'run':str(run)}


def decision(scores):
    """Predeclared three-fold gate, not a significance test or test-score gate."""
    baseline=np.array([scores['baseline'][str(f)]['rmse'] for f in range(3)])
    available=[key for key in scores if len(scores[key])==3]
    winner=min(available,key=lambda key:np.mean([scores[key][str(f)]['rmse'] for f in range(3)]))
    values=np.array([scores[winner][str(f)]['rmse'] for f in range(3)])
    gain=float(1-values.mean()/baseline.mean())
    return {'winner':winner,'mean_validation_rmse':float(values.mean()),'baseline_mean_validation_rmse':float(baseline.mean()),
            'relative_mean_improvement':gain,'worst_fold_relative_change':float(np.max(values/baseline-1)),
            'passes_gate':bool(winner!='baseline' and gain>=.01 and np.all(values<=baseline*1.05)),
            'gate':'at least1%mean validation RMSE improvement; no selected fold worse than baseline by more than5%',
            'interpretation':'Pilot stability screen only. Do not apply the pooled winner across outer folds; final LR selection must be performed separately inside each outer fold.'}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--gpus',default='0')
    parser.add_argument('--output',type=Path,default=ROOT/'experiments/validation_tuning')
    parser.add_argument('--baseline',type=Path,default=ROOT/'experiments/revision_suite')
    parser.add_argument('--legacy',type=Path,default=Path(os.environ.get('HDRUGNET_DATA_ROOT', str(ROOT/'datasets'))))
    parser.add_argument('--max-hours',type=float,default=4.)
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args();args.output=args.output.resolve();args.output.mkdir(parents=True,exist_ok=True)
    devices=args.gpus.split(',')
    if len(set(devices))!=len(devices) or not all(x.isdigit() for x in devices):raise ValueError('Distinct visible GPU indices required')
    if not torch.cuda.is_available() or max(map(int,devices))>=torch.cuda.device_count():raise ValueError('Requested GPU is not visible')
    lock=(args.output/'.tuning.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    began=time.monotonic();until=began+args.max_hours*3600
    template=json.loads((ROOT/'configs/experiments/main.json').read_text());template['epochs']=100
    current_hash=hashlib.sha256()
    for file in sorted((ROOT/'src').rglob('*.py')):
        current_hash.update(str(file.relative_to(ROOT/'src')).encode());current_hash.update(file.read_bytes())
    source=current_hash.hexdigest();trainer=hashlib.sha256((ROOT/'scripts/train.py').read_bytes()).hexdigest()
    data={name:hashlib.sha256((args.legacy/'data'/name).read_bytes()).hexdigest() for name in
          ['raw_frequency_750.mat','mask_mat_750.mat','blind_mask_mat_750.mat','drug_SMILES_750.csv','side_effect_label_750.mat']}
    plan={'scope':'warm-start learning-rate optimization only','rates':RATES,'epoch_cap':100,'patience':20,
          'seed':template['seed'],'folds':[0,1,2],'source_sha256':source,'training_script_sha256':trainer,'data_sha256':data,
          'stage1':'fold0 for both lower-LR settings, retain baseline reference',
          'stage2':'both lower-LR settings on folds1/2; pilot stability screen only',
          'no_test_access':True,'max_hours':args.max_hours,'smoke':args.smoke,
          'scientific_scope':'Post-review optimization after prior test summaries were inspected. No claim of an untouched final test set.'}
    plan_path=args.output/'plan.json'
    if plan_path.exists() and json.loads(plan_path.read_text())!=plan:raise ValueError('Tuning plan changed; choose a new output directory')
    plan_path.write_text(json.dumps(plan,indent=2))
    state={'status':'RUNNING','scores':{},'jobs':{},'plan':plan}
    status_path=args.output/'status.json'
    def save():
        temporary=status_path.with_suffix('.tmp');temporary.write_text(json.dumps(state,indent=2));temporary.replace(status_path)
    def check(run,key,fold,baseline=False):
        config=json.loads((run/'config.json').read_text())
        for name,wanted in {'source_sha256':source,'training_script_sha256':trainer,'data_sha256':data,'scene':'warm','fold':fold,
                            **{k:v for k,v in template.items() if k!='epochs'},'lr':RATES[key]}.items():
            if config.get(name)!=wanted:raise ValueError(f'Provenance/config mismatch {name} in {run}')
        if not baseline and not config.get('profile_only'):raise ValueError('Tuning candidate must exclude test evaluation')
        if config.get('smoke_batches',0)!=(1 if args.smoke and not baseline else 0):raise ValueError('Smoke/scientific output mismatch')
        return config
    if not args.smoke:
        for fold in range(3):
            run=args.baseline/'main/warm'/f'fold{fold}'
            if not (run/'result.json').exists():raise ValueError('Wait for completed baseline first3folds')
            check(run,'baseline',fold,True)
            state['scores'].setdefault('baseline',{})[str(fold)]=validation_best(run)
    def execute(key,fold,device):
        if torch.cuda.mem_get_info(int(device))[0]<16*1024**3:raise RuntimeError('Need16GiBfree. Use separately allocated GPUs; do not overlap the active queue.')
        run=args.output/key/f'fold{fold}';config_path=args.output/(key+'.json')
        desired=template|{'lr':RATES[key]}
        if args.smoke:desired['epochs']=1
        if not config_path.exists():config_path.write_text(json.dumps(desired,indent=2))
        elif json.loads(config_path.read_text())!=desired:raise ValueError('Candidate config mismatch')
        command=[sys.executable,str(ROOT/'scripts/train.py'),'--config',str(config_path),'--legacy',str(args.legacy),
                 '--scene','warm','--fold',str(fold),'--profile-only','--device',f'cuda:{device}','--output',str(run)]
        if args.smoke:command+=['--smoke-batches','1']
        if (run/'config.json').exists():check(run,key,fold)
        if (run/'result.json').exists():return key,fold,validation_best(run)
        if (run/'last.pt').exists():command.append('--resume')
        elif run.exists() and any(run.iterdir()):
            run.rename(run.with_name(run.name+f'.failed-{time.time_ns()}'))
        run.parent.mkdir(parents=True,exist_ok=True)
        remaining=until-time.monotonic()
        if remaining<=0:raise TimeoutError('Total tuning wall budget exhausted')
        with (run.parent/(run.name+'.log')).open('a') as log:
            result=subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,timeout=remaining,
                                  env={**os.environ,'PYTHONPATH':str(ROOT/'src'),'OMP_NUM_THREADS':'2'})
        if result.returncode or not (run/'result.json').exists():raise RuntimeError(f'Training failed: {run}; inspect its log')
        check(run,key,fold)
        if not args.smoke:
            with np.load(run/'split_masks.npz') as new,np.load(args.baseline/'main/warm'/f'fold{fold}'/'split_masks.npz') as old:
                if not all(np.array_equal(new[k],old[k]) for k in ('train','validation','test')):raise ValueError('Split mismatch')
        # This artifact is not produced by the profile-only training path.
        if (run/'predictions.npz').exists():raise ValueError('Unexpected test prediction artifact in tuning run')
        return key,fold,validation_best(run)
    def batch(tasks):
        # At most one process per GPU; each wave finishes before reusing a card.
        for offset in range(0,len(tasks),len(devices)):
            wave=tasks[offset:offset+len(devices)]
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(wave)) as pool:
                futures=[]
                for (key,fold),device in zip(wave,devices):
                    state['jobs'][f'{key}/fold{fold}']={'status':'RUNNING','gpu':device};save()
                    futures.append(pool.submit(execute,key,fold,device))
                for future in concurrent.futures.as_completed(futures):
                    key,fold,score=future.result();state['scores'].setdefault(key,{})[str(fold)]=score
                    state['jobs'][f'{key}/fold{fold}']['status']='COMPLETED';save()
    save()
    try:
        batch([(key,0) for key in ('lr_5e-5','lr_2e-5')])
        if args.smoke:
            state.update(status='SMOKE_PASSED',selection='No scientific candidate selection in smoke mode');save();return
        shortlist=['lr_5e-5','lr_2e-5']
        state['shortlist']=shortlist;save()
        batch([(key,fold) for key in shortlist if key!='baseline' for fold in (1,2)])
        selected=decision(state['scores']);selected['lr']=RATES[selected['winner']]
        (args.output/'selection.json').write_text(json.dumps(selected,indent=2))
        if selected['passes_gate']:
            (args.output/'confirmation_plan.json').write_text(json.dumps({'status':'PREPARED_NOT_LAUNCHED',
                'required':'Prespecified three-LR search independently inside each of10outer folds for BOTH main and mean pooling. Select each fold from its own inner validation only. A pooled pilot winner must not set the LR globally.',
                'rates':list(RATES.values()),'pilot_winner_descriptive_only':selected['lr'],
                'cold_scope':'Cold optimization needs separate inner-validation evidence.',
                'no_independent_test_claim':True},indent=2))
        state.update(status='COMPLETED',selection=selected);save()
    except Exception as exc:
        state.update(status='FAILED_OR_BUDGET_REACHED',error=repr(exc));save();raise


if __name__=='__main__':main()
