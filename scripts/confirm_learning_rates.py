"""Equal-budget, per-outer-fold LR confirmation; selection reads validation only."""
import argparse
import concurrent.futures
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
import numpy as np
import torch
from run_suite import source_hash
from shared_directory_lock import SharedDirectoryLock

ROOT = Path(__file__).resolve().parents[1]
RATES = [1e-4, 5e-5, 2e-5]


def save(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2)); tmp.replace(path)


def best_validation(run):
    # Interrupted writes can leave a repeated epoch. The latest completed row wins.
    rows = {x['epoch']: x for x in map(json.loads, (run/'history.jsonl').read_text().splitlines())}
    if max(rows) > 100:
        raise ValueError('Candidate exceeds the common 100-epoch budget')
    row = min(rows.values(), key=lambda x: x['validation']['rmse'])
    score = float(row['validation']['rmse'])
    if not np.isfinite(score): raise ValueError('Nonfinite validation RMSE')
    return {'run': str(run.resolve()), 'rmse': score, 'epoch': row['epoch']}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gpus', default='0')
    p.add_argument('--folds', default='0,1,2,3,4,5,6,7,8,9')
    p.add_argument('--output', type=Path, default=ROOT/'experiments/lr_confirmation')
    p.add_argument('--legacy', type=Path, default=Path(os.environ.get('HDRUGNET_DATA_ROOT', str(ROOT/'datasets'))))
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--prepare-only', action='store_true')
    p.add_argument('--job-timeout-hours', type=float, default=1.)
    p.add_argument('--min-free-gib', type=float, default=16.,help='Runtime memory gate; V100 wrappers use 14 for 16GB cards')
    args = p.parse_args(); args.output = args.output.resolve()
    if args.min_free_gib <= 0 or args.job_timeout_hours <= 0: raise ValueError('Positive memory and timeout limits required')
    folds = [int(x) for x in args.folds.split(',')]
    if len(set(folds)) != len(folds) or any(x not in range(10) for x in folds): raise ValueError('Distinct folds0-9 required')
    devices = args.gpus.split(',')
    if len(set(devices)) != len(devices) or not all(x.isdigit() for x in devices): raise ValueError('Distinct GPU indices required')
    args.output.mkdir(parents=True, exist_ok=True)
    lock = (args.output/'.confirmation.lock').open('w'); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    hashes = {'source_sha256': source_hash(), 'training_script_sha256': hashlib.sha256((ROOT/'scripts/train.py').read_bytes()).hexdigest(),
              'data_sha256': {name: hashlib.sha256((args.legacy/'data'/name).read_bytes()).hexdigest() for name in
                             ['raw_frequency_750.mat','mask_mat_750.mat','blind_mask_mat_750.mat','drug_SMILES_750.csv','side_effect_label_750.mat']}}
    plan = {'variants': ['main','max'], 'folds': folds, 'rates': RATES, 'epochs': 1 if args.smoke else 100,
            'patience': 20, 'smoke': args.smoke, **hashes,
            'selection': 'each outer fold and variant uses its own validation RMSE; fixed LR tie order',
            'disclosure': 'Post-review optimization after fixed-configuration test summaries were inspected; no untouched-test claim.'}
    plan_path = args.output/'plan.json'
    if plan_path.exists() and json.loads(plan_path.read_text()) != plan: raise ValueError('Immutable plan mismatch')
    save(plan_path, plan)
    candidates = {}; pending = []
    for variant in plan['variants']:
        template = json.loads((ROOT/'configs/experiments'/f'{variant}.json').read_text())
        for fold in folds:
            group = f'{variant}/warm/fold{fold}'; candidates[group] = []
            for index, lr in enumerate(RATES):
                config = template | {'epochs': plan['epochs'], 'lr': lr}
                run = args.output/'candidates'/variant/f'lr{lr:g}'/f'fold{fold}'
                if not args.smoke:
                    if index == 0: run = ROOT/'experiments/revision_suite'/variant/'warm'/f'fold{fold}'
                    elif variant == 'main' and fold < 3:
                        run = ROOT/'experiments/validation_tuning'/('lr_5e-5' if index == 1 else 'lr_2e-5')/f'fold{fold}'
                if (run/'config.json').exists():
                    old = json.loads((run/'config.json').read_text())
                    wanted = {**hashes, **{k:v for k,v in config.items() if k != 'epochs'}, 'scene':'warm','fold':fold,
                              'smoke_batches':1 if args.smoke else 0}
                    if index != 0 or args.smoke: wanted.update(profile_only=True, epochs=plan['epochs'])
                    if any(old.get(k) != v for k,v in wanted.items()): raise ValueError(f'Candidate provenance mismatch: {run}')
                candidates[group].append(run)
                if not (run/'result.json').exists():
                    if not args.smoke and (index == 0 or (variant == 'main' and fold < 3)):
                        raise ValueError(f'Required reusable candidate missing: {run}')
                    config_file = args.output/f'{variant}_lr{lr:g}.json'
                    save(config_file, config)
                    pending.append((run, config_file, fold))
    save(args.output/'workload.json', {'required_candidates':len(folds)*6,'new_training_runs':len(pending),
                                     'reused_candidates':len(folds)*6-len(pending)})
    if args.prepare_only:
        print((args.output/'workload.json').read_text()); return
    if not torch.cuda.is_available() or max(map(int, devices)) >= torch.cuda.device_count(): raise ValueError('GPU not visible')
    state = {'status':'RUNNING','jobs':{},'runtime_hardware':{
        'torch':torch.__version__,'cuda':torch.version.cuda,
        'gpus':{device:torch.cuda.get_device_name(int(device)) for device in devices}}}
    status_path = args.output/'status.json'; save(status_path, state)
    def execute(task, device):
        run, config_file, fold = task
        if torch.cuda.mem_get_info(int(device))[0] < args.min_free_gib*1024**3:
            raise RuntimeError(f'Need {args.min_free_gib:g}GiB free per GPU')
        run.parent.mkdir(parents=True, exist_ok=True)
        command = [sys.executable,str(ROOT/'scripts/train.py'),'--config',str(config_file),'--legacy',str(args.legacy),
                   '--scene','warm','--fold',str(fold),'--profile-only','--device',f'cuda:{device}','--output',str(run)]
        if args.smoke: command += ['--smoke-batches','1']
        if (run/'last.pt').exists(): command.append('--resume')
        elif run.exists() and any(run.iterdir()): run.rename(run.with_name(run.name+f'.failed-{time.time_ns()}'))
        with (run.parent/(run.name+'.log')).open('a') as log:
            subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True,
                           timeout=args.job_timeout_hours*3600,
                           env={**os.environ,'PYTHONPATH':str(ROOT/'src'),'OMP_NUM_THREADS':'2'})
        if not (run/'result.json').exists() or (run/'predictions.npz').exists(): raise ValueError('Invalid validation-only candidate')
        return str(run)
    try:
        for offset in range(0, len(pending), len(devices)):
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(devices)) as pool:
                futures = {}
                for task, device in zip(pending[offset:offset+len(devices)], devices):
                    state['jobs'][str(task[0])] = {'status':'RUNNING','gpu':device}; save(status_path,state)
                    futures[pool.submit(execute,task,device)] = str(task[0])
                for future in concurrent.futures.as_completed(futures):
                    try:
                        future.result()
                    except Exception:
                        state['jobs'][futures[future]].update(status='FAILED',error=traceback.format_exc())
                        save(status_path,state); raise
                    state['jobs'][futures[future]]['status']='COMPLETED'; save(status_path,state)
        selections = {}
        for group, runs in candidates.items():
            reference = np.load(runs[0]/'split_masks.npz')
            scores = []
            for run in runs:
                with np.load(run/'split_masks.npz') as split:
                    if not all(np.array_equal(reference[k],split[k]) for k in ['train','validation','test']): raise ValueError('Mask mismatch')
                scores.append(best_validation(run))
            winner = min(scores,key=lambda x:x['rmse'])
            selections[group] = {'candidates':scores,'selected':winner,
                                 'checkpoint_sha256':hashlib.sha256((Path(winner['run'])/'best.pt').read_bytes()).hexdigest()}
        save(args.output/'selections.json', selections)
        state['status']='SELECTION_FROZEN';save(status_path,state)
        subprocess.run([sys.executable,str(ROOT/'scripts/evaluate_confirmation.py'),'--root',str(args.output),
                        '--device',f'cuda:{devices[0]}'],cwd=ROOT,check=True,
                       env={**os.environ,'PYTHONPATH':str(ROOT/'src'),'OMP_NUM_THREADS':'2'},timeout=3600)
        if not args.smoke:
            subprocess.run([sys.executable,str(ROOT/'scripts/summarize.py'),'--root',str(args.output/'selected'),
                            '--validation-selected'],cwd=ROOT,check=True)
        state['status'] = 'SMOKE_PASSED' if args.smoke else 'COMPLETED'
        state['test_evaluation'] = 'Selected checkpoints evaluated after all validation selections were frozen'
        save(status_path,state); print(json.dumps({'status':state['status'],'groups':len(selections)}))
    except Exception:
        state.update(status='FAILED',error=traceback.format_exc()); save(status_path,state); raise


if __name__ == '__main__':
    outer=argparse.ArgumentParser(add_help=False)
    outer.add_argument('--output',type=Path,default=ROOT/'experiments/lr_confirmation')
    known,_=outer.parse_known_args()
    if (known.output/'CONCURRENCY_REPAIR_REQUIRED.json').exists():
        raise RuntimeError('Concurrent-write artifacts require recovery before this shard can resume')
    with SharedDirectoryLock(known.output/'.writer.atomic'):
        main()
