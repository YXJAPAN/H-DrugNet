"""Verify disjoint confirmation shards and render their combined ten-fold report on CPU."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

ROOT=Path(__file__).resolve().parents[1]


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_partitions(plans, expected):
    seen=set()
    for plan in plans:
        folds=plan['folds']
        if len(folds)!=len(set(folds)) or seen.intersection(folds):raise ValueError('Duplicate/overlapping fold assignments')
        seen.update(folds)
    if seen!=set(expected):raise ValueError(f'Fold coverage mismatch: got {sorted(seen)}, expected {sorted(expected)}')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--parts',type=Path,nargs='+',default=[ROOT/'experiments/lr_confirmation_v100_a',ROOT/'experiments/lr_confirmation_v100_b'])
    p.add_argument('--output',type=Path,default=ROOT/'experiments/lr_confirmation_v100_merged')
    p.add_argument('--expected-folds',default='0,1,2,3,4,5,6,7,8,9')
    p.add_argument('--smoke',action='store_true')
    args=p.parse_args();args.output=args.output.resolve();args.output.mkdir(parents=True,exist_ok=True)
    lock=(args.output/'.merge.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    plans=[json.loads((part/'plan.json').read_text()) for part in args.parts]
    validate_partitions(plans,[int(x) for x in args.expected_folds.split(',')])
    common={k:v for k,v in plans[0].items() if k!='folds'}
    if common['smoke']!=args.smoke:raise ValueError('Smoke/scientific mismatch')
    manifest={'smoke':args.smoke,'parts':[]};links=[]
    for part,plan in zip(args.parts,plans):
        if {k:v for k,v in plan.items() if k!='folds'}!=common:raise ValueError('Shard training/selection policies differ')
        state=json.loads((part/'status.json').read_text())
        if state['status']!=('SMOKE_PASSED' if args.smoke else 'COMPLETED'):raise ValueError(f'Shard not successfully finished: {part}')
        selections=json.loads((part/'selections.json').read_text());selection_hash=digest(part/'selections.json')
        expected={f'{v}/warm/fold{fold}' for v in plan['variants'] for fold in plan['folds']}
        if set(selections)!=expected:raise ValueError('Incomplete/extra model selections')
        for group,selection in selections.items():
            run=(part/'selected'/group).resolve();result=json.loads((run/'result.json').read_text())
            config=json.loads((run/'config.json').read_text())
            if result['result_type']!=('SMOKE_ONLY' if args.smoke else 'EXPERIMENT'):raise ValueError('Invalid result type')
            if result['selection_sha256']!=selection_hash or result['checkpoint_sha256']!=selection['checkpoint_sha256']:
                raise ValueError('Selected prediction provenance mismatch')
            if digest(run/'best.pt')!=selection['checkpoint_sha256']:raise ValueError('Selected checkpoint changed')
            if config.get('validation_search_space')!=plan['rates'] or config.get('confirmation_epoch_cap')!=plan['epochs']:
                raise ValueError('Selection policy metadata mismatch')
            for key in ['source_sha256','training_script_sha256','data_sha256']:
                if config[key]!=plan[key]:raise ValueError('Selected config provenance mismatch')
            for name in ['predictions.npz','split_masks.npz','validation_predictions.npz']:
                if not (run/name).exists():raise ValueError(f'Missing {name}')
            links.append((group,run))
        manifest['parts'].append({'path':str(part.resolve()),'folds':plan['folds'],'selection_sha256':selection_hash})
    manifest_path=args.output/'merge_manifest.json'
    if manifest_path.exists() and json.loads(manifest_path.read_text())!=manifest:raise ValueError('Merge input changed; choose a new output')
    for group,run in links:
        target=args.output/'selected'/group;target.parent.mkdir(parents=True,exist_ok=True)
        if target.is_symlink():
            if target.resolve()!=run:raise ValueError('Existing merged link targets a different run')
        elif target.exists():raise ValueError('Refusing to replace an existing output directory')
        else:target.symlink_to(run,target_is_directory=True)
    manifest_path.write_text(json.dumps(manifest,indent=2))
    status_path=args.output/'status.json'
    try:
        status_path.write_text(json.dumps({'status':'SUMMARIZING','selected_runs':len(links)}))
        subprocess.run([sys.executable,str(ROOT/'scripts/summarize.py'),'--root',str(args.output/'selected'),
                        '--validation-selected'],cwd=ROOT,check=True,
                       env={**os.environ,'PYTHONPATH':str(ROOT/'src'),'OMP_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'2'})
        if not args.smoke:
            completeness=json.loads((args.output/'selected/summary/completeness.json').read_text())
            if not completeness['complete']:raise ValueError('Merged scientific report is not ten-fold complete')
        status_path.write_text(json.dumps({'status':'SMOKE_PASSED' if args.smoke else 'COMPLETED','selected_runs':len(links)},indent=2))
        print(status_path.read_text())
    except Exception:
        status_path.write_text(json.dumps({'status':'FAILED','error':traceback.format_exc()},indent=2));raise


if __name__=='__main__':main()
