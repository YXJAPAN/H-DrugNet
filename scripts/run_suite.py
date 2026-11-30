"""One subprocess per requested visible GPU; resumable, fail-aware revision suite."""
import argparse
import concurrent.futures
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def source_hash():
    h=hashlib.sha256();source=ROOT/'src'
    for f in sorted(source.rglob('*.py')):
        h.update(str(f.relative_to(source)).encode());h.update(f.read_bytes())
    return h.hexdigest()


def jobs_for(stage, with_depth=False):
    suite=json.loads((ROOT/'configs/suite.json').read_text())
    groups=['primary','pooling'] if stage=='all' else [{'core':'primary'}.get(stage,stage)]
    if with_depth and 'depth' not in groups:groups.append('depth')
    jobs=[]
    if stage=='smoke':
        return [(v,s,0) for v,s in [('main','warm'),('main','cold'),('sag','warm'),('depth6_max','warm')]]
    for group in groups:
        spec=suite[group]
        jobs += [(v,s,f) for v in spec['variants'] for s in spec['scenes'] for f in spec['folds']]
    return jobs


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--gpus',default='0')
    parser.add_argument('--stage',choices=['smoke','core','pooling','depth','all'],default='core')
    parser.add_argument('--with-depth',action='store_true')
    parser.add_argument('--output',type=Path,default=ROOT/'experiments/revision_suite')
    parser.add_argument('--legacy',type=Path,default=Path(os.environ.get('HDRUGNET_DATA_ROOT', str(ROOT/'datasets'))))
    parser.add_argument('--job-timeout-hours',type=float,default=4.)
    parser.add_argument('--max-jobs',type=int,default=0)
    parser.add_argument('--wait-gpu-minutes',type=float,default=30.)
    args=parser.parse_args();args.output=args.output.resolve()
    devices=[x.strip() for x in args.gpus.split(',')]
    if len(set(devices))!=len(devices) or not all(x.isdigit() for x in devices):raise ValueError('GPU indices must be distinct nonnegative integers')
    import torch
    if not torch.cuda.is_available() or max(map(int,devices))>=torch.cuda.device_count():raise ValueError('Requested GPU is not visible to PyTorch')
    args.output.mkdir(parents=True,exist_ok=True)
    lock=(args.output/'.suite.lock').open('w')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    jobs=jobs_for(args.stage,args.with_depth)
    if args.max_jobs:jobs=jobs[:args.max_jobs]
    revision=source_hash()
    training_hash=hashlib.sha256((ROOT/'scripts/train.py').read_bytes()).hexdigest()
    data_hash={name:hashlib.sha256((args.legacy/'data'/name).read_bytes()).hexdigest() for name in
               ['raw_frequency_750.mat','mask_mat_750.mat','blind_mask_mat_750.mat','drug_SMILES_750.csv','side_effect_label_750.mat']}
    state_path=args.output/'suite_status.json'
    status=json.loads(state_path.read_text()) if state_path.exists() else {'jobs':{}}
    status.update(stage=args.stage,gpus=devices,source_sha256=revision,started_at=time.time())
    status_lock=threading.Lock()
    queue=list(jobs)
    failed=[]

    def save():
        temporary=state_path.with_suffix('.tmp')
        temporary.write_text(json.dumps(status,indent=2));temporary.replace(state_path)

    def worker(device):
        while True:
            with status_lock:
                if not queue:return
                variant,scene,fold=queue.pop(0)
            identifier=f'{variant}/{scene}/fold{fold}'
            target=args.output/variant/scene/f'fold{fold}'
            config_file=ROOT/'configs/experiments'/f'{variant}.json'
            expected=json.loads(config_file.read_text())
            config_path=target/'config.json'
            if config_path.exists():
                previous=json.loads(config_path.read_text())
                mismatch=[key for key,value in expected.items() if previous.get(key)!=value and not (args.stage=='smoke' and key=='epochs')]
                if previous.get('source_sha256')!=revision:mismatch.append('source_sha256')
                if previous.get('training_script_sha256')!=training_hash:mismatch.append('training_script_sha256')
                if previous.get('data_sha256')!=data_hash:mismatch.append('data_sha256')
                if previous.get('smoke_batches',0)!=(1 if args.stage=='smoke' else 0):mismatch.append('smoke_batches')
                if mismatch:
                    with status_lock:
                        status['jobs'][identifier]={'status':'CONFIG_MISMATCH','fields':mismatch};failed.append(identifier);save()
                    continue
            needs_checkpoint_analysis=args.stage!='smoke' and (variant=='main' or fold<3)
            if (target/'result.json').exists() and (not needs_checkpoint_analysis or (target/'analysis/profile.json').exists()):
                with status_lock:status['jobs'][identifier]={'status':'COMPLETED','reused':True};save()
                continue
            target.parent.mkdir(parents=True,exist_ok=True)
            cmd=[sys.executable,str(ROOT/'scripts/train.py'),'--config',str(config_file),'--legacy',str(args.legacy),
                 '--scene',scene,'--fold',str(fold),'--device',f'cuda:{device}','--output',str(target)]
            if args.stage=='smoke':cmd += ['--epochs','1','--smoke-batches','1']
            already_trained=(target/'result.json').exists()
            if (target/'last.pt').exists():cmd.append('--resume')
            elif config_path.exists():
                # Preserve failed pre-checkpoint metadata rather than overwrite.
                import shutil
                backup=target.with_name(target.name+f'.failed-{time.time_ns()}')
                shutil.move(str(target),str(backup))
            log_path=target.parent/(target.name+'.log')
            available_until=time.monotonic()+args.wait_gpu_minutes*60
            while torch.cuda.mem_get_info(int(device))[0] < 16*1024**3:
                with status_lock:
                    status['jobs'][identifier]={'status':'WAITING_FOR_GPU_MEMORY','gpu':device,'minimum_free_GiB':16};save()
                if time.monotonic()>=available_until:
                    with status_lock:
                        status['jobs'][identifier]['status']='GPU_MEMORY_UNAVAILABLE';failed.append(identifier);save()
                    break
                time.sleep(10)
            else:
                available_until=None
            if available_until is not None:continue
            with status_lock:
                status['jobs'][identifier]={'status':'RUNNING','gpu':device,'command':cmd,'started_at':time.time()};save()
            began=time.monotonic()
            try:
                with log_path.open('a') as log:
                    result=subprocess.CompletedProcess(cmd,0) if already_trained else subprocess.run(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,timeout=args.job_timeout_hours*3600,
                                           env={**os.environ,'PYTHONPATH':str(ROOT/'src'),'OMP_NUM_THREADS':'2'})
                    if result.returncode==0 and needs_checkpoint_analysis:
                        analysis_cmd=[sys.executable,str(ROOT/'scripts/analyze_checkpoint.py'),'--run',str(target),'--device',f'cuda:{device}']
                        remaining=args.job_timeout_hours*3600-(time.monotonic()-began)
                        if remaining<=0:raise subprocess.TimeoutExpired(analysis_cmd,args.job_timeout_hours*3600)
                        result=subprocess.run(analysis_cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,timeout=remaining,
                                              env={**os.environ,'PYTHONPATH':str(ROOT/'src'),'OMP_NUM_THREADS':'2'})
                good=result.returncode==0 and (target/'result.json').exists()
                outcome='COMPLETED' if good else 'FAILED'
                code=result.returncode
            except subprocess.TimeoutExpired:
                outcome='TIMED_OUT';code=None;good=False
            with status_lock:
                status['jobs'][identifier].update(status=outcome,returncode=code,elapsed_seconds=time.monotonic()-began)
                if not good:failed.append(identifier)
                save()

    save()
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(devices)) as executor:
        for future in [executor.submit(worker,g) for g in devices]:future.result()
    status['finished_at']=time.time();save()
    if args.stage!='smoke':
        command=[sys.executable,str(ROOT/'scripts/summarize.py'),'--root',str(args.output)]
        subprocess.run(command,cwd=ROOT,check=True)
    if failed:raise SystemExit(f'Failed jobs: {failed}. Fix cause and rerun same command to resume.')


if __name__=='__main__':main()
