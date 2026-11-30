"""One-GPU-per-run bounded ablation scheduler; explicit atomic shared lock."""
import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import queue
import signal
import subprocess
import sys
import threading
import time
import shutil
from shared_directory_lock import SharedDirectoryLock
from summarize_table5 import summarize

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--gpus',default='0,1')
    p.add_argument('--stage',choices=['smoke','pilot','all','summarize'],default='all')
    p.add_argument('--output',type=Path,default=ROOT/'experiments/table5_ablation')
    p.add_argument('--legacy',type=Path,default=Path(os.environ.get('HDRUGNET_DATA_ROOT', str(ROOT/'datasets'))))
    p.add_argument('--max-jobs',type=int,default=0)
    p.add_argument('--timeout-hours',type=float,default=4)
    args=p.parse_args();args.output=args.output.resolve();args.output.mkdir(parents=True,exist_ok=True)
    registry=json.loads((ROOT/'configs/table5_suite.json').read_text())
    if args.stage=='summarize':print(json.dumps(summarize(args.output,True),indent=2));return
    import torch
    devices=args.gpus.split(',')
    if len(set(devices))!=len(devices) or not all(d.isdigit() and int(d)<torch.cuda.device_count() for d in devices):raise ValueError('Distinct visible GPU indices required')
    if shutil.disk_usage(args.output).free<30*1024**3:raise ValueError('Reserve30GiB for checkpoints before full suite')
    configs=[r for r in registry['table_rows'] if 'config' in r]
    folds=[0] if args.stage in ['smoke','pilot'] else registry['folds']
    jobs=[(r,f) for f in folds for r in configs]
    if args.stage=='smoke':jobs.append(({'id':'full_reference','config':'configs/table5/full_reference.json'},0))
    if args.max_jobs:jobs=jobs[:args.max_jobs]
    root=args.output/'smoke' if args.stage=='smoke' else args.output
    root.mkdir(exist_ok=True,parents=True)
    status_path=root/'suite_status.json';state={'stage':args.stage,'status':'RUNNING','jobs':{},'started_at':time.time()}
    if status_path.exists():state['jobs']=json.loads(status_path.read_text()).get('jobs',{})
    mutex=threading.Lock();stop=threading.Event();active={};pending=queue.Queue();errors=[]
    for j in jobs:pending.put(j)

    def save():
        tmp=status_path.with_suffix('.json.tmp');tmp.write_text(json.dumps(state,indent=2));tmp.replace(status_path)

    def on_signal(signum,frame):
        stop.set()
        for process in list(active.values()):
            if process.poll() is None:process.terminate()
        raise KeyboardInterrupt

    def worker(gpu):
        while not stop.is_set():
            try:row,fold=pending.get_nowait()
            except queue.Empty:return
            name=f'{row["id"]}/warm/fold{fold}';run=root/name;run.mkdir(parents=True,exist_ok=True)
            config=ROOT/row['config'];expected=json.loads(config.read_text())
            result=run/'result.json'
            if result.exists():
                record=json.loads(result.read_text());cfg=json.loads((run/'config.json').read_text())
                accepted='SMOKE_ONLY' if args.stage=='smoke' else 'EXPERIMENT'
                if record.get('result_type')!=accepted or any(cfg.get(k)!=v for k,v in expected.items() if k!='epochs' or args.stage!='smoke'):
                    raise ValueError(f'Incompatible existing result: {run}')
                if cfg['training_script_sha256']!=hashlib.sha256((ROOT/'scripts/train_table5.py').read_bytes()).hexdigest() or cfg['ablation_model_sha256']!=hashlib.sha256((ROOT/'scripts/table5_models.py').read_bytes()).hexdigest():
                    raise ValueError('Ablation source changed; use a fresh output directory')
                with mutex:state['jobs'][name]={'status':'COMPLETED','reused_completed_output':True};save()
                continue
            # No other worker may write this output, even on a different node.
            with SharedDirectoryLock(run/'.writer.atomic'):
                command=[sys.executable,str(ROOT/'scripts/train_table5.py'),'--config',str(config),'--legacy',str(args.legacy),'--scene','warm','--fold',str(fold),'--device',f'cuda:{gpu}','--output',str(run)]
                if args.stage=='smoke':command+=['--epochs','1','--smoke-batches','1']
                if (run/'last.pt').exists():command+=['--resume']
                elif (run/'config.json').exists():
                    # Preserve a failed startup rather than overwriting its logs/config.
                    archive=run/'failed_startups'/str(time.time_ns());archive.mkdir(parents=True)
                    for f in list(run.iterdir()):
                        if f.is_file():shutil.move(str(f),archive/f.name)
                if torch.cuda.mem_get_info(int(gpu))[0]<14*1024**3:raise RuntimeError(f'GPU{gpu} has <14GiB free; refusing contention')
                start=time.time()
                with mutex:state['jobs'][name]={'status':'RUNNING','gpu':gpu,'command':command,'start':start};save()
                log_path=run/'launcher.log'
                try:
                    with log_path.open('a') as log:
                        proc=subprocess.Popen(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,env={**os.environ,'PYTHONPATH':str(ROOT/'src'),'OMP_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'2'})
                        with mutex:active[name]=proc
                        try:code=proc.wait(timeout=args.timeout_hours*3600)
                        except subprocess.TimeoutExpired:proc.terminate();proc.wait(timeout=30);raise RuntimeError('Job timeout; saved last.pt may be resumed')
                    if code:raise RuntimeError(f'Exit{code}; see{log_path}')
                    if not result.exists():raise RuntimeError('Child exited without result.json')
                    with mutex:state['jobs'][name].update(status='COMPLETED',wall_seconds=time.time()-start);save()
                    print(f'COMPLETED {name} GPU{gpu} {time.time()-start:.1f}s',flush=True)
                except Exception as exc:
                    with mutex:errors.append(name);state['jobs'][name].update(status='FAILED',error=str(exc));save()
                    print(f'FAILED {name}: {exc}',flush=True)
                finally:
                    with mutex:active.pop(name,None)
                if args.stage!='smoke':
                    with mutex:summarize(args.output,False)

    with SharedDirectoryLock(args.output/'.coordinator.atomic'):
        old_handlers={s:signal.signal(s,on_signal) for s in [signal.SIGINT,signal.SIGTERM]}
        try:
            save()
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(devices)) as pool:
                futures=[pool.submit(worker,g) for g in devices]
                try:
                    for future in concurrent.futures.as_completed(futures):future.result()
                except BaseException:
                    stop.set()
                    for process in list(active.values()):
                        if process.poll() is None:process.terminate()
                    raise
            state['status']='FAILED' if errors else 'COMPLETED';save()
            if args.stage!='smoke':
                report=summarize(args.output,True)
                if args.stage=='all' and not report['complete']:raise RuntimeError('Missing ten-fold rows; see completeness.json')
            if errors:raise RuntimeError(f'{len(errors)}jobs failed; rerun same command to resume')
        except BaseException:
            stop.set()
            for process in list(active.values()):
                if process.poll() is None:process.terminate()
            state['status']='STOPPED_OR_FAILED';save();raise
        finally:
            for s,h in old_handlers.items():signal.signal(s,h)


if __name__=='__main__':main()
