"""Single V100 entry: four GPUs run the complete suite; two GPUs use the shard route."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
from shared_directory_lock import SharedDirectoryLock

ROOT=Path(__file__).resolve().parents[1]
LABELS=('a','b')


def visible_gpu_count():
    import torch
    return torch.cuda.device_count()


def four_gpu_command(root):
    return ['bash',str(root/'scripts/platform_confirmation.sh'),'--gpus','0,1,2,3',
            '--output',str(root/'experiments/lr_confirmation'),'--min-free-gib','14','--job-timeout-hours','2']


def shard_path(root,label):return root/'experiments'/f'lr_confirmation_v100_{label}'


def completed(root,label):
    status=shard_path(root,label)/'status.json'
    return status.exists() and json.loads(status.read_text()).get('status')=='COMPLETED'


def claim_shard(root):
    for label in LABELS:
        if completed(root,label):continue
        directory=shard_path(root,label);directory.mkdir(parents=True,exist_ok=True)
        try:handle=SharedDirectoryLock(directory/'.auto_claim.atomic')
        except BlockingIOError:
            continue
        if completed(root,label):
            handle.close();continue
        if (directory/'.writer.atomic').exists():
            handle.close();continue
        # Also respect a task launched with the older explicit A/B command.
        with (directory/'.confirmation.lock').open('a') as actual:
            try:fcntl.flock(actual,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                handle.close();continue
        return label,handle
    return None


def merge_when_ready(root):
    if not all(completed(root,label) for label in LABELS):
        print('This shard is complete. The last finishing task will merge both shards.',flush=True);return
    try:lock=SharedDirectoryLock(root/'experiments/.auto_confirmation_merge.atomic')
    except BlockingIOError:
        print('Another task is merging the final report.',flush=True);return
    with lock:
        print('Both shards complete. Verifying and merging the ten-fold report.',flush=True)
        subprocess.run(['bash',str(root/'scripts/platform_confirmation_merge.sh')],cwd=root,check=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--dry-run',action='store_true')
    parser.add_argument('--recover-after-stop',action='store_true',help='Asserts all older platform tasks have been stopped before recovery')
    args=parser.parse_args()
    if args.recover_after_stop:
        from recover_confirmation import recover
        recover(ROOT)
    elif not args.dry_run and any((shard_path(ROOT,label)/'CONCURRENCY_REPAIR_REQUIRED.json').exists() for label in LABELS):
        raise RuntimeError('Stop the old platform tasks first, then restart this entry with --recover-after-stop. Concurrent-write artifacts require isolation.')
    count=visible_gpu_count()
    if args.dry_run:
        print(json.dumps({'mode':'DRY_RUN_NO_TRAINING','visible_gpu_count':count,
            'route':'single_four_gpu_suite' if count>=4 else ('two_gpu_shards' if count==2 else 'insufficient_gpus'),
            'four_gpu_command':four_gpu_command(ROOT),'tasks':{
            label:{'complete':completed(ROOT,label),'output':str(shard_path(ROOT,label))} for label in LABELS},
            'usage':'Recommended: one task exposing four GPUs runs the entire suite and final report.'},indent=2));return
    if count>=4:
        if any((shard_path(ROOT,label)/'status.json').exists() for label in LABELS):
            raise ValueError('Split-task status already exists. Resolve or resume that work before starting a separate full suite.')
        print('Four GPUs detected. Running the complete ten-fold confirmation on GPUs 0,1,2,3.',flush=True)
        subprocess.run(four_gpu_command(ROOT),cwd=ROOT,check=True,
                       env={**os.environ,'HDRUGNET_CONFIRM_LOG':str(ROOT/'results/confirmation_v100_4gpu_launcher.log')})
        return
    if count!=2:raise ValueError('Allocate one task with four visible GPUs (or two for the earlier shard mode).')
    while True:
        claim=claim_shard(ROOT)
        if claim is None:
            if all(completed(ROOT,label) for label in LABELS):merge_when_ready(ROOT)
            else:print('Remaining work is claimed by another task; no duplicate training started.',flush=True)
            return
        label,lock=claim
        try:
            print(f'Claimed task {label.upper()}; using local GPUs 0,1.',flush=True)
            subprocess.run(['bash',str(ROOT/'scripts'/f'platform_confirmation_v100_{label}.sh')],cwd=ROOT,check=True)
        finally:lock.close()
        # A single two-GPU task can finish both shards sequentially. With two
        # tasks, the other shard is already claimed and this task exits early.


if __name__=='__main__':main()
