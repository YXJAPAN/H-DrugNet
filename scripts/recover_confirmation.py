"""Quarantine known concurrent writes only after the operator stops old platform tasks."""
import json
from pathlib import Path
import shutil
import time
from shared_directory_lock import SharedDirectoryLock


def flags(root):return sorted((root/'experiments').glob('lr_confirmation_v100_*/CONCURRENCY_REPAIR_REQUIRED.json'))


def recover(root):
    if not flags(root):return
    until=time.monotonic()+60
    while True:
        try:
            lock=SharedDirectoryLock(root/'experiments/.confirmation_repair.atomic');break
        except BlockingIOError:
            if not flags(root):return
            if time.monotonic()>until:raise RuntimeError('Another recovery is still holding the shared repair lock')
            time.sleep(.2)
    with lock:
        for flag in flags(root):
            shard=flag.parent;incident=json.loads(flag.read_text())
            archive=root/'experiments/recovery_archive'/incident['incident_id']/shard.name
            archive.mkdir(parents=True,exist_ok=True)
            status=shard/'status.json'
            if status.exists() and not (archive/'previous_status.json').exists():shutil.copy2(status,archive/'previous_status.json')
            for relative in incident['quarantine_runs']:
                source=shard/relative
                if not source.resolve().is_relative_to(shard.resolve()):raise ValueError('Unsafe quarantine path')
                destination=archive/relative;destination.parent.mkdir(parents=True,exist_ok=True)
                if source.exists():
                    if destination.exists():raise ValueError('Refusing to overwrite quarantined evidence')
                    source.rename(destination)
                log=source.with_suffix('.log')
                if log.exists():log.rename(destination.with_suffix('.log'))
            for name in ['selections.json','selected']:
                source=shard/name
                if source.exists():source.rename(archive/name)
            if status.exists():
                state=json.loads(status.read_text());state['status']='INTERRUPTED_FOR_VERIFIED_RECOVERY'
                state['recovery_archive']=str(archive)
                for relative in incident['quarantine_runs']:
                    key=str((shard/relative).resolve())
                    if key in state.get('jobs',{}):state['jobs'][key]['status']='INVALIDATED_CONCURRENT_WRITE'
                temporary=status.with_suffix('.tmp');temporary.write_text(json.dumps(state,indent=2));temporary.replace(status)
            # Explicit --recover-after-stop is required before clearing abandoned locks.
            for label in ['a','b']:
                part=root/'experiments'/f'lr_confirmation_v100_{label}'
                for name in ['.auto_claim.atomic','.writer.atomic']:
                    stale=part/name
                    if stale.exists():
                        target=archive/'abandoned_locks'/label/name;target.parent.mkdir(parents=True,exist_ok=True)
                        stale.rename(target)
            flag.rename(archive/flag.name)
            print(f'Quarantined {len(incident["quarantine_runs"])} concurrent-write candidates into {archive}. Other results/checkpoints retained.',flush=True)
