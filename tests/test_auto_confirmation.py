import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from auto_confirmation_v100 import claim_shard,completed,shard_path
import auto_confirmation_v100 as coordinator


def test_concurrent_claims_are_distinct_and_interruption_releases(tmp_path):
    first=claim_shard(tmp_path);second=claim_shard(tmp_path)
    assert first[0]=='a' and second[0]=='b'
    assert claim_shard(tmp_path) is None
    first[1].close()
    resumed=claim_shard(tmp_path)
    assert resumed[0]=='a'
    resumed[1].close();second[1].close()


def test_completed_shard_is_never_retrained(tmp_path):
    directory=shard_path(tmp_path,'a');directory.mkdir(parents=True)
    (directory/'status.json').write_text(json.dumps({'status':'COMPLETED'}))
    assert completed(tmp_path,'a')
    claim=claim_shard(tmp_path);assert claim[0]=='b';claim[1].close()


def test_one_task_can_complete_both_shards_then_merge(tmp_path,monkeypatch):
    calls=[]
    def execute(command,**kwargs):
        name=Path(command[1]).name;calls.append(name)
        if name in ['platform_confirmation_v100_a.sh','platform_confirmation_v100_b.sh']:
            label='a' if name.endswith('_a.sh') else 'b'
            (shard_path(tmp_path,label)/'status.json').write_text(json.dumps({'status':'COMPLETED'}))
    monkeypatch.setattr(coordinator,'ROOT',tmp_path)
    monkeypatch.setattr(coordinator,'visible_gpu_count',lambda:2)
    monkeypatch.setattr(coordinator.subprocess,'run',execute)
    monkeypatch.setattr(sys,'argv',['auto_confirmation_v100.py'])
    coordinator.main()
    assert calls==['platform_confirmation_v100_a.sh','platform_confirmation_v100_b.sh','platform_confirmation_merge.sh']


def test_four_gpu_entry_runs_full_suite_once(tmp_path,monkeypatch):
    calls=[]
    monkeypatch.setattr(coordinator,'ROOT',tmp_path)
    monkeypatch.setattr(coordinator,'visible_gpu_count',lambda:4)
    monkeypatch.setattr(sys,'argv',['auto_confirmation_v100.py'])
    monkeypatch.setattr(coordinator.subprocess,'run',lambda command,**kwargs:calls.append(command))
    coordinator.main()
    assert len(calls)==1
    command=calls[0]
    assert command[command.index('--gpus')+1]=='0,1,2,3'
    assert command[command.index('--output')+1]==str(tmp_path/'experiments/lr_confirmation')
    assert '--folds' not in command  # Default is the complete ten-fold suite.
