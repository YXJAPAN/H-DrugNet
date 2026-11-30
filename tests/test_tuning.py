import importlib.util
import json
from pathlib import Path

MODULE_PATH=Path(__file__).resolve().parents[1]/'scripts/tune_validation.py'
spec=importlib.util.spec_from_file_location('tuning',MODULE_PATH)
tuning=importlib.util.module_from_spec(spec)
spec.loader.exec_module(tuning)


def test_selection_uses_validation_and_epoch_cap_only(tmp_path):
    rows=[{'epoch':1,'validation':{'rmse':1.1},'test':{'rmse':.1}},
          {'epoch':2,'validation':{'rmse':.9},'test':{'rmse':99}},
          {'epoch':101,'validation':{'rmse':.01},'test':{'rmse':0}}]
    (tmp_path/'history.jsonl').write_text('\n'.join(json.dumps(r) for r in rows))
    best=tuning.validation_best(tmp_path)
    assert best['epoch']==2 and best['rmse']==.9


def test_gate_rejects_single_fold_damage():
    scores={'baseline':{str(i):{'rmse':1.} for i in range(3)},
            'candidate':{'0':{'rmse':1.06},'1':{'rmse':.8},'2':{'rmse':.8}}}
    assert not tuning.decision(scores)['passes_gate']


def test_gate_retains_baseline_without_required_gain():
    scores={'baseline':{str(i):{'rmse':1.} for i in range(3)},
            'candidate':{str(i):{'rmse':.995} for i in range(3)}}
    assert not tuning.decision(scores)['passes_gate']
