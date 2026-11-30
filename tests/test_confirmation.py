import json
from pathlib import Path
import sys
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from confirm_learning_rates import best_validation
from summarize import summarize
from merge_confirmation import validate_partitions


def test_interrupted_epoch_uses_latest_validation_row(tmp_path):
    rows=[{'epoch':1,'validation':{'rmse':1.1}},
          {'epoch':2,'validation':{'rmse':.1}},
          {'epoch':2,'validation':{'rmse':1.2}}]
    (tmp_path/'history.jsonl').write_text('\n'.join(map(json.dumps,rows)))
    assert best_validation(tmp_path)['epoch']==1


def test_shards_must_cover_folds_once():
    validate_partitions([{'folds':[0,3,4,5,6]},{'folds':[1,2,7,8,9]}],range(10))
    with pytest.raises(ValueError,match='overlapping'):
        validate_partitions([{'folds':[0,1]},{'folds':[1,2]}],range(3))
    with pytest.raises(ValueError,match='coverage'):
        validate_partitions([{'folds':[0]},{'folds':[2]}],range(3))


def test_common_search_policy_allows_different_realized_lr(tmp_path):
    for fold,lr in [(0,1e-4),(1,5e-5)]:
        run=tmp_path/'main/warm'/f'fold{fold}';(run/'analysis').mkdir(parents=True)
        config={'fold':fold,'lr':lr,'epochs':100,'validation_search_space':[1e-4,5e-5,2e-5],
                'confirmation_epoch_cap':100}
        result={'result_type':'EXPERIMENT','test':{'rmse':1.+fold*.2},
                'selection_sha256':f'frozen-shard{fold}','checkpoint_sha256':f'checkpoint{fold}'}
        (run/'config.json').write_text(json.dumps(config));(run/'result.json').write_text(json.dumps(result))
        (run/'analysis/pu_sensitivity.json').write_text('{}')
    with pytest.raises(ValueError,match='Mixed configs'):
        summarize(tmp_path,render=False)
    out=summarize(tmp_path,render=False,validation_selected=True)
    assert (out/'mean_sd.csv').exists()
    config['validation_search_space']=[1e-4]
    (run/'config.json').write_text(json.dumps(config))
    with pytest.raises(ValueError,match='common validation search policy'):
        summarize(tmp_path,render=False,validation_selected=True)
