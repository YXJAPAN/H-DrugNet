import json
from pathlib import Path
import sys
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from shared_directory_lock import SharedDirectoryLock
from recover_confirmation import recover


def test_atomic_claim_rejects_competitor_and_releases(tmp_path):
    path=tmp_path/'claim'
    with SharedDirectoryLock(path):
        with pytest.raises(BlockingIOError):SharedDirectoryLock(path)
        assert (path/'owner.json').exists()
    with SharedDirectoryLock(path):pass
    assert not path.exists()


def test_recovery_preserves_unaffected_work_and_archives_known_collision(tmp_path):
    shard=tmp_path/'experiments/lr_confirmation_v100_a'
    bad=shard/'candidates/main/lr2e-05/fold3';bad.mkdir(parents=True)
    (bad/'last.pt').write_text('concurrent checkpoint evidence')
    good=shard/'candidates/main/lr2e-05/fold4';good.mkdir(parents=True)
    (good/'last.pt').write_text('unaffected checkpoint')
    (shard/'status.json').write_text(json.dumps({'status':'RUNNING','jobs':{}}))
    flag=shard/'CONCURRENCY_REPAIR_REQUIRED.json'
    flag.write_text(json.dumps({'incident_id':'test-incident','quarantine_runs':['candidates/main/lr2e-05/fold3']}))
    recover(tmp_path)
    assert not bad.exists() and not flag.exists()
    archive=tmp_path/'experiments/recovery_archive/test-incident/lr_confirmation_v100_a'
    assert (archive/'candidates/main/lr2e-05/fold3/last.pt').read_text()=='concurrent checkpoint evidence'
    assert (good/'last.pt').read_text()=='unaffected checkpoint'
    recover(tmp_path)  # A concurrent second launcher must not repeat the quarantine.
