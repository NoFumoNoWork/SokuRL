import json
from unittest.mock import Mock

import pytest
import run_slot_oge_trial as trial


@pytest.mark.parametrize('error', [FileNotFoundError(), PermissionError(),
                                    json.JSONDecodeError('partial', '', 0)])
def test_cleanup_receipt_can_arrive_after_worker_exit(monkeypatch, error):
    reader = Mock(side_effect=[error, {'status': 'REMOVED_PRIVATE_ARCHIVES'}])
    monkeypatch.setattr(trial, 'read', reader)
    monkeypatch.setattr(trial.time, 'sleep', lambda _: None)
    assert trial.read_cleanup('receipt')['status'] == 'REMOVED_PRIVATE_ARCHIVES'
    assert reader.call_count == 2


def test_missing_receipt_does_not_allow_handoff(monkeypatch):
    monkeypatch.setattr(trial, 'read', Mock(side_effect=FileNotFoundError()))
    with pytest.raises(FileNotFoundError):
        trial.read_cleanup('receipt', timeout=0)


def test_unrelated_read_failure_is_not_retried(monkeypatch):
    reader = Mock(side_effect=OSError('disk failure'))
    monkeypatch.setattr(trial, 'read', reader)
    with pytest.raises(OSError, match='disk failure'):
        trial.read_cleanup('receipt')
    assert reader.call_count == 1


def test_invalid_cleanup_status_still_rejects_stage(monkeypatch, tmp_path):
    report = dict(status='COMPLETE', games=[{}], native_closed=True,
                  bridge_verified=True, checkpoint=dict(path='checkpoint', sha256='hash'))
    saved = dict(model='model', rng='rng', model_sha256='hash', rng_sha256='hash')
    monkeypatch.setattr(trial, 'read', Mock(side_effect=[report, saved]))
    monkeypatch.setattr(trial, 'sha256', lambda _: 'hash')
    monkeypatch.setattr(trial, 'read_cleanup', lambda _: dict(status='FAILED'))
    with pytest.raises(RuntimeError, match='cleanup failed'):
        trial.validate(tmp_path, 1)
