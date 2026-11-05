"""A stalled scene reset may restart only its owned slot, once."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from sokurl_platform.batch import EngineBatch
from sokurl_platform.match import LEGACY_MATCH


def batch_with_slots(monkeypatch, failure=TimeoutError('stalled')):
    batch = EngineBatch(1)
    batch.processes = {0: SimpleNamespace(pid=100), 1: SimpleNamespace(pid=101)}
    batch.active = {0, 1}
    batch.slot_matches = {0: LEGACY_MATCH, 1: LEGACY_MATCH}
    batch.frames = {0: 20, 1: 30}
    batch.clients = {}
    for slot in (0, 1):
        batch.clients[slot] = SimpleNamespace(
            snapshot=lambda: SimpleNamespace(latest=SimpleNamespace(segmentId=7)),
            reset_episode=Mock(return_value=12), wait_for_reset=Mock(return_value='raw'))
    batch.clients[0].wait_for_reset.side_effect = failure
    batch._observe = Mock(side_effect=lambda slot, raw, dropped: (slot, raw))
    monkeypatch.setattr('sokurl_platform.batch.sokurl._read_process_values', lambda pid: (5, 3, 1, 0))
    def close(slots):
        for slot in slots:
            batch.processes.pop(slot)
            batch.clients.pop(slot)
            batch.active.discard(slot)
    batch._close_slots = Mock(side_effect=close)
    def launch(seeds):
        assert seeds == {0: 123}
        assert batch.slot_matches[0] == LEGACY_MATCH
        batch.processes[0] = SimpleNamespace(pid=200)
        batch.frames[0] = 0
        batch.active.add(0)
        return {0: 'replacement'}
    batch._launch_slots = Mock(side_effect=launch)
    return batch


def test_timeout_restarts_only_failed_slot(monkeypatch, caplog):
    batch = batch_with_slots(monkeypatch)
    neighbor = batch.clients[1]
    assert batch.reset_slots({0: 123}) == {0: 'replacement'}
    batch._close_slots.assert_called_once_with({0})
    batch._launch_slots.assert_called_once_with({0: 123})
    assert batch.clients[1] is neighbor
    assert batch.frames == {0: 0, 1: 30}
    assert batch.active == {0, 1}
    assert '100 -> 200' in caplog.text


def test_other_pending_reset_still_completes(monkeypatch):
    batch = batch_with_slots(monkeypatch)
    assert batch.reset_slots({0: 123, 1: 456}) == {0: 'replacement', 1: (1, 'raw')}
    batch.clients[1].reset_episode.assert_called_once_with(456)
    assert batch.frames[1] == 0


def test_restart_failure_is_terminal(monkeypatch):
    batch = batch_with_slots(monkeypatch)
    batch._launch_slots.side_effect = TimeoutError('startup failed')
    with pytest.raises(RuntimeError, match='single process restart failed: startup failed'):
        batch.reset_slots({0: 123})
    assert batch._launch_slots.call_count == 1
    assert 0 not in batch.active


@pytest.mark.parametrize('failure', [RuntimeError('reset rejected'), RuntimeError('hash mismatch')])
def test_non_timeout_errors_do_not_restart(monkeypatch, failure):
    batch = batch_with_slots(monkeypatch, failure)
    with pytest.raises(RuntimeError, match=str(failure)):
        batch.reset_slots({0: 123})
    batch._close_slots.assert_not_called()
    batch._launch_slots.assert_not_called()


def test_success_keeps_original_pid(monkeypatch):
    batch = batch_with_slots(monkeypatch)
    batch.clients[0].wait_for_reset.side_effect = None
    assert batch.reset_slots({0: 123}) == {0: (0, 'raw')}
    assert batch.processes[0].pid == 100
    batch._launch_slots.assert_not_called()
