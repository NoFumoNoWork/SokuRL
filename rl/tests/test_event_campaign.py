"""Explicit eight-worker resource admission; no game deployment in unit tests."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest


spec = importlib.util.spec_from_file_location('feature_campaign',
    Path(__file__).resolve().parents[1] / 'tools/prepare_event_campaign.py')
campaign = importlib.util.module_from_spec(spec)
spec.loader.exec_module(campaign)


def test_eight_workers_require_accounted_memory_and_system_reserve():
    assert campaign.memory_requirement(8, 1280, 1024) == 11264 * 1024**2
    assert campaign.memory_requirement(4, 1800, 1024) == 8224 * 1024**2


@pytest.mark.parametrize('workers,per_worker,reserve', [
    (0, 1800, 1024), (9, 1800, 1024), (8, 1279, 1024), (8, 1280, 1023)])
def test_no_implicit_worker_or_memory_fallback(workers, per_worker, reserve):
    with pytest.raises(ValueError):
        campaign.memory_requirement(workers, per_worker, reserve)


def test_telemetry_permission_failure_is_explicit_not_a_game_failure(tmp_path, monkeypatch):
    def denied(path):
        raise PermissionError(13, 'deliberate telemetry fault', str(path))
    monkeypatch.setattr(campaign, 'read_progress', denied)
    state = campaign.worker_status(SimpleNamespace(pid=1, poll=lambda: None), {'output': str(tmp_path)})
    assert state['exit_code'] is None
    assert state['completed_games'] is None and state['live'] is None
    assert len(state['telemetry_errors']) == 2
    assert not (tmp_path / 'STOP').exists()


def test_one_failed_process_does_not_stop_other_processes(tmp_path):
    from soku_rl.rl.feature_progress import read_progress
    failed, healthy = tmp_path / 'failed', tmp_path / 'healthy'
    failed.mkdir()
    healthy.mkdir()
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', TEMP=str(tmp_path), TMP=str(tmp_path))
    script = ('import sys,time;from pathlib import Path;'
        'from soku_rl.rl.feature_progress import write_progress;'
        'p=Path(sys.argv[1]);'
        'exec("for i in range(30):\\n write_progress(p/\'live.json\',{\'frame\':i})\\n time.sleep(.01)");'
        'write_progress(p/"progress.json",{"cases":[{}]})')
    first = subprocess.Popen([sys.executable, '-B', '-c', 'raise SystemExit(7)'], env=env)
    second = subprocess.Popen([sys.executable, '-B', '-c', script, str(healthy)], env=env)
    status = {}
    try:
        campaign.monitor_workers(tmp_path, [first, second],
            [{'output': str(failed)}, {'output': str(healthy)}], status,
            reserve_memory_mib=1024, started=time.perf_counter(), poll_seconds=.01)
        assert first.wait() == 7 and second.wait() == 0
        assert status['status'] == 'RUNNING_WITH_WORKER_FAILURES'
        assert status['worker_failure_count'] == 1
        assert read_progress(healthy / 'live.json')['frame'] == 29
        assert not (tmp_path / 'STOP').exists()
    finally:
        for process in (first, second):
            if process.poll() is None:
                process.terminate()
            process.wait()


def test_malformed_telemetry_not_reported_as_success(tmp_path):
    (tmp_path / 'live.json').write_text('{broken', encoding='utf-8')
    state = campaign.worker_status(SimpleNamespace(pid=1, poll=lambda: 7), {'output': str(tmp_path)})
    assert state['exit_code'] == 7 and state['live'] is None
    assert 'JSONDecodeError' in state['telemetry_errors'][0]['error']


def test_status_publish_error_and_low_ram_do_not_signal_global_stop(tmp_path, monkeypatch):
    import psutil
    def denied(*args):
        raise PermissionError(13, 'deliberate status publication fault')
    monkeypatch.setattr(campaign, 'write_progress', denied)
    monkeypatch.setattr(psutil, 'virtual_memory', lambda: SimpleNamespace(available=0))
    status = {}
    campaign.monitor_workers(tmp_path, [SimpleNamespace(pid=1, poll=lambda: 0)],
        [{'output': str(tmp_path)}], status, reserve_memory_mib=1024,
        started=time.perf_counter(), poll_seconds=0)
    assert status['low_memory_warning'] is True
    assert 'PermissionError' in status['status_publish_error']
    assert not (tmp_path / 'STOP').exists()
