"""Offline scheduling tests: no native game, learner or evaluator is launched."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import review_grounded_fixed_course as review


def native(count, root='other'):
    return [dict(pid=i, exe=str(Path(root)/str(i)/'th123.exe')) for i in range(count)]


def capacity(rows, children=None, jobs=None, status='PASS_TRAINING', available=8*1024**3):
    return review.admission(dict(status=status), children or {}, jobs or {}, rows, available)


@pytest.mark.parametrize('status', ['PREPARING', 'TRAINING', 'RESTORE_CHECK'])
def test_reserve_eight_learner_slots_even_during_empty_startup(status):
    result = capacity([], status=status)
    assert not result['allowed']
    assert 'learner' in result['reason']


@pytest.mark.parametrize('count,allowed', [(0, True), (6, True), (7, True), (8, False), (9, False)])
def test_actual_native_limit_includes_unrelated_games(count, allowed):
    result = capacity(native(count))
    assert result['allowed'] is allowed
    assert result['actual_native'] == count


def test_pending_evaluator_occupies_last_slot_before_native_appears(tmp_path):
    jobs = {'first': dict(output=str(tmp_path/'evaluation'))}
    result = capacity(native(7), {'first': object()}, jobs)
    assert not result['allowed']
    assert result['pending_native_reservations'] == 1
    assert result['occupied_slots'] == 8


def test_visible_evaluator_is_not_double_counted(tmp_path):
    output = tmp_path/'evaluation'
    rows = native(6) + [dict(pid=42, exe=str(output/'game/th123.exe'))]
    result = capacity(rows, {'first': object()}, {'first': dict(output=str(output))})
    assert result['allowed']
    assert result['pending_native_reservations'] == 0
    assert result['occupied_slots'] == 7


def test_unreadable_executable_counts_native_and_keeps_pending_reservation(tmp_path):
    rows = native(6) + [dict(pid=42, exe=None)]
    result = capacity(rows, {'first': object()}, {'first': dict(output=str(tmp_path))})
    assert not result['allowed']
    assert result['occupied_slots'] == 8


def test_two_evaluators_maximum_even_if_neither_native_exists(tmp_path):
    jobs = {key: dict(output=str(tmp_path/key)) for key in ('a', 'b')}
    result = capacity([], dict.fromkeys(jobs), jobs)
    assert not result['allowed']
    assert result['pending_native_reservations'] == 2


@pytest.mark.parametrize('available', [0, 4*1024**3])
def test_memory_threshold(available):
    assert not capacity([], available=available)['allowed']


def test_unknown_process_snapshot_fails_closed():
    assert not capacity(None)['allowed']


def milestones():
    return {m: dict(path=f'model-{m}.zip', sha256='a'*64, completed_games=int(m))
            for m in review.MILESTONES}


def test_preserve_98_game_plan_pairing_and_no_duplicate_admission(monkeypatch, tmp_path):
    monkeypatch.setattr(review, 'check_file', lambda *a: None)
    known = set()
    jobs = review.pending_jobs(dict(milestones=milestones()), known)
    assert len(jobs) == 17
    assert review.pending_jobs(dict(milestones=milestones()), known) == []
    assert sum(review.evaluation_command(*job, tmp_path)[1] for job in jobs) == 98
    assert [job[0] for job in jobs if job[2] == 'reimu'] == ['800']
    for job in jobs:
        command, count = review.evaluation_command(*job, tmp_path)
        assert command[command.index('--checkpoint')+1] == job[1]['path']
        assert command[command.index('--checkpoint-sha')+1] == job[1]['sha256']
        assert command[command.index('--loader')+1] == 'grounded'
        assert '--capture-context' in command
        assert ('--passive' in command) == (job[2] == 'passive')
        assert count == (10 if job[0] == '800' else 4)


def test_reject_unknown_milestones(monkeypatch):
    monkeypatch.setattr(review, 'check_file', lambda *a: None)
    with pytest.raises(ValueError, match='Unknown'):
        review.pending_jobs(dict(milestones={'1000': {}}), set())


def test_reject_checkpoint_before_milestone(monkeypatch):
    monkeypatch.setattr(review, 'check_file', lambda *a: None)
    data = milestones()
    data['200']['completed_games'] = 178
    with pytest.raises(ValueError, match='count'):
        review.pending_jobs(dict(milestones=data), set())


def fake_review(monkeypatch, tmp_path, *, stop_after_two=False):
    run, out = tmp_path/'run', tmp_path/'review'
    run.mkdir()
    current = dict(status='PASS_TRAINING', parent_games=5000, course_target=800,
                   training_games=[{}]*800, milestones=milestones())
    (run/'report.json').write_text(json.dumps(current), encoding='utf8')
    monkeypatch.setattr(review, 'STORAGE', tmp_path)
    monkeypatch.setattr(review, 'baseline', lambda role: [])
    monkeypatch.setattr(review, 'check_file', lambda *a: None)
    monkeypatch.setattr(review, 'native_snapshot', lambda: [])
    monkeypatch.setattr(review, 'psutil', SimpleNamespace(
        Process=lambda: SimpleNamespace(create_time=lambda: 123),
        virtual_memory=lambda: SimpleNamespace(available=8*1024**3)))
    monkeypatch.setattr(review, 'time', SimpleNamespace(time=lambda: 123, sleep=lambda seconds: None))
    spawned = []

    def spawn(command, **kwargs):
        spawned.append(command)
        if stop_after_two and len(spawned) == 2:
            (out/'STOP').write_text('drain', encoding='utf8')
        return SimpleNamespace(pid=100+len(spawned), poll=lambda: 0)

    monkeypatch.setattr(review, 'subprocess', SimpleNamespace(Popen=spawn, CREATE_NO_WINDOW=0))
    def finish(key, job, sources, report):
        job['status'] = 'PASS'
        report['results'][key] = {}
    monkeypatch.setattr(review, 'finish_job', finish)
    review.review(SimpleNamespace(run=run, output=out))
    return json.loads((out/'report.json').read_text()), spawned


def test_complete_offline_dispatch_preserves_budget(monkeypatch, tmp_path):
    result, spawned = fake_review(monkeypatch, tmp_path)
    assert result['status'] == 'COMPLETE'
    assert len(spawned) == 17
    assert result['scheduled_games'] == 98
    assert sum(job['planned_games'] for job in result['jobs'].values()) == 98
    assert result['still_running_evaluators'] == []


def test_stop_drains_running_jobs_without_admitting_queue(monkeypatch, tmp_path):
    result, spawned = fake_review(monkeypatch, tmp_path, stop_after_two=True)
    assert result['status'] == 'STOPPED'
    assert len(spawned) == 2
    assert len(result['results']) == 2
    assert result['scheduled_games'] == 8
    assert result['queued_jobs'] == 15
    assert result['still_running_evaluators'] == []


def test_native_snapshot_counts_only_native_and_blocks_incomplete_inspection(monkeypatch):
    processes = [SimpleNamespace(pid=1, info=dict(name='TH123.EXE', exe='game/th123.exe')),
                 SimpleNamespace(pid=2, info=dict(name='python.exe', exe='python.exe'))]
    monkeypatch.setattr(review.psutil, 'process_iter', lambda attrs: iter(processes))
    assert review.native_snapshot() == [dict(pid=1, exe='game/th123.exe')]
    processes.append(SimpleNamespace(pid=3, info=dict(name=None, exe=None)))
    assert review.native_snapshot() is None
