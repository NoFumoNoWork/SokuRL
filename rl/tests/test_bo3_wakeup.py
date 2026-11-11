import hashlib
import json
from types import SimpleNamespace

import pytest

from run_bo3_wakeup import TRIAL_DONE, checkpoint_at, exit_event, ready_milestones
from train_bo3_cards import LEGACY_LOW_MEMORY_ERROR, SCHEMA, phase_plan, resume_prefix


def test_end_wake_requires_verified_completed_run(tmp_path):
    checkpoint = tmp_path/'model.zip'
    checkpoint.write_bytes(b'weights')
    receipt = dict(path=str(checkpoint), sha256=hashlib.sha256(b'weights').hexdigest(), completed_games=100)
    report = dict(status='PASS_TRAINING', cumulative_completed=100, finished=123,
                  native_closed=True, dll_restored=True, checkpoints=[receipt])
    assert checkpoint_at(report, 100) == str(checkpoint)
    assert checkpoint_at(report, 200) is None
    assert exit_event(report, 100, 0) == ('complete', TRIAL_DONE)
    assert exit_event(report, 100, 1)[0] == 'failed'
    checkpoint.write_bytes(b'corrupt')
    assert exit_event(report, 100, 0)[0] == 'failed'


def test_unexpected_exit_without_report_still_wakes():
    event, text = exit_event({}, 100, 9)
    assert event == 'failed'
    assert '退出码 9' in text
    assert '自动续跑原计划的剩余场次' in text
    assert exit_event(dict(status='STOPPED', cumulative_completed=8), 100, 0)[0] == 'stopped'


def test_memory_pause_wakes_for_recovery():
    report = dict(status='STOPPED', stop_reason='memory_pressure', cumulative_completed=17)
    event, text = exit_event(report, 100, 0)
    assert event == 'memory-pressure'
    assert '17/100' in text and '自动续跑' in text


def test_milestones_use_checkpointed_progress_after_resume_and_at_exit(tmp_path):
    receipts = []
    for count in (200, 400, 600, 800):
        model = tmp_path/f'{count}.zip'
        payload = str(count).encode()
        model.write_bytes(payload)
        receipts.append(dict(path=str(model), sha256=hashlib.sha256(payload).hexdigest(),
                             completed_games=count))
    report = dict(cumulative_completed=399, checkpoints=receipts[:1])
    assert ready_milestones(report, 800, set()) == [200]
    assert ready_milestones(report, 800, {200}) == []
    report.update(resume=dict(completed=250), cumulative_completed=600, checkpoints=receipts[1:3])
    assert ready_milestones(report, 800, set()) == [400, 600]
    (tmp_path/'400.zip').write_bytes(b'corrupt')
    assert ready_milestones(report, 800, set()) == [600]
    report.update(status='PASS_TRAINING', cumulative_completed=800, finished=123,
                  native_closed=True, dll_restored=True, checkpoints=receipts)
    assert ready_milestones(report, 800, {600}) == []
    event, text = exit_event(report, 800, 0)
    assert event == 'complete' and '800/800' in text


@pytest.mark.parametrize('count,phase,counts', [(16, 0, [4, 4, 4, 4]), (25, 1, [0, 0, 0, 0])])
def test_low_memory_resume_uses_receipt_and_keeps_serial_budget(tmp_path, count, phase, counts):
    plans = phase_plan(100, serial=True)
    games = []
    for plan in plans[:2]:
        for ordinal in range(max(plan['quotas'])):
            for slot, (role, seat) in enumerate(plan['lanes']):
                if ordinal < plan['quotas'][slot]:
                    games.append(dict(index=len(games)+1, phase=plan['index'], lane_id=slot,
                                      role=role, learner_seat=seat, context=dict(match_ordinal=ordinal)))
    ledger, rng, model, report_path = (tmp_path/name for name in ('ledger.json', 'rng.pt', 'model.zip', 'report.json'))
    ledger.write_text(json.dumps(games[:count]), encoding='utf-8')
    rng.write_bytes(b'random state')
    digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    receipt = dict(path=str(model), sha256='checkpoint', completed_games=count, boundary='full_update',
                   ledger=str(ledger), ledger_sha256=digest(ledger), rng=str(rng), rng_sha256=digest(rng))
    report = dict(schema=SCHEMA, status='FAILED', error=LEGACY_LOW_MEMORY_ERROR, serial_tasks=True,
                  max_round=100, seed=7, native_closed=True, dll_restored=True, checkpoints=[receipt],
                  training_games=games[:count+1], updates=20, parent_games=1600)
    report_path.write_text(json.dumps(report), encoding='utf-8')
    args = SimpleNamespace(mode='train', serial_tasks=True, max_round=100, seed=7,
                           source_kind='card65', resume_report=report_path, checkpoint=model,
                           checkpoint_sha='checkpoint')
    result = resume_prefix(args, plans)
    assert result['games'] == games[:count] and result['reported_completed'] == count+1
    assert result['phase_index'] == phase and result['counts_by_phase'][phase] == counts
    report['error'] = 'Unverified failure'
    report_path.write_text(json.dumps(report), encoding='utf-8')
    with pytest.raises(ValueError, match='verified stopped or low-memory run'):
        resume_prefix(args, plans)
