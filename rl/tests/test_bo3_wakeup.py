import hashlib

from run_bo3_wakeup import TRIAL_DONE, checkpoint_at, exit_event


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
    assert exit_event(dict(status='STOPPED', cumulative_completed=8), 100, 0)[0] == 'stopped'
