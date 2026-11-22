"""Collector boundaries and frame alignment, no native launches."""
from types import SimpleNamespace

import numpy as np
import pytest

from collect_bo3_lfo import teacher_row, trajectory, audit_transport, self_choice, parser, record_unmodified_requests
from soku_rl.env.encoding import encode_action
from soku_rl.policy.action65 import INDEX


def test_teacher_strips_executor_without_mutating_source():
    raw = np.arange(1547, dtype=np.float32)
    value = teacher_row(raw)
    assert not value[299:303].any() and not value[327:329].any()
    np.testing.assert_array_equal(value[1481:], raw[1481:])
    assert raw[299] == 299


def test_teacher_payload_exact_allowlist_and_full_prefix_grid():
    rows = np.zeros((3,1547), np.float32)
    data = trajectory(rows, [0,4,8])
    assert set(data) == {'schema','observations','frames','episode_starts'}
    assert data['episode_starts'].tolist() == [True,False,False]
    for frames in ([1,5,9], [0,4,9], [0,8,12]):
        with pytest.raises(ValueError,match='grid'):
            trajectory(rows, frames)


def test_full_match_archive_preserves_4f_history_beyond_lfo_projection_limit():
    rows = np.zeros((4500,1547), np.float32)
    frames = np.arange(len(rows))*4
    with pytest.raises(ValueError,match='4096'):
        trajectory(rows,frames)
    data = trajectory(rows,frames,full_match=True)
    assert data['observations'].shape == (4500,1547)
    assert data['frames'][-1] == 17996
    assert data['episode_starts'].sum() == 1


def test_two_frame_full_prefix_requires_explicit_grid():
    rows = np.arange(5 * 1547, dtype=np.float32).reshape(5, 1547)
    two = trajectory(rows, [0, 2, 4, 6, 8], full_match=True, interval=2)
    assert two['frames'].tolist() == [0, 2, 4, 6, 8]
    assert two['observations'].shape == (5, 1547)
    with pytest.raises(ValueError, match='grid'):
        trajectory(rows, [0, 2, 4, 6, 8], full_match=True)
    with pytest.raises(ValueError, match='full-match'):
        trajectory(rows, [0, 2, 4, 6, 8], interval=2)


@pytest.mark.parametrize('column',[6,7])
def test_actual_card_counter_transport_not_activation(column):
    keys = [0]*8; keys[column] = 1
    commands = [encode_action(keys), encode_action([0]*8)]
    consumed = [keys.copy(), [0]*8]; consumed[0][column] = 3
    row = audit_transport(16, commands, consumed, segment=2)
    assert row['frame'] == 16 and row['consumed_frame'] == 17
    assert row['card_transport_matches'] == [True,True]
    assert 'activation' not in row
    consumed[0][column] = 0
    with pytest.raises(RuntimeError,match='consumed'):
        audit_transport(16, commands, consumed, segment=2)


def test_raw_teacher_audit_keeps_both_buttons_between_4f_decisions():
    commands = [encode_action([0, 0, 1, 0, 0, 0, 1, 1]), encode_action([0]*8)]
    consumed = [[0, 0, 2, 0, 0, 0, 1, 2], [0]*8]
    row = audit_transport(17, commands, consumed, segment=2)
    with pytest.raises(RuntimeError, match='modified'):
        record_unmodified_requests(row, commands, {0: (16, commands[0]), 1: (17, commands[1])})
    requests = {seat: (17, cmd) for seat, cmd in enumerate(commands)}
    record_unmodified_requests(row, commands, requests)
    assert row['teacher_requested'][0][6:] == [1, 1]
    assert row['consumed'][0][6:] == [1, 2]
    assert not requests


def test_empty_hand_attempts_and_busy_executor_keep_real_semantics():
    native = SimpleNamespace(players=[{'cards':[-1]*10}])
    controller = SimpleNamespace(attack_busy=False)
    assert self_choice(controller,native,0) == 63
    assert self_choice(controller,native,2) == 64
    controller.attack_busy = True
    assert self_choice(controller,native,0) == INDEX['5move']


def test_no_model_or_ppo_cli():
    options = {a.dest for a in parser()._actions}
    assert not options & {'checkpoint','learning_rate','train','ppo'}
