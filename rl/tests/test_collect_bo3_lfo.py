"""Collector boundaries and frame alignment, no native launches."""
from types import SimpleNamespace

import numpy as np
import pytest

from collect_bo3_lfo import teacher_row, trajectory, audit_transport, self_choice, parser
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
