import json
from types import SimpleNamespace

import numpy as np
import pytest

from soku_rl.rl.bo3_training_env import BO3FrameAccounting
from soku_rl.rl.frame_decisions import duration_advantages
from soku_rl.rl.pressure_trajectory import PressureTrajectory
from test_passive_corner_credit import frame
from test_corner_break_task import block
from train_target_card_bo3 import SlotAudit, build_parser


def buffer(n, lanes=1):
    shape = (n, lanes)
    return SimpleNamespace(rewards=np.zeros(shape, np.float32), values=np.zeros(shape, np.float32),
                           durations=np.full(shape, 4), episode_starts=np.zeros(shape),
                           n_envs=lanes, bootstrap_dones=np.ones(lanes), gamma=1., gae_lambda=.99,
                           actor_keep=np.ones(shape), full=True)


def info(t, trace=(), transition=None, forced=False):
    events = []
    if transition:
        before, after, instance = transition
        events.append(dict(kind='ACTION_TRANSITION', attacker_seat=0, accepted=True, native_input_scope=1,
                           lineage='DIRECT', action_before=before, action_after=after, attack_instance=instance))
    reward = sum(e.get('reward', 0.) for e in trace or ())
    row = dict(frame=t, bo3=dict(events=[]), native_combat_events=events,
               bo3_reward=dict(pressure_chain=trace, passive_corner_credit=reward))
    return dict(learner_seat=0, decision_action=t, forced_input_continuation=forced,
                decision_native_frames=1, decision_frame_infos=[row])


def collect(p, b, slots, steps):
    p.start(b)
    for b.pos, infos in enumerate(steps):
        p.record(b, slots, infos)
    b.rewards += p.sparse
    b.advantages, b.returns = duration_advantages(b.rewards, b.values, b.episode_starts, b.durations,
                                                np.zeros(b.n_envs), b.bootstrap_dones, 1., .99)


LOSS = dict(kind='loss', instance=2, loss=230)
GAP = dict(kind='gap', reward=-.0025)
BREAK = dict(kind='break', reward=.05)


def test_slot_callback_replaces_only_guard_advantage_and_skips_forced_rows(tmp_path):
    p = PressureTrajectory(tmp_path/'pressure.jsonl')
    b = buffer(6, 2)
    b.rewards[5] = .1
    other, _ = duration_advantages(b.rewards, b.values, b.episode_starts, b.durations,
                                   np.zeros(2), b.bootstrap_dones, 1., .99)
    common = [info(0), info(4, transition=(0, 321, 1)), info(8, transition=(321, 410, 2)),
              info(12, forced=True), info(16, [LOSS], (410, 209, 3))]
    collect(p, b, [5, 3], [[x, x] for x in common] + [[info(20, [dict(LOSS, instance=4), BREAK],
                                                          (209, 308, 4)), info(20, [GAP])]])
    old_returns = b.returns.copy()
    audit = SlotAudit.__new__(SlotAudit)
    audit.model = SimpleNamespace(rollout_buffer=b)
    audit.pressure = p
    audit.actor_keep = np.ones((6, 2))
    audit.actor_keep[3] = 0
    audit._on_rollout_end()
    np.testing.assert_array_equal(b.returns, old_returns)
    d = .99**4
    expected = p.assigned.copy()
    expected[4, 0] += d * expected[5, 0]
    expected[2, 0] += d**2 * expected[4, 0]
    expected[1, 0] += d * expected[2, 0]
    np.testing.assert_allclose(b.advantages-other, expected, atol=2e-8)
    np.testing.assert_allclose(p.assigned[:, 0], [0, .00625, .00625, 0, .00625, .03125])
    np.testing.assert_allclose(p.assigned[:, 1], [0, 0, 0, 0, 0, -.0025])
    success, failure = map(json.loads, p.output.read_text().splitlines())
    assert success['slot'] == 5 and success['contacts'][0]['root'] == 1
    assert failure['slot'] == 3 and failure['decisions'][2]['forced']


def test_lane_retirement_preserves_only_live_suffix_and_round_reset_isolates(tmp_path):
    p = PressureTrajectory(tmp_path/'pressure.jsonl')
    first = buffer(2, 2)
    collect(p, first, [2, 5], [[info(0), info(0, transition=(0, 410, 2))],
                               [info(4), info(4, [LOSS])]])
    p.apply(first)
    second = buffer(3)
    collect(p, second, [5], [[info(8)], [info(12, [GAP])], [info(16, None)]])
    p.apply(second)
    assert not first.advantages.any()
    assert p.stats['clipped_prefix'] == 1
    np.testing.assert_allclose(second.advantages[:, 0], [-.00125*(1+.99**4), -.00125, 0])
    assert 5 not in p.slots
    assert len(json.loads(p.output.read_text())['decisions']) == 4


def test_same_step_without_followup_does_not_blame_opener(tmp_path):
    p = PressureTrajectory(tmp_path/'pressure.jsonl')
    b = buffer(1)
    collect(p, b, [0], [[info(1, [LOSS, GAP], (0, 410, 2))]])
    p.apply(b)
    assert b.advantages.item() == 0 and b.returns.item() == pytest.approx(-.0025)
    assert p.stats['no_writable_action'] == 1


def test_delayed_launch_is_not_debited_or_rewarded_for_unrelated_recovery(tmp_path):
    p = PressureTrajectory(tmp_path/'pressure.jsonl')
    b = buffer(10)
    steps = [info(1, transition=(321, 410, 2)), info(5, transition=(410, 209, 3)),
             info(9, [LOSS]), info(13, [LOSS]), info(17), info(21, [GAP]),
             info(25, transition=(209, 414, 4), forced=True), info(29),
             info(33, [dict(LOSS, instance=4)]), info(37, [dict(LOSS, instance=4), BREAK])]
    collect(p, b, [0], [[i] for i in steps])
    b.actor_keep[6] = 0
    p.apply(b)
    np.testing.assert_allclose(p.assigned[:, 0], [0, 0, 0, 0, -.0025, .05, 0, 0, 0, 0])
    np.testing.assert_allclose(b.advantages, p.assigned, atol=1e-8)
    gap, success = map(json.loads, p.output.read_text().splitlines())
    assert gap['weights'] == {'4': -.0025} and success['weights'] == {'5': .05}


def test_old_finisher_or_missing_launch_never_pays_a_later_action(tmp_path):
    p = PressureTrajectory(tmp_path/'pressure.jsonl')
    first = buffer(1)
    collect(p, first, [0], [[info(1, transition=(0, 410, 2))]])
    p.apply(first)
    b = buffer(3)
    collect(p, b, [0], [[info(5)], [info(9, [LOSS, BREAK])],
                        [info(13, [dict(LOSS, instance=None), BREAK])]])
    returns = b.returns.copy()
    p.apply(b)
    np.testing.assert_allclose(b.advantages, 0, atol=1e-8)
    np.testing.assert_array_equal(b.returns, returns)
    assert p.stats['unassigned_break'] == 2


def test_successful_followup_movement_excluded_from_earlier_gap(tmp_path):
    p = PressureTrajectory(tmp_path/'pressure.jsonl')
    b = buffer(7)
    steps = [info(1, [LOSS], (0, 410, 2)), info(5),
             info(9, transition=(410, 414, 3)), info(13, [GAP]),
             info(17, [dict(LOSS, instance=3)]),
             info(21, transition=(414, 308, 4)), info(25, [dict(LOSS, instance=4), BREAK])]
    collect(p, b, [0], [[i] for i in steps])
    p.apply(b)
    gap, success = map(json.loads, p.output.read_text().splitlines())
    assert gap['weights'] == {'1': -.0025}
    assert success['weights']['3'] > 0 and sum(success['weights'].values()) == pytest.approx(.05)
    assert not set(gap['weights']).intersection(success['weights'])


@pytest.mark.parametrize('scope,passive,expected', [('all', False, -.0025), ('passive', False, 0.),
                                                    ('passive', True, -.0025)])
def test_scope_in_actual_bo3_accounting(scope, passive, expected):
    args = build_parser().parse_args(['named', 'bridge', 'output', '--bridge-sha', 'sha',
                                      '--pressure-chain-credit', scope])
    b = BO3FrameAccounting(0, pressure_chain_credit=args.pressure_chain_credit)
    frame(b, 0)
    parts = frame(b, 1, loc=640, passive=passive, spirit=770, events=[block(1000, 770)])[2]
    assert bool(parts['pressure_chain']) == bool(expected)
    assert frame(b, 2, passive=passive, spirit=821)[1] == pytest.approx(expected)
