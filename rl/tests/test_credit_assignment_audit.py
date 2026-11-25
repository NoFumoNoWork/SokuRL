import gzip
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from soku_rl.policy.action65 import INDEX
from soku_rl.rl.credit_assignment_audit import CreditAssignmentAudit
from soku_rl.rl.frame_decisions import duration_advantages
from soku_rl.rl.target_card_view import PREPARE_CHOICES


def test_credit_trace_aligns_decisions_and_records_real_surrogate_terms(tmp_path):
    actions = np.array([[[INDEX['623B']*PREPARE_CHOICES], [0]], [[0], [0]]], np.int64)
    rewards = np.array([[.1, 0.], [-.02, .05]], np.float32)
    values = np.zeros((2, 2), np.float32)
    starts = np.array([[1, 1], [0, 0]], np.float32)
    durations = np.ones((2, 2), np.int64)
    last = np.zeros(2, np.float32)
    dones = np.ones(2, bool)
    advantages, returns = duration_advantages(rewards, values, starts, durations,
        last, dones, 1., .99, lambda_per_decision=True)
    buffer = SimpleNamespace(buffer_size=2, n_envs=2, pos=0, full=True,
        actions=actions, rewards=rewards, values=values, episode_starts=starts,
        durations=durations, bootstrap_values=last, bootstrap_dones=dones,
        gamma=1., gae_lambda=.99, gae_per_decision=True,
        advantages=advantages, returns=returns,
        log_probs=np.zeros((2, 2), np.float32), actor_keep=np.ones((2, 2), np.float32))
    audit = CreditAssignmentAudit(tmp_path)
    audit.start_rollout()
    for step in range(2):
        buffer.pos = step
        infos = [dict(decision_native_frames=1, learner_seat=lane, episode_id=lane,
                      decision_frame_rewards=[float(rewards[step, lane])],
                      decision_frame_infos=[dict(frame=step, bo3_reward={'guard_spirit_credit': .1},
                                                 native_combat_events=[])]) for lane in range(2)]
        audit.record_step(buffer, [0, 1], actions[step, :, 0], infos)
    captured = audit.before_update(buffer, 4)
    with gzip.open(captured['decisions_file'], 'rt', encoding='utf-8') as stream:
        rows = [json.loads(line) for line in stream]
    assert len(rows) == 4 and captured['requested_623b'] == 1
    with np.load(captured['data']) as saved:
        np.testing.assert_array_equal(saved['advantages'], advantages)
    audit.record_minibatch(0, torch.tensor([INDEX['623B']*PREPARE_CHOICES]),
        torch.tensor([True]), torch.tensor([advantages[0, 0]]), torch.tensor([-.5]),
        torch.tensor([.9]), torch.tensor([0.]), torch.tensor([0.]), .2)
    result = audit.after_update()
    optimizer = json.loads(open(result['optimizer'], encoding='utf-8').read())
    assert optimizer['rows'][0]['logprob_gradient_coefficient'] == pytest.approx(-.45)
    assert optimizer['rows'][0]['surrogate_clipped'] is False
    assert (optimizer['rows'][0]['step'], optimizer['rows'][0]['lane']) == (0, 0)


def test_credit_trace_rejects_misaligned_actions(tmp_path):
    audit = CreditAssignmentAudit(tmp_path)
    audit.start_rollout()
    buffer = SimpleNamespace(pos=0)
    info = dict(decision_native_frames=1, learner_seat=0, episode_id=1,
                decision_frame_rewards=[0.],
                decision_frame_infos=[dict(frame=0, bo3_reward={}, native_combat_events=[])])
    audit.record_step(buffer, [0], [0], [info])
    assert audit.rollout_rows[0]['action'] == 0
    with pytest.raises(RuntimeError, match='duration mismatch'):
        audit.record_step(buffer, [0], [0], [info | {'decision_native_frames': 2}])
