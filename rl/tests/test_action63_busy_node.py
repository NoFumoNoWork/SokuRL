"""Real Lua source nodes, synthetic observations, real protected executor."""
import copy

import numpy as np
import pytest

from soku_rl.env.observation.shared_native import SCHEMA
from soku_rl.policy.action63 import INDEX
from soku_rl.policy.god.continuous import ExecutionReceipt
from soku_rl.rl.action63 import Action63Controller
from soku_rl.rl.action63_teacher import Action63DAgger
from test_command_panel import compiler
from test_delayed_intents import state as command_state
from test_node_dagger import setup
from test_node_following import state
from test_teacher_continuous import MASK


@pytest.mark.parametrize('node', ['far_a', 'aaa'])
def test_protected_hold_rejects_node_without_label_or_memory_reset(node):
    template, view = setup()
    guide = Action63DAgger(template.package, template.spec, template.interface,
        seed=17, max_bc_steps=0, query_schedule='student_boundary', attack_requests=True)
    controller = Action63Controller(compiler())
    controller.select(INDEX['22holdB_48'], dict(command_state(), character=1))
    view.controllers = [controller]
    view.current = [state(0, node)]
    guide._start(view, 0)
    actor = guide.actors[0]
    offer = copy.deepcopy(guide.advice[0]['node_offer'])
    memory = {k:v for k,v in actor.memory.items()
              if isinstance(v, (int, float, bool, bytes, str)) or v is None}
    random_state = actor.api.random_state
    execution = controller.execution
    guide.trusted[0] = True
    guide.source_plans[0] = dict(stale=True)
    actions = np.array([INDEX['5move']])
    guide.begin_decision(view, actions, np.zeros((1, 1481), np.float32))
    assert actor.waiting_node is None
    assert actor.runner is actor.pending is None
    assert controller.execution is execution and controller.attack_busy
    assert actions.tolist() == [INDEX['5move']]
    assert {k:actor.memory[k] for k in memory} == memory
    assert actor.api.random_state == random_state
    assert not guide.samples and not guide.probes and not guide.trusted[0]
    assert 0 not in guide.source_plans
    assert guide.counts['protected_source_node_rejections'] == 1
    assert actor.node_history[-1]['token'] == offer['token']
    assert actor.node_history[-1]['reason'] == 'PROTECTED_ATTACK_SOURCE_NODE'
    # The next observation advances calculation rather than raising the guard.
    row = actor.query(state(1, node), schema=SCHEMA, legal_actions=MASK,
        trusted_boundary=False, receipt=ExecutionReceipt(0, actor.initial_action,
            1, 0, True, proof_version=2, sample_verified=True, sample_index=1))
    assert actor.frame == 1 and actor.memory[b'old_bt'] == 1
    assert row['training_label'] is None
    # Once control is free, a fresh source node still supplies a real target.
    controller.execution = None
    view.current = [state(4, node)]
    for frame in range(2, 5):
        row = actor.query(state(frame, node), schema=SCHEMA, legal_actions=MASK,
            trusted_boundary=frame == 4,
            receipt=ExecutionReceipt(frame-1, actor.initial_action,
                1, frame-1, True, proof_version=2, sample_verified=True, sample_index=frame))
    guide.advice[0] = guide._admit(0, row, True)
    assert guide.advice[0]['node_offer']['token'] != offer['token']
    guide.begin_decision(view, np.array([INDEX['6A']]), np.zeros((1, 1481), np.float32))
    assert len(guide.samples) == 1


def test_pending_node_guard_still_rejects_unreconciled_callers():
    guide, _ = setup()
    with pytest.raises(ValueError, match='resolve or reject source node'):
        guide.actors[0].query(state(1), schema=SCHEMA, legal_actions=MASK)
