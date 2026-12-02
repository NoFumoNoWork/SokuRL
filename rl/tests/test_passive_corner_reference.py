from hashlib import sha256
import json
from types import SimpleNamespace

import pytest
import torch
from torch.distributions import Categorical

from soku_rl.rl.danger_contract import FIGHTER_WIDTH
from soku_rl.rl.passive_corner_reference import PassiveCornerReference, ReferenceGate
from soku_rl.rl.target_card_view import MASKED_OPPONENT_HP, OPPONENT_HP_INDEX
from train_target_card_bo3 import build_parser, passive_reference_spec


@pytest.mark.parametrize('seat,wall,x,facing', [(0, 'left', 50, 1), (1, 'right', 1230, -1)])
def test_held_back_through_break_and_hit_remains_free_until_new_block_or_round(seat, wall, x, facing):
    gate = ReferenceGate(seat)
    defender = SimpleNamespace(x=x, input=SimpleNamespace(horizontalAxis=-facing), facing=facing,
                               maxSpirit=1000, actionId=0)
    learner = SimpleNamespace(x=x+80*facing)
    native = SimpleNamespace(p1=learner if seat == 0 else defender, p2=defender if seat == 0 else learner, frameId=0)
    block = dict(kind='BLOCK_HIGH_RESOLUTION', hit_or_block='BLOCK', attacker_seat=seat, defender_seat=1-seat)
    gate.observe(native, [], True)
    assert gate.site == wall
    native.frameId = 12
    defender.maxSpirit, defender.actionId = 800, 143
    gate.observe(native, [block], False)
    assert gate.site == 'post_break'
    defender.actionId = 50
    hit = dict(kind='HIT_RESOLUTION', hit_or_block='HIT', attacker_seat=seat, defender_seat=1-seat)
    gate.observe(native, [hit], False)
    gate.observe(native, [dict(block, attacker_seat=1-seat, defender_seat=seat)], False)
    assert gate.site == 'post_break'
    gate.observe(native, [block], False)
    assert gate.site == wall
    defender.maxSpirit, defender.actionId = 600, 145
    gate.observe(native, [block], False)
    assert gate.site == 'post_break'
    gate.observe(native, [], True)
    assert gate.site == wall
    defender.input.horizontalAxis = facing
    gate.observe(native, [], False)
    assert gate.site == 'passive_no_back'
    learner.x = 640
    gate.observe(native, [], False)
    assert gate.site == 'passive_outside'


def test_masked_recurrence_gates_pre_action_and_full_distribution_including_card():
    class Teacher:
        lstm_hidden_state_shape = (1, 1, 1)

        def get_distribution(self, obs, state, starts):
            assert obs[:, OPPONENT_HP_INDEX].tolist() == [MASKED_OPPONENT_HP]
            h = state[0]*(1-starts[None, :, None]) + obs[None, :, :1]
            logits = obs.new_zeros((len(obs), 408))
            logits[:, -1] = h.flatten()
            return SimpleNamespace(distribution=Categorical(logits=logits)), (h, h)

    passive = {5: False}
    raw = SimpleNamespace(slots=[5], world=SimpleNamespace(passive_controls_observation=passive.__getitem__))
    site = SimpleNamespace(frame=0, site='left')
    ref = PassiveCornerReference(raw, Teacher(), {5: site}, .1)
    buffer = SimpleNamespace(n_envs=1, buffer_size=5, pos=0)
    ref.model = SimpleNamespace(rollout_buffer=buffer, action_space=SimpleNamespace(n=408))
    ref._on_rollout_start()
    for i, following_site in enumerate(('passive_outside', 'left', 'right', 'post_break', 'left')):
        old_frame = site.frame
        obs = torch.zeros(1, 8 + 2*FIGHTER_WIDTH + 1)
        obs[:, 0] = 1
        obs[:, OPPONENT_HP_INDEX] = 1234
        obs[:, -1] = old_frame
        # Mimic SB3: the frame and gate have advanced before the callback sees obs.
        site.frame, site.site = old_frame + 4, following_site
        passive[5] = True
        buffer.pos = i
        ref.locals = dict(obs_tensor=obs, episode_starts=torch.tensor([float(i == 0)]))
        ref._on_step()
        assert obs[0, OPPONENT_HP_INDEX] == 1234
    assert [ref.phase_names[i] for i in ref.routes[0]] == ['god','passive_outside','left','right','post_break']
    logits = torch.zeros(5, 408, requires_grad=True)
    data = SimpleNamespace(rollout_indices=torch.arange(5), mask=torch.ones(5))
    loss = ref.loss(data, Categorical(logits=logits), torch.ones(5, dtype=torch.bool))
    loss.backward()
    assert logits.grad[:, -1].ne(0).tolist() == [False, False, True, True, False]
    expected = torch.softmax(torch.tensor([0.]*407+[3.]), dim=0)
    torch.testing.assert_close(ref.targets[0, 2], expected)
    summary = ref.summary()
    assert summary['sampled_decisions'] == dict(god=1, passive_outside=1, passive_no_back=0, post_break=1, active=2)
    assert summary['active_walls'] == summary['loss_walls'] == dict(left=1,right=1)
    assert summary['mask_changed_rows'] == 5 and summary['kl_sum'] > 0


def test_opt_in_source_integrity_and_independent_student_checkpoint(tmp_path):
    model = tmp_path / 'teacher.zip'
    model.write_bytes(b'teacher')
    receipt = tmp_path / 'checkpoint.json'
    receipt.write_text(json.dumps(dict(model=str(model), model_sha256=sha256(model.read_bytes()).hexdigest())))
    args = build_parser().parse_args(['named','bridge','out','--seed','7','--bridge-sha','x',
                                     '--single-role','MarisaGodToPassive','--passive-no-chip-visible-hp'])
    assert passive_reference_spec(args) is None
    args.passive_corner_reference = receipt
    spec = passive_reference_spec(args)
    assert spec['teacher']['model'] == str(model) and spec['coefficient'] == .1
    assert spec['teacher']['sha256'] == sha256(receipt.read_bytes()).hexdigest()
    args.frozen = True
    with pytest.raises(ValueError, match='mixed BO3 training'):
        passive_reference_spec(args)
    args.frozen = False
    model.write_bytes(b'changed')
    with pytest.raises(ValueError, match='model receipt'):
        passive_reference_spec(args)
