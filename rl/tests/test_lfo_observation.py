"""Offline data-boundary, causal-window and bounded synthetic-fit checks."""
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from soku_rl.rl import lfo_observation as lfo


def raw(rows=8):
    obs = np.zeros((rows, 1547), np.float32)
    frames = np.arange(rows, dtype=np.int64)*4
    obs[:, 8] = np.arange(rows)*10
    obs[:, 292] = frames
    return dict(schema='factual1547_v1', observations=obs, frames=frames,
                episode_starts=np.arange(rows) == 0)


def packed(rows=8):
    return lfo.project_observations(raw(rows))


@pytest.mark.parametrize('field', ['keys', 'intents', 'logits', 'actions', 'true_actions', 'audit', 'metadata'])
def test_teacher_boundary_rejects_extra_fields_instead_of_dropping_them(field):
    teacher = packed()
    teacher[field] = {'secret': [1, 2, 3]}
    with pytest.raises(ValueError, match='allowlist'):
        lfo.observation_payload(teacher)
    source = raw()
    source[field] = [1]
    with pytest.raises(ValueError, match='allowlist'):
        lfo.project_observations(source)


def test_projection_removes_program_state_but_keeps_native_ids_and_maps():
    source = raw()
    source['observations'][:] = np.arange(1547)
    before = lfo.project_observations(source)
    source['observations'][:, 299:303] = -123
    source['observations'][:, 327:329] = -456
    after = lfo.project_observations(source)
    assert after['observations'].shape == (8, 1541)
    np.testing.assert_array_equal(before['observations'], after['observations'])
    for index in [29, 171, 329, 1488, 1538]:
        packed_index = np.flatnonzero(lfo.INDICES == index).item()
        assert after['observations'][0, packed_index] == index
    after['observations'][0, 0] = 999
    assert source['observations'][0, 0] == 0  # exported storage is independent


@pytest.mark.parametrize('change', ['schema', 'object', 'nan', 'first_start', 'frames', 'fraction', 'shape', 'flag'])
def test_reject_invalid_teacher_trajectory(change):
    data = packed()
    if change == 'schema': data['schema'] = 'self_commands'
    if change == 'object': data['observations'] = data['observations'].astype(object)
    if change == 'nan': data['observations'][1, 8] = np.nan
    if change == 'first_start': data['episode_starts'][0] = False
    if change == 'frames': data['frames'][2] = data['frames'][1]
    if change == 'fraction': data['frames'] = data['frames'].astype(float)+.5
    if change == 'shape': data['observations'] = data['observations'][:, :-1]
    if change == 'flag': data['episode_starts'] = np.full(8, 2)
    with pytest.raises(ValueError):
        lfo.observation_payload(data)


def test_window_alignment_actual_frames_reset_and_incomplete_tail():
    data = packed(7)
    data['frames'] = np.array([0, 4, 5, 0, 4, 8, 12])
    data['episode_starts'] = np.array([1, 0, 0, 1, 0, 0, 0])
    w = lfo.temporal_windows(data, past=1, future=2)
    np.testing.assert_array_equal(w['complete'], [1, 0, 0, 1, 1, 0, 0])
    np.testing.assert_array_equal(w['relative_frames'][0], [0, 0, 4, 5])
    np.testing.assert_array_equal(w['relative_frames'][4], [-4, 0, 4, 8])
    np.testing.assert_array_equal(w['present'][3], [0, 1, 1, 1])
    np.testing.assert_array_equal(w['observations'][3, :, 8], [0, 30, 40, 50])
    np.testing.assert_array_equal(w['present'][2], [1, 1, 0, 0])


def test_inverse_may_see_future_but_student_features_cannot():
    a = packed()
    b = deepcopy(a)
    b['observations'][4:] += 500
    ia = lfo.temporal_windows(a)
    ib = lfo.temporal_windows(b)
    assert not np.array_equal(ia['observations'][2], ib['observations'][2])
    inferred = dict(labels=np.zeros(8, np.int64), accepted=np.ones(8, bool), fingerprint=ia['fingerprint'])
    sa = lfo.student_batch(a, inferred)
    with pytest.raises(ValueError, match='different'):
        lfo.student_batch(b, inferred)
    inferred['fingerprint'] = ib['fingerprint']
    sb = lfo.student_batch(b, inferred)
    torch.testing.assert_close(sa['features'][:4], sb['features'][:4], rtol=0, atol=0)
    assert set(sa) == {'features', 'labels', 'accepted'}


def test_abstention_and_ambiguity_never_fall_back_to_action_zero():
    p = np.array([[.9,.1,0], [.51,.49,0], [.4,.3,.3], [.01,.01,.98], [.9,.1,0]])
    labels = lfo.select_labels(p, [1,1,1,1,0], [1,1,0], confidence=.5, margin=.2)
    np.testing.assert_array_equal(labels['status'], [lfo.ACCEPTED,lfo.AMBIGUOUS,lfo.REJECTED,
                                                   lfo.REJECTED,lfo.INCOMPLETE])
    np.testing.assert_array_equal(labels['labels'], [0,-1,-1,-1,-1])
    np.testing.assert_array_equal(labels['candidates'][1], [1,1,0])
    np.testing.assert_array_equal(labels['candidates'][4], [0,0,0])


def test_invalid_probabilities_and_unfitted_inverse_rejected():
    with pytest.raises(ValueError, match='Normalized'):
        lfo.select_labels([[.1,.1]], [1], [1,1])
    with pytest.raises(ValueError, match='first fit'):
        lfo.infer_actions(lfo.TemporalInverse(actions=3), packed())


def test_self_fit_requires_executed_commands_and_explicit_known_mask():
    model = lfo.TemporalInverse(actions=3)
    with pytest.raises(ValueError, match='allowlist'):
        lfo.fit_inverse(model, packed())
    trace = dict(schema=lfo.SELF_SCHEMA, trajectory=packed(), executed_commands=np.full(8,-1),
                 command_valid=np.ones(8))
    with pytest.raises(ValueError, match='Unknown'):
        lfo.fit_inverse(model, trace)
    trace['command_valid'][:] = 0
    with pytest.raises(ValueError, match='No complete'):
        lfo.fit_inverse(model, trace)


@pytest.mark.parametrize('command', [63, 64])
def test_card_command_survives_inverse_inference_student_loss_and_audit(command):
    teacher = packed()
    model = lfo.TemporalInverse(actions=65)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        model.network[-1].bias[command] = 15
        model.supported_actions[command] = True
        model.fitted.fill_(True)
    inferred = lfo.infer_actions(model, teacher)
    batch = lfo.student_batch(teacher, inferred)
    assert batch['labels'][batch['accepted']].tolist() == [command] * 5
    assert lfo.audit_original_truth(inferred, true_commands=[command] * 8)['correct'] == 5
    logits = torch.zeros((8, 65), requires_grad=True)
    lfo.imitation_loss(logits, batch).backward()
    assert (logits.grad[:5, command] < 0).all()
    assert (logits.grad[5:] == 0).all()


def test_masked_imitation_has_no_rejected_gradient_and_truth_is_audit_only():
    logits = torch.tensor([[1.,0.,0.], [0.,2.,0.]], requires_grad=True)
    batch = dict(labels=torch.tensor([0,-1]), accepted=torch.tensor([True,False]))
    loss = lfo.imitation_loss(logits, batch)
    loss.backward()
    assert logits.grad[0].abs().sum() > 0
    assert logits.grad[1].abs().sum() == 0
    batch['accepted'][:] = False
    with pytest.raises(ValueError, match='No accepted'):
        lfo.imitation_loss(logits, batch)
    inferred = dict(labels=np.array([0,-1]), accepted=np.array([True,False]))
    before = deepcopy(inferred)
    assert lfo.audit_original_truth(inferred, true_commands=[0,2])['accuracy'] == 1
    assert lfo.audit_original_truth(inferred, true_commands=[1,0])['accuracy'] == 0
    for key in inferred:
        np.testing.assert_array_equal(inferred[key], before[key])


def synthetic(seed, episodes):
    """Three known synthetic commands; enemy position supplies a causal cue.

    Own displacement verifies command consequences. This intentionally simple
    world proves fitting and disjoint-episode plumbing, not native identifiability.
    """
    rng = np.random.default_rng(seed)
    data = raw(episodes*8)
    truth = np.empty(episodes*8, np.int64)
    for e in range(episodes):
        action = e % 3
        start = rng.uniform(-100, 100)
        for t in range(8):
            row = e*8+t
            data['observations'][row, 8] = start + t*(action-1)*80
            data['observations'][row, 150] = (action-1)*640
            data['observations'][row, 292] = t*4
            data['frames'][row] = t*4
            data['episode_starts'][row] = t == 0
            truth[row] = action
    return lfo.project_observations(data), truth


def test_short_synthetic_fit_with_disjoint_teacher_episodes(capsys):
    previous_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng():
            torch.manual_seed(2311)
            self_obs, own_commands = synthetic(11, 12)
            teacher_obs, audit_only_truth = synthetic(29, 6)
            inverse = lfo.TemporalInverse(actions=3, hidden=32)
            fit = lfo.fit_inverse(inverse, dict(schema=lfo.SELF_SCHEMA, trajectory=self_obs,
                executed_commands=own_commands, command_valid=np.ones(len(own_commands))), steps=80)
            inferred = lfo.infer_actions(inverse, teacher_obs)
            quality = lfo.audit_original_truth(inferred, true_commands=audit_only_truth)
            assert fit['final_loss'] < fit['initial_loss']*.1
            assert quality['accepted'] == 30  # 5 complete windows per disjoint8-row episode
            assert quality['accuracy'] == 1
            student = lfo.student_batch(teacher_obs, inferred)
            actor = torch.nn.Sequential(torch.nn.Linear(student['features'].shape[1], 16),
                                        torch.nn.Tanh(), torch.nn.Linear(16, 3))
            optimizer = torch.optim.Adam(actor.parameters(), lr=.02, weight_decay=0.)
            initial = float(lfo.imitation_loss(actor(student['features']), student).detach())
            for _ in range(60):
                optimizer.zero_grad(set_to_none=True)
                loss = lfo.imitation_loss(actor(student['features']), student)
                loss.backward()
                optimizer.step()
            final = float(lfo.imitation_loss(actor(student['features']), student).detach())
            assert final < initial*.1
            # A third, disjoint set is used only for final synthetic student accuracy.
            heldout, heldout_truth = synthetic(43, 6)
            labels = lfo.infer_actions(inverse, heldout)
            heldout_batch = lfo.student_batch(heldout, labels)
            with torch.no_grad():
                decisions = actor(heldout_batch['features']).argmax(1).numpy()
            accuracy = float((decisions[labels['accepted']] == heldout_truth[labels['accepted']]).mean())
            assert accuracy >= .95
            with capsys.disabled():
                print(json.dumps(dict(proof='synthetic_only', self_episodes=12, teacher_episodes=6,
                    heldout_episodes=6, inverse_fit=fit, inverse_teacher_audit=quality,
                    student_steps=60, student_loss_before=initial, student_loss_after=final,
                    student_heldout_accuracy=accuracy, native_games=0)))
    finally:
        torch.set_num_threads(previous_threads)


def test_candidate_config_does_not_select_checkpoint_or_enable_training():
    path = Path(__file__).resolve().parents[1]/'config/lfo_observation_candidate.json'
    cfg = json.loads(path.read_text(encoding='utf8'))
    assert cfg['initialization']['selected'] is None
    assert cfg['initialization']['candidates'] == ['BC4200','PPO1600']
    assert not cfg['dataset']['teacher_keys_intents_logits_true_commands']
    assert cfg['student']['l2_coefficient'] == cfg['student']['weight_decay'] == 0
    assert not cfg['student']['old_grounding_enabled']
    experiment = cfg['candidate_experiment']
    assert 'MarisaPassive' in experiment['roles']
    assert experiment['match_format'] == 'best_of_three'
    assert experiment['timeout'] == 'student_round_forfeit'
    assert not experiment['hp_lead_timeout_win']
    assert not experiment['training_enabled']
