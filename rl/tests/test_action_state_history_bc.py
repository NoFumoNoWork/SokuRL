from pathlib import Path
import copy
import numpy as np
import pytest
import torch
from soku_rl.rl.action_state_history_bc import (
    observed_records, reconstruct_records, encode_records, attach_records, FactualHistoryEncoder,
    initialize, optimizer_for, parameter_groups, step, save_actor, load_actor, WIDTH, SOURCE_SHA)
from soku_rl.rl.factual_history_training import select_replay
from soku_rl.rl.danger_contract import FIGHTER_WIDTH
from soku_rl.rl.recurrent_action63 import causal_actor_distribution
from soku_rl.rl.source_training import tree_equal

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT/'rl/runs/native-decision-bc-resume-20261028/epoch-001.zip'


def planes(frames=65):
    records = np.zeros((2, frames, 10), np.float32)
    t = np.arange(frames)
    records[0] = np.column_stack((t, t+10, t+300, t % 3, t % 7,
                                 t+100, t+20, t+400, t % 4, t % 9))
    records[1, :, :5] = records[0, :, 5:]
    records[1, :, 5:] = records[0, :, :5]
    result = []
    for phase in range(4):
        for seat in (0, 1):
            ix = np.arange(phase, frames, 4)
            x = np.zeros((len(ix), 1481), np.float32)
            x[:, 8+2*FIGHTER_WIDTH] = ix
            for s in (0, 1):
                x[:, 8+s*FIGHTER_WIDTH+np.array([0, 1, 21, 22, 23])] = records[seat, ix, s*5:s*5+5]
            result.append((phase, seat, x))
    return records, result


def test_full_frame_seat_and_phase_alignment():
    records, pp = planes()
    np.testing.assert_array_equal(reconstruct_records(iter(pp), 65), records)
    for phase, seat, x in pp:
        ep = dict(obs=x, phase=phase, seat=seat, decisions=np.arange(len(x)))
        y = attach_records(ep, records)
        assert y['obs'].shape == (len(x), WIDTH)
        assert y['decisions'] is ep['decisions']
        np.testing.assert_array_equal(y['obs'][:, :1481], x)
        for j, frame in enumerate(range(phase, 65, 4)):
            h = y['obs'][j, 1481:1541].reshape(6, 10)
            for k, offset in enumerate((0, 6, 12, 24, 36, 60)):
                np.testing.assert_array_equal(h[k], records[seat, frame-offset] if frame >= offset else 0)


def test_no_future_frames_and_real_actions_not_commands():
    records, pp = planes()
    original = encode_records(records[0], np.array([12]))
    records[0, 13:] = 0
    np.testing.assert_array_equal(original, encode_records(records[0], np.array([12])))
    assert original[0, 2] == 312  # Actual current native action, not a63-policy index.
    assert original[0, 12] == 306
    with pytest.raises(ValueError):
        reconstruct_records(iter(pp[:-1]), 65)
    phase, seat, x = pp[0]
    bad = x.copy(); bad[0, 29] += .5
    with pytest.raises(ValueError):
        reconstruct_records(iter([(phase, seat, bad)]+pp[1:]), 65)


def test_encoder_presence_ids_and_gradient_flow():
    torch.set_num_threads(1)
    records, _ = planes()
    x = torch.tensor(encode_records(records[0], np.array([0, 64])))
    e = FactualHistoryEncoder()
    assert torch.equal(e(x), torch.zeros(2, 128))
    with torch.no_grad():
        e.network[-1].weight.fill_(.01)
    e(x).square().mean().backward()
    assert e.action_embedding.weight.grad.abs().sum() > 0
    assert e.network[0].weight.grad.abs().sum() > 0
    for index, value in [(2, 2048), (2, 1.5), (3, -1), (60, .5), (60, 0), (10, 1)]:
        bad = torch.tensor(encode_records(records[0], np.array([0])))
        bad[0, index] = value
        with pytest.raises(ValueError):
            e(bad)


def test_replay_limits_and_no_duplicate_hidden_repeats():
    candidates = [dict(phase=i % 4, seat=0, frame=i, chain=str(i//4), command='6B') for i in range(20)]
    selected = select_replay(candidates, 7, np.random.default_rng(1))
    assert len(selected) == 7
    assert len({c['frame'] for c in selected}) == 7
    from collections import Counter
    assert max(Counter(c['chain'] for c in selected).values()) <= 2
    assert select_replay(candidates, 0, np.random.default_rng(1)) == []
    with pytest.raises(ValueError):
        select_replay(candidates+[candidates[0]], 7, np.random.default_rng(1))


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_source_identity_joint_gradients_and_restore(device, tmp_path):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('No CUDA')
    torch.set_num_threads(1)
    actor = initialize(SOURCE, device)
    optimizer = optimizer_for(actor)
    assert {g['group_name']: g['lr'] for g in optimizer.param_groups} == dict(actor=.001, history=.001, state=.0005)
    assert all(g['eps'] == 1e-8 for g in optimizer.param_groups)
    raw = np.load(ROOT/'rl/runs/position-residual-ppo-20261103/formal/before-context/game-000.npz')['obs'][:16, :1481]
    records = observed_records(raw)
    h = encode_records(records, np.arange(len(raw), dtype=np.int64))
    x = torch.tensor(np.concatenate((raw, h), 1), device=device)
    s = x.new_zeros(len(x)); s[0] = 1
    zero = lambda: tuple(torch.zeros(1, 1, 256, device=device) for _ in range(2))
    with torch.no_grad():
        old, os = causal_actor_distribution(actor.base, x[:, :1481], zero(), s)
        new, ns = causal_actor_distribution(actor, x, zero(), s)
    assert torch.equal(old.distribution.probs, new.distribution.probs)
    assert all(torch.equal(a, b) for a, b in zip(os, ns))
    frozen = {k: v.clone() for k, v in actor.base.state_dict().items()
              if not k.startswith(('lstm_actor.', 'mlp_extractor.policy_net.', 'action_net.', 'state_branch.'))}
    before = {g: [p.detach().clone() for p in ps] for g, ps in parameter_groups(actor).items()}
    target = np.zeros((len(x), 63), bool)
    legal = actor.action_masks(x).cpu().numpy()
    for i in range(len(x)):
        target[i, 6 if legal[i, 6] else np.flatnonzero(legal[i])[0]] = True
    ep = dict(obs=x.cpu().numpy(), valid=np.ones(len(x), bool), acceptable_actions=target)
    for _ in range(2):
        row = step(actor, optimizer, ep, 0, len(x), np.arange(len(x)), device)
        assert all(np.isfinite(v) for v in row['gradient_norms'].values())
    for group, ps in parameter_groups(actor).items():
        assert any(not torch.equal(a, b) for a, b in zip(before[group], ps))
    assert all(torch.equal(v, actor.base.state_dict()[k]) for k, v in frozen.items())
    save_actor(tmp_path/'model.pt', actor, SOURCE, optimizer, dict(boundary='complete game'))
    restored, payload = load_actor(tmp_path/'model.pt', device)
    opt = optimizer_for(restored); opt.load_state_dict(payload['optimizer'])
    assert tree_equal(optimizer.state_dict(), opt.state_dict())
    assert tree_equal(actor.state_dict(), restored.state_dict())
    # A resumed next update must reproduce the uninterrupted next update.
    step(actor, optimizer, ep, 0, len(x), np.arange(len(x)), device)
    step(restored, opt, ep, 0, len(x), np.arange(len(x)), device)
    assert tree_equal(actor.state_dict(), restored.state_dict())
    assert tree_equal(optimizer.state_dict(), opt.state_dict())
