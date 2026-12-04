"""CPU sampler / CUDA learner publication and CLI contracts."""
from types import SimpleNamespace

import pytest
import torch

from soku_rl.rl.b2ppo_learner import CudaLearner
from train_target_card_bo3 import build_parser, cpu_execution_plan


def test_cuda_requires_explicit_b2ppo_and_device(monkeypatch):
    args = build_parser().parse_args([
        'model', 'bridge', 'out', '--bridge-sha', 'test', '--single-role', 'MarisaGodToPassive',
        '--lane-count', '6', '--sampler-workers', '6', '--learner-device', 'cuda'])
    with pytest.raises(ValueError, match='requires b2PPO'):
        cpu_execution_plan(args)
    args.b2ppo_stage = 1
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    with pytest.raises(RuntimeError, match='cannot access CUDA'):
        cpu_execution_plan(args)
    args.learner_device = 'cpu'
    assert 'learner_device' not in cpu_execution_plan(args)[1]
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'get_device_name', lambda: 'test')
    args.learner_device = 'cuda'
    execution, identity = cpu_execution_plan(args)
    assert execution['learner_device'] == identity['learner_device'] == 'cuda'
    assert set(identity['cuda_sources']) == {'b2ppo_learner.py', 'b2ppo_sequences.py'}


class Policy(torch.nn.Linear):
    def __init__(self):
        super().__init__(3, 2)
        self.optimizer = torch.optim.Adam([dict(params=[self.bias], lr=.01),
                                           dict(params=[self.weight], lr=.001)])

    def _process_sequence(self, *args):
        raise AssertionError('No recurrent minibatch in this optimizer test')

    def update(self):
        self.optimizer.zero_grad()
        self(torch.ones(3, device=self.weight.device)).sum().backward()
        self.optimizer.step()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='Needs CUDA')
def test_learner_publishes_adam_and_restores_cpu_after_error():
    actor = Policy()
    actor.update()
    cpu = torch.device('cpu')
    model = SimpleNamespace(policy=actor, device=cpu, rollout_buffer=SimpleNamespace(device=cpu))
    learner = CudaLearner(actor)
    tf32 = torch.backends.cudnn.allow_tf32
    with learner.updating(model, None):
        assert model.policy is learner.policy and model.device.type == model.rollout_buffer.device.type == 'cuda'
        assert not torch.backends.cudnn.allow_tf32
        model.policy.update()
    assert model.policy is actor and model.device == model.rollout_buffer.device == cpu
    assert torch.backends.cudnn.allow_tf32 == tf32
    assert [g['lr'] for g in actor.optimizer.param_groups] == [.01, .001]
    assert learner.metrics['peak_allocated_bytes'] > 0
    for p, q in zip(actor.parameters(), learner.policy.parameters(), strict=True):
        assert torch.equal(p, q.cpu())
        for key, tensor in actor.optimizer.state[p].items():
            assert tensor.device.type == 'cpu'
            assert torch.equal(tensor, learner.policy.optimizer.state[q][key].cpu())
    snapshot = actor.weight.detach().clone()
    with pytest.raises(RuntimeError, match='interrupted'), learner.updating(model, None):
        model.policy.update()
        raise RuntimeError('interrupted')
    assert model.policy is actor and model.device == model.rollout_buffer.device == cpu
    assert torch.equal(actor.weight, snapshot) and actor.optimizer.state[actor.weight]['step'].item() == 2
    assert torch.backends.cudnn.allow_tf32 == tf32
