from copy import deepcopy
from threading import Event
from types import SimpleNamespace

from gymnasium import spaces
import pytest
from sb3_contrib.common.recurrent.policies import RecurrentActorCriticPolicy
import torch

from soku_rl.rl.b2ppo_teacher import AsyncPassiveCornerReference
from soku_rl.rl.danger_contract import FIGHTER_WIDTH
from soku_rl.rl.passive_corner_reference import PassiveCornerReference


WIDTH = 8 + 2 * FIGHTER_WIDTH + 1


def test_async_teacher_exact_targets_through_resets_and_lane_retirement():
    teacher = RecurrentActorCriticPolicy(spaces.Box(-1e5, 1e5, shape=(WIDTH,)), spaces.Discrete(7),
                                         lambda _: 0., lstm_hidden_size=8, net_arch=[]).eval().requires_grad_(False)
    passive = {4: False, 2: True}
    raw = SimpleNamespace(slots=[4, 2], world=SimpleNamespace(passive_controls_observation=passive.__getitem__))
    sites = {4: SimpleNamespace(frame=0, site='left'), 2: SimpleNamespace(frame=0, site='right')}
    sync = PassiveCornerReference(raw, teacher, sites, .1)
    other = deepcopy(teacher)
    entered, release = Event(), Event()
    predict = other.get_distribution

    def blocked(*args):
        entered.set()
        assert release.wait(10)
        return predict(*args)

    other.get_distribution = blocked
    ref = AsyncPassiveCornerReference(raw, other, sites, .1)
    buffer = SimpleNamespace(n_envs=2, buffer_size=4, pos=0)
    sync.model = ref.model = SimpleNamespace(rollout_buffer=buffer, action_space=teacher.action_space)

    def step(pos, starts):
        buffer.pos = pos
        obs = torch.randn(buffer.n_envs, WIDTH)
        obs[:, -1] = torch.tensor([sites[s].frame for s in raw.slots])
        for slot in raw.slots:
            sites[slot].frame += 4
            sites[slot].site = 'left' if slot == 2 else 'right'
        passive[4] = True
        sync.locals = ref.locals = dict(obs_tensor=obs, episode_starts=torch.tensor(starts, dtype=torch.float32))
        assert sync._on_step() and ref._on_step()
        obs.fill_(float('nan'))
        ref.locals['episode_starts'].fill_(1.)

    def check(rows):
        assert ref.metrics()['rows'] == rows and ref.metrics()['pending'] == 0
        assert ref.metrics()['worker_seconds'] > 0 and ref.metrics()['wait_seconds'] >= 0
        assert torch.equal(sync.targets, ref.targets) and torch.equal(sync.routes, ref.routes)
        assert sync.summary() == ref.summary()
        for slot in (4, 2):
            for a, b in zip(sync.history['pressure'][slot], ref.history['pressure'][slot], strict=True):
                assert torch.equal(a, b)

    try:
        sync._on_rollout_start()
        ref._on_rollout_start()
        step(0, [1, 1])
        assert entered.wait(10)
        step(1, [0, 0])
        step(2, [1, 0])
        assert ref.metrics()['peak_pending'] == 3
        raw.slots[:] = [2]
        release.set()
        ref.drain()
        check(6)
        buffer.n_envs = 1
        sync._on_rollout_start()
        ref._on_rollout_start()
        for pos in range(4):
            step(pos, [0])
        ref._on_rollout_end()
        check(4)
    finally:
        release.set()
        ref.close()


def test_async_teacher_raises_worker_failure_at_drain():
    class FailedTeacher:
        lstm_hidden_state_shape = (1, 1, 1)

        def get_distribution(self, *args):
            raise ValueError('invalid teacher input')

    raw = SimpleNamespace(slots=[2], world=SimpleNamespace(passive_controls_observation=lambda _: True))
    ref = AsyncPassiveCornerReference(raw, FailedTeacher(), {2: SimpleNamespace(frame=0, site='left')}, .1)
    ref.model = SimpleNamespace(rollout_buffer=SimpleNamespace(n_envs=1, buffer_size=1, pos=0),
                                action_space=spaces.Discrete(2))
    ref._on_rollout_start()
    ref.locals = dict(obs_tensor=torch.zeros(1, WIDTH), episode_starts=torch.ones(1))
    assert ref._on_step()
    with pytest.raises(ValueError, match='invalid teacher input'):
        ref.drain()
    ref.close()
