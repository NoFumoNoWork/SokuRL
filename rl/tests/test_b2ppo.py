"""Exercise the b2PPO scheduler over local pipes without launching a game."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from multiprocessing import Pipe
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, call

import numpy as np
import pytest
from sb3_contrib.common.recurrent.type_aliases import RNNStates
import torch

from b2ppo import ReadySampler
from parallel_bo3 import ParallelBO3, Shard


class Policy(torch.nn.Module):
    """Different recurrent fingerprints for all four actor and critic tensors."""

    def forward(self, obs, states, starts):
        x = obs[:, 0]

        def advance(state, scale):
            return state * (1 - starts)[None, :, None] + scale * x[None, :, None]

        pi = advance(states.pi[0], 1), advance(states.pi[1], 2)
        vf = advance(states.vf[0], 3), advance(states.vf[1], 4)
        return pi[0][0, :, 0].long(), vf[0][0], -pi[1][0, :, 0], RNNStates(pi, vf)


@contextmanager
def samplers(terminals, allowed=1):
    # Delay slot 1's first reply until slot 3 has received its second action.
    # A synchronous implementation times out the event and fails the assertion.
    fast = Event()
    actions = {1: [], 3: []}
    observed = []

    def worker(slot, pipe):
        with pipe:
            while True:
                op, payload = pipe.recv()
                if op == 'close':
                    return
                assert op == 'advance'
                actions[slot].append(int(payload[0]))
                step = len(actions[slot])
                if slot == 1 and step == 1:
                    observed.append(fast.wait(3))
                done = (slot, step) in terminals
                reset = False
                if done:
                    pipe.send(('decision', ([slot], [slot])))
                if slot == 3 and step == 2:
                    fast.set()
                if done:
                    op, reset = pipe.recv()
                    if op == 'close':
                        return
                    assert op == 'continue' and reset in (0, 1)
                duration = 2 if done else 4
                info = dict(decision_action=actions[slot][-1], decision_native_frames=duration,
                            decision_frame_infos=[{}] * duration, decision_frame_rewards=[0.] * duration)
                obs = np.array([[10 * slot + step]], dtype=np.float32)
                result = obs, np.array([duration]), np.array([done]), [info]
                packet = (result, {slot: (step, 'left', False)}, [dict(lane_id=slot)] if done else [],
                          [dict(slot=slot)] if reset else [], {slot} if done and not reset else set())
                pipe.send(('result', packet))

    env = object.__new__(ParallelBO3)
    env.num_envs = 2
    env.venv = SimpleNamespace(venv=SimpleNamespace(frames=4))
    world = SimpleNamespace(games=[], counts=[0] * 4, resets=[])
    env.raw = SimpleNamespace(world=world, retire=set(), slots=list(actions))
    env.gates = {slot: SimpleNamespace() for slot in actions}
    env.passive = {}
    env.pending = False
    env.control = SimpleNamespace(admit=Mock(return_value=allowed))
    env.workers = []
    with ThreadPoolExecutor(2) as pool:
        futures = []
        for slot in actions:
            parent, child = Pipe()
            env.workers.append(Shard([slot], None, parent))
            futures.append(pool.submit(worker, slot, child))
        workers = list(env.workers)
        try:
            yield env, actions
        finally:
            fast.set()
            for w in workers:
                try:
                    w.pipe.send(('close', None))
                except OSError:
                    pass
            try:
                for future in futures:
                    future.result()
            finally:
                for w in workers:
                    w.pipe.close()
    assert observed == [True]


def collect(env, model, scheduler, initial, expected, previous=None):
    obs = torch.tensor(initial, dtype=torch.float32)[:, None]
    starts = torch.ones(len(initial)) if previous is None else torch.zeros(len(initial))
    memory = torch.tensor(previous or initial, dtype=torch.float32)[None, :, None]
    states = RNNStates((memory, 2 * memory), (3 * memory, 4 * memory))
    with scheduler.collecting():
        for row, fingerprint in enumerate(expected, 1):
            actions, values, logs, states = model.policy.forward(obs, states, starts)
            actual, rewards, dones, infos = env.step(actions.numpy())
            assert actions.tolist() == fingerprint
            assert [info['decision_action'] for info in infos] == fingerprint
            assert rewards.tolist() == [2 if done else 4 for done in dones]
            assert actual[:, 0].tolist() == [x + row for x in initial]
            assert [env.gates[s].frame for s in env.raw.slots] == [int(x) % 10 + row for x in initial]
            check = torch.tensor(fingerprint, dtype=torch.float32)
            assert torch.equal(values[:, 0], 3 * check)
            assert torch.equal(logs, -2 * check)
            for scale, t in enumerate((*states.pi, *states.vf), 1):
                assert torch.equal(t[0, :, 0], scale * check)
            obs, starts = torch.from_numpy(actual), torch.as_tensor(dones, dtype=torch.float32)
        if len(expected) == model.n_steps:
            assert scheduler.metrics()['outstanding'] == 0
            with pytest.raises(RuntimeError, match='budget exhausted'):
                model.policy.forward(obs, states, starts)


def test_ready_lane_advances_before_slow_reply_and_resets_only_its_own_lstm():
    with samplers({(3, 2)}) as (env, actions):
        model = SimpleNamespace(policy=Policy(), n_steps=4, _n_updates=7)
        scheduler = ReadySampler(env, model)
        collect(env, model, scheduler, [10, 30], [[10, 30], [21, 61], [33, 32], [46, 65]])
        assert actions == {1: [10, 21, 33, 46], 3: [30, 61, 32, 65]}
        env.control.admit.assert_called_once_with(1, 1, 1)
        assert env.raw.world.resets == [dict(slot=3)]
        assert not env.raw.retire


def test_retirement_preserves_survivor_in_flight_without_repeating_an_action():
    with samplers({(1, 1)}, allowed=0) as (env, actions):
        model = SimpleNamespace(policy=Policy(), n_steps=3, _n_updates=7)
        scheduler = ReadySampler(env, model)
        collect(env, model, scheduler, [10, 30], [[10, 30]])
        assert env.raw.retire == {1}
        env.control.admit.assert_called_once_with(1, 1, 1)
        env.raw.slots = [3]
        env.num_envs = 1
        env.workers = env.workers[1:]
        env.raw.retire.clear()
        model._n_updates += 1
        with pytest.raises(RuntimeError, match='crossed a policy update'), scheduler.collecting():
            pass
        model._n_updates -= 1
        collect(env, model, scheduler, [31], [[61], [93], [126]], previous=[30])
        assert scheduler.metrics()['carried'] >= 1
        assert actions == {1: [10], 3: [30, 61, 93, 126]}
        assert env.raw.world.counts == [0, 1, 0, 0]
        assert not env.raw.world.resets


def test_early_terminal_cannot_consume_an_earlier_rows_restart_budget():
    # Slot 3 announces its second-row terminal before slot 1 reports row one.
    with samplers({(1, 1), (3, 2)}) as (env, actions):
        model = SimpleNamespace(policy=Policy(), n_steps=4, _n_updates=7)
        scheduler = ReadySampler(env, model)
        env.control.admit.side_effect = [1, 0]
        collect(env, model, scheduler, [10, 30], [[10, 30], [11, 61]])
        assert env.control.admit.call_args_list == [call(1, 1, 1), call(2, 1, 1)]
        assert [g['lane_id'] for g in env.raw.world.games] == [1, 3]
        assert env.raw.world.resets == [dict(slot=1)]
        assert env.raw.retire == {3}
        assert actions[3] == [30, 61]
