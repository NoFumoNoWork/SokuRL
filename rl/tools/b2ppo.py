"""Independent game clocks with ordered commits to the recurrent PPO buffer."""
from collections import Counter, deque
from contextlib import contextmanager
from dataclasses import dataclass
from multiprocessing.connection import wait
from unittest.mock import patch

import torch
from sb3_contrib.common.recurrent.type_aliases import RNNStates

from parallel_bo3 import decision_plan


def _lane(states, i):
    return RNNStates(*(tuple(t[:, i:i+1] for t in pair) for pair in states))


def _join(states):
    return RNNStates(*(tuple(torch.cat(tensors, dim=1) for tensors in zip(*pairs, strict=True))
                       for pairs in zip(*states, strict=True)))


@dataclass
class Decision:
    outputs: tuple
    state: RNNStates
    packet: tuple | None = None
    terminal: tuple | None = None


class ReadySampler:
    """Issue work as lanes finish and expose only consecutive, complete rows.

    Only a terminal needs permission from the coordinator. Resolve those in
    logical row order so future games cannot consume the restart budget.
    A retirement cancels PPO training for the partial buffer. Ahead-of-row
    decisions on surviving lanes then belong to the same policy version.
    """

    lead = 8

    def __init__(self, env, model):
        self.env, self.model = env, model
        self.queues = {w.slots[0]: deque() for w in env.workers}
        self.version = None

    @contextmanager
    def collecting(self):
        self.workers = self.env.workers.copy()
        self.rows = [self.queues[w.slots[0]] for w in self.workers]
        if any(self.rows) and self.version != self.model._n_updates:
            raise RuntimeError('Uncommitted decisions crossed a policy update')
        self.version = self.model._n_updates
        self.remaining = self.model.n_steps
        self.batches = Counter()
        self.carried = sum(map(len, self.rows))
        self.peak = 0
        self.infer = self.model.policy.forward
        # Keep SB3 in charge of history, callbacks, timeout values and GAE.
        with (patch.object(self.model.policy, 'forward', self.forward),
              patch.object(self.env, 'step', self.step)):
            yield

    def metrics(self):
        return dict(policy_updates_at_start=self.version, batch_sizes=dict(self.batches),
                    carried=self.carried, max_outstanding_per_lane=self.peak,
                    outstanding=sum(map(len, self.rows)))

    def _dispatch(self, indices, obs, states, starts):
        inputs, memory, reset = [], [], []
        for i in indices:
            q = self.rows[i]
            if q:
                next_obs, _, done, _ = q[-1].packet[0]
                inputs.append(torch.as_tensor(next_obs))
                memory.append(q[-1].state)
                reset.append(torch.as_tensor(done, dtype=starts.dtype))
            else:
                inputs.append(obs[i:i+1])
                memory.append(_lane(states, i))
                reset.append(starts[i:i+1])
        *outputs, following = self.infer(torch.cat(inputs), _join(memory), torch.cat(reset))
        self.batches[len(indices)] += 1
        actions = outputs[0].numpy()
        for j, i in enumerate(indices):
            self.workers[i].pipe.send(('advance', actions[j:j+1]))
            self.rows[i].append(Decision(tuple(t[j:j+1] for t in outputs), _lane(following, j)))
            self.peak = max(self.peak, len(self.rows[i]))

    def _receive_ready(self):
        pending = {w.pipe: q[-1] for w, q in zip(self.workers, self.rows, strict=True)
                   if q and q[-1].packet is None and q[-1].terminal is None}
        ready = [pipe for pipe in pending if pipe.poll()]
        if not ready:
            ready = wait(pending, timeout=360)
        if not ready:
            raise TimeoutError('No b2PPO sampler replied')
        for pipe in ready:
            kind, data = pipe.recv()
            if kind == 'error':
                raise RuntimeError(data)
            if kind == 'decision' and data[0]:
                pending[pipe].terminal = data
            elif kind == 'result':
                pending[pipe].packet = data
            else:
                raise RuntimeError(f'Unexpected b2PPO sampler reply {kind}')

    def forward(self, obs, states, starts):
        if not self.remaining:
            raise RuntimeError('b2PPO rollout budget exhausted')
        self.settlement = (set(), set())
        while True:
            complete = all(q and q[0].packet is not None for q in self.rows)
            if not complete and all(q and (q[0].packet is not None or q[0].terminal) for q in self.rows):
                replies = [q[0].terminal or ((), ()) for q in self.rows]
                self.settlement = decision_plan(self.workers, len(self.env.raw.world.games),
                                                replies, self.env.control.admit)
                for w, q in zip(self.workers, self.rows, strict=True):
                    if q[0].terminal:
                        w.pipe.send(('continue', int(w.slots[0] in self.settlement[1])))
                        q[0].terminal = None
            ready = [i for i, q in enumerate(self.rows) if len(q) < min(self.lead, self.remaining)
                     and (not q or (q[-1].packet is not None and not q[-1].packet[4]))]
            if ready:
                self._dispatch(ready, obs, states, starts)
            if complete:
                break
            self._receive_ready()
        outputs = zip(*(q[0].outputs for q in self.rows), strict=True)
        actions, values, logs = (torch.cat(parts) for parts in outputs)
        return actions, values, logs, _join([q[0].state for q in self.rows])

    def step(self, actions):
        row = [q.popleft() for q in self.rows]
        self.remaining -= 1
        return self.env.merge([d.packet for d in row], self.settlement)
