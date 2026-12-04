"""CUDA updates for b2PPO with a synchronous, CPU-resident sampler."""
from contextlib import contextmanager
from copy import deepcopy
from time import perf_counter
from unittest.mock import patch

import torch
from sb3_contrib.common.recurrent.type_aliases import RNNStates

from .b2ppo_sequences import fused_sequences


def _fp32_recurrence():
    cudnn = torch.backends.cudnn
    return cudnn.flags(enabled=cudnn.enabled, benchmark=cudnn.benchmark,
                       deterministic=cudnn.deterministic, allow_tf32=False)


class CudaLearner:
    """Keep one device policy between updates and publish a portable CPU snapshot."""

    def __init__(self, actor):
        self.device = torch.device('cuda')
        self.policy = deepcopy(actor).to(self.device)
        # Module.to can replace parameters. Bind Adam to the final parameters
        # by name, retaining the card and residual groups and their own options.
        params = dict(self.policy.named_parameters())
        mapping = {id(p): params[k] for k, p in actor.named_parameters()}
        self.policy.optimizer = deepcopy(actor.optimizer, mapping)
        self.policy.optimizer.load_state_dict(deepcopy(actor.optimizer.state_dict()))
        self.metrics = {}

    @contextmanager
    def updating(self, model, reference):
        actor = model.policy
        torch.cuda.reset_peak_memory_stats(self.device)
        if reference is not None:
            reference.prepare_loss(self.device)
        with (_fp32_recurrence(),
              patch.object(model, 'policy', self.policy),
              patch.object(model, 'device', self.device),
              patch.object(model.rollout_buffer, 'device', self.device),
              fused_sequences(self.policy)):
            yield
        torch.cuda.synchronize(self.device)
        start = perf_counter()
        actor.load_state_dict(self.policy.state_dict())
        snapshot = self.policy.optimizer.state_dict()
        # Adam step counters can be CPU tensors even on the CUDA learner.
        # Isolate them so an interrupted update cannot advance the actor's Adam.
        snapshot['state'] = {key: {name: t.detach().to('cpu', copy=True) if torch.is_tensor(t) else t
                                  for name, t in state.items()}
                             for key, state in snapshot['state'].items()}
        actor.optimizer.load_state_dict(snapshot)
        self.metrics = dict(publish_seconds=perf_counter() - start,
                            peak_allocated_bytes=torch.cuda.max_memory_allocated(self.device))

    def refresh(self, model, history):
        """Replay actual per-lane observations, then resume CPU inference."""
        with (_fp32_recurrence(),
              patch.object(model, 'policy', self.policy), patch.object(model, 'device', self.device)):
            history.refresh(model)
        model._last_lstm_states = RNNStates(*(tuple(t.cpu() for t in pair)
                                             for pair in model._last_lstm_states))
