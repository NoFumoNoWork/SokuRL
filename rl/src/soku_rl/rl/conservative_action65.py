"""Opt-in 2F Action65 execution view for the learnable conservative opponent.

This is an executor/observation contract, not a trained policy. The existing
4F TargetCard and Action65 views retain their original cadence and checkpoint.
"""
import hashlib
from pathlib import Path

import numpy as np
import torch
from torch import nn

from soku_rl.policy.action65 import INDEX
from soku_rl.policy.action63 import MOVEMENT
from soku_rl.rl.danger_contract import ACTION63_CONTROL_INDEX
from soku_rl.rl.factual65_policy import Action65View


class ConservativeAction65View(Action65View):
    def __init__(self, *args, **kwargs):
        if 'frames' in kwargs:
            raise ValueError('Conservative view fixes native decision cadence at 2F')
        super().__init__(*args, frames=2, **kwargs)

    def observation_contract(self):
        return dict(super().observation_contract(), decision_frames=2,
                    schema_variant='conservative_action65_2f_v1',
                    checkpoint_compatible_with_4f=False)


class ConservativeProbeActor(nn.Module):
    """Small offline BC probe; movement choices only, no combat claim."""
    def __init__(self, action_count):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(1547, 128), nn.GELU(),
                                     nn.Linear(128, 128), nn.GELU(),
                                     nn.Linear(128, action_count))

    def forward(self, observations):
        return self.network(observations)


class ConservativeProbeInference:
    """Load an audited probe as a constrained candidate for later native testing.

    Teacher causal archives have neutral command-executor fields. Until DAgger
    supplies student-state examples, the inference input keeps those four
    features neutral rather than exposing untrained random-weight responses.
    """
    def __init__(self, checkpoint, expected_sha256):
        checkpoint = Path(checkpoint)
        actual = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        if actual != expected_sha256:
            raise ValueError('Conservative probe checkpoint SHA differs')
        saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
        choices = tuple(int(value) for value in saved['choices'])
        allowed = {INDEX[name] for name in MOVEMENT}
        if not choices or len(set(choices)) != len(choices) or not set(choices) <= allowed:
            raise ValueError('Probe choices must be unique Action65 movement choices')
        self.mean = np.asarray(saved['mean'], np.float32)
        self.std = np.asarray(saved['std'], np.float32)
        if (self.mean.shape != (1547,) or self.std.shape != (1547,)
                or not np.isfinite(self.mean).all() or not np.isfinite(self.std).all()
                or np.any(self.std <= 0)):
            raise ValueError('Probe normalization is invalid')
        self.choices = choices
        self.model = ConservativeProbeActor(len(choices))
        self.model.load_state_dict(saved['state'], strict=True)
        self.model.eval()
        self.checkpoint_sha256 = actual

    def predict(self, observations):
        values = np.asarray(observations, np.float32)
        if values.ndim != 2 or values.shape[1] != 1547 or not np.isfinite(values).all():
            raise ValueError('Expected finite batch of 1547 causal features')
        features = values.copy()
        features[:, ACTION63_CONTROL_INDEX:ACTION63_CONTROL_INDEX + 4] = 0
        features = np.clip((features - self.mean) / self.std, -10, 10)
        with torch.no_grad():
            indices = self.model(torch.from_numpy(features)).argmax(1).tolist()
        return np.asarray([self.choices[index] for index in indices], dtype=np.int64)
