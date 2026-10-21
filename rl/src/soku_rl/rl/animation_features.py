"""Categorical animation proxies with sparse past-only temporal attention."""
import torch
from contextvars import ContextVar
import numpy as np
from torch import nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from soku_rl.env.observation.animation import frame_width, HISTORY_OFFSETS


_validated_animation = ContextVar('validated_animation_inference', default=None)


def predict_cpu_validated(model, observations, *, deterministic=False):
    """Opt-in inference on an owned CPU copy validated before device transfer.

    No validation token persists on the model or enters its state dictionary.
    The context is local to this invocation/thread, and never bypasses training
    checks. Ordinary SB3 predict() retains the strict device-side path.
    """
    values = np.array(observations, copy=True)
    shape = model.observation_space.shape
    if (values.dtype != np.float32 or values.ndim not in (1, 2)
            or values.shape[-1:] != shape or not np.isfinite(values).all()):
        raise ValueError('expected finite float32 CPU observations matching the policy')
    extractor = model.policy.pi_features_extractor
    public = extractor if isinstance(extractor, AnimationTokenFeatures) else getattr(extractor, 'public', None)
    if not isinstance(public, AnimationTokenFeatures):
        raise TypeError('CPU-validated inference requires the existing animation encoder')
    public.validate_cpu_observations(values.reshape(-1, *shape)[:, :public._observation_space.shape[0]])
    token = _validated_animation.set(public)
    try:
        with torch.no_grad():
            return model.predict(values, deterministic=deterministic)
    finally:
        _validated_animation.reset(token)


class AnimationTokenFeatures(BaseFeaturesExtractor):
    def __init__(self, observation_space, object_slots=16, width=64, heads=4, features_dim=128,
                 timing_vocab_size=1024, world_coordinates=False):
        base = len(HISTORY_OFFSETS) * frame_width(object_slots, world_coordinates)
        if observation_space.shape[0] < base or width % heads:
            raise ValueError('invalid animation-token observation contract')
        super().__init__(observation_space, features_dim)
        if type(timing_vocab_size) is not int or timing_vocab_size < 1024:
            raise ValueError('timing vocabulary must have at least 1024 rows')
        self.slots, self.base, self.frame_size = object_slots, base, frame_width(object_slots, world_coordinates)
        self.world_coordinates = world_coordinates
        self.world_features = len(HISTORY_OFFSETS) * 2 * (2+object_slots) if world_coordinates else 0
        self.position = nn.Linear(4, width)
        # Exact bounded IDs. Out-of-vocabulary states trap, never hash or alias.
        self.categories = nn.ModuleList(nn.Embedding(size, width) for size in
                                       (20, 2048, 256, timing_vocab_size, timing_vocab_size, timing_vocab_size))
        self.roles = nn.Embedding(4, width)
        layer = lambda: nn.TransformerEncoderLayer(width, heads, width*2, dropout=0.,
                                                   activation='gelu', batch_first=True, norm_first=True)
        self.spatial = nn.TransformerEncoder(layer(), 1, enable_nested_tensor=False)
        self.temporal = nn.TransformerEncoder(layer(), 1, enable_nested_tensor=False)
        self.time = nn.Parameter(torch.zeros(8, width))
        self.output = nn.Sequential(nn.Linear(width+5+observation_space.shape[0]-base+self.world_features, features_dim), nn.Tanh())
        self.register_buffer('causal', torch.ones(8, 8, dtype=torch.bool).triu(1), persistent=False)

    def validate_cpu_observations(self, observations):
        """Validate exact integer category IDs, ownership and finite CPU input."""
        if (not isinstance(observations, np.ndarray) or observations.dtype != np.float32
                or observations.ndim != 2 or not len(observations)
                or observations.shape[1:] != self._observation_space.shape
                or not np.isfinite(observations).all()):
            raise ValueError('invalid finite float32 animation observation batch')
        frames = observations[:, :self.base].reshape(-1, self.frame_size)
        tokens = frames[:, :frame_width(self.slots)][:, :-5].reshape(-1, 2+self.slots, 10)
        categories = tokens[..., 4:10]
        bounds = np.asarray([embedding.num_embeddings for embedding in self.categories])
        if (np.any(categories != np.trunc(categories)) or np.any(categories < 0)
                or np.any(categories >= bounds)):
            raise ValueError('unsupported animation category')
        if np.any(tokens[:, 2:, 9] > 1):
            raise ValueError('unsupported object ownership category')

    def forward(self, observations):
        trusted = (_validated_animation.get() is self and not self.training
                   and not torch.is_grad_enabled())
        if not trusted and not torch.isfinite(observations).all():
            raise ValueError('non-finite animation observation')
        frames = observations[:, :self.base].reshape(-1, self.frame_size)
        core = frames[:, :frame_width(self.slots)]
        tokens = core[:, :-5].reshape(-1, 2+self.slots, 10)
        encoded = self.position(tokens[..., :4])
        for index, embedding in enumerate(self.categories):
            values = tokens[..., 4+index]
            # Object last column is ownership, not fighter elapsed counter.
            ids = values.long()
            if not trusted and (torch.any(values != ids) or torch.any(ids < 0) or torch.any(ids >= embedding.num_embeddings)):
                raise ValueError(f'unsupported animation category {index}')
            encoded = encoded + embedding(ids)
        roles = torch.zeros_like(tokens[..., 0], dtype=torch.long)
        roles[:, 1] = 1
        roles[:, 2:] = 2 + tokens[:, 2:, 9].long()
        encoded = encoded + self.roles(roles)
        mask = tokens[..., 0] <= 0
        # Keep self summary query valid even when the fighter is invisible.
        mask[:, 0] = False
        summaries = self.spatial(encoded, src_key_padding_mask=mask)[:, 0]
        history = summaries.reshape(observations.shape[0], 8, -1)
        latest = self.temporal(history+self.time, mask=self.causal)[:, -1]
        globals_ = core.reshape(observations.shape[0], 8, -1)[:, -1, -5:]
        parts = [latest, globals_, observations[:, self.base:]]
        if self.world_coordinates:
            parts.append(frames[:, frame_width(self.slots):].reshape(observations.shape[0], -1) / 1280.)
        return self.output(torch.cat(parts, -1))
