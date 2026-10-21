"""Opt-in lossless padding reduction; teachers retain the original full view.

This is a distinct checkpoint contract. Capacity overflow is an error, not a
nearest-object selection. Only unused, verified-zero object slots are removed.
"""
import numpy as np
import torch
from torch.nn import functional as F
from gymnasium import spaces

from soku_rl.env.observation.shared_native import PUBLIC_FEATURES, SHARED_FEATURES
from soku_rl.env.observation.memory_schema import (
    WORLD_NAMES, FIGHTER_NAMES, FIGHTER_WIDTH, PLAYER_WIDTH, OBJECT_WIDTH, MAX_OBJECTS)
from soku_rl.rl.shared_native_features import SharedNativeFeatures


SCHEMA = 'shared_native_compact_slots_v1'


class CompactLayout:
    def __init__(self, slots=64):
        if type(slots) is not int or not 1 <= slots <= MAX_OBJECTS:
            raise ValueError('explicit bounded object capacity required')
        self.slots = slots
        self.world = len(WORLD_NAMES) * 2
        self.player = (FIGHTER_WIDTH + slots * OBJECT_WIDTH) * 2
        self.width = PUBLIC_FEATURES + self.world + 2 * self.player
        indices = list(range(PUBLIC_FEATURES + self.world))
        for seat in (0, 1):
            start = PUBLIC_FEATURES + self.world + seat * PLAYER_WIDTH * 2
            indices.extend(range(start, start + self.player))
        self.indices = np.asarray(indices)

    def pack(self, observations):
        x = np.asarray(observations)
        if (x.dtype != np.float32 or x.ndim not in (1, 2)
                or x.shape[-1] != SHARED_FEATURES or not np.isfinite(x).all()):
            raise ValueError('finite float32 full shared observations required')
        rows = x.reshape(-1, SHARED_FEATURES)
        for seat in (0, 1):
            start = PUBLIC_FEATURES + self.world + seat * PLAYER_WIDTH * 2
            index = start + FIGHTER_NAMES.index('obj_n') * 2
            count = rows[:, index].astype(np.float64) * 4294967296. + rows[:, index+1] * 65536.
            if np.any(count != np.trunc(count)) or np.any(count < 0) or np.any(count > self.slots):
                raise ValueError('BLOCKED: compact object capacity exceeded or invalid count')
            # A nonzero removed slot is not padding: never discard it silently.
            if np.any(rows[:, start+self.player:start+PLAYER_WIDTH*2] != 0):
                raise ValueError('nonzero removed object padding')
        return np.array(x[..., self.indices], copy=True)

    def unpack(self, observations):
        x = np.asarray(observations)
        if (x.dtype != np.float32 or x.ndim not in (1, 2)
                or x.shape[-1] != self.width or not np.isfinite(x).all()):
            raise ValueError('invalid compact shared observations')
        full = np.zeros((*x.shape[:-1], SHARED_FEATURES), np.float32)
        full[..., self.indices] = x
        self.pack(full)  # Recheck count versus capacity before teacher exposure.
        return full


class CompactSharedFeatures(SharedNativeFeatures):
    """Original weights, original ordered slots, smaller input/Linear execution.

    Keep all original parameter shapes for explicit strict weight transfer.
    Omitted player Linear columns multiply zeros, not encoded empty objects.
    """
    def __init__(self, observation_space, slots=64, **kwargs):
        self.layout = CompactLayout(slots)
        if observation_space.shape != (self.layout.width,):
            raise ValueError('compact observation/checkpoint contract mismatch')
        full_space = spaces.Box(-np.inf, np.inf, (SHARED_FEATURES,), np.float32)
        super().__init__(full_space, **kwargs)
        self._observation_space = observation_space

    def forward(self, observations):
        layout = self.layout
        frames = observations[:, PUBLIC_FEATURES:]
        world = frames[:, :layout.world]
        players = frames[:, layout.world:].reshape(-1, layout.player)
        fighters = players[:, :FIGHTER_WIDTH*2]
        objects = players[:, FIGHTER_WIDTH*2:].reshape(-1, layout.slots, OBJECT_WIDTH*2)
        native = self.native
        index = FIGHTER_NAMES.index('obj_n') * 2
        counts = fighters[:, index] * 4294967296. + fighters[:, index+1] * 65536.
        present = native.object_indices[:layout.slots][None, :] < counts[:, None]
        encoded = native.object_encoder(native.numeric_features(objects)) * present.unsqueeze(-1)
        fighter_features = native.numeric_features(fighters)
        linear = native.player_encoder[0]
        split = fighter_features.shape[-1]
        value = (F.linear(fighter_features, linear.weight[:, :split], linear.bias)
                 + F.linear(encoded.flatten(1), linear.weight[:, split:split+encoded.shape[1]*encoded.shape[2]]))
        value = native.player_encoder[1:](value)
        context = native.frame_context(frames, player_width=layout.player//2)
        result = native.output(torch.cat((native.numeric_features(world), value.reshape(len(frames), -1), context), dim=1))
        return self.public(observations[:, :PUBLIC_FEATURES]) + result
