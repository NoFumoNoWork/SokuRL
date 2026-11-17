"""Build causal E/F supervision from verified BO3 action exports."""

from dataclasses import dataclass
import gzip
import json
from pathlib import Path

import numpy as np

from .event_dataset import sha256


@dataclass
class CardSequence:
    observations: np.ndarray | None
    history: np.ndarray | None
    teacher: np.ndarray
    unavailable: np.ndarray
    empty: np.ndarray
    frames: np.ndarray
    card_events: tuple = ()


def load_sequences(export, seed, verified_use, *, include_observations=True):
    folder = Path(export)/str(seed)
    receipt = json.loads((folder/'receipt.json').read_bytes())
    if receipt['seed'] != seed:
        raise ValueError('BO3 export receipt has different seed')
    for name, digest in receipt['files'].items():
        if sha256(folder/name) != digest:
            raise ValueError(f'Changed BO3 export {name}')
    labels = json.loads(gzip.decompress((folder/'events.json.gz').read_bytes()))['labels']
    use_rows = {}
    if verified_use is not None:
        path = Path(verified_use['folder'])/verified_use['file']
        if sha256(path) != verified_use['sha256']:
            raise ValueError(f'Changed verified Use receipt for {seed}')
        for trace in json.loads(path.read_bytes())['trajectories']:
            use_rows[trace['seat']] = [row for row in trace['targets'] if row['action'] == 64]

    with np.load(folder/'windows.npz', allow_pickle=False) as windows:
        frames = windows['frames']
        for seat, hand in enumerate(windows['hands']):
            pressed = windows['card_pressed'][seat]
            teacher = np.full(len(frames), -1, dtype=np.int8)
            teacher[(frames+4 <= receipt['frames']) & ~pressed.any(axis=1)] = 0
            rotations = set()
            card_events = []
            for label in labels:
                if label['seat'] != seat or label['kind'] not in ('confirmed_rotation', 'confirmed_cast'):
                    continue
                card_events.append(label)
                anchor = label['anchor']//4
                teacher[anchor] = -1
                if label['kind'] == 'confirmed_rotation' and pressed[anchor, 0] and not pressed[anchor, 1]:
                    rotations.add(anchor)
            teacher[list(rotations)] = 1
            count = (hand[:, ::2] >= 0).sum(axis=1)
            empty = count == 0
            unavailable = (frames+4 <= receipt['frames']) & (empty | ((hand[:, 1] > 0) & (hand[:, 1] > count)))
            for label in use_rows.get(seat, ()):
                frame = label['frame']
                anchor = frame//4
                if (frames[anchor] != frame or hand[anchor, 0] != label['card_id']
                        or unavailable[anchor]):
                    raise ValueError(f'Verified Use does not match source hand for seed {seed} seat {seat}')
                # The independently verified Use receipt wins a single-target
                # training conflict. The native rotation remains in events.json.
                teacher[anchor] = 2
            observations = None
            if include_observations:
                source_name = f'teacher-seat{seat}.npz'
                source = Path(receipt['source'])/source_name
                if sha256(source) != receipt['source_hashes'][source_name]:
                    raise ValueError(f'Changed teacher observation source {source}')
                with np.load(source, allow_pickle=False) as raw:
                    if not np.array_equal(raw['frames'], frames):
                        raise ValueError('Teacher observations and windows have different timing')
                    observations = raw['observations']
            yield CardSequence(observations, windows['history'][seat] if include_observations else None,
                               teacher, unavailable, empty, frames, tuple(card_events))
