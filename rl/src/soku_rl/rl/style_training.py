"""Fixed tactical diversity per lane, with independent match state and seats."""
from collections import Counter

import numpy as np

from soku_rl.env.match import PlayerSetup
from soku_rl.rl.curriculum import FixedOpponentSchedule
from soku_rl.rl.cross_teaching import OriginalGodPolicy
from soku_rl.rl.style_opponents import PROFILES, StyleOpponent


class StyleSchedule(FixedOpponentSchedule):
    def __init__(self, raw):
        self.raw = raw

    def observe(self, context, info):
        actor = self.raw.actors[context['style_lane']]
        if hasattr(actor, 'report'):
            full = actor.report()
            info['training_context']['opponent_style_summary'] = {
                k: full[k] for k in ('profile', 'seed', 'frames', 'phase_frames',
                                    'attack_key_frames', 'd_key_frames', 'key_delay', 'data_delay')
            }
        return {}


class StyleStarts:
    """Each physical slot keeps its assigned style, alternating learner seats."""
    def __init__(self, raw, scripts, *, indices=None, completed=None):
        self.raw = raw
        self.original = raw._reset_slots
        self.counts = Counter()
        self.rounds = Counter()
        self.current = {}
        self.previous = {}
        self.indices = tuple(range(6)) if indices is None else tuple(indices)
        if not self.indices or len(set(self.indices)) != len(self.indices) or any(i not in range(6) for i in self.indices):
            raise ValueError('Unique active style indices required')
        self.completed = completed or {}
        raw.opponents = [StyleOpponent(name) for name in PROFILES]
        raw.opponents.append(OriginalGodPolicy(scripts, '01_marisa_main.ai'))
        raw.setups = [PlayerSetup(1, 0, 0) for _ in raw.opponents]
        raw.curriculum = StyleSchedule(raw)
        raw._reset_slots = self.reset

    def reset(self, seeds):
        for slot, seed in seeds.items():
            if type(slot) is not int or not 0 <= slot < len(self.indices):
                raise ValueError('Unexpected physical style lane')
            index = self.indices[slot]
            self.raw.probabilities = np.eye(6, dtype=float)[index]
            self.raw.player = (index + self.completed.get(index, 0) + self.rounds[slot]) % 2
            self.original({slot: seed})
            name = self.raw.opponents[index].name
            self.previous[slot] = self.current.get(slot)
            self.current[slot] = name
            self.counts[name] += 1
            self.rounds[slot] += 1
            self.raw.episode_context[slot].update(style_lane=slot, style_index=index, style_profile=name,
                style_round=self.rounds[slot], seat_rule='alternate each match within lane')

    def snapshot(self):
        return dict(assignments={str(slot): self.raw.opponents[index].name for slot,index in enumerate(self.indices)},
            current=dict(self.current), previous=dict(self.previous), openings=dict(self.counts),
            rounds=dict(self.rounds), update='shared student policy; opponents fixed per lane')


def phase_budget(remaining):
    if type(remaining) is not int or remaining < 1:
        raise ValueError('Positive remaining complete-game budget required')
    lanes = 6 if remaining >= 6 else 1
    # One step can finish all lanes together. Reserve that exact headroom.
    return lanes, remaining - (lanes - 1)


def style_counts(rows):
    counts = Counter({i: 0 for i in range(6)})
    for row in rows:
        index = row['context']['style_index']
        if type(index) is not int or index not in range(6):
            raise ValueError('Missing or invalid completed style identity')
        counts[index] += 1
    return counts


def active_indices(report):
    counts = style_counts(report['additional_games'])
    if any(n > 100 for n in counts.values()):
        raise RuntimeError('Per-style 100-game quota exceeded')
    return [i for i in range(6) if counts[i] < 100]
