"""Opt-in spirit potential on existing observations; no native interpretation changes.

For the existing gamma=1 finite-horizon task, F=Phi(next)-Phi(current),
with Phi(terminal)=0. Regeneration and terminal settlement repay prior credit.
This changes transient TD targets, not the undiscounted episode objective.
"""
from dataclasses import dataclass
import math

import numpy as np

from soku_rl.env.encoding import encode_action
from soku_rl.env.observation.shared_native import SCHEMA, decode_shared
from soku_rl.rl.cross_teaching import NativeTeacherInput


def spirit_potential(spirit, coefficient, maximum=1000):
    if not math.isfinite(spirit) or not 0 <= spirit <= 1000:
        raise ValueError(f"Expected existing Clear-weather spirit in [0,1000], got {spirit}")
    if not math.isfinite(maximum) or not spirit <= maximum <= 1000:
        raise ValueError("Existing current/max spirit must satisfy 0 <= current <= max <= 1000")
    if not math.isfinite(coefficient) or not 0 <= coefficient <= .2:
        raise ValueError("Explicit bounded fixed coefficient in [0,.2] required")
    # A known 200-capacity break can refill up to1000 current spirit. Give the
    # lost capacity at least that potential so successful breaks are not taxed.
    # Range[0,1] at coefficient.2; actual regeneration/capacity repair repays it.
    return coefficient * ((maximum-spirit)/1000 + (1000-maximum)/200)


def potential_delta(before, after, terminal, coefficient, before_max=1000, after_max=1000):
    previous = spirit_potential(before, coefficient, before_max)
    # Validate the observed final value even though absorbing potential is zero.
    following = spirit_potential(after, coefficient, after_max)
    return (0. if terminal else following) - previous


@dataclass(frozen=True)
class HoldBackPolicy:
    crouch: bool = False
    adaptive_guard: bool = False

    @property
    def name(self):
        if self.adaptive_guard:
            return "continuous-reactive-back-guard"
        return "continuous-crouch-back" if self.crouch else "continuous-standing-back"

    @property
    def fingerprint(self):
        return self.name + ":logical-relative-back-v1"

    def spawn(self, seed):
        return self

    def act(self, observation):
        players = decode_shared(observation, schema=SCHEMA).players
        own = players[0]
        facing = int(own['dir'])
        if facing not in (-1, 1):
            raise ValueError("Invalid existing facing")
        crouch = self.crouch
        if self.adaptive_guard:
            # The reviewed God guard fragment chooses down-back on native
            # attack flag 32768 and standing back on 16384. Keep the back key
            # throughout; crouch by default to cover low threats at rest.
            flags = int(players[1]['aflags'])
            crouch = not (bool(flags & 16384) and not bool(flags & 32768))
        return NativeTeacherInput(encode_action((-facing, int(crouch), 0, 0, 0, 0, 0, 0)))


class CornerPunishPolicy:
    """Corner guard until a genuinely guaranteed punish can be identified.

    The God script's close A choice is a probabilistic neutral attack, while
    its A-chain continuation requires an actual hit. Neither supplies a
    guaranteed punish starter from the public observation available here.
    Fail closed rather than turn a late animation frame into an unsafe 5A.
    """
    name = 'corner-guard-no-unverified-punish'
    fingerprint = 'corner-guard-no-unverified-punish-v2'

    def __init__(self):
        self.guard = HoldBackPolicy(adaptive_guard=True)
        self.opening_attempts = 0
        self.confirmed_extensions = 0
        self.max_native_combo_damage = 0
        self.max_native_combo_hits = 0

    def spawn(self, seed):
        return CornerPunishPolicy()

    def audit(self):
        return dict(opening_attempts=self.opening_attempts,
                    confirmed_extensions=self.confirmed_extensions,
                    max_native_combo_damage=self.max_native_combo_damage,
                    max_native_combo_hits=self.max_native_combo_hits)

    def act(self, observation):
        return self.guard.act(observation)


class PressureLedger:
    def __init__(self, coefficient):
        spirit_potential(1000, coefficient)
        self.coefficient = coefficient
        self.clear()

    def clear(self):
        self.initial = None
        self.total = self.positive = self.negative = 0.
        self.spirit_lost = self.spirit_regenerated = 0.
        self.minimum = 1000.
        self.frames = self.crushes = self.hits = self.blocks = 0
        self.hit_roots = set()
        self.crush_frames = []
        self.last_frame = None

    def step(self, before, after, terminal, frame, old_action, action, events, seat,
             before_max=1000, after_max=1000):
        if self.last_frame is not None and frame != self.last_frame + 1:
            raise ValueError("Pressure credit requires consecutive native frames")
        if self.initial is None:
            self.initial = spirit_potential(before, self.coefficient, before_max)
        delta = potential_delta(before, after, terminal, self.coefficient, before_max, after_max)
        self.total += delta
        self.positive += max(delta, 0.)
        self.negative += min(delta, 0.)
        self.spirit_lost += max(before-after, 0.)
        self.spirit_regenerated += max(after-before, 0.)
        self.minimum = min(self.minimum, before, after)
        self.frames += 1
        self.last_frame = frame
        # Already verified public action identifiers, diagnostic only, no reward.
        if action in (143, 145) and old_action != action:
            self.crushes += 1
            self.crush_frames.append(frame)
        for event in events:
            if event.get('defender_seat') != 1-seat:
                continue
            if event.get('hit_or_block') == 'HIT':
                self.hits += 1
                if event.get('attack_instance') is not None:
                    self.hit_roots.add(event['attack_instance'])
            elif event.get('hit_or_block') == 'BLOCK':
                self.blocks += 1
        if not terminal:
            return delta, None
        error = abs(self.total + self.initial)
        if error > 1e-8:
            raise RuntimeError("Potential failed finite-horizon telescoping")
        summary = dict(shaping_sum=self.total, positive=self.positive, negative=self.negative,
                       initial_potential=self.initial, telescope_error=error,
                       spirit_lost=self.spirit_lost, spirit_regenerated=self.spirit_regenerated,
                       minimum_opponent_spirit=self.minimum, frames=self.frames,
                       guard_crush_entries=self.crushes, guard_crush_frames=self.crush_frames,
                       hit_contacts=self.hits, block_contacts=self.blocks,
                       identified_hit_roots=len(self.hit_roots))
        self.clear()
        return delta, summary


def attach_pressure(base, coefficient):
    """Run after existing executor/history observers, before 4F reward summation."""
    ledgers = [PressureLedger(coefficient) for _ in range(base.num_envs)]
    original = base._observe_native

    def observe(observations, rewards, dones, infos):
        previous = base.current
        original(observations, rewards, dones, infos)
        for lane, info in enumerate(infos):
            following = info['terminal_observation'] if dones[lane] else observations[lane]
            old = decode_shared(previous[lane], schema=SCHEMA).players[1]
            new = decode_shared(following, schema=SCHEMA).players[1]
            delta, summary = ledgers[lane].step(
                float(old['rei']), float(new['rei']), bool(dones[lane]), int(info['frame']),
                int(old['act']), int(new['act']), info['native_combat_events'], int(info['learner_seat']),
                float(old['rmax']), float(new['rmax']))
            info['pressure_base_reward'] = float(rewards[lane])
            info['pressure_shaping'] = delta
            rewards[lane] += delta
            if summary is not None:
                summary['base_return'] = info['episode']['r']
                info['episode']['r'] += summary['shaping_sum']
                info['training_context']['pressure'] = summary
    base._observe_native = observe
    return ledgers


def independent_gae(rewards, values, starts, durations, bootstrap, dones, gamma, lam):
    """Float64 reference, deliberately independent from the production helper."""
    r, v = np.asarray(rewards, np.float64), np.asarray(values, np.float64)
    result = np.zeros_like(r)
    for lane in range(r.shape[1]):
        acc = 0.
        for t in range(len(r)-1, -1, -1):
            end = bool(dones[lane]) if t == len(r)-1 else bool(starts[t+1, lane])
            next_value = bootstrap[lane] if t == len(r)-1 else v[t+1, lane]
            discount = gamma ** int(durations[t, lane])
            td = r[t, lane] - v[t, lane] + (0. if end else discount * next_value)
            acc = td + (0. if end else discount * lam ** int(durations[t, lane]) * acc)
            result[t, lane] = acc
    return result, result + v
