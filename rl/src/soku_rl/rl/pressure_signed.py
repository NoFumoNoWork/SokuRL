"""Reward-only adapter for the existing uint16 transport of signed spirit.

SokuLib Player.hpp defines currentSpirit as short. TH123 1.10a 47C126
subtracts a word, then 47C1CE tests AX with signed JG/JGE before guard crush.
Thus 65496 is -40 during settlement. Policy observations are not changed.
Available spirit saturates at zero; this adds no negative-spirit reward.
"""
import math

from soku_rl.rl.pressure_curriculum import PressureLedger
from soku_rl.env.observation.shared_native import SCHEMA, decode_shared


def signed_spirit(raw):
    raw = float(raw)
    if not math.isfinite(raw) or raw != int(raw) or not 0 <= raw <= 65535:
        raise ValueError(f'Expected uint16 spirit transport, got {raw}')
    value = raw - 65536 if raw >= 32768 else raw
    if value > 1000:
        raise ValueError(f'Unexpected positive Clear-weather spirit: {value}')
    return value


class SignedPressureLedger(PressureLedger):
    def clear(self):
        super().clear()
        self.negative_frames = 0
        self.minimum_signed = 1000.

    def step(self, before, after, terminal, frame, old_action, action, events, seat,
             before_max=1000, after_max=1000):
        before, after = signed_spirit(before), signed_spirit(after)
        self.negative_frames += int(after < 0)
        self.minimum_signed = min(self.minimum_signed, before, after)
        negative_frames, minimum = self.negative_frames, self.minimum_signed
        result, summary = super().step(max(0., before), max(0., after), terminal,
            frame, old_action, action, events, seat, before_max, after_max)
        if summary is not None:
            summary.update(negative_spirit_frames=negative_frames,
                           minimum_signed_spirit=minimum,
                           spirit_adapter='signed16_available_nonnegative_v1')
        return result, summary


def attach_signed_pressure(base, coefficient):
    ledgers = [SignedPressureLedger(coefficient) for _ in range(base.num_envs)]
    original = base._observe_native

    def observe(observations, rewards, dones, infos):
        previous = base.current
        original(observations, rewards, dones, infos)
        for lane, info in enumerate(infos):
            following = info['terminal_observation'] if dones[lane] else observations[lane]
            old = decode_shared(previous[lane], schema=SCHEMA).players[1]
            new = decode_shared(following, schema=SCHEMA).players[1]
            delta, summary = ledgers[lane].step(float(old['rei']), float(new['rei']),
                bool(dones[lane]), int(info['frame']), int(old['act']), int(new['act']),
                info['native_combat_events'], int(info['learner_seat']),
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
