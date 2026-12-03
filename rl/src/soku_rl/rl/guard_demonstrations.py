"""Select ordinary-action labels for a teacher's first successful guard chain."""
from collections import defaultdict
from dataclasses import dataclass
from types import SimpleNamespace

from soku_rl.policy.action63 import ACTIONS, HAS_ATTACK, INDEX
from .pressure_chain import PressureChain


# SokuLib Action.hpp. Directions are relative to the fighter, as in Action63.
_JUMP = {208: INDEX['8D'], 209: INDEX['9D'], 210: INDEX['7D'],
         211: INDEX['8D'], 212: INDEX['9D']}


@dataclass(frozen=True)
class GuardSegment:
    kind: str
    launch: int | None
    first_contact: int
    end: int
    loss: int
    reward: float


@dataclass(frozen=True)
class GuardDemonstration:
    segments: tuple[GuardSegment, ...]
    steps: tuple[int, ...]
    targets: tuple[int, ...]
    jump_steps: tuple[int, ...]


def _segments(frames, seat):
    """One native episode. Keep launches across gaps for projectiles still in flight."""
    ledger = PressureChain(seat)
    roots, jumps = {}, defaultdict(list)
    segments, contacts = [], []
    streak = []
    consumed = set()
    identity = None
    for t, row in enumerate(frames):
        if t == 0:
            identity = row['lane'], row['segment'], row['round']
        if row['frame'] != t or identity != (row['lane'], row['segment'], row['round']):
            raise ValueError('Expected one contiguous teacher round starting at frame zero')
        player = row['p1' if seat else 'p2']
        defender = SimpleNamespace(spirit=player['spirit'], maxSpirit=player['max_spirit'],
                                   actionId=player['action'])
        raw = SimpleNamespace(p1=defender if seat else None, p2=None if seat else defender)
        if t == 0:
            ledger.prime(raw)
            continue
        events = row['native_events']
        for event in events:
            if event['kind'] != 'ACTION_TRANSITION' or event['attacker_seat'] != seat:
                continue
            code = event['action_after']
            if not (event['accepted'] and event['lineage'] == 'DIRECT' and event.get('native_input_scope')):
                if event['action_before'] != code:
                    streak.clear()
                continue
            if code in _JUMP:
                jumps[(t-1)//4].append((t-1, _JUMP[code]))
            if not 300 <= code < 700:
                streak.clear()
                continue
            if streak and streak[-1][0] != event['action_before']:
                streak.clear()
            instance = event.get('attack_instance')
            streak.append((code, t, instance))
            if instance:
                roots.setdefault(instance, tuple(streak))
        ledger.observe(raw, events, True)
        for event in ledger.trace:
            if event['kind'] == 'loss':
                contacts.append((t, event['instance'], event['loss']))
                continue
            # An earlier failed attack may itself have been cancelled into a
            # successful projectile. Exclude that prefix, not the new launch.
            launches = []
            for _, instance, _ in contacts:
                if instance not in roots or instance in consumed:
                    continue
                prefix = roots[instance]
                start = max((i+1 for i, (_, _, k) in enumerate(prefix) if k in consumed), default=0)
                launches.append(prefix[start][1])
            consumed.update(k for _, k, _ in contacts if k is not None)
            segments.append(GuardSegment(event['kind'], min(launches, default=None),
                                         contacts[0][0] if contacts else t, t,
                                         sum(n for _, _, n in contacts), event['reward']))
            contacts.clear()
            if event['kind'] == 'break':
                return segments, jumps
    if identity is None:
        raise ValueError('Empty teacher trace')
    if contacts:
        segments.append(GuardSegment('boundary', None, contacts[0][0], t,
                                     sum(n for _, _, n in contacts), 0.))
    return segments, jumps


def extract_guard_demonstration(frames, labels, observation_frames, seat):
    """Read one archived 4F teacher prefix and its original Lua intent records.

    Keep the entire observation history for recurrent inference. Only the returned
    row indices carry targets. A transition at native t follows command t-1, while
    the observation for that command is the preceding multiple of four.
    """
    if not len(observation_frames) or any(t != i*4 for i, t in enumerate(observation_frames)):
        raise ValueError('Expected 4-frame teacher observations starting at frame zero')
    segments, jumps = _segments(frames, seat)
    if not segments or segments[-1].kind != 'break' or segments[-1].launch is None:
        return GuardDemonstration(tuple(segments), (), (), ())
    success = segments[-1]
    first = (success.launch - 1) // 4
    if (success.end - 1) // 4 >= len(observation_frames):
        raise ValueError('Teacher prefix ends before the first break')
    bins = defaultdict(list)
    for frame, _, exact, candidate in labels:
        target = exact if exact is not None else candidate
        if target is None or not 0 <= target < len(ACTIONS):
            continue
        step = frame // 4
        if first <= step and frame < success.end:
            # Prefix movement sharing the opener's bin must not teach approach.
            if step == first and not HAS_ATTACK[target] and frame < success.launch - 1:
                continue
            bins[step].append((frame, target))
    steps, targets, jump_steps = [], [], []
    for step, items in sorted(bins.items()):
        options = {a for _, a in items}
        chosen = {a for a in options if HAS_ATTACK[a]} or options
        # Require the actual Lua label on the submission frame. A move or D
        # elsewhere in the same bin alone does not identify the executed jump.
        if len(jumps[step]) == 1 and jumps[step][0] in items:
            chosen = {jumps[step][0][1]}
            jump_steps.append(step)
        if len(chosen) == 1:
            steps.append(step)
            targets.append(chosen.pop())
    return GuardDemonstration(tuple(segments), tuple(steps), tuple(targets), tuple(jump_steps))
