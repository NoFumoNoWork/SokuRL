"""Assign the guard component of PPO actor credit to observed pressure decisions."""
from collections import Counter
import json

import numpy as np

from .frame_decisions import duration_advantages


class PressureTrajectory:
    """Keep round history by physical slot, with writable rows local to one rollout."""

    def __init__(self, output):
        self.output = output
        self.slots = {}
        self.batch = 0

    def start(self, buffer):
        self.batch += 1
        self.sparse = np.zeros_like(buffer.rewards)
        self.assigned = np.zeros_like(buffer.rewards)
        self.segments = []
        self.stats = Counter()

    def record(self, buffer, slots, infos):
        step = buffer.pos
        for lane, (slot, info) in enumerate(zip(slots, infos, strict=True)):
            frames = info['decision_frame_infos']
            if len(frames) != info['decision_native_frames']:
                raise RuntimeError('Pressure trajectory lost native frames')
            for f in frames:
                parts = f['bo3_reward']
                trace = parts['pressure_chain']
                if trace is None:
                    self._close(slot, lane, 'boundary', 0.)
                    self.slots.pop(slot, None)
                    continue
                if slot not in self.slots:
                    self.slots[slot] = dict(rows=[], roots={}, losses=[], last_free=None,
                                            previous=None, prefix=None, seat=int(info['learner_seat']),
                                            episode=str(f.get('episode_id', '')), segment=f.get('segment'))
                state = self.slots[slot]
                rows = state['rows']
                if not rows or (rows[-1]['batch'], rows[-1]['step']) != (self.batch, step):
                    rows.append(dict(batch=self.batch, step=step, frame=int(f['frame']),
                                     action=int(info['decision_action']), executed=[],
                                     forced=bool(info['forced_input_continuation'])))
                    if not rows[-1]['forced']:
                        state['last_free'] = len(rows)-1
                for ev in f['native_combat_events']:
                    if (ev['kind'] != 'ACTION_TRANSITION' or ev.get('attacker_seat') != info['learner_seat']
                            or not ev.get('accepted') or not ev.get('native_input_scope')
                            or ev.get('lineage') != 'DIRECT'):
                        continue
                    action = int(ev['action_after'])
                    rows[-1]['executed'].append([int(f['frame']), int(ev['action_before']), action])
                    instance = ev.get('attack_instance')
                    if instance and 300 <= action < 700:
                        root = state['last_free']
                        root = len(rows)-1 if root is None else root
                        # Include directly chained starters such as 5A -> 5AA -> 5AAA -> 5C.
                        if state['previous'] != ev['action_before']:
                            state['prefix'] = root
                        state['roots'].setdefault(instance, (root, state['prefix']))
                        state['previous'] = action
                    else:
                        state['previous'] = None
                reward = float(parts['passive_corner_credit'])
                self.sparse[step, lane] += reward
                if abs(sum(e.get('reward', 0.) for e in trace) - reward) > 1e-9:
                    raise RuntimeError('Pressure trace disagrees with frame reward')
                for event in trace:
                    if event['kind'] == 'loss':
                        source = state['roots'].get(event['instance'])
                        if source is None:
                            self.stats['unlinked_contacts'] += 1
                            source = (len(rows)-1, len(rows)-1)
                        root, prefix = source
                        state['losses'].append(dict(frame=int(f['frame']), root=root,
                                                    prefix=prefix, instance=event['instance'], loss=event['loss']))
                    else:
                        if event['kind'] == 'break' and not state['losses']:
                            # A confirmed break can have no remaining spirit to debit.
                            state['losses'].append(dict(frame=int(f['frame']), root=len(rows)-1,
                                                        prefix=len(rows)-1, instance=None, loss=0))
                        self._close(slot, lane, event['kind'], event['reward'])
                if 'round_finished' in f['bo3']['events']:
                    self._close(slot, lane, 'boundary', 0.)
                    self.slots.pop(slot, None)

    def _close(self, slot, lane, kind, reward):
        state = self.slots.get(slot)
        if not state or not state['losses']:
            if reward:
                raise RuntimeError('Guard settlement without a pressure segment')
            return
        rows, losses = state['rows'], state['losses']
        state['losses'] = []
        state['previous'] = None
        start = min(e['prefix'] for e in losses)
        last = losses[-1]['root'] if kind == 'break' else max(e['root'] for e in losses)
        # The last successful attack can still be in flight when a cancel is
        # chosen. Include choices after its launch, even before final contact.
        first = start if kind == 'break' else last+1
        usable = [r['step'] for r in rows[first:] if r['batch'] == self.batch and not r['forced']]
        self.stats[kind] += 1
        if rows[start]['batch'] != self.batch:
            self.stats['clipped_prefix'] += 1
        weights = {}
        if reward and usable:
            finish = rows[last]
            target = (finish['step'] if finish['batch'] == self.batch and not finish['forced']
                      else usable[-1])
            share = reward * (.5 if kind == 'break' else 1.) / len(usable)
            weights = {s: share for s in usable}
            if kind == 'break':
                weights[target] += reward * .5
        elif reward:
            # No eligible primary decision here. Preserve the critic's ledger
            # without blaming a forced command or the preceding good attack.
            self.stats['no_writable_action'] += 1
        if weights:
            if not np.isclose(sum(weights.values()), reward, atol=1e-10):
                raise RuntimeError('Pressure allocation changed settlement value')
            for step, value in weights.items():
                self.assigned[step, lane] += value
        self.segments.append(dict(slot=int(slot), lane=lane, kind=kind, reward=reward,
                                  episode=state['episode'], seat=state['seat'],
                                  segment=int(state['segment']) if state['segment'] is not None else None,
                                  decisions=rows[start:], contacts=[
                                      dict(e, root=e['root']-start, prefix=e['prefix']-start) for e in losses],
                                  weights=weights, batch=self.batch))

    def apply(self, buffer):
        """Replace just the sparse reward term in actor GAE. Keep value targets intact."""
        if not buffer.full or buffer.gamma != 1 or self.sparse.shape != buffer.rewards.shape:
            raise RuntimeError('Pressure credit requires a complete undiscounted rollout')
        if np.any((self.assigned != 0) & (buffer.actor_keep == 0)):
            raise RuntimeError('Pressure credit assigned to masked action')
        zeros = np.zeros_like(buffer.values)
        original, _ = duration_advantages(
            self.sparse, zeros, buffer.episode_starts, buffer.durations,
            np.zeros(buffer.n_envs), buffer.bootstrap_dones, buffer.gamma, buffer.gae_lambda,
            lambda_per_decision=getattr(buffer, 'gae_per_decision', False))
        # Propagate within each allocation interval only. In particular, a
        # later gap must not cast a negative trace onto its successful opener.
        bounded = np.zeros_like(buffer.rewards)
        per_decision = getattr(buffer, 'gae_per_decision', False)
        for segment in self.segments:
            weights = segment['weights']
            if not weights:
                continue
            lane = segment['lane']
            carry = 0.
            for step in range(max(weights), min(weights)-1, -1):
                exponent = 1 if per_decision else int(buffer.durations[step, lane])
                carry = weights.get(step, 0.) + buffer.gae_lambda ** exponent * carry
                if step in weights:
                    bounded[step, lane] += carry
        buffer.pressure_adjustment = bounded - original
        buffer.advantages += buffer.pressure_adjustment
        for segment in self.segments:
            lane = segment['lane']
            for row in segment['decisions']:
                if row['batch'] == self.batch:
                    row['advantage'] = float(buffer.advantages[row['step'], lane])
                    row['pressure'] = float(self.assigned[row['step'], lane])
                    row['pressure_advantage'] = float(bounded[row['step'], lane])
        self.stats.update(settled=float(self.sparse.sum()), assigned=float(self.assigned.sum()))
        self.write(True)

    def write(self, updated):
        if self.segments:
            with self.output.open('a', encoding='utf8') as stream:
                for row in self.segments:
                    stream.write(json.dumps(dict(row, applied=updated), separators=(',', ':'))+'\n')
        self.segments.clear()
