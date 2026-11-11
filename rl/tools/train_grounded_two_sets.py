"""Alternate two opponent sets, two fixed seats each, at most four natives.

A = MarisaGod/YoumuGod; B = CirnoGod/MarisaPassive. Each set visit grants
each unfinished role/seat ten completed games, capped by its final quota.
Only this process's scheduling bindings are adapted; pinned files are untouched.
The existing fixed driver owns PPO, reward, source verification and checkpoints.
"""
from contextlib import contextmanager
from copy import deepcopy

import train_grounded_fixed_ppo as fixed


CONTRACT = 'grounded_two_sets_fixed_seats_v1'
SETS = (((0, 0), (0, 1), (1, 0), (1, 1)),
        ((2, 0), (2, 1), (3, 0), (3, 1)))
GAMES_PER_VISIT = 10


class TwoSetPlanner:
    """Advance only after all local caps; repeated queries cannot rotate a set."""
    def __init__(self):
        self.target = None
        self.set_index = 0
        self.visit = 0
        self.starts = None
        self.caps = None

    def _begin(self, counts):
        self.starts = deepcopy(counts)
        self.caps = deepcopy(counts)
        for role, seat in SETS[self.set_index]:
            self.caps[role][seat] = min(self.target//8, counts[role][seat]+GAMES_PER_VISIT)

    def restore(self, games, target, state=None):
        counts = fixed.pair_counts(games, target)
        self.target = target
        if state is None:
            self._begin(counts)
        else:
            if (state.get('contract') != CONTRACT or state.get('target') != target
                    or state.get('games_per_lane_visit') != GAMES_PER_VISIT
                    or type(state.get('set_index')) is not int or state['set_index'] not in (0, 1)
                    or type(state.get('visit')) is not int or state['visit'] < 0):
                raise ValueError('Invalid two-set continuation schedule')
            self.set_index, self.visit = state['set_index'], state['visit']
            self.starts = deepcopy(state['start_counts'])
            if (len(self.starts) != 4 or any(len(p) != 2 for p in self.starts)
                    or any(type(n) is not int or not 0 <= n <= target//8 for p in self.starts for n in p)):
                raise ValueError('Invalid two-set starting counts')
            self._begin(self.starts)
            if state['caps'] != self.caps:
                raise ValueError('Two-set local caps changed')
        self.select(games, target)

    def select(self, games, target, max_lanes=4, preferred=()):
        if max_lanes != 4:
            raise ValueError('Two-set scheduler requires max_lanes=4')
        counts = fixed.pair_counts(games, target)
        if self.target is None:
            self.target = target
            self._begin(counts)
        if self.target != target:
            raise ValueError('Course target changed during scheduling')
        if any(not self.starts[r][s] <= counts[r][s] <= self.caps[r][s]
               for r in range(4) for s in (0, 1)):
            raise ValueError('Actual ledger escaped the active set local caps')
        if all(n == target//8 for pair in counts for n in pair):
            return ()
        # At most one completed visit plus one exhausted set can be skipped.
        for _ in range(3):
            pairs = tuple((r, s) for r, s in SETS[self.set_index] if counts[r][s] < self.caps[r][s])
            if pairs:
                return pairs
            self.set_index = 1-self.set_index
            self.visit += 1
            self._begin(counts)
        raise RuntimeError('No unfinished pair in a non-complete course')

    def snapshot(self):
        return dict(contract=CONTRACT, target=self.target, set_index=self.set_index,
                    active_set='AB'[self.set_index], visit=self.visit,
                    games_per_lane_visit=GAMES_PER_VISIT,
                    start_counts=deepcopy(self.starts), caps=deepcopy(self.caps))


@contextmanager
def scheduling_adapter(planner):
    """Scoped dependency injection into the reused driver; restore even on error."""
    originals = {name:getattr(fixed, name) for name in
                 ('active_pairs', 'FixedSeatStarts', 'resume_bundle', 'publish_checkpoint')}
    live_report = None
    inherited_milestones = {}

    def verified_milestones(previous):
        result = {}
        for threshold, receipt in previous.get('milestones', {}).items():
            if (threshold not in ('200', '400', '600', '800') or receipt.get('verified') is not True
                    or receipt['completed_games'] < int(threshold)
                    or receipt['completed_games'] > len(previous['training_games'])
                    or receipt['parent_games'] != previous['parent_games']):
                raise ValueError('Invalid inherited milestone receipt')
            if fixed.read_json(receipt['receipt']) != receipt:
                raise ValueError('Inherited published milestone receipt changed')
            for path_key, hash_key in (('path','sha256'), ('ledger','ledger_sha256'), ('rng','rng_sha256')):
                fixed.check_hash(receipt[path_key], receipt[hash_key])
            ledger = fixed.read_json(receipt['ledger'])['games']
            fixed.pair_counts(ledger, previous['course_target'])
            if (len(ledger) != receipt['completed_games']
                    or ledger != previous['training_games'][:len(ledger)]):
                raise ValueError('Inherited milestone ledger is not the actual course prefix')
            result[threshold] = deepcopy(receipt)
        return result

    def describe(report):
        report.update(scheduling_contract=CONTRACT,
            scheduling='A(MarisaGod+YoumuGod), B(CirnoGod+MarisaPassive); both fixed seats; alternate10 completed per lane',
            parallelism_note='At most4 native lanes; original n_steps and PPO settings unchanged',
            opponent_sets=[[fixed.ROLES[r]['name'] for r in (0, 1)],
                           [fixed.ROLES[r]['name'] for r in (2, 3)]],
            two_set_schedule=planner.snapshot())

    def resume(args, **kwargs):
        nonlocal inherited_milestones
        result = originals['resume_bundle'](args, **kwargs)
        games, previous, _, _ = result
        if previous.get('scheduling_contract') not in (None, CONTRACT):
            raise ValueError('Unknown source scheduling contract')
        state = previous.get('two_set_schedule')
        if previous.get('scheduling_contract') == CONTRACT and state is None:
            raise ValueError('Two-set continuation must preserve its local cap state')
        planner.restore(games, args.target, state)
        inherited_milestones = verified_milestones(previous)
        return result

    def publish(model, out, report, boundary, **kwargs):
        nonlocal live_report
        live_report = report
        for threshold, receipt in inherited_milestones.items():
            report['milestones'].setdefault(threshold, deepcopy(receipt))
        describe(report)
        return originals['publish_checkpoint'](model, out, report, boundary, **kwargs)

    class TwoSetStarts(originals['FixedSeatStarts']):
        def __init__(self, *args, **kwargs):
            from soku_rl.rl.curriculum import FixedOpponentSchedule
            super().__init__(*args, **kwargs)
            self.local_caps = deepcopy(planner.caps)
            owner = self

            class Schedule(FixedOpponentSchedule):
                def observe(self, context, info):
                    role, seat = context['grounded_role_index'], context['player']
                    if context['grounded_pair_episode_index']+1 >= owner.local_caps[role][seat]:
                        owner.stop_after_step = True
                        owner.raw.auto_reset = False
                    return {}

            self.raw.curriculum = Schedule()
            if live_report is not None:
                describe(live_report)

        def reset(self, seeds):
            for slot in seeds:
                role, seat = self.pairs[slot]
                if self.completed[role][seat]+self.opened[slot] >= self.local_caps[role][seat]:
                    raise RuntimeError('Refusing game beyond two-set local cap')
            super().reset(seeds)
            for slot in seeds:
                self.raw.episode_context[slot].update(two_set_visit=planner.visit,
                    two_set_index=planner.set_index, two_set_cap=self.local_caps[self.pairs[slot][0]][self.pairs[slot][1]])

    fixed.active_pairs = planner.select
    fixed.FixedSeatStarts = TwoSetStarts
    fixed.resume_bundle = resume
    fixed.publish_checkpoint = publish
    try:
        yield
    finally:
        for name, value in originals.items():
            setattr(fixed, name, value)


def parser():
    p = fixed.parser()
    p.description = __doc__
    # Keep the shared CLI but reject eight/auto explicitly rather than silently
    # overriding the operator's request. The default for this entry is four.
    p.set_defaults(lanes='4')
    return p


def run(args):
    if args.lanes != '4':
        raise ValueError('This entry requires --lanes4 (default); never eight native instances')
    with scheduling_adapter(TwoSetPlanner()):
        return fixed.run(args)


if __name__ == '__main__':
    run(parser().parse_args())
