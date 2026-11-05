"""Select from an existing history pool: Reimu matchup, then D/P, then diversity.

No list API calls. Frozen old-file exclusion and independent-player test split
are preserved. Month/tier marginals are descriptive, never forced quotas.
"""
import argparse
from collections import Counter
import hashlib
from pathlib import Path

from . import replay_collect as base
from . import replay_history as history


def priority(row, info):
    reimu = sorted((row['serverCharacter'], row['clientCharacter'])) == [0, 1]
    return (not reimu, info['tier'] not in ('diamond', 'platinum'))


def focal(info):
    return info['player_ids'][0 if info['focal_side'] == 'server' else 1]


def select(candidates, count, cap, banned, prior_sets, seed, test=False, train_capacity=None):
    counts, months, sets = Counter(), Counter(), Counter(prior_sets)
    result, reserved = [], set()
    frequency = Counter(p for _, f in candidates for p in f['player_ids'])
    focal_frequency = Counter(focal(f) for _, f in candidates)
    capacity = sum(min(train_capacity[1], n) for n in focal_frequency.values()) if train_capacity else None
    tie = {str(r['id']): history.stable(seed, r['id']) for r, _ in candidates}
    for rank in ((False, False), (False, True), (True, False), (True, True)):
        remaining = [(r, f) for r, f in candidates if priority(r, f) == rank and not set(f['player_ids']) & banned]
        while remaining and len(result) < count:
            allowed = []
            for row, info in remaining:
                if sets[info['set_id']] >= 2 or any(counts[p] >= cap for p in info['player_ids']):
                    continue
                if train_capacity is not None:
                    needed, train_cap = train_capacity
                    loss = sum(min(train_cap, focal_frequency.get(p, 0)) for p in info['player_ids'] if p not in reserved)
                    if capacity - loss < needed:
                        continue
                score = (counts[focal(info)], max(counts[p] for p in info['player_ids']),
                         sum(counts[p] for p in info['player_ids']), months[info['month']],
                         sum(frequency[p] for p in info['player_ids']) if test else 0, tie[str(row['id'])])
                allowed.append((score, row, info))
            if not allowed:
                break
            _, row, info = min(allowed, key=lambda value: value[0])
            result.append((row, info))
            if train_capacity is not None:
                capacity -= sum(min(train_capacity[1], focal_frequency.get(p, 0)) for p in info['player_ids'] if p not in reserved)
            reserved.update(info['player_ids'])
            counts.update(info['player_ids'])
            months[info['month']] += 1
            sets[info['set_id']] += 1
            remaining = [(r, f) for r, f in remaining if r['id'] != row['id']]
        if len(result) == count:
            break
    return result


def audit(rows, prior_players, settings):
    if len(rows) != 1000 or len({r['id'] for r in rows}) != 1000:
        raise ValueError('Plan must contain exactly 1000 different IDs')
    populations, summary, all_sets = {}, {}, Counter()
    for split in ('train', 'test'):
        group = [r for r in rows if r['_sampling']['split'] == split]
        infos = [history.describe(r) for r in group]
        if any(info is None for info in infos) or len(group) != settings[split + '_count']:
            raise ValueError('Invalid candidate or wrong split count')
        counts = Counter(p for f in infos for p in f['player_ids'])
        if max(counts.values(), default=0) > settings[split + '_cap']:
            raise ValueError('Player cap exceeded')
        populations[split] = set(counts)
        all_sets.update(f['set_id'] for f in infos)
        summary[split] = {'games': len(group), 'unique_players': len(counts),
                          'unique_marisa_players': len({focal(f) for f in infos}),
                          'max_player_games': max(counts.values(), default=0),
                          'reimu_matchup': sum(priority(r, f)[0] is False for r, f in zip(group, infos)),
                          'both_high_reimu': sum(f['high_reimu'] for f in infos),
                          'tiers': dict(Counter(f['tier'] for f in infos)),
                          'months': dict(sorted(Counter(f['month'] for f in infos).items()))}
    if populations['train'] & populations['test'] or populations['test'] & set(prior_players):
        raise ValueError('Player leakage into test split')
    if max(all_sets.values(), default=0) > 2:
        raise ValueError('SET cap exceeded')
    return {'valid': True, 'splits': summary, 'total_unique_players': len(populations['train'] | populations['test']),
            'max_set_games': max(all_sets.values(), default=0), 'shared_players': [],
            'test_player_ids': sorted(populations['test']), 'settings': settings}


def make_plan(pool, prior_players, excluded_ids):
    candidates = [(r, history.describe(r)) for r in pool]
    candidates = [(r, f) for r, f in candidates if f is not None and str(r['id']) not in set(excluded_ids)]
    attempts = []
    # Keep the previous contribution caps and 80/20 split when possible; soft
    # fallbacks avoid making arbitrary split proportions block the user's quota.
    for train_cap in (20, 40, 60, 80, 120, 200):
        for test_count in (200, 100):
            for seed in range(20261016, 20261017):
                settings = {'train_count': 1000 - test_count, 'test_count': test_count,
                            'train_cap': train_cap, 'test_cap': 10, 'set_cap': 2}
                test = select(candidates, test_count, 10, set(prior_players), {}, seed,
                              test=True, train_capacity=(1000 - test_count, train_cap))
                if len(test) != test_count:
                    attempts.append(dict(settings, selected_test=len(test)))
                    continue
                reserved = {p for _, f in test for p in f['player_ids']}
                train = select(candidates, 1000 - test_count, train_cap, reserved,
                               Counter(f['set_id'] for _, f in test), seed)
                if len(train) != 1000 - test_count:
                    attempts.append(dict(settings, selected_train=len(train)))
                    print(f'Plan attempt: test={test_count}, train cap={train_cap}, selected train={len(train)}', flush=True)
                    continue
                rows = [dict(r, _sampling={'dataset': 'priority-history-20261016', 'split': split, **f,
                                          'priority': list(priority(r, f)), 'tier_basis': history.policy()['tier_basis']})
                        for split, group in [('train', train), ('test', test)] for r, f in group]
                return {'created_at': base.now(), 'strategy': 'Reimu matchup > site Diamond/Platinum > Gold; balance players/months within priority',
                        'settings': settings, 'seed': seed, 'rows': rows, 'audit': audit(rows, prior_players, settings),
                        'fallback_attempts': attempts}
    raise ValueError(f'Cannot select 1000 with player isolation/SET cap: {attempts[-3:]}')


def execute(args):
    folder = args.run_dir.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    args.output.mkdir(parents=True, exist_ok=True)
    with base.output_lock(args.output):
        source = args.source_run.resolve()
        pool_path = source / 'candidate-pool.json'
        pool = base.load(pool_path)
        baseline = base.load(source / 'baseline.json')
        prior = base.load(source / 'prior-train-player-ids.json')
        base.save(folder / 'source.json', {'pool': str(pool_path), 'sha256': hashlib.sha256(pool_path.read_bytes()).hexdigest(),
                                         'candidates': len(pool), 'source_run': str(source)})
        # The six provisional files belong to this candidate pool, not old data;
        # reuse its original exclusion snapshot so selected cached files count.
        if not (folder / 'baseline.json').exists():
            base.save(folder / 'baseline.json', baseline)
        if not (folder / 'plan.json').exists():
            base.save(folder / 'plan.json', make_plan(pool.values(), prior, baseline['ids']))
        plan = base.load(folder / 'plan.json')
        base.save(folder / 'pre-download-audit.json', audit(plan['rows'], prior, plan['settings']))
    if args.prepare_only:
        return plan['audit']
    args.count, args.character, args.opponent, args.interval = 1000, 1, -1, 2
    args.plan_file = folder / 'plan.json'
    args.existing_dir, args.exclude_index = [], []
    status = {'pid': __import__('os').getpid(), 'started_at': base.now(), 'phase': 'download', 'target': 1000}
    base.save(folder / 'pipeline-status.json', status)
    try:
        result = base.run(args)
        accepted = base.load(folder / 'index.json')['games']
        rows = [r for r in plan['rows'] if accepted.get(str(r['id']), {}).get('status') == 'ok']
        base.save(folder / 'dataset-audit.json', audit(rows, prior, plan['settings']))
        base.save(folder / 'splits.json', {split: [r['id'] for r in rows if r['_sampling']['split'] == split] for split in ('train', 'test')})
        status.update(phase='complete', finished_at=base.now(), download=result)
    except BaseException as exc:
        status.update(phase='stopped', reason=repr(exc), finished_at=base.now())
        raise
    finally:
        base.save(folder / 'pipeline-status.json', status)
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-run', type=Path, required=True)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    import json
    print(json.dumps(execute(args), ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
