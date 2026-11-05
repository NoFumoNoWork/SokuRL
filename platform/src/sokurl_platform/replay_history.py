"""Historical month/tier sampling with strict, both-player-disjoint splits.

Uses only observed list parameters, time-ordered offset seeking, and local
month filtering. Site league fields are NOT claimed to be historical ranks.
"""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import http.client
from pathlib import Path
import time
import urllib.error
import urllib.parse

from . import replay_collect as base


class Insufficient(ValueError):
    pass


def policy():
    months = [f'{year}-{month:02}' for year in range(2023, 2027)
              for month in ((1, 4, 7, 9) if year == 2026 else (1, 4, 7, 10))]
    return {'dataset': 'historical-marisa-20261016', 'seed': 20261016,
            'train': {'months': {m: 50 for m in months}, 'tiers': {'diamond': 400, 'platinum': 280, 'gold': 120},
                      'high_reimu': 240, 'player_cap': 20},
            'test': {'months': {m: 13 if i % 4 in (0, 2) else 12 for i, m in enumerate(months)},
                     'tiers': {'diamond': 100, 'platinum': 70, 'gold': 30}, 'high_reimu': 60, 'player_cap': 10},
            'set_cap': 2, 'metadata_request_budget': 1400,
            'tier_basis': 'site league at collection; historical timing unverified; positive pregame ELO required'}


def describe(row):
    players = [base.player(row, side) for side in ('server', 'client')]
    if not all(p['id'] is not None for p in players):
        return None
    if players[0]['id'] == players[1]['id'] or row.get('setId') is None:
        return None
    focal = next((i for i, p in enumerate(players) if p['character_id'] == 1), None)
    if focal is None or not players[focal]['rating_label_usable'] or players[focal]['league'] not in ('diamond', 'platinum', 'gold'):
        return None
    return {'month': datetime.fromtimestamp(row['time'] // 10**9, timezone.utc).strftime('%Y-%m'),
            'tier': players[focal]['league'], 'player_ids': tuple(str(p['id']) for p in players),
            'set_id': str(row['setId']), 'focal_side': ('server', 'client')[focal],
            'high_reimu': sorted(p['character_id'] for p in players) == [0, 1]
                          and all(p['rating_label_usable'] and p['league'] in ('diamond', 'platinum') for p in players)}


def stable(seed, value):
    return hashlib.sha256(f'{seed}:{value}'.encode()).hexdigest()


def transport(options, month_left, tier_left, special_left):
    """Exact remaining month/tier/special marginals via a small max-flow graph."""
    graph = defaultdict(list)
    def edge(left, right, capacity):
        forward = [right, capacity, len(graph[right]), capacity]
        reverse = [left, 0, len(graph[left]), 0]
        graph[left].append(forward)
        graph[right].append(reverse)
        return forward
    source, sink = 'source', 'sink'
    for tier, amount in tier_left.items():
        edge(source, ('tier', tier), amount)
    references = {}
    for month, amount in month_left.items():
        edge(('special', month), sink, special_left[month])
        edge(('rest', month), sink, amount - special_left[month])
    for (month, tier), rows in options.items():
        node = ('bucket', month, tier)
        edge(('tier', tier), node, len(rows))
        references[(month, tier, True)] = edge(node, ('special', month), sum(f['high_reimu'] for _, f in rows))
        references[(month, tier, False)] = edge(node, ('rest', month), len(rows))
    total = 0
    while True:
        levels, queue = {source: 0}, [source]
        for node in queue:
            for target, capacity, _, _ in graph[node]:
                if capacity and target not in levels:
                    levels[target] = levels[node] + 1
                    queue.append(target)
        if sink not in levels:
            break
        cursor = defaultdict(int)
        def push(node, amount):
            if node == sink:
                return amount
            while cursor[node] < len(graph[node]):
                item = graph[node][cursor[node]]
                target, capacity, reverse, _ = item
                if capacity and levels.get(target) == levels[node] + 1:
                    sent = push(target, min(amount, capacity))
                    if sent:
                        item[1] -= sent
                        graph[target][reverse][1] += sent
                        return sent
                cursor[node] += 1
            return 0
        while True:
            sent = push(source, 1000000)
            if not sent:
                break
            total += sent
    if total != sum(month_left.values()):
        raise Insufficient(f'Remaining month/tier/Reimu marginals infeasible: flow={total}, need={sum(month_left.values())}')
    return {key: item[3] - item[1] for key, item in references.items()}


def draw(candidates, name, spec, rules, banned, seed, prior_sets=None):
    eligible = [(r, f) for r, f in candidates if not set(f['player_ids']) & banned]
    frequency = Counter(p for _, f in eligible for p in f['player_ids'])
    buckets = defaultdict(list)
    for row, info in eligible:
        buckets[(info['month'], info['tier'])].append((row, info))
    for bucket in buckets.values():
        bucket.sort(key=lambda pair: ((sum(frequency[p] for p in pair[1]['player_ids']) if name == 'test' else 0), stable(seed, pair[0]['id'])))
    month_left, tier_left = spec['months'].copy(), spec['tiers'].copy()
    # Distribute the high-level Reimu minimum across all months, not one SET/day.
    keys = list(month_left)
    special_left = {m: spec['high_reimu'] // len(keys) + (i < spec['high_reimu'] % len(keys)) for i, m in enumerate(keys)}
    counts, sets, used, result = Counter(), Counter(prior_sets or {}), set(), []
    for special_phase in (True, False):
        while (sum(special_left.values()) if special_phase else sum(month_left.values())):
            available = {}
            for (month, tier), bucket in buckets.items():
                if month_left.get(month, 0) <= 0 or tier_left.get(tier, 0) <= 0:
                    continue
                options = [(r, f) for r, f in bucket if str(r['id']) not in used
                           and sets[f['set_id']] < rules['set_cap']
                           and all(counts[p] < spec['player_cap'] for p in f['player_ids'])]
                if options:
                    available[(month, tier)] = options
            flows = transport(available, month_left, tier_left, special_left)
            choices = []
            for (month, tier), options in available.items():
                demand = flows.get((month, tier, special_phase), 0)
                if demand:
                    options = [(r, f) for r, f in options if not special_phase or f['high_reimu']]
                    if options:
                        pick = min(options, key=lambda pair: (sum(counts[p] for p in pair[1]['player_ids']), stable(seed, pair[0]['id'])))
                        choices.append((len(options) / demand, stable(seed, month + tier), pick))
            if not choices:
                raise Insufficient(f'{name}: selected {len(result)}; missing months={month_left}, tiers={tier_left}, special={special_left}')
            row, info = min(choices, key=lambda value: value[:2])[2]
            used.add(str(row['id']))
            counts.update(info['player_ids'])
            sets[info['set_id']] += 1
            month_left[info['month']] -= 1
            tier_left[info['tier']] -= 1
            if info['high_reimu']:
                special_left[info['month']] = max(0, special_left[info['month']] - 1)
            result.append(dict(row, _sampling={'dataset': rules['dataset'], 'split': name, **info,
                                              'tier_basis': rules['tier_basis']}))
    return result


def audit(rows, rules, prior_players):
    ids = [str(r['id']) for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError('Repeated game ID')
    populations, summary, all_sets = {}, {}, Counter()
    for split in ('train', 'test'):
        group = [r for r in rows if r['_sampling']['split'] == split]
        infos = [describe(r) for r in group]
        if any(f is None for f in infos):
            raise ValueError('Invalid or unknown rating label in plan')
        spec = rules[split]
        months, tiers = Counter(f['month'] for f in infos), Counter(f['tier'] for f in infos)
        counts = Counter(p for f in infos for p in f['player_ids'])
        if dict(months) != spec['months'] or dict(tiers) != spec['tiers']:
            raise ValueError(f'{split}: month or tier quotas violated')
        special = sum(f['high_reimu'] for f in infos)
        if special < spec['high_reimu'] or max(counts.values(), default=0) > spec['player_cap']:
            raise ValueError(f'{split}: Reimu minimum or player cap violated')
        populations[split] = set(counts)
        all_sets.update(f['set_id'] for f in infos)
        summary[split] = {'games': len(group), 'months': dict(months), 'tiers': dict(tiers),
                          'high_reimu': special, 'unique_players': len(counts), 'max_player_games': max(counts.values(), default=0)}
    if populations['train'] & populations['test'] or populations['test'] & set(prior_players):
        raise ValueError('Both-player leakage between train/test or prior collections')
    if max(all_sets.values(), default=0) > rules['set_cap']:
        raise ValueError('SET contribution cap violated')
    if len(rows) != sum(rules['train']['months'].values()) + sum(rules['test']['months'].values()):
        raise ValueError('Wrong plan size or unexpected split')
    return {'valid': True, 'splits': summary, 'max_set_games': max(all_sets.values(), default=0),
            'shared_players': [], 'test_players_seen_in_prior_collections': [], 'test_player_ids': sorted(populations['test'])}


def make_plan(pool, rules, prior_players):
    candidates = [(r, describe(r)) for r in pool]
    candidates = [(r, f) for r, f in candidates if f is not None and f['month'] in rules['train']['months']]
    last = None
    for attempt in range(12):
        try:
            seed = rules['seed'] + attempt
            test = draw(candidates, 'test', rules['test'], rules, set(prior_players), seed)
            reserved = {p for r in test for p in describe(r)['player_ids']}
            train = draw(candidates, 'train', rules['train'], rules, reserved, seed,
                         Counter(describe(r)['set_id'] for r in test))
            rows = train + test
            result = audit(rows, rules, prior_players)
            return {'created_at': base.now(), 'policy': rules, 'rows': rows, 'audit': result, 'attempt': attempt}
        except Insufficient as exc:
            last = exc
    raise Insufficient(str(last))


def month_bounds(month):
    year, value = map(int, month.split('-'))
    start = datetime(year, value, 1, tzinfo=timezone.utc)
    end = datetime(year + (value == 12), value % 12 + 1, 1, tzinfo=timezone.utc)
    return int(start.timestamp()) * 10**9, int(end.timestamp()) * 10**9


class Archive:
    def __init__(self, folder, budget):
        self.folder, self.budget = folder, budget
        # One attempt for expensive offset queries: don't replay an expensive timeout.
        self.http = base.HTTP(folder / 'metadata-requests.jsonl', timeout=120, attempts=1)
        self.prior_requests = sum(1 for line in (folder / 'metadata-requests.jsonl').open(encoding='utf-8')) if (folder / 'metadata-requests.jsonl').exists() else 0
        self.cache = base.load(folder / 'seek-cache.json', {})

    def get(self, opponent, offset, limit):
        if self.prior_requests + self.http.requests >= self.budget:
            raise RuntimeError('Historical metadata request budget exhausted')
        query = {'order': 'last', 'char1': 1, 'char2': opponent, 'from': 0, 'offset': offset, 'limit': limit}
        import json
        result = json.loads(self.http.get(base.BASE + '/replays?' + urllib.parse.urlencode(query)))
        base.save(self.folder / 'last-metadata-response.json', {'query': query, 'response': result})
        return result

    def observe(self, opponent, offset):
        key = str(opponent)
        observations = self.cache.setdefault(key, {})
        if str(offset) not in observations:
            rows = self.get(opponent, offset, 1)['replays']
            observations[str(offset)] = str(rows[0]['time']) if rows else '0'
            base.save(self.folder / 'seek-cache.json', self.cache)
        return int(observations[str(offset)])

    def seek_before(self, opponent, end):
        if self.observe(opponent, 0) < end:
            return 0
        observations = self.cache[str(opponent)]
        lower = max(int(k) for k, value in observations.items() if int(value) >= end)
        upper_candidates = [int(k) for k, value in observations.items() if int(value) < end and int(k) > lower]
        upper = min(upper_candidates) if upper_candidates else self.next_probe(observations, lower, end)
        while self.observe(opponent, upper) >= end:
            lower = upper
            upper = self.next_probe(observations, lower, end)
            if upper > 1000000:
                raise RuntimeError('Offset seek budget exhausted')
        for _ in range(30):
            if upper - lower <= 50:
                return lower
            lo_time, hi_time = self.observe(opponent, lower), self.observe(opponent, upper)
            fraction = (lo_time - end) / max(1, lo_time - hi_time)
            # Interpolate within a bracket, retaining logarithmic progress.
            middle = lower + int((upper - lower) * min(.9, max(.1, fraction)))
            if self.observe(opponent, middle) >= end:
                lower = middle
            else:
                upper = middle
        raise RuntimeError('Could not establish historical time bracket')

    @staticmethod
    def next_probe(observations, lower, end):
        """Extrapolate from actual observed dates; don't double into empty tails."""
        earlier = sorted((int(k), int(v)) for k, v in observations.items() if int(k) < lower and int(v) > 0)
        current = int(observations[str(lower)])
        step = 128
        if earlier:
            offset, stamp = earlier[-1]
            if stamp > current:
                step = int((current - end) * (lower - offset) / (stamp - current)) + 32
        return lower + max(64, min(2048, step))


def prefetch(pool, output, folder, excluded_hashes, archive):
    """Download at most six provisional candidates; never assign them a split.

    Files can later be reused by the audited plan. Unselected candidates remain
    explicitly provisional and never count toward the final 1000-game quota.
    """
    cache = base.load(folder / 'candidate-cache.json', {})
    rejected = base.load(folder / 'candidate-rejected.json', {})
    if len(cache) >= 6:
        return
    client = base.HTTP(folder / 'candidate-requests.jsonl')
    client.last_end = archive.http.last_end
    aggregate = base.load(output / 'index.json', {}).get('games', {})
    hashes = set(excluded_hashes) | {v['sha256'] for v in cache.values()}
    sets = Counter(v['set_id'] for v in cache.values())
    for key, row in pool.items():
        info = describe(row)
        if len(cache) >= 6:
            break
        if key in cache or key in rejected or not info['high_reimu'] or sets[info['set_id']] >= 2:
            continue
        path = output / (key + '.rep')
        data = path.read_bytes() if path.exists() else client.get(base.BASE + '/download_replay/' + key)
        check = base.validate(data, row)
        digest = hashlib.sha256(data).hexdigest()
        if digest in hashes:
            rejected[key] = {'status': 'duplicate', 'sha256': digest, 'time': base.now()}
            base.save(folder / 'candidate-rejected.json', rejected)
            continue
        if not path.exists():
            part = path.with_suffix('.rep.part')
            with part.open('wb') as stream:
                stream.write(data)
                stream.flush()
                __import__('os').fsync(stream.fileno())
            part.replace(path)
        record = {'id': row['id'], 'set_id': info['set_id'], 'status': 'provisional',
                  'collection_run': str(folder), 'file': str(path), 'file_url': base.BASE + '/download_replay/' + key,
                  'sha256': digest, 'bytes': len(data), 'time_ns': str(row['time']),
                  'time_utc': datetime.fromtimestamp(row['time'] // 10**9, timezone.utc).isoformat(),
                  'players': {side: base.player(row, side) for side in ('server', 'client')},
                  'sampling': {'dataset': policy()['dataset'], 'split': None, 'provisional': True, **info}, 'parser': check}
        cache[key] = record
        aggregate[key] = record
        hashes.add(digest)
        sets[info['set_id']] += 1
        base.save(folder / 'candidate-cache.json', cache)
        base.save(output / 'index.json', {'schema_version': 1, 'source': base.BASE, 'updated_at': base.now(), 'games': aggregate})
    archive.http.last_end = max(archive.http.last_end, client.last_end)


def prior_player_ids(output, indexes):
    result = set()
    for path in [output / 'index.json', *indexes]:
        value = base.load(path, {})
        items = value.get('games', value) if isinstance(value, dict) else {}
        for entry in items.values():
            if not isinstance(entry, dict):
                continue
            players = list(entry.get('players', {}).values())
            players += [entry.get(side + '_player', {}) for side in ('server', 'client')]
            result.update(str(p['id']) for p in players if p.get('id') is not None)
    return sorted(result)


def fill_window(archive, folder, output, month, opponent, depth, windows, pool, baseline, state):
    start, end = month_bounds(month)
    key = month + ':' + str(opponent)
    window = windows.get(key)
    if window and (window.get('errors', 0) >= 2 or window.get('retry_after', 0) > time.time()):
        return
    if window is None or 'offset' not in window:
        state.update(month=month, opponent=opponent, operation='seek', updated_at=base.now())
        base.save(folder / 'sampling-status.json', state)
        old = window or {}
        window = dict(old, offset=archive.seek_before(opponent, end), pages=0, done=False)
        windows[key] = window
        base.save(folder / 'windows.json', windows)
    excluded = set(baseline['ids'])
    while window['pages'] < depth and not window['done']:
        result = archive.get(opponent, window['offset'], 50)
        rows = result['replays']
        base.save(folder / f'window-{month}-{opponent}-{window["pages"]:02}.json', result)
        for row in rows:
            if type(row.get('id')) is not int:
                raise ValueError('Invalid replay ID')
            if start <= row['time'] < end and str(row['id']) not in excluded and describe(row) is not None:
                pool.setdefault(str(row['id']), row)
        window['offset'] += len(rows)
        window['pages'] += 1
        window['done'] = not rows or not result['more'] or rows[-1]['time'] < start
        base.save(folder / 'candidate-pool.json', pool)
        base.save(folder / 'windows.json', windows)
        prefetch(pool, output, folder, baseline['sha256'], archive)
        state.update(operation='collect', eligible_candidates=len(pool), month=month, opponent=opponent,
                     provisional_files=len(base.load(folder / 'candidate-cache.json', {})),
                     metadata_requests=archive.prior_requests + archive.http.requests, updated_at=base.now())
        base.save(folder / 'sampling-status.json', state)


def execute(args):
    folder, output = args.run_dir.resolve(), args.output.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    rules = policy()
    state = {'pid': __import__('os').getpid(), 'started_at': base.now(), 'phase': 'metadata', 'target': 1000}
    with base.output_lock(output):
        previous_policy = base.load(folder / 'sampling-policy.json')
        if previous_policy is not None and previous_policy != rules:
            raise ValueError('Sampling policy changed; refusing to resume under different constraints')
        base.save(folder / 'sampling-policy.json', rules)
        if not (folder / 'baseline.json').exists():
            base.save(folder / 'baseline.json', base.inventory(output, args.existing_dir, args.exclude_index))
        prior = base.load(folder / 'prior-train-player-ids.json')
        if prior is None:
            prior = prior_player_ids(output, args.exclude_index)
            base.save(folder / 'prior-train-player-ids.json', prior)
        base.save(folder / 'history-ready.json', {'pid': state['pid'], 'time': base.now(), 'policy': rules, 'baseline_ready': True,
                                                'sampler_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                                                'collector_sha256': hashlib.sha256(Path(base.__file__).read_bytes()).hexdigest()})
        baseline = base.load(folder / 'baseline.json')
        excluded = set(baseline['ids'])
        pool = base.load(folder / 'candidate-pool.json', {})
        windows = base.load(folder / 'windows.json', {})
        archive = Archive(folder, rules['metadata_request_budget'])
        base.save(folder / 'retrieval-version.json', {'version': 2, 'time': base.now(),
                  'strategy': 'bounded date extrapolation; opponent shards; recent months first; isolated window timeouts',
                  'candidate_cache_limit': 6, 'final_sampling_constraints_unchanged': True})
        try:
            if not (folder / 'plan.json').exists():
                for depth in (3, 6, 10, 15, 20):
                    for month in sorted(rules['train']['months'], reverse=True):
                        index = list(rules['train']['months']).index(month)
                        others = list(range(2, 20))
                        for opponent in (0, others[index % len(others)], others[(index + 7) % len(others)]):
                            key = month + ':' + str(opponent)
                            try:
                                fill_window(archive, folder, output, month, opponent, depth, windows, pool, baseline, state)
                            except (TimeoutError, ConnectionError, urllib.error.URLError, http.client.IncompleteRead) as exc:
                                if isinstance(exc, urllib.error.HTTPError):
                                    raise
                                window = windows.setdefault(key, {})
                                window.update(errors=window.get('errors', 0) + 1, error=repr(exc), retry_after=time.time() + 60)
                                base.save(folder / 'windows.json', windows)
                                state.update(operation='window_deferred', month=month, opponent=opponent,
                                             last_window_error=repr(exc), updated_at=base.now())
                                base.save(folder / 'sampling-status.json', state)
                                continue
                    state.update(operation='plan', depth=depth, updated_at=base.now())
                    base.save(folder / 'sampling-status.json', state)
                    try:
                        plan = make_plan(pool.values(), rules, prior)
                        base.save(folder / 'plan.json', plan)
                        break
                    except Insufficient as exc:
                        base.save(folder / 'shortfall.json', {'time': base.now(), 'depth': depth, 'eligible_candidates': len(pool), 'reason': str(exc)})
                else:
                    raise Insufficient('Candidate budget exhausted; quotas NOT relaxed; see shortfall.json')
            plan = base.load(folder / 'plan.json')
            base.save(folder / 'pre-download-audit.json', audit(plan['rows'], rules, prior))
        except BaseException as exc:
            state.update(phase='stopped', reason=repr(exc), updated_at=base.now())
            base.save(folder / 'sampling-status.json', state)
            raise
    # Reuse the tested collector and original REP decoder; no second downloader.
    state.update(phase='download', updated_at=base.now())
    base.save(folder / 'sampling-status.json', state)
    args.count, args.character, args.opponent, args.interval = 1000, 1, -1, 2
    args.plan_file = folder / 'plan.json'
    try:
        result = base.run(args)
        index = base.load(folder / 'index.json')['games']
        accepted = [r for r in plan['rows'] if index.get(str(r['id']), {}).get('status') == 'ok']
        final_audit = audit(accepted, rules, prior)
        base.save(folder / 'dataset-audit.json', final_audit)
        base.save(folder / 'splits.json', {split: [r['id'] for r in accepted if r['_sampling']['split'] == split] for split in ('train', 'test')})
        state.update(phase='complete', finished_at=base.now(), download=result)
    except BaseException as exc:
        state.update(phase='stopped', reason=repr(exc), updated_at=base.now())
        raise
    finally:
        base.save(folder / 'sampling-status.json', state)
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--existing-dir', type=Path, action='append', default=[])
    parser.add_argument('--exclude-index', type=Path, action='append', default=[])
    args = parser.parse_args()
    print(execute(args), flush=True)


if __name__ == '__main__':
    main()
