"""Collect new SokuReplay games serially, with resumable JSON indexes.

Example: python platform/tools/collect_sokureplays.py --count 1000
  --output third_party/SokuReplay --run-dir platform/reports/replay-1000
  --existing-dir third_party/sokureplays --exclude-index previous/index.json

The quota counts new unique IDs AND SHA-256 contents, excluding pre-run files.
HTTP Range is not used. Ratings are site-provided proxies, not verified skill.
"""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import http.client
import json
import os
from pathlib import Path
import time
import urllib.error
import urllib.parse
import urllib.request

from .replay_format import Replay

BASE = 'https://sokureplaysback.delthas.fr'
CHARACTERS = ('reimu', 'marisa', 'sakuya', 'alice', 'patchouli', 'youmu',
              'remilia', 'yuyuko', 'yukari', 'suika', 'reisen', 'aya',
              'komachi', 'iku', 'tenshi', 'sanae', 'cirno', 'meiling', 'utsuho', 'suwako')


def now():
    return datetime.now(timezone.utc).isoformat()


def save(path, value):
    part = path.with_suffix(path.suffix + '.tmp')
    with part.open('w', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(part, path)


def load(path, default=None):
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else default


@contextmanager
def output_lock(output):
    """OS lock is released on crash; the lock file may safely persist."""
    with (output / '.collector.lock').open('a+b') as stream:
        stream.seek(0, 2)
        if stream.tell() == 0:
            stream.write(b'0')
            stream.flush()
        stream.seek(0)
        if os.name == 'nt':
            import msvcrt
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == 'nt':
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


class Throttled(RuntimeError):
    pass


class HTTP:
    def __init__(self, log, interval=2, timeout=30, attempts=3):
        self.log = log
        self.interval = max(2, interval)
        self.last_end = 0
        self.requests = 0
        self.timeout = timeout
        self.attempts = attempts

    def get(self, url):
        for attempt in range(self.attempts):
            time.sleep(max(0, self.interval - (time.monotonic() - self.last_end)))
            event = {'time': now(), 'url': url, 'attempt': attempt + 1}
            self.requests += 1
            start = time.monotonic()
            try:
                request = urllib.request.Request(url, headers={'User-Agent': 'SokuRL-ReplayCollector/1.0 (serial; 2s minimum idle)'})
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    data = response.read(8 * 1024 * 1024 + 1)
                    event.update(status=response.status, bytes=len(data), headers=dict(response.headers))
                    if response.status != 200 or len(data) > 8 * 1024 * 1024:
                        raise ValueError('Unexpected response status or body exceeds 8 MiB')
                    return data
            except urllib.error.HTTPError as exc:
                event.update(status=exc.code, error=str(exc), retry_after=exc.headers.get('Retry-After'))
                if exc.code in (429, 503):
                    raise Throttled(f'HTTP {exc.code}; stopped; Retry-After={exc.headers.get("Retry-After")}') from exc
                if exc.code not in (500, 502, 504) or attempt + 1 == self.attempts:
                    raise
            except (urllib.error.URLError, TimeoutError, ConnectionError, http.client.IncompleteRead) as exc:
                event['error'] = repr(exc)
                if attempt + 1 == self.attempts:
                    raise
            finally:
                self.last_end = time.monotonic()
                event['seconds'] = self.last_end - start
                with self.log.open('a', encoding='utf-8') as stream:
                    stream.write(json.dumps(event, ensure_ascii=True) + '\n')
            time.sleep(2 ** (attempt + 2))


def collect_ids(value):
    if isinstance(value, dict):
        if type(value.get('id')) is int:
            yield str(value['id'])
        for key, child in value.items():
            # Player IDs are not replay IDs.
            if key not in ('players', 'server_player', 'client_player') and not key.endswith('player'):
                yield from collect_ids(child)
    elif isinstance(value, list):
        for child in value:
            yield from collect_ids(child)


def inventory(output, existing_dirs, exclude_indexes):
    ids, hashes = set(), set()
    roots = {output.resolve(), *(p.resolve() for p in existing_dirs)}
    for root in roots:
        if not root.is_dir():
            raise ValueError(f'Existing asset directory not found: {root}')
        for path in root.rglob('*.rep'):
            if path.stem.isdecimal():
                ids.add(str(int(path.stem)))
            hashes.add(hashlib.sha256(path.read_bytes()).hexdigest())
    for path in exclude_indexes:
        if not path.is_file():
            raise ValueError(f'Exclusion index not found: {path}')
        ids.update(collect_ids(load(path)))
    return {'ids': sorted(ids), 'sha256': sorted(hashes), 'created_at': now(),
            'asset_roots': [str(p) for p in roots], 'indexes': [str(p.resolve()) for p in exclude_indexes]}


def player(row, side):
    hidden = {key: row.get(side + key) for key in ('Hidden', 'RankingHidden', 'UserHidden', 'ReplayHidden', 'Inactive')}
    masked = any(hidden[key] for key in ('RankingHidden', 'UserHidden', 'ReplayHidden'))
    rating_visible = not masked and not hidden['Hidden']
    pre = row.get(side + 'UserOldElo')
    return {
        'character_id': row[side + 'Character'], 'character': CHARACTERS[row[side + 'Character']],
        'id': None if masked else row.get(side + 'UserId'),
        'nickname': None if masked else row.get(side + 'UserNick'),
        'league': row.get(side + 'UserLeague') if rating_visible else None,
        'global_league': row.get(side + 'UserGlobalLeague') if rating_visible else None,
        'elo': row.get(side + 'UserElo') if rating_visible else None,
        'elo_before': pre if rating_visible else None,
        'elo_after': row.get(side + 'UserNewElo') if rating_visible else None,
        'ranking': row.get(side + 'UserRanking') if rating_visible else None,
        'character_ranking': row.get(side + 'UserCharRanking') if rating_visible else None,
        'rating_label_usable': bool(rating_visible and not row.get('unranked') and isinstance(pre, (int, float)) and pre > 0),
        'rating_source': 'sokureplays API; league/ranking historical timing unverified',
        'site_flags': hidden,
    }


def validate(data, row):
    replay = Replay.decode(data)
    if replay.encode() != data:
        raise ValueError('Replay roundtrip mismatch')
    expected = [row['serverCharacter'], row['clientCharacter']]
    if any([p.character for p in match.players] != expected or not match.input_words for match in replay.matches):
        raise ValueError('Replay characters differ from metadata or input stream is empty')
    return {'version': replay.version, 'matches': len(replay.matches), 'roundtrip': True,
            'input_counts': [len(m.input_words) for m in replay.matches]}


def run(args):
    output, folder = args.output.resolve(), args.run_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    folder.mkdir(parents=True, exist_ok=True)
    with output_lock(output):
        http = HTTP(folder / 'requests.jsonl', args.interval)
        config = {'count': args.count, 'character': args.character, 'opponent': args.opponent,
                  'output': str(output), 'interval': max(2, args.interval)}
        plan_file = getattr(args, 'plan_file', None)
        if plan_file:
            config['plan_file'] = str(plan_file.resolve())
        previous = load(folder / 'config.json')
        if previous is not None and previous != config:
            raise ValueError('Existing run configuration differs; use a new run directory')
        save(folder / 'config.json', config)
        baseline = load(folder / 'baseline.json')
        if baseline is None:
            baseline = inventory(output, args.existing_dir, args.exclude_index)
            save(folder / 'baseline.json', baseline)
        excluded_ids, excluded_hashes = set(baseline['ids']), set(baseline['sha256'])
        selection = load(folder / 'selection.json', {'offset': 0, 'rows': {}, 'more': True, 'anchor_ns': str(time.time_ns()), 'pages': 0})
        if plan_file and not (folder / 'selection.json').exists():
            plan = load(plan_file)
            if len(plan['rows']) != args.count:
                raise ValueError('Plan size must match download quota')
            selection.update(rows={str(row['id']): row for row in plan['rows']}, more=False)
            save(folder / 'selection.json', selection)
        entries = load(folder / 'index.json', {}).get('games', {})
        aggregate = load(output / 'index.json', {}).get('games', {})
        status = {'pid': os.getpid(), 'started_at': now(), 'state': 'running', 'target_new_games': args.count,
                  'output': str(output), 'excluded_ids': len(excluded_ids), 'excluded_hashes': len(excluded_hashes)}

        def checkpoint():
            good = [v for v in entries.values() if v['status'] == 'ok']
            status.update(updated_at=now(), completed_new_games=len(good), session_http_requests=http.requests,
                          selected_ids=len(selection['rows']), listing_pages=selection['pages'],
                          duplicate_contents=sum(v['status'] == 'duplicate' for v in entries.values()))
            save(folder / 'index.json', {'schema_version': 1, 'source': BASE, 'config': config,
                                        'updated_at': now(), 'games': entries})
            aggregate.update({key: entry for key, entry in entries.items() if entry['status'] == 'ok'})
            save(output / 'index.json', {'schema_version': 1, 'source': BASE, 'updated_at': now(), 'games': aggregate})
            save(folder / 'status.json', status)
            return len(good)

        # Revalidate completed files on restart; never credit absent/damaged files.
        for key, entry in list(entries.items()):
            if entry['status'] == 'ok':
                path = Path(entry['file'])
                if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != entry['sha256']:
                    entries.pop(key)
        completed = checkpoint()
        save(folder / 'ready.json', {'pid': os.getpid(), 'time': now(), 'config': config, 'baseline_ready': True,
                                    'collector_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
        hashes = excluded_hashes | {v['sha256'] for v in entries.values() if v['status'] in ('ok', 'duplicate')}
        errors = 0
        try:
            while completed < args.count:
                pending = [key for key in selection['rows'] if key not in entries and key not in excluded_ids]
                needed = args.count - completed
                # Freeze a bounded candidate list before download, refill only if needed.
                if len(pending) < needed and selection['more']:
                    if selection['pages'] >= 500:
                        raise RuntimeError('Listing budget exhausted (500 pages)')
                    query = {'order': 'last', 'char1': args.character, 'char2': args.opponent, 'from': 0,
                             'offset': selection['offset'], 'limit': 20}
                    url = BASE + '/replays?' + urllib.parse.urlencode(query)
                    result = json.loads(http.get(url))
                    save(folder / f'page-{selection["pages"]:04}.json', {'url': url, 'time': now(), 'response': result})
                    rows = result['replays']
                    for row in rows:
                        if type(row.get('id')) is not int or row['id'] < 0:
                            raise ValueError('Invalid replay ID in API response')
                        chars = [row['serverCharacter'], row['clientCharacter']]
                        if args.character not in chars or (args.opponent >= 0 and sorted(chars) != sorted([args.character, args.opponent])):
                            raise ValueError('API returned a game outside character filter')
                        key = str(row['id'])
                        if key not in excluded_ids and row['time'] <= int(selection['anchor_ns']):
                            selection['rows'].setdefault(key, row)
                    selection['offset'] += len(rows)
                    selection['pages'] += 1
                    selection['more'] = bool(rows and result['more'])
                    save(folder / 'selection.json', selection)
                    checkpoint()
                    continue
                if not pending:
                    raise RuntimeError('No more eligible new games before requested quota')
                key = pending[0]
                row = selection['rows'][key]
                url = BASE + '/download_replay/' + key
                path = output / (key + '.rep')
                try:
                    # A crash after file rename but before index commit is recoverable locally.
                    data = path.read_bytes() if path.exists() else http.get(url)
                    check = validate(data, row)
                    digest = hashlib.sha256(data).hexdigest()
                    if digest in hashes:
                        entries[key] = {'id': row['id'], 'status': 'duplicate', 'sha256': digest, 'file_url': url}
                    else:
                        if not path.exists():
                            part = path.with_suffix('.rep.part')
                            with part.open('wb') as stream:
                                stream.write(data)
                                stream.flush()
                                os.fsync(stream.fileno())
                            os.replace(part, path)
                        entries[key] = {'id': row['id'], 'set_id': str(row['setId']) if row.get('setId') is not None else None, 'status': 'ok',
                                        'collection_run': str(folder),
                                        'time_ns': str(row['time']), 'time_utc': datetime.fromtimestamp(row['time'] // 10**9, timezone.utc).isoformat(),
                                        'players': {'server': player(row, 'server'), 'client': player(row, 'client')},
                                        'unranked': row.get('unranked'), 'mountain_vapor_bug': row.get('mountainVaporBug'),
                                        'file': str(path), 'file_url': url, 'sha256': digest, 'bytes': len(data),
                                        'downloaded_at': now(), 'parser': check}
                        if '_sampling' in row:
                            entries[key]['sampling'] = row['_sampling']
                        hashes.add(digest)
                    errors = 0
                except Throttled:
                    raise
                except Exception as exc:
                    errors += 1
                    entries[key] = {'id': row['id'], 'status': 'failed', 'error': repr(exc), 'file_url': url}
                    checkpoint()
                    if errors >= 3:
                        raise RuntimeError('Stopped after three consecutive game failures') from exc
                completed = checkpoint()
                print(json.dumps({'completed_new_games': completed, 'target': args.count, 'last_id': key}), flush=True)
            status['state'] = 'complete'
        except BaseException as exc:
            status.update(state='stopped', reason=repr(exc))
            checkpoint()
            raise
        finally:
            status['finished_at'] = now()
            checkpoint()
        return status


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--count', type=int, default=1000)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--existing-dir', type=Path, action='append', default=[])
    parser.add_argument('--exclude-index', type=Path, action='append', default=[])
    parser.add_argument('--character', type=int, choices=range(20), default=1)
    parser.add_argument('--opponent', type=int, choices=range(-1, 20), default=-1)
    parser.add_argument('--interval', type=float, default=2)
    parser.add_argument('--plan-file', type=Path, help='Frozen rows with optional _sampling split labels; no list API requests')
    args = parser.parse_args()
    if not 1 <= args.count <= 10000 or args.interval < 2:
        parser.error('count must be 1..10000 and interval must be at least 2 seconds')
    print(json.dumps(run(args), ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
