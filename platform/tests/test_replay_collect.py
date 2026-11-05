"""Collector quota/dedup/restart and HTTP failure controls, without network."""
import argparse
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import urllib.error

from sokurl_platform import replay_collect as collector
from sokurl_platform.replay_format import Replay, ReplayMatch, ReplayPlayer


def replay(seed):
    players = tuple(ReplayPlayer(c, 0, (), side, 0, 0) for side, c in enumerate((1, 5)))
    header = b'\0' * 7 + b'\1\0\0'
    return Replay(0xD2, header, (ReplayMatch(players, 0, 0, 0, seed, (0, 1, 0)),)).encode()


def row(key):
    return {'id': key, 'setId': 20, 'time': 1000000000000000000, 'serverCharacter': 1, 'clientCharacter': 5,
            'serverUserId': 9001, 'serverUserNick': 'test', 'serverUserLeague': 'gold', 'serverUserOldElo': 1500,
            'clientRankingHidden': True, 'clientUserLeague': 'diamond', 'unranked': False}


class CollectorTests(unittest.TestCase):
    def test_new_quota_excludes_old_ids_hashes_and_resumes_without_network(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            old = root / 'old'
            old.mkdir()
            (old / '101.rep').write_bytes(replay(1))
            args = argparse.Namespace(output=root / 'output', run_dir=root / 'run', count=2, character=1,
                                      opponent=-1, interval=2, existing_dir=[old], exclude_index=[])
            called = []
            def get(url):
                called.append(url)
                if '/replays?' in url:
                    return json.dumps({'replays': [row(i) for i in range(101, 106)], 'more': False}).encode()
                key = int(url.rsplit('/', 1)[1])
                return replay({102: 1, 103: 2, 104: 2, 105: 3}[key])
            with patch.object(collector.HTTP, 'get', side_effect=get), redirect_stdout(io.StringIO()):
                result = collector.run(args)
            self.assertEqual(result['completed_new_games'], 2)
            self.assertEqual(result['state'], 'complete')
            games = collector.load(args.run_dir / 'index.json')['games']
            self.assertEqual({key for key, value in games.items() if value['status'] == 'ok'}, {'103', '105'})
            self.assertEqual(games['102']['status'], 'duplicate')
            self.assertEqual(games['104']['status'], 'duplicate')
            self.assertFalse(any(url.endswith('/101') for url in called))
            self.assertEqual(len(list(args.output.glob('*.rep'))), 2)
            aggregate = collector.load(args.output / 'index.json')['games']
            self.assertEqual(set(aggregate), {'103', '105'})
            self.assertEqual(aggregate['103']['players']['server']['league'], 'gold')
            self.assertTrue(aggregate['103']['players']['server']['rating_label_usable'])
            self.assertIsNone(aggregate['103']['players']['client']['league'])
            self.assertIsInstance(aggregate['103']['time_ns'], str)
            with patch.object(collector.HTTP, 'get', side_effect=AssertionError('Resume must not use network')), redirect_stdout(io.StringIO()):
                self.assertEqual(collector.run(args)['completed_new_games'], 2)

    def test_exclusion_indexes_do_not_treat_player_ids_as_game_ids(self):
        value = {'games': {'50': {'id': 50, 'players': {'server': {'id': 9001}}}}}
        self.assertEqual(set(collector.collect_ids(value)), {'50'})

    def test_http_stops_on_throttling_and_has_bounded_network_retries(self):
        with tempfile.TemporaryDirectory() as temporary:
            client = collector.HTTP(Path(temporary) / 'requests.jsonl')
            with patch.object(collector.time, 'sleep'), patch.object(collector.urllib.request, 'urlopen',
                    side_effect=urllib.error.URLError('injected outage')) as opener:
                with self.assertRaises(urllib.error.URLError):
                    client.get('https://offline.invalid')
                self.assertEqual(opener.call_count, 3)
            for status in (429, 503):
                with patch.object(collector.time, 'sleep'), patch.object(collector.urllib.request, 'urlopen',
                        side_effect=urllib.error.HTTPError('https://offline.invalid', status, 'stop', {'Retry-After': '60'}, None)) as opener:
                    with self.assertRaises(collector.Throttled):
                        client.get('https://offline.invalid')
                    self.assertEqual(opener.call_count, 1)


if __name__ == '__main__':
    unittest.main()
