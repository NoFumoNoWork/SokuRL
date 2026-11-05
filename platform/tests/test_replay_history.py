"""Historical quota planning and leakage checks; no service requests."""
from collections import Counter
from copy import deepcopy
from pathlib import Path
import tempfile
import argparse
import hashlib
import unittest
from unittest.mock import patch

from sokurl_platform import replay_history as history
from sokurl_platform.replay_format import Replay, ReplayMatch, ReplayPlayer


def candidates():
    rows = []
    key = 1
    for month in history.policy()['train']['months']:
        start, _ = history.month_bounds(month)
        for tier in ('diamond', 'platinum', 'gold'):
            for _ in range(40):
                row = {'id': key, 'setId': key, 'time': start + 86400 * 10**9,
                       'serverCharacter': 1, 'clientCharacter': 0,
                       'serverUserId': key * 2, 'clientUserId': key * 2 + 1,
                       'serverUserLeague': tier, 'clientUserLeague': tier,
                       'serverUserOldElo': 1800, 'clientUserOldElo': 1800, 'unranked': False}
                rows.append(row)
                key += 1
    return rows


class HistoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rules = history.policy()
        cls.plan = history.make_plan(candidates(), cls.rules, [])

    def test_exact_1000_month_tier_quotas_and_disjoint_players(self):
        audit = history.audit(self.plan['rows'], self.rules, [])
        self.assertTrue(audit['valid'])
        self.assertEqual(audit['splits']['train']['games'], 800)
        self.assertEqual(audit['splits']['test']['games'], 200)
        self.assertEqual(len(audit['splits']['train']['months']), 16)
        tiers = Counter()
        for split in audit['splits'].values():
            tiers.update(split['tiers'])
        self.assertEqual(dict(tiers), {'diamond': 500, 'platinum': 350, 'gold': 150})
        self.assertGreaterEqual(sum(v['high_reimu'] for v in audit['splits'].values()), 300)

    def test_audit_rejects_opponent_leakage_prior_players_and_set_caps(self):
        rows = deepcopy(self.plan['rows'])
        test = next(r for r in rows if r['_sampling']['split'] == 'test')
        rows[0]['clientUserId'] = test['serverUserId']
        with self.assertRaises(ValueError):
            history.audit(rows, self.rules, [])
        with self.assertRaises(ValueError):
            history.audit(self.plan['rows'], self.rules, [str(test['serverUserId'])])
        rows = deepcopy(self.plan['rows'])
        for row in rows[:3]:
            row['setId'] = rows[0]['setId']
        with self.assertRaises(ValueError):
            history.audit(rows, self.rules, [])
        rows = deepcopy(self.plan['rows'])
        for row in rows[:21]:
            row['serverUserId'] = 9999999
        with self.assertRaises(ValueError):
            history.audit(rows, self.rules, [])

    def test_shortfall_does_not_relax_rules_and_unknown_grades_are_rejected(self):
        with self.assertRaises(history.Insufficient):
            history.make_plan(candidates()[:20], self.rules, [])
        row = candidates()[0]
        row['serverHidden'] = True
        self.assertIsNone(history.describe(row))
        row['serverHidden'] = False
        row['serverUserOldElo'] = 0
        self.assertIsNone(history.describe(row))
        row['serverUserOldElo'] = 1800
        row['clientUserLeague'] = 'bronze'
        self.assertEqual(history.describe(row)['tier'], 'diamond')
        self.assertFalse(history.describe(row)['high_reimu'])

    def test_seek_uses_known_offset_and_limit_then_local_time_filter(self):
        with tempfile.TemporaryDirectory() as temporary:
            archive = history.Archive(Path(temporary), 100)
            calls = []
            def get(opponent, offset, limit):
                calls.append((opponent, offset, limit))
                return {'replays': [{'time': 20000 - offset}] if offset < 20000 else [], 'more': True}
            with patch.object(archive, 'get', side_effect=get):
                offset = archive.seek_before(0, 18500)
            self.assertLessEqual(offset, 1500)
            self.assertLessEqual(1500 - offset, 50)
            self.assertTrue(all(limit == 1 for _, _, limit in calls))

    def test_probe_does_not_double_past_last_observed_archive_date(self):
        observations = {'0': str(1792142620701280497), '10000': str(1743929470675614230), '20000': str(1684428062948804857)}
        _, end = history.month_bounds('2023-01')
        next_offset = history.Archive.next_probe(observations, 20000, end)
        self.assertGreater(next_offset, 20000)
        self.assertLessEqual(next_offset, 22048)

    def test_prefetch_is_provisional_reuses_files_and_skips_duplicate_content(self):
        def payload(seed):
            players = tuple(ReplayPlayer(c, 0, (), side, 0, 0) for side, c in enumerate((1, 0)))
            return Replay(0xD2, b'\0' * 7 + b'\1\0\0', (ReplayMatch(players, 0, 0, 0, seed, (0, 1)),)).encode()
        with tempfile.TemporaryDirectory() as temporary:
            folder, output = Path(temporary) / 'run', Path(temporary) / 'rep'
            folder.mkdir()
            output.mkdir()
            pool = {str(r['id']): r for r in candidates()[:3]}
            archive = argparse.Namespace(http=argparse.Namespace(last_end=0))
            excluded = [hashlib.sha256(payload(1)).hexdigest()]
            with patch.object(history.base.HTTP, 'get', side_effect=lambda url: payload(int(url.rsplit('/', 1)[1]))):
                history.prefetch(pool, output, folder, excluded, archive)
            cache = history.base.load(folder / 'candidate-cache.json')
            self.assertEqual(len(cache), 2)
            self.assertEqual(len(list(output.glob('*.rep'))), 2)
            self.assertTrue(all(r['status'] == 'provisional' and r['sampling']['split'] is None for r in cache.values()))
            with patch.object(history.base.HTTP, 'get', side_effect=AssertionError('No repeated prefetch')):
                history.prefetch(pool, output, folder, excluded, archive)


if __name__ == '__main__':
    unittest.main()
