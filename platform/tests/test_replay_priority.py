"""Priority and diversity tests without metadata or download requests."""
from copy import deepcopy
import unittest

from sokurl_platform import replay_priority as sampler
from sokurl_platform.replay_history import describe


def row(key, opponent=0, tier='diamond', player_id=None, set_id=None):
    return {'id': key, 'setId': set_id or key, 'time': 1790000000000000000,
            'serverCharacter': 1, 'clientCharacter': opponent,
            'serverUserId': player_id or 100000 + key, 'clientUserId': 200000 + key,
            'serverUserLeague': tier, 'clientUserLeague': 'platinum',
            'serverUserOldElo': 1800, 'clientUserOldElo': 1700, 'unranked': False}


class PriorityTests(unittest.TestCase):
    def test_reimu_matchup_precedes_non_reimu_high_tier(self):
        rows = [row(1, tier='gold'), row(2), row(3, opponent=5), row(4, tier='platinum')]
        selected = sampler.select([(r, describe(r)) for r in rows], 3, 20, set(), {}, 42)
        ids = [r['id'] for r, _ in selected]
        self.assertEqual(set(ids), {1, 2, 4})
        self.assertEqual(ids[-1], 1)

    def test_spreads_marisa_players_and_enforces_both_player_and_set_caps(self):
        rows = [row(i, player_id=10) for i in range(1, 11)] + [row(i, player_id=i) for i in range(11, 15)]
        selected = sampler.select([(r, describe(r)) for r in rows], 5, 20, set(), {}, 42)
        self.assertEqual(len({sampler.focal(f) for _, f in selected}), 5)
        rows = [row(i, set_id=5) for i in range(1, 8)]
        self.assertEqual(len(sampler.select([(r, describe(r)) for r in rows], 7, 20, set(), {}, 42)), 2)
        rows = [row(i, player_id=10) for i in range(1, 8)]
        self.assertEqual(len(sampler.select([(r, describe(r)) for r in rows], 7, 3, set(), {}, 42)), 3)

    def test_final_audit_preserves_holdout_and_rejects_set_leakage(self):
        rows = [dict(row(i), _sampling={'split': 'train' if i <= 800 else 'test'}) for i in range(1, 1001)]
        settings = {'train_count': 800, 'test_count': 200, 'train_cap': 20, 'test_cap': 10}
        self.assertTrue(sampler.audit(rows, [], settings)['valid'])
        with self.assertRaises(ValueError):
            sampler.audit(rows, [str(rows[-1]['serverUserId'])], settings)
        bad = deepcopy(rows)
        bad[0]['clientUserId'] = rows[-1]['serverUserId']
        with self.assertRaises(ValueError):
            sampler.audit(bad, [], settings)
        bad = deepcopy(rows)
        for r in bad[:3]:
            r['setId'] = 1
        with self.assertRaises(ValueError):
            sampler.audit(bad, [], settings)


if __name__ == '__main__':
    unittest.main()
