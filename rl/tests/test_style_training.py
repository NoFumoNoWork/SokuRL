from types import SimpleNamespace

import numpy as np
import pytest

from soku_rl.rl.style_opponents import style_package
from soku_rl.rl.style_training import StyleStarts, StyleSchedule, phase_budget


class Raw:
    def __init__(self):
        self.records = []
        self.episode_context = {}
        self.actors = {}

    def _reset_slots(self, seeds):
        for slot, seed in seeds.items():
            index = int(np.argmax(self.probabilities))
            assert np.count_nonzero(self.probabilities) == 1
            self.records.append((slot, index, self.player, seed))
            self.actors[slot] = self.opponents[index].spawn(seed)
            self.episode_context[slot] = dict(player=self.player, opponent=self.opponents[index].name)


def test_six_lanes_have_unique_policies_and_alternating_seats():
    raw = Raw()
    # No native game/source script execution required for the original policy.
    from unittest.mock import patch
    class Original:
        name = 'original-source-opponent'
        def __init__(self, scripts, name): pass
        def spawn(self, seed): return SimpleNamespace(seed=seed)
    with patch('soku_rl.rl.style_training.OriginalGodPolicy', Original):
        starts = StyleStarts(raw, style_package())
    starts.reset(dict(enumerate(range(100, 106))))
    actors = list(raw.actors.values())
    starts.reset(dict(enumerate(range(200, 206))))
    assert len({p.name for p in raw.opponents}) == 6
    assert [(r[1], r[2]) for r in raw.records[:6]] == [(i, i % 2) for i in range(6)]
    assert [(r[1], r[2]) for r in raw.records[6:]] == [(i, 1-i % 2) for i in range(6)]
    assert all(a is not raw.actors[i] for i, a in enumerate(actors))
    assert list(starts.counts.values()) == [2] * 6
    assert raw.episode_context[3]['style_round'] == 2
    assert starts.snapshot()['current'][4] == 'style:air_ground'


def test_style_summary_uses_actual_actor_without_inventing_native_results():
    raw = SimpleNamespace(actors={2:SimpleNamespace(report=lambda:dict(profile='feint',seed=7,
        frames=12,phase_frames={'feint_stop':12},attack_key_frames=0,d_key_frames=0,
        key_delay=0,data_delay=0,transitions=[{'frame':0}]))})
    info = dict(training_context={})
    assert StyleSchedule(raw).observe({'style_lane':2}, info) == {}
    summary = info['training_context']['opponent_style_summary']
    assert summary['frames'] == 12 and 'transitions' not in summary
    assert 'hits' not in summary


@pytest.mark.parametrize('remaining', [1,2,5,6,7,10,95,100])
def test_parallel_completion_cannot_exceed_budget(remaining):
    lanes, quota = phase_budget(remaining)
    assert quota >= 1 and quota + lanes - 1 == remaining


def test_nonpositive_budget_rejected():
    with pytest.raises(ValueError): phase_budget(0)
