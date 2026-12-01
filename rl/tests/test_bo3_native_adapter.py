"""Offline snapshots only. One recorded r4 transition; continuations synthetic."""
from copy import deepcopy

import pytest

from sokurl_platform.bridge_shared import RawFrameState
from sokurl_platform.human_session import HumanMatchSnapshot
from soku_rl.rl.bo3_contract import BO3Config, ContinuityError
from soku_rl.rl.bo3_native_adapter import NativeBO3Adapter


def facts(frame=0, *, native_round=0, scores=(0, 0), hp=(10000, 10000),
          phase='battle', match=1, scene=5):
    status = HumanMatchSnapshot(scene, phase, match, native_round, scores, 0, 0, frame, False)
    raw = RawFrameState()
    raw.segmentId, raw.frameId, raw.sceneId, raw.roundId = match, frame, scene, native_round
    raw.battleMode = 3
    raw.p1.hp, raw.p2.hp = hp
    return status, raw


def test_recorded_r4_score_round_and_zero_hp_then_synthetic_refill():
    # Source: P:/SokuRL/runs/bo3-lfo-preparation-20261111/native-seat0-r4/report.json
    # Report contains frame321/round1/score[0,1]/HP[0,10000], but not full wire
    # snapshots. Transport identity below is synthetic; this is not an E2E replay.
    adapter = NativeBO3Adapter(0, BO3Config(round_limit_frames=320))
    adapter.observe(*facts())
    assert adapter.observe(*facts(320)).request_forfeit
    step = adapter.observe(*facts(321, native_round=1, scores=(0, 1), hp=(0, 10000)),
                           synthetic_hp_zero=True)
    assert step.events == ('round_finished',) and step.phase == 'between_rounds'
    assert not step.terminated and step.damage_dealt == step.damage_taken == 0
    assert adapter.accounting.last.round == 1 and adapter.accounting.round_start == 0
    # The real r4 stalled. All subsequent refill/timeouts here are synthetic.
    step = adapter.observe(*facts(5000, native_round=1, scores=(0, 1), hp=(0, 10000)))
    assert not step.events and not step.request_forfeit
    step = adapter.observe(*facts(5100, native_round=1, scores=(0, 1)))
    assert step.events == ('round_started',) and step.damage_dealt == step.damage_taken == 0
    assert adapter.accounting.round_start == 5100
    assert not adapter.observe(*facts(5100, native_round=1, scores=(0, 1))).events
    assert not adapter.observe(*facts(5419, native_round=1, scores=(0, 1))).request_forfeit
    assert adapter.observe(*facts(5420, native_round=1, scores=(0, 1))).request_forfeit
    final = adapter.observe(*facts(5421, native_round=2, scores=(0, 2), hp=(0, 10000),
                                   phase='postmatch'), synthetic_hp_zero=True)
    assert final.terminated and final.match_winner == 1
    assert final.damage_dealt == final.damage_taken == 0


@pytest.mark.parametrize('seat', [0, 1])
def test_simultaneous_natural_ko_score_round_then_refill(seat):
    adapter = NativeBO3Adapter(seat)
    adapter.observe(*facts())
    hp = [10000, 10000]; hp[1-seat] = 0
    scores = [0, 0]; scores[seat] = 1
    step = adapter.observe(*facts(100, native_round=1, scores=tuple(scores), hp=tuple(hp)))
    assert step.events == ('awaiting_native_score', 'round_finished')
    assert step.damage_dealt == 10000 and step.damage_taken == 0
    assert not step.terminated
    assert adapter.observe(*facts(200, native_round=1, scores=tuple(scores))).events == ('round_started',)


def test_hp_refill_without_native_round_advance_is_not_start():
    adapter = NativeBO3Adapter(0)
    adapter.observe(*facts())
    adapter.observe(*facts(10, scores=(1, 0), hp=(10000, 0)))
    assert not adapter.observe(*facts(20, scores=(1, 0))).events
    assert adapter.accounting.round_start == 0


@pytest.mark.parametrize('field', ['segmentId', 'frameId', 'sceneId', 'roundId'])
def test_mixed_snapshots_fail_transactionally(field):
    adapter = NativeBO3Adapter(0)
    adapter.observe(*facts())
    before = deepcopy(adapter.accounting.__dict__)
    status, raw = facts(1)
    setattr(raw, field, getattr(raw, field)+1)
    with pytest.raises(ContinuityError, match='aligned'):
        adapter.observe(status, raw)
    assert adapter.accounting.__dict__ == before


@pytest.mark.parametrize('bad', [dict(native_round=1), dict(native_round=2),
    dict(phase='postmatch'), dict(phase='postmatch', scores=(2, 0)),
    dict(native_round=1, scores=(1, 0))])
def test_unproven_transitions_do_not_commit(bad):
    adapter = NativeBO3Adapter(0)
    adapter.observe(*facts())
    before = deepcopy(adapter.accounting.__dict__)
    with pytest.raises(ContinuityError):
        adapter.observe(*facts(1, **bad))
    assert adapter.accounting.__dict__ == before


def test_raw_round_not_replaced_and_lifecycle_faults_not_losses():
    adapter = NativeBO3Adapter(0)
    with pytest.raises(ContinuityError, match='round zero'):
        adapter.observe(*facts(native_round=3))
    adapter.observe(*facts())
    step = adapter.observe(*facts(5, phase='menu', scene=3))
    assert step.truncated and not step.terminated and step.match_winner is None


def test_synthetic_opponent_forfeit_not_mislabelled_as_combat_win():
    adapter = NativeBO3Adapter(0)
    adapter.observe(*facts())
    with pytest.raises(ContinuityError, match='requires a pending curriculum forfeit'):
        adapter.observe(*facts(10, native_round=1, scores=(1, 0), hp=(10000, 0)),
                        synthetic_hp_zero=True)


def test_wrong_mode_and_transport_types_rejected():
    adapter = NativeBO3Adapter(0)
    status, raw = facts(); raw.battleMode = 2
    with pytest.raises(ContinuityError, match='VSPLAYER'):
        adapter.observe(status, raw)
    with pytest.raises(TypeError):
        adapter.observe(status, object())
