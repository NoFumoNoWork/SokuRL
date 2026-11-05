import copy

import pytest

from soku_rl.rl.attack_sequences import AttackSequenceError, execution_chains


def event(frame, before, after, *, accepted=True, seat=0, segment=1):
    return dict(frame=frame, order=frame, segment=segment, attacker_seat=seat,
                action_before=before, action_after=after, accepted=accepted)


def index(events, node_frames):
    nodes = [dict(decision_id=str(e["frame"]), category="attack", seat=e["attacker_seat"],
                  segment=e["segment"], frame=e["frame"] - 1, native_frame=e["frame"],
                  action_id=e["action_after"], native_event=e) for e in events if e["frame"] in node_frames]
    return dict(decisions=nodes, transitions=events)


def test_aaa_and_b_c_are_chains_without_any_damage_contact_requirement():
    source = index([event(1, 0, 300), event(2, 300, 320), event(3, 320, 321),
                    event(4, 321, 400), event(5, 400, 405)], {1, 2, 3, 4, 5})
    result = execution_chains(source)
    assert len(result["chains"]) == 1
    assert [r["role"] for r in result["roots"].values()] == ["OPENING"] + ["FOLLOWUP"] * 4


@pytest.mark.parametrize("exit_action", [0, 50, 150, 208, 214])
def test_recovery_hitstun_guard_or_movement_exit_starts_new_execution_chain(exit_action):
    source = index([event(1, 0, 300), event(2, 300, exit_action, accepted=False),
                    event(3, exit_action, 400)], {1, 3})
    result = execution_chains(source)
    assert len(result["chains"]) == 2
    assert result["roots"]["3"]["role"] == "OPENING"
    assert result["roots"]["3"]["parent_root"] is None


def test_automatic_attack_phase_does_not_become_an_independent_choice():
    source = index([event(1, 0, 300), event(2, 300, 320, accepted=False),
                    event(3, 320, 400)], {1, 3})
    result = execution_chains(source)
    assert list(result["roots"]) == ["1", "3"]
    assert result["roots"]["3"]["parent_root"] == "1"


def test_no_arbitrary_time_gap_rule():
    result = execution_chains(index([event(1, 0, 300), event(1000, 300, 400)], {1, 1000}))
    assert result["roots"]["1000"]["role"] == "FOLLOWUP"


def test_missing_parent_is_error_not_unknown_or_new_opening():
    with pytest.raises(AttackSequenceError, match="MISSING_LIVE_ATTACK_PARENT"):
        execution_chains(index([event(3, 300, 320)], {3}))


def test_intervening_exit_cannot_be_ignored_to_reuse_an_old_parent():
    with pytest.raises(AttackSequenceError, match="MISSING_LIVE_ATTACK_PARENT"):
        execution_chains(index([event(1, 0, 300), event(2, 300, 0), event(3, 300, 320)], {1, 3}))


def test_seat_and_segment_state_are_isolated():
    with pytest.raises(AttackSequenceError):
        execution_chains(index([event(1, 0, 300, seat=0), event(2, 300, 320, seat=1)], {1, 2}))
    with pytest.raises(AttackSequenceError):
        execution_chains(index([event(1, 0, 300, segment=1), event(2, 300, 320, segment=2)], {1, 2}))


def test_unbound_or_duplicated_events_are_errors():
    source = index([event(1, 0, 300)], {1})
    source["transitions"] = []
    with pytest.raises(AttackSequenceError):
        execution_chains(source)
    source = index([event(1, 0, 300)], {1})
    source["transitions"] *= 2
    with pytest.raises(AttackSequenceError):
        execution_chains(source)


def test_no_command_default_mask_or_source_mutation():
    source = index([event(1, 0, 300), event(2, 300, 320)], {1, 2})
    original = copy.deepcopy(source)
    result = execution_chains(source)
    assert source == original
    assert result["filtering"] is False and result["fallback"] is False
    assert all("action63" not in r and "mask" not in r and "role_known" not in r
               for r in result["roots"].values())
