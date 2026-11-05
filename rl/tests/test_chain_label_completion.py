from copy import deepcopy

import pytest

from soku_rl.policy.action63 import INDEX
from soku_rl.rl.chain_label_completion import CompletionConflict, complete_labels


def fixture(fourth=True):
    node = dict(decision_id="target", category="attack", frame=8, native_frame=9,
                seat=0, action_id=322 if fourth else 306,
                native_event=dict(action_before=321 if fourth else 214))
    parent = dict(decision_id="parent", category="attack", action_id=321)
    operation = dict(frame=8, seat=0, source_command="tap3A" if fourth else "5A",
        helper="key_event2" if fourth else "key_event", arguments=[4, 11] if fourth else [4],
        source_sha256="source", pre_operation_state=dict(frame=8, action=node["native_event"]["action_before"]),
        receipt=dict(valid=True, start_frame=8, end_frame=11, frames=3, input_sha256="receipt"))
    shard = dict(labels=[dict(attack_root="parent", frame=1, seat=0)], operations=[operation],
        source_sha256="source", role_annotations=dict(roots={
            "target": dict(a_chain=dict(status="FOLLOWUP", stage=4, parent_root="parent") if fourth else
                           dict(status="NOT_A_CHAIN"))}))
    execution = dict(roots={"parent": dict(chain_id="parent", role="OPENING"),
        "target": dict(chain_id="parent", parent_root="parent", role="FOLLOWUP")})
    return shard, dict(decisions=[parent, node]), execution


def test_real_source_3a_fourth_is_not_fabricated_as_five_a():
    result = complete_labels(*fixture())
    assert len(result["additions"]) == 1 and not result["remaining"]
    row = result["additions"][0]
    assert row["action"] == INDEX["3A"] and row["command"] == "3A"
    assert row["frame"] == 8 and row["native_activation_frame"] == 9
    assert row["source_operation"]["source_command"] == "tap3A"


def test_current_source_can_be_supervised_without_exclusive_historical_buffer_claim():
    shard, index, execution = fixture(False)
    earlier = deepcopy(shard["operations"][0])
    earlier.update(frame=3, status="MULTIPLE_SOURCE_ONSETS_FOR_ONE_ROOT")
    shard["operations"].insert(0, earlier)
    result = complete_labels(shard, index, execution)
    row = result["additions"][0]
    assert row["command"] == "5A" and row["frame"] == 8
    assert row["exclusive_buffer_event_attribution"] == "NOT_CLAIMED"


def test_earlier_only_source_is_not_moved_forward_to_fill_a_gap():
    args = fixture(False)
    args[0]["operations"][0]["frame"] = 3
    result = complete_labels(*args)
    assert not result["additions"]
    assert result["remaining"][0]["reasons"] == ["NO_SAVED_SOURCE_OPERATION_AT_NATIVE_INPUT_FRAME"]


@pytest.mark.parametrize("change", ["wrong_stage", "wrong_parent", "wrong_target"])
def test_contextual_rule_requires_the_complete_existing_chain_proof(change):
    shard, index, execution = fixture()
    if change == "wrong_stage":
        shard["role_annotations"]["roots"]["target"]["a_chain"]["stage"] = 3
    elif change == "wrong_parent":
        execution["roots"]["target"]["parent_root"] = "other"
    else:
        index["decisions"][1]["action_id"] = 320
    result = complete_labels(shard, index, execution)
    assert not result["additions"] and len(result["remaining"]) == 1


def test_unproven_hold_duration_is_not_changed_to_24_48_or_tap():
    args = fixture(False)
    args[0]["operations"][0].update(source_command="hold2B", helper="key_on", arguments=[5])
    assert not complete_labels(*args)["additions"]


@pytest.mark.parametrize("change", ["duplicate", "source_hash", "prestate", "other_root", "position"])
def test_actual_conflicts_raise_instead_of_skipping_or_guessing(change):
    shard, index, execution = fixture(False)
    op = shard["operations"][0]
    if change == "duplicate":
        shard["operations"].append(deepcopy(op))
    elif change == "source_hash":
        op["source_sha256"] = "wrong"
    elif change == "prestate":
        op["pre_operation_state"]["action"] = 0
        index["transitions"] = []
    elif change == "other_root":
        op["attack_root"] = "parent"
    else:
        shard["labels"].append(dict(attack_root=None, frame=8, seat=0))
    with pytest.raises(CompletionConflict):
        complete_labels(shard, index, execution)


def test_receipt_failure_is_reported_and_original_rows_are_never_changed():
    args = fixture()
    args[0]["operations"][0]["receipt"]["valid"] = False
    before = deepcopy(args)
    result = complete_labels(*args)
    assert args == before and not result["additions"]
    assert result["remaining"][0]["reasons"] == ["SOURCE_RECEIPT_NOT_VERIFIED:tap3A"]
    assert result["filtering"] is False and result["new_masks"] is False and result["fallback"] is False


def test_within_frame_dash_guard_attack_path_is_kept_at_original_source_frame():
    shard, index, execution = fixture(False)
    op = shard["operations"][0]
    op["pre_operation_state"]["action"] = 200
    target = index["decisions"][1]
    target["segment"] = 2
    target["native_event"].update(action_before=204, order=4)
    index["transitions"] = [dict(frame=9, segment=2, attacker_seat=0, order=1,
                                action_before=200, action_after=204)]
    result = complete_labels(shard, index, execution)
    row = result["additions"][0]
    assert row["frame"] == 8 and len(row["same_frame_transition_prefix"]) == 1
    assert row["source_operation"]["pre_operation_state"]["action"] == 200
    index["transitions"][0]["action_before"] = 0
    with pytest.raises(CompletionConflict, match="PRESTATE_TRANSITION_PREFIX_BROKEN"):
        complete_labels(shard, index, execution)
