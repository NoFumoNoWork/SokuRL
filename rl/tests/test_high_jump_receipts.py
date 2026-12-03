"""Native high jumps require both a direction-specific command and a consumed D."""
import copy

import pytest

from soku_rl.rl.event_command_receipts import convert_game


def movement_game(action=209, facing=1, commands=((0, "6move"), (1, "9D"))):
    records = [dict(states=[dict(segment=1, facing=facing, action=410)] * 2,
                    source_intents=[[], []], consumed=[(0,) * 8, (0,) * 8],
                    proposal_consumed=[True, True]) for _ in range(5)]
    for frame, command in commands:
        dx = {6: 1, 7: -1, 8: 0, 9: 1}[int(command[0])] * facing
        up = int(command[0] in "789")
        d = int(command.endswith("D"))
        after = [up, 0, int(dx < 0), int(dx > 0), 0, 0, 0, d, 0, 0]
        entry = dict(helper="key_on", arguments=[13], requested=[0] * 10,
                     requested_after=after, completed_frame=frame, facing=facing,
                     frame=frame, input_delay=0, command=command, entry_id=frame)
        records[frame]["source_intents"][0].append(entry)
        records[frame]["consumed"][0] = (dx, -up, 0, 0, 0, d, 0, 0)
    native = dict(frame=3, attacker_seat=0, kind="ACTION_TRANSITION", accepted=True,
                  lineage="DIRECT", native_input_scope=42, action_before=410, action_after=action)
    node = dict(frame=2, native_frame=3, seat=0, category="continuous_mobility",
                decision_id="root", action_id=action, native_event=native)
    return dict(game_id="jump", source_sha256="test", records=records, index=dict(decisions=[node]))


@pytest.mark.parametrize("action,command", [(208,"8D"), (209,"9D"), (210,"7D")])
@pytest.mark.parametrize("facing", [-1, 1])
def test_only_direction_and_d_own_high_jump(action, command, facing):
    game = movement_game(action, facing, ((0, "6move"), (1, command)))
    result = convert_game(game, None)
    assert [(x["frame"], x["command"], x["group"], x["native_activation_frame"])
            for x in result["labels"]] == [(1, command, "movement", 3)]
    assert result["operations"][0]["status"] == "NO_UNIQUE_NATIVE_OUTCOME"
    assert result["labels"][0]["native_root"] == "root"


@pytest.mark.parametrize("command", ["7D", "8D", "9move", "6move"])
def test_unrelated_move_or_wrong_jump_does_not_own_forward_jump(command):
    assert not convert_game(movement_game(commands=((1, command),)), None)["labels"]


@pytest.mark.parametrize("field,value", [("lineage", "UNKNOWN"), ("accepted", False),
    ("native_input_scope", None), ("attacker_seat", 1), ("action_after", 210), ("frame", 5)])
def test_unverified_or_mismatched_jump_transition_rejected(field, value):
    game = movement_game()
    game["index"]["decisions"][0]["native_event"][field] = value
    assert not convert_game(game, None)["labels"]


def test_unconsumed_d_and_side_change_rejected():
    game = movement_game()
    game["records"][1]["consumed"][0] = (1, -1, 0, 0, 0, 0, 0, 0)
    assert not convert_game(game, None)["labels"]
    game = movement_game()
    game["records"][2]["states"][0]["facing"] = -1
    assert not convert_game(game, None)["labels"]


def test_two_distinct_jump_onsets_cannot_share_one_activation():
    result = convert_game(movement_game(commands=((0, "9D"), (1, "9D"))), None)
    assert not result["labels"]
    assert [o["status"] for o in result["operations"]] == ["MULTIPLE_SOURCE_ONSETS_FOR_ONE_ROOT"] * 2


def test_two_eligible_movement_outcomes_remain_ambiguous():
    game = movement_game()
    second = copy.deepcopy(game["index"]["decisions"][0])
    second["decision_id"] = "other"
    game["index"]["decisions"].append(second)
    assert not convert_game(game, None)["labels"]


def test_other_mobility_keeps_existing_receipts():
    result = convert_game(movement_game(200, commands=((1, "6move"),)), None)
    assert [x["command"] for x in result["labels"]] == ["6move"]
