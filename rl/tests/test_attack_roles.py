"""Strict role fixtures: no temporal, command-name or unknown-to-starter fallback."""
from copy import deepcopy

import pytest

from soku_rl.rl.attack_roles import RoleEvidenceError, checked_role, classify_attacks


def attack(root, action, before=0, frame=1, segment=1, seat=0):
    return dict(decision_id=root, category="attack", seat=seat, segment=segment,
        frame=frame - 1, native_frame=frame, action_id=action,
        native_event=dict(accepted=True, action_before=before, action_after=action,
                          attacker_seat=seat, segment=segment, order=frame))


def label(node, command="5A"):
    return dict(attack_root=node["decision_id"], seat=node["seat"], action=5,
                command=command, group="attack", native_activation_frame=node["native_frame"])


def contact(root, count=1, frame=10, combo=1, kind="HIT", segment=1, seat=0):
    damage = 100 if kind == "HIT" else 0
    return dict(activation_id=root, damage=damage,
        event=dict(segment=segment, attacker_seat=seat, native_combo_id=combo,
                   combo_count_after=count, hit_or_block=kind, hp_before=10000,
                   hp_after=10000 - damage, frame=frame, order=frame))


def index(nodes, contacts=()):
    groups = {}
    for c in contacts:
        e = c["event"]
        if e["hit_or_block"] != "HIT" or e["native_combo_id"] is None:
            continue
        key = e["segment"], e["attacker_seat"], e["native_combo_id"]
        groups.setdefault(key, []).append(c)
    combos = []
    for (segment, seat, cid), cs in groups.items():
        combos.append(dict(segment=segment, seat=seat, native_combo_id=cid,
            hits=len(cs), damage=sum(c["damage"] for c in cs),
            attack_activation_ids=list(dict.fromkeys(c["activation_id"] for c in cs
                                                    if c["activation_id"] is not None))))
    return dict(decisions=nodes, contacts=list(contacts), combos=combos)


def test_aaa_is_one_chain_not_three_starters_even_when_blocked():
    ns = [attack("a", 300), attack("aa", 320, 300, 2), attack("aaa", 321, 320, 3)]
    result = classify_attacks(index(ns, [contact(n["decision_id"], kind="BLOCK") for n in ns]),
                              [label(n) for n in ns])
    assert len(result["a_chains"]) == 1
    assert result["a_chains"][0]["roots"] == ["a", "aa", "aaa"]
    assert [result["roots"][n]["a_chain"]["status"] for n in ("a", "aa", "aaa")] == [
        "FIRST_STAGE", "FOLLOWUP", "FOLLOWUP"]
    assert all(r["native_combo"]["status"] == "NO_DAMAGE_COMBO" for r in result["roots"].values())
    assert all(r["neutral_opener"]["status"] == "UNKNOWN" for r in result["roots"].values())


def test_aa_may_be_first_damaging_hit_without_becoming_a_chain_head():
    ns = [attack("a", 300), attack("aa", 320, 300, 2)]
    result = classify_attacks(index(ns, [contact("a", kind="BLOCK"), contact("aa")]), [])
    row = result["roots"]["aa"]
    assert row["native_combo"]["status"] == "STARTER_ONLY"
    assert row["a_chain"]["status"] == "FOLLOWUP"


def test_same_attack_multihit_is_one_choice_not_three_choices():
    ns = [attack("b", 402)]
    result = classify_attacks(index(ns, [contact("b", n, 9 + n) for n in (1, 2, 3)]), [label(ns[0], "5B")])
    memberships = result["roots"]["b"]["native_combo"]["memberships"]
    assert len(memberships) == 1 and memberships[0]["role"] == "STARTER"
    assert result["stats"]["multi_attack_combos"] == 0


@pytest.mark.parametrize("counter", [None, 0, 2])
def test_unproven_first_hit_is_unknown_never_a_starter(counter):
    ns = [attack("a", 300)]
    result = classify_attacks(index(ns, [contact("a", counter)]), [label(ns[0])])
    row = result["roots"]["a"]["native_combo"]
    assert row["status"] == "UNKNOWN" and not row["role_known"]
    assert row["memberships"][0]["role"] == "UNKNOWN"


def test_missing_combo_id_is_unknown_not_no_hit_or_starter():
    ns = [attack("a", 300)]
    row = classify_attacks(index(ns, [contact("a", combo=None)]), [label(ns[0])])["roots"]["a"]
    assert row["native_combo"]["status"] == "UNKNOWN"


def test_missing_first_root_does_not_promote_next_root_to_starter():
    ns = [attack("b", 402)]
    result = classify_attacks(index(ns, [contact(None), contact("b", 2, 11)]), [])
    membership = result["roots"]["b"]["native_combo"]["memberships"][0]
    assert membership["role"] == "FOLLOWUP" and membership["distinct_attack_ordinal"] is None


def test_one_root_can_start_one_combo_and_extend_another():
    ns = [attack("b", 402), attack("c", 405, frame=2)]
    cs = [contact("b"), contact("c", 1, 20, 2), contact("b", 2, 21, 2)]
    result = classify_attacks(index(ns, cs), [])
    assert result["roots"]["b"]["native_combo"]["status"] == "STARTER_AND_FOLLOWUP"
    assert len(result["roots"]["b"]["native_combo"]["memberships"]) == 2


def test_combo_reset_is_a_new_starter_even_one_frame_later():
    ns = [attack("b", 402), attack("c", 405, frame=2)]
    result = classify_attacks(index(ns, [contact("b"), contact("c", 1, 11, 2)]), [])
    assert all(r["native_combo"]["status"] == "STARTER_ONLY" for r in result["roots"].values())


@pytest.mark.parametrize("nodes", [
    [attack("aa", 320, 300)],
    [attack("a", 300), attack("aa", 320, 300, 2, segment=2)],
    [attack("a", 300), attack("b", 402, frame=2), attack("aa", 320, 300, 3)],
    [attack("a", 300), attack("aa", 320, 301, 2)],
])
def test_unproven_derivative_is_not_a_new_head(nodes):
    row = classify_attacks(index(nodes), [label(n) for n in nodes])["roots"]["aa"]["a_chain"]
    assert row["status"] == "UNKNOWN" and "chain_id" not in row


def test_fourth_stage_without_command_stays_a_followup_with_no_fake_action():
    ns = [attack("a", 300), attack("aa", 320, 300, 2),
          attack("aaa", 321, 320, 3), attack("aaaa", 322, 321, 4)]
    row = classify_attacks(index(ns), [label(n) for n in ns[:3]])["roots"]["aaaa"]
    assert row["a_chain"]["stage"] == 4 and row["a_chain"]["status"] == "FOLLOWUP"
    assert row["command"] is None and row["action63"] is None
    assert not row["action_label_known"]


def test_unknown_a_variant_does_not_use_a_guessed_predecessor():
    ns = [attack("a", 300), attack("variant", 324, 300, 2)]
    assert classify_attacks(index(ns), [])["roots"]["variant"]["a_chain"]["status"] == "UNKNOWN"


def test_legacy_labels_and_wrong_axes_are_rejected_by_consumer():
    n = attack("a", 300)
    row = label(n)
    with pytest.raises(KeyError):
        checked_role(row, axis="native_combo")
    result = classify_attacks(index([n]), [row])
    row["strict_attack_role"] = result["roots"]["a"]
    with pytest.raises(RoleEvidenceError):
        checked_role(row, axis="automatic")
    assert checked_role(row, axis="a_chain")["status"] == "FIRST_STAGE"


def test_role_classifier_does_not_mutate_original_inputs():
    ns = [attack("a", 300)]
    source, labels = index(ns, [contact("a")]), [label(ns[0])]
    before = deepcopy((source, labels))
    classify_attacks(source, labels)
    assert (source, labels) == before


@pytest.mark.parametrize("corruption", ["seat", "root", "combo"])
def test_wrong_seat_root_or_combo_fails_instead_of_fallback(corruption):
    ns = [attack("a", 300)]
    source, labels = index(ns, [contact("a")]), [label(ns[0])]
    if corruption == "seat":
        labels[0]["seat"] = 1
    elif corruption == "root":
        source["contacts"][0]["activation_id"] = "absent"
    else:
        source["combos"][0]["damage"] += 1
    with pytest.raises(RoleEvidenceError):
        classify_attacks(source, labels)
