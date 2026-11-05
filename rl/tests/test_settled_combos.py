import copy

import pytest

from soku_rl.rl.settled_combos import SettlementChains, SettlementError, compare_partitions


def hit(frame=1, order=1, seat=0, root=10, count=0, damage=100, **changes):
    event = dict(kind='HIT_RESOLUTION', segment=2, frame=frame, order=order,
                 attacker_seat=seat, defender_seat=1-seat, attack_instance=root,
                 hit_or_block='HIT', hp_before=10000, hp_after=10000-damage,
                 combo_count_before=count, combo_count_at_damage=count,
                 combo_count_after=count+1, rate_read_count=1, native_combo_id=123)
    event.update(changes)
    return event


def annotate(*events):
    builder = SettlementChains()
    for event in events:
        builder.consume(event)
    return builder.finish()


def test_stale_display_does_not_join_previous_combo():
    result = annotate(hit(), hit(20, root=11, combo_count_before=6))
    assert len(result['chains']) == 2
    assert all(c['hits'][0]['hit_role'] == 'FIRST_HIT' for c in result['chains'])


def test_natural_link_and_time_gap_do_not_replace_native_counter():
    result = annotate(hit(), dict(kind='ACTION_TRANSITION', action_before=305, action_after=0),
                      hit(1000, root=11, count=1))
    assert len(result['chains']) == 1
    assert result['chains'][0]['attack_instances'] == [10, 11]
    assert result['chains'][0]['hits'][1]['hit_role'] == 'CONTINUATION'


def test_same_frame_opposing_hits_are_independent():
    result = annotate(hit(), hit(order=2, seat=1), hit(2, count=1), hit(2, order=2, seat=1, count=1))
    assert [len(c['hits']) for c in result['chains']] == [2, 2]


def test_multi_hit_is_not_multiple_attack_instances():
    result = annotate(hit(), hit(2, count=1), hit(3, count=2, root=11))
    assert [h['distinct_attack_ordinal'] for h in result['chains'][0]['hits']] == [1, 1, 2]


def test_blocks_are_separate_neutral_contacts_and_do_not_invent_membership():
    block = hit(2, root=11, kind='BLOCK_HIGH_RESOLUTION', hit_or_block='BLOCK', damage=10)
    result = annotate(hit(), block, hit(3, root=12))
    assert len(result['chains']) == 2
    assert result['blocks'][0]['outcome'] == 'BLOCK'
    assert result['counts']['chip_damage'] == 10


def test_zero_hp_hit_uses_native_count_not_damage_proxy():
    result = annotate(hit(damage=0), hit(2, count=1))
    assert result['counts']['hit_events'] == 2


@pytest.mark.parametrize('changes,code', [
    ({'combo_count_at_damage': None}, 'MISSING_DAMAGE_POINT_COUNT'),
    ({'rate_read_count': 0}, 'DAMAGE_POINT_NOT_OBSERVED'),
    ({'combo_count_after': 3}, 'NATIVE_HIT_COUNT_NOT_INCREMENTED_ONCE'),
    ({'count': 1}, 'MISSING_NATIVE_CHAIN_PREFIX'),
    ({'defender_seat': 0}, 'CONTACT_SEAT_CONFLICT'),
    ({'attack_instance': None}, 'MISSING_OR_INVALID_ATTACK_INSTANCE'),
    ({'hp_after': 11000}, 'CONTACT_HP_INCREASE'),
])
def test_invalid_evidence_fails_instead_of_assigning_a_label(changes, code):
    with pytest.raises(SettlementError, match=code):
        annotate(hit(**changes))


def test_duplicate_order_and_counter_discontinuity_fail():
    for events, code in [((hit(), hit()), 'DUPLICATE_CONTACT'),
                         ((hit(2), hit()), 'CONTACT_ORDER_CONFLICT'),
                         ((hit(), hit(2, count=2)), 'NATIVE_CHAIN_COUNTER_DISCONTINUITY')]:
        with pytest.raises(SettlementError, match=code):
            annotate(*events)


def test_legacy_ids_do_not_change_reconstruction_or_acceptance():
    events = [hit(), hit(2, count=1)]
    original = annotate(*events)
    changed = copy.deepcopy(events)
    changed[1]['native_combo_id'] = 999
    assert annotate(*changed) == original
    comparison = compare_partitions(original, [dict(event=e, damage=100) for e in changed])
    assert comparison['only_new_partitions'] == 1
    assert comparison['only_old_partitions'] == 2
    assert comparison['acceptance_uses_difference'] is False
