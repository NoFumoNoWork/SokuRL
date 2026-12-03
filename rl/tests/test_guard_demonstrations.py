import pytest

from soku_rl.policy.action63 import INDEX
from soku_rl.rl.guard_demonstrations import extract_guard_demonstration
from test_corner_break_task import block


def transition(before, after, instance, seat=0, direct=True):
    return dict(kind='ACTION_TRANSITION', attacker_seat=seat, action_before=before,
                action_after=after, attack_instance=instance, lineage='DIRECT',
                accepted=True, native_input_scope=1 if direct else None)


def label(frame, name):
    return frame, name, INDEX[name], None


def frames(count, seat=0):
    return [dict(frame=t, lane=2, segment=1, round=0, native_events=[],
                 **{('p1' if seat else 'p2'): dict(spirit=1000, max_spirit=1000, action=0)})
            for t in range(count)]


def crush(rows, t, seat=0, instance=1, before=1000):
    rows[t]['native_events'].append(block(before, 800, seat=seat, attack=instance, action=143))
    rows[t]['p1' if seat else 'p2'].update(spirit=800, max_spirit=800, action=143)


@pytest.mark.parametrize('seat', [0, 1])
@pytest.mark.parametrize('code,direction', [(208, '8D'), (209, '9D'), (210, '7D')])
def test_executed_jump_kept_even_before_first_projectile_contact(seat, code, direction):
    rows = frames(19, seat)
    rows[6]['native_events'] = [transition(0, 410, 1, seat)]
    rows[12]['native_events'] = [transition(410, code, 2, seat)]
    crush(rows, 14, seat)
    labels = [label(0, '6move'), label(4, '4move'), label(5, '5C'), label(8, '4move'),
              label(11, direction), label(12, '5C'), label(14, '5A'), label(16, '5B')]
    result = extract_guard_demonstration(rows, labels, range(0, 19, 4), seat)
    assert result.steps == (1, 2, 3)
    assert result.targets == (INDEX['5C'], INDEX[direction], INDEX['5C'])
    assert result.jump_steps == (2,)
    assert result.segments[0].launch == 6
    assert result.segments[0].first_contact == result.segments[0].end == 14


@pytest.mark.parametrize('direct,direction,frame', [(False, '9D', 10), (True, '7D', 10), (True, '9D', 9)])
def test_no_jump_inferred_from_conflict_without_matching_execution(direct, direction, frame):
    rows = frames(15)
    rows[5]['native_events'] = [transition(0, 410, 1)]
    rows[11]['native_events'] = [transition(410, 209, 2, direct=direct)]
    crush(rows, 14)
    labels = [label(4, '5C'), label(8, '6move'), label(frame, direction)]
    result = extract_guard_demonstration(rows, labels, range(0, 15, 4), 0)
    assert result.steps == (1,)
    assert not result.jump_steps


def test_gap_excludes_failed_prefix_but_keeps_already_launched_follow_up():
    rows = frames(18)
    rows[2]['native_events'] = [transition(0, 300, 1)]
    rows[4]['native_events'] = [block(1000, 770)]
    for t in range(4, 10):
        rows[t]['p2']['spirit'] = 770
    rows[9]['native_events'] = [transition(300, 410, 2)]
    rows[10]['p2']['spirit'] = 820
    rows[11]['p2']['spirit'] = 821
    crush(rows, 12, instance=2, before=821)
    result = extract_guard_demonstration(rows, [label(1, '5A'), label(4, '4move'), label(8, '5C')],
                                         range(0, 18, 4), 0)
    gap, success = result.segments
    assert (gap.kind, gap.loss, gap.end, gap.reward) == ('gap', 230, 11, -.0025)
    assert (success.kind, success.launch, success.end) == ('break', 9, 12)
    assert result.steps == (2,)
    assert result.targets == (INDEX['5C'],)


def test_direct_prefix_and_positive_loss_restart_recovery_budget():
    rows = frames(18)
    rows[2]['native_events'] = [transition(0, 300, 1)]
    rows[5]['native_events'] = [transition(300, 320, 2)]
    rows[8]['native_events'] = [transition(320, 410, 3), block(1000, 800, attack=3)]
    rows[8]['p2']['spirit'] = 800
    rows[9]['p2']['spirit'] = 850
    rows[10]['native_events'] = [block(850, 750, attack=3)]
    rows[10]['p2']['spirit'] = 750
    rows[11]['p2']['spirit'] = 800
    crush(rows, 12, instance=3, before=800)
    result = extract_guard_demonstration(rows, [label(1, '5A'), label(7, '5C')], range(0, 18, 4), 0)
    assert len(result.segments) == 1 and result.segments[0].launch == 2
    assert result.targets == (INDEX['5A'], INDEX['5C'])


def test_neither_unlinked_break_nor_unfinished_pressure_provides_targets():
    rows = frames(9)
    rows[2]['native_events'] = [transition(0, 410, 1)]
    rows[8]['native_events'] = [block(1000, 700)]
    rows[8]['p2']['spirit'] = 700
    labels = [label(1, '5C')]
    unfinished = extract_guard_demonstration(rows, labels, (0, 4, 8), 0)
    assert unfinished.segments[0].kind == 'boundary' and not unfinished.steps
    rows[8]['native_events'] = []
    crush(rows, 8, instance=3)
    unknown = extract_guard_demonstration(rows, labels, (0, 4, 8), 0)
    assert unknown.segments[0].kind == 'break' and not unknown.steps
    with pytest.raises(ValueError, match='4-frame'):
        extract_guard_demonstration(rows, labels, (0, 5), 0)
    rows[4]['segment'] = 2
    with pytest.raises(ValueError, match='contiguous'):
        extract_guard_demonstration(rows, labels, (0, 4, 8), 0)
