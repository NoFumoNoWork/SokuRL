from types import SimpleNamespace as NS

from soku_rl.rl.native_623_audit import Native623Audit


def raw(frame, action=0):
    return NS(frameId=frame, p1=NS(actionId=action), p2=NS(actionId=action))


def step(*events):
    return NS(events=events)


def accepted():
    return dict(kind='ACTION_TRANSITION', attacker_seat=0, action_after=520,
                command_combination_before=514, accepted=True)


def contact(outcome, source=520):
    return dict(kind='BLOCK_HIGH_RESOLUTION' if outcome == 'BLOCK' else 'HIT_RESOLUTION',
                attacker_seat=0, defender_seat=1, hit_or_block=outcome,
                source_action=source)


def test_confirmed_623_whiff_inside_prior_pressure():
    audit = Native623Audit(0)
    audit.observe(raw(0), (), step('round_started'))
    audit.observe(raw(10), (contact('BLOCK', 410),), step())
    audit.observe(raw(20, 520), (accepted(),), step())
    audit.observe(raw(100), (), step())
    audit.observe(raw(141), (), step())
    audit.observe(raw(200), (), step('round_finished'))
    result = audit.summary()
    assert result['accepted_623b'] == 1
    assert result['empty_at_action_end'] == 1
    assert result['no_source_contact_120f'] == 1
    assert result['bad_623b_120f'] == 1
    assert result['pressure_attempts_120f'] == 1


def test_blocked_623_and_later_block_do_not_count_as_empty():
    audit = Native623Audit(0)
    audit.observe(raw(0), (), step('round_started'))
    audit.observe(raw(1, 520), (accepted(),), step())
    audit.observe(raw(40, 520), (contact('BLOCK'),), step())
    audit.observe(raw(90), (), step())
    audit.observe(raw(130), (), step('round_finished'))
    result = audit.summary()
    assert result['source_block_only_120f'] == 1
    assert result['bad_623b_120f'] == 1
    assert result['empty_at_action_end'] == 0
    assert result['no_source_contact_120f'] == 0


def test_short_terminal_window_is_censored():
    audit = Native623Audit(0)
    audit.observe(raw(0), (), step('round_started'))
    audit.observe(raw(80, 520), (accepted(),), step())
    audit.observe(raw(100, 520), (), step('round_finished'))
    result = audit.summary()
    assert result['accepted_623b'] == 1
    assert result['complete_120f'] == 0
    assert result['no_source_contact_120f'] == 0
    assert result['bad_623b_120f'] == 0


def test_other_action_520_does_not_count_without_623_command():
    audit = Native623Audit(0)
    audit.observe(raw(0), (), step('round_started'))
    wrong_command = accepted() | dict(command_combination_before=0)
    audit.observe(raw(1, 520), (wrong_command,), step())
    audit.observe(raw(130), (), step('round_finished'))
    assert audit.summary()['accepted_623b'] == 0
