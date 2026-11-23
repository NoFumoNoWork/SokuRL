from types import SimpleNamespace as NS

from soku_rl.rl.corner_guard_audit import CornerGuardAudit


def frame(number, *, hp=500, spirit=1000, maximum=1000, action=0, horizontal=1):
    player = NS(hp=hp, x=40., spirit=spirit, maxSpirit=maximum, actionId=action, facing=1,
                input=NS(horizontalAxis=horizontal, verticalAxis=0, a=0, b=0, c=0,
                         d=0, changeCard=0, spellcard=0))
    return NS(frameId=number, p1=player, p2=player)


def sample(number, kind, **extra):
    return dict(kind=kind, frame=number, defender_seat=0, hit_or_block=extra.pop('contact', None), **extra)


def run_case(*, release=False, early_hit=False, chip=False):
    audit = CornerGuardAudit(0)
    audit.observe(frame(0), (), NS(events=('round_started',)), [])
    audit.observe(frame(1, horizontal=0 if release else -1),
                  (sample(1, 'BLOCK_HIGH_RESOLUTION', contact='BLOCK'),), NS(events=()), [])
    if early_hit:
        audit.observe(frame(2, hp=300, horizontal=-1),
                      (sample(2, 'HIT_RESOLUTION', contact='HIT'),), NS(events=()), [])
    if chip:
        audit.observe(frame(2, hp=400, horizontal=-1),
                      (sample(2, 'BLOCK_HIGH_RESOLUTION', contact='BLOCK'),), NS(events=()), [])
    audit.observe(frame(3, spirit=700, maximum=800, action=143, horizontal=-1),
                  (), NS(events=()), [])
    audit.observe(frame(4, hp=0, spirit=700, maximum=800, horizontal=-1),
                  (sample(4, 'HIT_RESOLUTION', contact='HIT'),), NS(events=()), [])
    audit.observe(frame(5, hp=0, spirit=700, maximum=800, horizontal=-1),
                  (), NS(events=('round_finished',)), [dict(reason='ko', winner=1)])
    return audit.summary()['rounds'][0]


def test_proven_guard_crush_before_ko():
    row = run_case()
    assert row['guard_break_confirmed'] and row['break_before_hit'] and row['corner_guard_ko']


def test_native_held_key_counter_uses_direction_sign():
    audit = CornerGuardAudit(0)
    audit.observe(frame(0), (), NS(events=('round_started',)), [])
    audit.observe(frame(1, horizontal=-5),
                  (dict(kind='NATIVE_INPUT_SAMPLE', attacker_seat=0,
                        native_inputs_before=(-5, 0, 0, 0, 0, 0, 0, 0)),),
                  NS(events=()), [])
    assert not audit.current['wrong_direction_frames']
    assert not audit.current.get('native_sample_wrong_direction')


def test_released_back_rejects_guard_ko_claim():
    row = run_case(release=True)
    assert row['guard_break_confirmed'] and not row['corner_guard_ko']


def test_unblocked_hit_before_crush_rejects_guard_ko_claim():
    row = run_case(early_hit=True)
    assert row['guard_break_confirmed'] and not row['break_before_hit']


def test_guarded_chip_before_crush_can_still_confirm_guard_ko():
    row = run_case(chip=True)
    assert row['precrush_hp_events'][0]['classification'] == 'BLOCK_CHIP'
    assert row['break_before_hit'] and row['corner_guard_ko']


def test_sustained_back_guard_precedes_first_contact_and_tracks_one_hp():
    audit = CornerGuardAudit(0)
    audit.observe(frame(0), (), NS(events=('round_started',)), [])
    for n in range(1, 131):
        audit.observe(frame(n, action=2, horizontal=-n), (), NS(events=()), [])
    audit.observe(frame(131, hp=1, action=2, horizontal=-131),
                  (sample(131, 'BLOCK_HIGH_RESOLUTION', contact='BLOCK'),), NS(events=()), [])
    audit.observe(frame(132, hp=1, action=2, horizontal=-132),
                  (), NS(events=('round_finished',)), [dict(reason='timeout', winner=1)])
    row = audit.summary()['rounds'][0]
    assert row['guard_ready_frame'] == 121
    assert row['first_contact_frame'] == 131
    assert row['guard_ready_before_contact']
    assert row['first_hp_one_frame'] == 131
    assert row['hp_one_guard_max_streak'] == 2
