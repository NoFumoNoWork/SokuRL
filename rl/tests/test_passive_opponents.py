from collections import Counter
import copy
import hashlib
from pathlib import Path

import pytest

from test_style_opponents import fixture
from soku_rl.env.encoding import decode_action
from soku_rl.env.observation.shared_native import SharedFrame,sanitize_native
from soku_rl.env.observation.privileged import PrivilegedObservation
from soku_rl.env.observation.memory_schema import OBJECT_NAMES
from soku_rl.rl.passive_opponents import PASSIVE_PROFILES,PassiveOpponent,passive_package,SOURCES
from soku_rl.rl.style_opponents import PROFILES,StyleOpponent


def sample(frame, *, distance=300, own_x=400, hp=10000, spirit=1000,
           flags=0, projectile=False, **kw):
    original=fixture(frame,distance=distance,**kw)
    world=dict(original.native.world)
    players=copy.deepcopy(original.native.players)
    players[0].update(x=own_x,hp=hp,rei=spirit)
    players[1].update(x=own_x+distance,aflags=flags)
    if projectile:
        obj=dict.fromkeys(OBJECT_NAMES,0)
        obj.update(act=800,x=own_x+65,y=75,hp=1,img=200,frame=frame,
            xspeed=-6,address=0x12345000,attackarea=((own_x+40,130,own_x+80,0),),
            hitarea=(),attackarea_n=1,hitarea_n=0)
        players[1].update(objects=(obj,),obj_n=1)
    return SharedFrame(original.public,sanitize_native(PrivilegedObservation(world,tuple(players))))


def inputs(actor,row):
    return decode_action(actor.act(row).command).inputs


def test_original_five_population_is_unchanged_and_source_helpers_are_exact():
    assert len(PROFILES)==5
    package=passive_package()
    root=Path(__file__).resolve().parents[2]/'third_party/th123_ai/package/th123ai/script'
    for name in ('def_clc.lua','function_command.txt'):
        assert package.files[name]==(root/name).read_bytes()
    assert b'function passive_source_guard' in package.files['god_guard_fragment.lua']
    assert set(PASSIVE_PROFILES).isdisjoint(PROFILES)
    assert package.fingerprint=='3da321511bed8d5e90d3f890526e3c8515d0d9aea6d297e264132f0f0775e7ec'
    assert PassiveOpponent('evasive_keepaway').fingerprint=='9d56e830737268a62e71545bf55d4a12f3f0a3c7420badb103b763d685f82b35'
    assert 'responsive_common.lua' not in package.files
    assert 'responsive_common.lua' in passive_package(True).files


@pytest.mark.parametrize('profile',PASSIVE_PROFILES)
def test_seed_reset_and_consecutive_frame_contract(profile):
    a,b=PassiveOpponent(profile).spawn(7),PassiveOpponent(profile).spawn(7)
    for frame in range(100):
        row=sample(frame)
        assert a.act(row)==b.act(row)
    assert a.report()==b.report()
    assert a.report()['key_delay']==a.report()['data_delay']==0
    with pytest.raises(ValueError):a.act(sample(102))


def test_keepaway_never_attacks_in_long_idle_state():
    actor=PassiveOpponent('evasive_keepaway').spawn(9)
    for frame in range(1800):
        assert not any(inputs(actor,sample(frame,distance=600))[2:5])
    assert actor.report()['attack_presses']==0


@pytest.mark.parametrize('profile',['evasive_keepaway'])
def test_fails_two_corner_escapes_then_stays_in_guard(profile):
    actor=PassiveOpponent(profile).spawn(2)
    for frame in range(500):
        key=inputs(actor,sample(frame,own_x=80,distance=160))
        if frame>100:assert not key[5]
    report=actor.report()
    assert report['escape_attempts']==2 and report['escape_failures']==2
    assert report['mode']=='guard' and report['mode_switches']==1


@pytest.mark.parametrize('profile',['evasive_keepaway'])
def test_persistent_guard_damage_causes_a_different_escape_attempt(profile):
    actor=PassiveOpponent(profile).spawn(2)
    for frame in range(200):
        hp=10000 if frame<100 else 9500 if frame<150 else 9000
        inputs(actor,sample(frame,own_x=80,distance=160,hp=hp))
    assert actor.report()['guard_failures']>=2
    assert actor.report()['mode_switches']>=2
    assert actor.report()['escape_attempts']>=3


@pytest.mark.parametrize('flag,vertical',[(32768,1),(16384,0)])
def test_original_low_high_guard_clauses_control_keys(flag,vertical):
    actor=PassiveOpponent('evasive_keepaway').spawn(8)
    key=inputs(actor,sample(0,distance=120,enemy_action=303,flags=flag))
    assert key[0]<0 and key[1]==vertical and not any(key[2:5])


def test_responsive_escape_remains_active_without_hit_or_crush():
    actor=PassiveOpponent('responsive_keepaway').spawn(2)
    for frame in range(500):
        inputs(actor,sample(frame,own_x=80,distance=160,
                            hp=9500 if frame>=100 else 10000))
    report=actor.report()
    assert report['escape_failures']>=2
    assert report['mode']=='escape' and report['mode_switches']==0


def test_responsive_guard_stays_put_without_confirmed_hit_or_crush():
    actor=PassiveOpponent('responsive_keepaway').spawn(2)
    for frame in range(400):
        action=50 if frame in (10,11) else 150 if frame==200 else 0
        hp=9400 if frame>=200 else 9500 if frame>=10 else 10000
        key=inputs(actor,sample(frame,distance=600,hp=hp,own_action=action))
        if frame>40: assert not key[5]
    report=actor.report()
    assert report['mode']=='guard' and report['mode_switches']==1
    assert report['quiet_resets']==report['shot_attempts']==0


@pytest.mark.parametrize('own_x,distance,facing,expected_back',[
    (40,600,1,-1),(1240,-600,-1,1),
    (40,-20,1,-1),(1240,20,-1,1)])
def test_responsive_critical_corner_uses_continuous_adaptive_back_guard(
        own_x,distance,facing,expected_back):
    actor=PassiveOpponent('responsive_keepaway').spawn(23)
    for frame in range(180):
        flags=16384 if 60 <= frame < 90 else 32768 if 90 <= frame < 120 else 0
        key=inputs(actor,sample(frame,own_x=own_x,distance=distance,
                                facing=facing,hp=500,flags=flags))
        assert key[0] == expected_back
        assert key[1] == (0 if 60 <= frame < 90 else 1)
        assert not any(key[2:])
    report=actor.report()
    assert report['mode']=='guard'
    assert report['phase_frames']['critical_corner_guard'] >= 180
    assert report['shot_attempts']==report['melee_attempts']==0


@pytest.mark.parametrize('profile',['evasive_keepaway'])
def test_projectile_predictor_selects_graze_without_attack(profile):
    actor=PassiveOpponent(profile).spawn(8)
    for frame in range(64):
        key=inputs(actor,sample(frame,distance=600,projectile=frame>=10))
        assert not any(key[2:5])
    assert actor.report()['graze_requests']>0
    assert actor.report()['d_key_frames']>0


def test_responsive_movement_is_interrupted_by_incoming_projectile():
    actor=PassiveOpponent('responsive_keepaway').spawn(8)
    first=inputs(actor,sample(0,distance=600))
    interrupted=inputs(actor,sample(1,distance=600,projectile=True))
    assert first[0]<0
    assert interrupted[0]<0 and not interrupted[5]
    for frame in range(2,24):
        key=inputs(actor,sample(frame,distance=600,projectile=True))
        assert key[0]<0 and not key[5] and not any(key[2:5])
    assert actor.report()['mode']=='escape'
    assert actor.report()['phase_frames'].get('patient_guard',0)>0
    assert actor.report()['graze_requests']==0


@pytest.mark.parametrize('profile',['evasive_keepaway','responsive_keepaway'])
def test_close_melee_defense_precedes_projectile_response(profile):
    actor=PassiveOpponent(profile).spawn(8)
    for frame in range(24):
        key=inputs(actor,sample(frame,distance=100,enemy_action=303,flags=32768,projectile=True))
        assert not key[5]
    assert actor.report()['source_guards']>0


def test_sparse_peck_is_rare_and_never_has_followup_attack():
    actor=PassiveOpponent('evasive_peck').spawn(12)
    for frame in range(4000):
        inputs(actor,sample(frame,distance=600))
    report=actor.report()
    assert 1<=report['attack_presses']<=4
    assert report['attack_key_frames']<=8


def test_responsive_profile_probes_idle_far_and_close_without_overriding_threats():
    far=PassiveOpponent('responsive_keepaway').spawn(12)
    close=PassiveOpponent('responsive_keepaway').spawn(12)
    threatened=PassiveOpponent('responsive_keepaway').spawn(12)
    for frame in range(600):
        inputs(far,sample(frame,distance=600))
        inputs(close,sample(frame,distance=120))
        inputs(threatened,sample(frame,distance=120,enemy_action=303,flags=32768))
    assert far.report()['shot_attempts']>0 and far.report()['melee_attempts']==0
    assert close.report()['melee_attempts']>0 and close.report()['shot_attempts']==0
    assert threatened.report()['shot_attempts']==threatened.report()['melee_attempts']==0
    assert threatened.report()['source_guards']>0


def test_responsive_profile_defers_shots_to_projectile_defense_and_low_hp_guard():
    no_projectile=PassiveOpponent('responsive_keepaway').spawn(19)
    projectile=PassiveOpponent('responsive_keepaway').spawn(19)
    low_hp=PassiveOpponent('responsive_keepaway').spawn(19)
    for frame in range(1600):
        inputs(no_projectile,sample(frame,distance=600))
        inputs(projectile,sample(frame,distance=600,projectile=True))
        inputs(low_hp,sample(frame,distance=600,hp=1000))
    assert no_projectile.report()['shot_attempts']>0
    assert projectile.report()['shot_attempts']==0
    assert projectile.report()['phase_frames'].get('patient_guard',0)>0
    assert projectile.report()['graze_requests']==0
    assert low_hp.report()['shot_attempts']<no_projectile.report()['shot_attempts']
    assert low_hp.report()['low_hp_guard_choices']>0


def test_responsive_near_wall_movement_uses_absolute_direction():
    left=PassiveOpponent('responsive_keepaway').spawn(14)
    right=PassiveOpponent('responsive_keepaway').spawn(14)
    left_key=inputs(left,sample(0,own_x=80,distance=600))
    right_key=inputs(right,sample(0,own_x=1200,distance=-600,facing=-1))
    assert left_key[0] == 1 and right_key[0] == -1
    assert 'retreat_walk' in left.report()['phase_frames']


@pytest.mark.parametrize('own_x,distance,facing,direction',[
    (80,160,1,1),(1200,-160,-1,-1)])
def test_responsive_wakeup_holds_direction_to_farther_wall(
        own_x,distance,facing,direction):
    actor=PassiveOpponent('responsive_keepaway').spawn(17)
    keys=[inputs(actor,sample(frame,own_x=own_x,distance=distance,
                               facing=facing,own_action=97)) for frame in range(20)]
    assert all(key[0] == direction and key[5] for key in keys)
    assert actor.report()['phase_frames']['wake_escape'] == 20


def test_responsive_guard_crush_seeks_mobility_after_recovery_at_high_hp():
    high=PassiveOpponent('responsive_keepaway').spawn(3)
    low=PassiveOpponent('responsive_keepaway').spawn(3)
    pressured=PassiveOpponent('responsive_keepaway').spawn(3)
    for frame in range(70):
        action=50 if frame in (4,5) else 143 if frame in (10,11,12) else 0
        inputs(high,sample(frame,distance=300,own_action=action,
                           hp=9500 if frame>=4 else 10000))
        inputs(low,sample(frame,distance=300,own_action=action,
                          hp=3500 if frame>=4 else 10000))
        inputs(pressured,sample(frame,distance=120,own_action=action,
                               hp=9500 if frame>=4 else 10000,
                               enemy_action=303))
    assert high.report()['crush_entries'] == 1
    assert high.report()['crush_escape_attempts'] >= 1
    assert 'crush_recovery_escape' in high.report()['phase_frames']
    assert low.report()['crush_entries'] == 1
    assert low.report()['crush_escape_attempts'] == 0
    assert low.report()['mode'] == 'guard'
    assert pressured.report()['crush_entries'] == 1
    assert pressured.report()['crush_escape_attempts'] == 0
    assert 'source_guard' in pressured.report()['phase_frames'] or 'patient_guard' in pressured.report()['phase_frames']


def test_low_resource_airborne_falls_back_to_guard():
    actor=PassiveOpponent('evasive_keepaway').spawn(8)
    for frame in range(30):
        key=inputs(actor,sample(frame,distance=300,y=200,spirit=100))
        assert not key[5] and not any(key[2:5])


def test_typhoon_does_not_try_source_blocking_and_scorching_sun_lands():
    actor=PassiveOpponent('evasive_keepaway').spawn(8)
    for frame in range(100):inputs(actor,sample(frame,distance=120,weather=13))
    assert actor.report()['source_guards']==0
    actor=PassiveOpponent('evasive_keepaway').spawn(8)
    for frame in range(40):inputs(actor,sample(frame,distance=300,weather=17,y=240))
    assert 'weather_land' in actor.report()['phase_frames']


def test_unknown_passive_profile_rejected():
    with pytest.raises(ValueError):PassiveOpponent('invalid')


@pytest.mark.parametrize('profile',PASSIVE_PROFILES)
def test_serialized_float_transport_has_same_commands_as_compact_transport(profile):
    from soku_rl.env.observation.shared_native import assemble_shared
    left,right=PassiveOpponent(profile).spawn(9),PassiveOpponent(profile).spawn(9)
    for frame in range(64):
        compact=sample(frame)
        serialized=assemble_shared(compact.public,compact.native,public_frame=frame)
        assert left.act(compact)==right.act(serialized)
    assert left.report()['native_graze_frames']==right.report()['native_graze_frames']
