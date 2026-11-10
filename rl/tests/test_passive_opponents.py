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


def test_fails_two_corner_escapes_then_stays_in_guard():
    actor=PassiveOpponent('evasive_keepaway').spawn(2)
    for frame in range(500):
        key=inputs(actor,sample(frame,own_x=80,distance=160))
        if frame>100:assert not key[5]
    report=actor.report()
    assert report['escape_attempts']==2 and report['escape_failures']==2
    assert report['mode']=='guard' and report['mode_switches']==1


def test_persistent_guard_damage_causes_a_different_escape_attempt():
    actor=PassiveOpponent('evasive_keepaway').spawn(2)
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


def test_projectile_predictor_selects_graze_without_attack():
    actor=PassiveOpponent('evasive_keepaway').spawn(8)
    for frame in range(64):
        key=inputs(actor,sample(frame,distance=600,projectile=frame>=10))
        assert not any(key[2:5])
    assert actor.report()['graze_requests']>0
    assert actor.report()['d_key_frames']>0


def test_close_melee_defense_precedes_projectile_graze():
    actor=PassiveOpponent('evasive_keepaway').spawn(8)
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
