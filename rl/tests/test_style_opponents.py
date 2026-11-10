"""Synthetic state tests: policy behavior, not original-game legality claims."""
import copy
from pathlib import Path

import numpy as np
import pytest

from soku_rl.rl.style_opponents import PROFILES,StyleOpponent,style_package
from soku_rl.env.encoding import decode_action
from soku_rl.env.observation.memory_schema import FIGHTER_NAMES,WORLD_NAMES
from soku_rl.env.observation.privileged import PrivilegedObservation
from soku_rl.env.observation.shared_native import SharedFrame,sanitize_native


def fixture(frame,*,distance=320,enemy_action=0,own_action=0,y=0,ey=0,weather=21,facing=1):
    players=[]
    for seat in (0,1):
        p=dict.fromkeys(FIGHTER_NAMES,0)
        p.update(char=1,x=400+distance*seat,y=y if seat==0 else ey,dir=facing if seat==0 else -facing,
            act=own_action if seat==0 else enemy_action,act_block=0,frame=frame,hp=10000,
            rei=1000,rmax=1000,fflags=32,aflags=0,skills=(0,)*16,cards=(-1,)*10,
            special=(0,)*28,keys=(0,)*10,deck=(0,)*20,objects=(),obj_n=0,
            hitarea=(),attackarea=(),hitarea_n=0,attackarea_n=0)
        players.append(p)
    world=dict.fromkeys(WORLD_NAMES,0);world.update(frame=frame,battle_time=frame,weather=weather,weather2=weather)
    native=sanitize_native(PrivilegedObservation(world,tuple(players)))
    public=np.zeros(1832,np.float32) # invisible public tokens; native is the actual synthetic input.
    return SharedFrame(public,native)


def trace(profile,count=120,**state):
    actor=StyleOpponent(profile).spawn(12345)
    inputs=[decode_action(actor.act(fixture(f,**state)).command).inputs for f in range(count)]
    return inputs,actor.report()


def test_five_unique_profiles_and_unchanged_original_api():
    policies=[StyleOpponent(n) for n in PROFILES]
    assert len({p.fingerprint for p in policies})==5
    assert all(p.character==1 and p.name=='style:'+p.profile for p in policies)
    root=Path(__file__).resolve().parents[2]
    assert style_package().api==(root/'third_party/th123_ai/source/th123_ai/api.ai').read_bytes()


@pytest.mark.parametrize('profile',PROFILES)
def test_seed_reproducibility_frame_clock_and_reset(profile):
    a=StyleOpponent(profile).spawn(9);b=StyleOpponent(profile).spawn(9)
    sequence=[fixture(f) for f in range(80)]
    left=[a.act(s).command for s in sequence]
    right=[b.act(s).command for s in sequence]
    assert left==right and a.report()==b.report()
    fresh=StyleOpponent(profile).spawn(9)
    assert fresh.act(fixture(0)).command==left[0]
    assert a.report()['key_delay']==a.report()['data_delay']==0
    with pytest.raises(ValueError):a.act(fixture(82))


def test_guard_does_not_initiate_attacks_against_idle_target():
    inputs,report=trace('counter_guard',distance=120)
    assert not any(any(k[2:5]) for k in inputs)
    assert 'patient_guard' in report['phase_frames']


def test_guard_responds_after_observed_attack():
    actor=StyleOpponent('counter_guard').spawn(5)
    commands=[]
    for f in range(100):commands.append(decode_action(actor.act(fixture(f,distance=120,enemy_action=300 if f<20 else 0)).command).inputs)
    assert any(any(k[2:5]) for k in commands)


def test_shooter_initiates_without_enemy_attack():
    inputs,report=trace('spacing_shooter',distance=420)
    assert any(k[3] or k[4] for k in inputs)
    assert 'shoot' in report['phase_frames']


def test_feints_are_finite_and_eventually_commit():
    inputs,report=trace('feint',count=240,distance=120)
    assert 'feint_stop' in report['phase_frames']
    assert 'commit_attack' in report['phase_frames']


def test_pressure_initiates_melee_at_close_distance():
    inputs,report=trace('pressure',distance=120)
    assert any(k[2] for k in inputs)
    assert 'pressure_entry' in report['phase_frames']


def test_air_profile_has_jump_and_landing_phases():
    inputs,report=trace('air_ground',distance=350)
    assert any(k[1]<0 for k in inputs)
    assert 'jump_entry' in report['phase_frames']
    actor=StyleOpponent('air_ground').spawn(1)
    for f in range(30):actor.act(fixture(f,distance=100,y=200,ey=0))
    assert any(n in actor.report()['phase_frames'] for n in ('air_melee','land'))


@pytest.mark.parametrize('profile',PROFILES)
def test_no_attack_keys_during_existing_reaction(profile):
    inputs,_=trace(profile,own_action=50)
    assert not any(any(k[2:5]) for k in inputs)


def test_typhoon_guard_uses_evasion_and_sun_profile_lands():
    inputs,report=trace('counter_guard',weather=13)
    assert 'typhoon_evade' in report['phase_frames']
    _,report=trace('air_ground',y=240,weather=17)
    assert 'weather_land' in report['phase_frames']


def test_rejects_unknown_profile():
    with pytest.raises(ValueError):StyleOpponent('unknown')
