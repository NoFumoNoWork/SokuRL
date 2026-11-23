from types import SimpleNamespace

import numpy as np
import pytest

from soku_rl.rl import pressure_curriculum as p
from soku_rl.rl.frame_decisions import duration_advantages
from soku_rl.env.encoding import decode_action


@pytest.mark.parametrize('coefficient',[0.,.2])
@pytest.mark.parametrize('initial',[1000,600,0])
def test_terminal_potential_is_constant_not_farmable(coefficient,initial):
    trajectory=[initial,800,600,650,1000,400,800,200]
    rewards=[p.potential_delta(a,b,i==len(trajectory)-2,coefficient)
             for i,(a,b) in enumerate(zip(trajectory,trajectory[1:]))]
    assert sum(rewards)==pytest.approx(-p.spirit_potential(initial,coefficient),abs=1e-12)
    assert p.potential_delta(600,1000,False,coefficient)<=0


def test_shaping_scale_and_regeneration():
    assert p.potential_delta(1000,800,False,.2)==pytest.approx(.04)
    assert p.potential_delta(1000,960,False,.2)==pytest.approx(.008)
    assert sum([p.potential_delta(1000,400,False,.2),p.potential_delta(400,1000,False,.2)])==0
    assert p.potential_delta(0,1000,True,.2)==-.2


def test_break_refill_is_not_negative_and_capacity_repair_repays():
    assert p.potential_delta(18,800,False,.2,1000,800)==pytest.approx(.0036)
    assert p.potential_delta(1,600,False,.2,800,600)>0
    sequence=[(1000,1000),(18,1000),(800,800),(1,800),(600,600),(1000,1000)]
    rewards=[p.potential_delta(a,b,False,.2,ma,mb) for (a,ma),(b,mb) in zip(sequence,sequence[1:])]
    assert sum(rewards)==pytest.approx(0.,abs=1e-12)
    assert max(p.spirit_potential(s,.2,m) for m in range(0,1001,200) for s in (0,m))<=1


@pytest.mark.parametrize('bad',[float('nan'),-1,1001])
def test_no_silent_spirit_clamping(bad):
    with pytest.raises(ValueError):p.potential_delta(1000,bad,True,.2)


def test_native_gae_independent_with_terminal_and_short_durations():
    rng=np.random.default_rng(11)
    rewards=rng.normal(0,.1,(256,2)).astype(np.float32)
    values=rng.normal(0,.2,(256,2)).astype(np.float32)
    starts=np.zeros((256,2),np.float32);starts[[0,40,99],0]=1;starts[[0,54,170],1]=1
    durations=rng.integers(1,5,(256,2))
    bootstrap=np.array([.3,-.2],np.float32);dones=np.array([False,True])
    a,r=duration_advantages(rewards,values,starts,durations,bootstrap,dones,1.,.99)
    independent_a,independent_r=p.independent_gae(rewards,values,starts,durations,bootstrap,dones,1.,.99)
    assert np.max(abs(a-independent_a))<1e-5
    assert np.max(abs(r-independent_r))<1e-5
    assert a[-1,1]==pytest.approx(rewards[-1,1]-values[-1,1])


def test_ledger_resets_and_counts_only_own_contacts():
    ledger=p.PressureLedger(.2)
    ledger.step(1000,800,False,1,0,143,[],0)
    _,receipt=ledger.step(800,1000,True,2,143,143,
                         [dict(defender_seat=1,hit_or_block='HIT'),dict(defender_seat=0,hit_or_block='HIT')],0)
    assert receipt['shaping_sum']==0
    assert receipt['guard_crush_entries']==1
    assert receipt['hit_contacts']==1
    assert ledger.last_frame is None
    _,second=ledger.step(1000,500,True,1,0,0,[],1)
    assert second['shaping_sum']==0


@pytest.mark.parametrize('direction',[-1,1])
@pytest.mark.parametrize('crouch',[False,True])
def test_defender_relative_logical_input(monkeypatch,direction,crouch):
    monkeypatch.setattr(p,'decode_shared',lambda obs,schema:SimpleNamespace(players=[dict(dir=direction)]))
    command=p.HoldBackPolicy(crouch).act(None).command
    assert decode_action(command).inputs==(-direction,int(crouch),0,0,0,0,0,0)


@pytest.mark.parametrize('flags,vertical',[(0,1),(32768,1),(16384,0),(32768|16384,1)])
def test_corner_reactive_guard_keeps_back_and_uses_reviewed_attack_flags(monkeypatch,flags,vertical):
    monkeypatch.setattr(p,'decode_shared',lambda obs,schema:SimpleNamespace(
        players=[dict(dir=-1),dict(aflags=flags)]))
    command=p.HoldBackPolicy(adaptive_guard=True).act(None).command
    assert decode_action(command).inputs==(1,vertical,0,0,0,0,0,0)


def test_corner_punish_requires_blocked_pressure_and_hit_confirm(monkeypatch):
    own = dict(dir=1, act=150, hitstop=0, x=40., y=0., aflags=0, dam=0, combo=0)
    enemy = dict(act=500, frame=25, x=140., y=0., aflags=0)
    monkeypatch.setattr(p,'decode_shared',lambda obs,schema:SimpleNamespace(players=[own,enemy]))
    policy = p.CornerPunishPolicy()
    assert decode_action(policy.act(None).command).inputs[0] == -1
    own['act'] = 0
    assert decode_action(policy.act(None).command).inputs[2] == 1
    own.update(act=300, hitstop=2)
    enemy['act'] = 55
    assert decode_action(policy.act(None).command).inputs[2] == 1
    assert decode_action(policy.act(None).command).inputs[2] == 0
    own.update(act=320, hitstop=2)
    assert decode_action(policy.act(None).command).inputs[2] == 1


def test_corner_punish_does_not_guess_from_distance_alone(monkeypatch):
    own = dict(dir=-1, act=0, hitstop=0, x=1240., y=0., aflags=0, dam=0, combo=0)
    enemy = dict(act=500, frame=40, x=1140., y=0., aflags=0)
    monkeypatch.setattr(p,'decode_shared',lambda obs,schema:SimpleNamespace(players=[own,enemy]))
    policy = p.CornerPunishPolicy()
    assert decode_action(policy.act(None).command).inputs == (1,1,0,0,0,0,0,0)


def test_frame_adapter_preserves_history_and_uses_terminal_not_reset(monkeypatch):
    def observation(rei,act=0):return SimpleNamespace(players=[{},dict(rei=rei,rmax=1000,act=act)])
    monkeypatch.setattr(p,'decode_shared',lambda obs,schema:obs)
    old=observation(1000)
    calls=[]
    base=SimpleNamespace(num_envs=1,current=[old])
    def original(obs,reward,done,infos):
        calls.append('history/executor');base.current=obs
    base._observe_native=original
    p.attach_pressure(base,.2)
    rewards=np.array([0.],np.float32)
    info=dict(frame=1,native_combat_events=[],learner_seat=0)
    base._observe_native([observation(800)],rewards,[False],[info])
    assert rewards[0]==pytest.approx(.04)
    info=dict(frame=2,native_combat_events=[],learner_seat=0,
              terminal_observation=observation(200,143),episode=dict(r=1.),training_context={})
    reward=np.array([1.],np.float32)
    base._observe_native([observation(1000)],reward,[True],[info])
    assert reward[0]==pytest.approx(.96)
    assert info['episode']['r']==pytest.approx(1.)
    assert info['training_context']['pressure']['minimum_opponent_spirit']==200
    assert len(calls)==2
