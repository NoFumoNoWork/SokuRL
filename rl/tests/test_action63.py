import numpy as np
import pytest
import torch
from gymnasium import spaces
from sokurl_platform.command_input import CommandPlayer
from soku_rl.policy.action63 import *
from soku_rl.rl.action63 import Action63Controller,Action63Policy,CHARACTER_INDEX,CONTROL_INDEX
from soku_rl.rl.danger_tokens import DangerTokenFeatures
from test_command_panel import compiler
from test_delayed_intents import state


def test_exact_order_and_character_only_no_alias_merge():
    assert len(ACTIONS)==63 and [len(x) for x in (ATTACKS,SKILLS,HOLDS,MOVEMENT)]==[15,10,19,19]
    assert not any('tap' in n for n in ACTIONS)
    assert character_mask(1)[INDEX['214C']] and character_mask(1)[INDEX['22C']]
    assert not character_mask(0)[INDEX['6C']] and character_mask(0)[INDEX['421C']]
    assert not character_mask(1)[INDEX['421C']]
    assert character_mask(0).sum()==50 and character_mask(1).sum()==58


def test_all_programs_finite_exact_holds_terminal_direction_release():
    c=Action63Compiler(compiler())
    for name in ACTIONS:
        program=c.program(name);p=CommandPlayer(program);frames=[]
        for f in range(sum(s.frames for s in program)):
            frames.append(p.next(f,1,segment=1))
        assert p.done and len(frames)<64,name
        if name in HOLDS:
            n=int(name.rsplit('_',1)[1]);button=name.split('_')[0][-1]
            column=2+'ABC'.index(button)
            held=[keys for keys in frames if keys[column]]
            assert len(held)==n,name
            assert len({k[:2] for k in held})==1,name
            assert frames[-1]==(0,)*8,name
            if name.startswith('236hold'):assert held[0][:2]==(1,0)
            if name.startswith('22hold'):assert held[0][:2]==(0,1)


def test_attack_protected_movement_interruptible():
    c=Action63Controller(compiler());s=dict(state(),character=1)
    c.select(INDEX['6D'],s);moving=c.execution
    c.select(INDEX['623B'],s);attack=c.execution
    assert moving is not attack and c.attempts[0]['closed_by']=='MOVEMENT_INTERRUPTED'
    with pytest.raises(RuntimeError):c.select(INDEX['5B'],s)
    assert c.execution is attack
    c.select(INDEX['5move'],s);assert c.execution is attack
    for f in range(16):
        c.tick(dict(s,frame=f));c.observe((),0,dict(s,frame=f+1))
        if c.execution is None:break
    assert c.execution is None and not c.attempts[-1]['accepted']


def test_teacher_projection_never_invents_hold_duration_or_delay():
    from soku_rl.rl.action63_teacher import project_target,LEGACY,Action63DAgger
    from types import SimpleNamespace
    legacy={e['name']:i*4 for i,e in enumerate(LEGACY)}
    assert project_target(legacy['623B'],1)[0]==INDEX['623B']
    assert project_target(legacy['tap6A'],1)[0]==INDEX['6A']
    assert project_target(legacy['421B'],1)[0] is None
    assert project_target(legacy['623B']+1,1)[0] is None
    assert project_target(legacy['236holdB'],1)[0] is None
    with pytest.raises(ValueError):project_target(-1,1)
    with pytest.raises(ValueError):Action63DAgger.restore_state(SimpleNamespace(),{})


def test_policy_mask_sampling_gradients_and_restore(tmp_path):
    torch.set_num_threads(1)
    policy=Action63Policy(spaces.Box(-np.inf,np.inf,(1481,),np.float32),spaces.Discrete(63),lambda _:3e-5,
        features_extractor_class=DangerTokenFeatures,
        features_extractor_kwargs=dict(special_slots=0,combat_state=True,current_only=True))
    x=torch.zeros(4,1481);x[:,CHARACTER_INDEX]=torch.tensor([0,1,1,1])
    x[2,CONTROL_INDEX]=(INDEX['623B']+1)/63
    x[3,CONTROL_INDEX]=(INDEX['6D']+1)/63
    probs=policy.get_distribution(x).distribution.probs
    assert (probs>0).sum(1).tolist()==[50,58,1,58]
    a,v,log=policy(x);vv,ll,entropy=policy.evaluate_actions(x,a)
    torch.testing.assert_close(v,vv);torch.testing.assert_close(log,ll)
    assert a[2]==INDEX['5move'] and ll[2]==0
    (-ll.mean()+vv.square().mean()).backward()
    assert all(torch.isfinite(p.grad).all() for p in policy.parameters() if p.grad is not None)
    policy.save(tmp_path/'policy.pt');restored=Action63Policy.load(tmp_path/'policy.pt',device='cpu')
    torch.testing.assert_close(probs,restored.get_distribution(x).distribution.probs)


@pytest.mark.parametrize('seat',[0,1])
def test_three_damage_rewards_are_cumulative_and_symmetric(seat):
    from soku_rl.env.reward import CombatReward,CombatRewardConfig
    from test_reward_v2 import hit,step
    r=CombatReward(CombatRewardConfig(combo_beta=0,counter_coefficient=0,passive_b=0,
        damage_goal_milestone=.2,damage_goal_second_milestone=.3,damage_goal_win=.4,
        damage_goal_cumulative=True))
    r.reset(step(0));hp=[10000,10000];bonus=0
    for f,(before,after,expected) in enumerate([(10000,8000,5000),(8000,7000,2500),(7000,6000,2500)],1):
        e=hit(f,before,after);e.update(attacker_seat=seat,defender_seat=1-seat);hp[1-seat]=after
        _,parts=r.step(step(f,tuple(hp),(e,)))
        delta=parts[seat]['milestone']+parts[seat]['terminal'];assert delta==expected
        bonus+=delta
    assert bonus==10000 and r.ended
