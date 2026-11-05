"""Executor ownership and policy-mask checks, not native move legality."""
import numpy as np
import pytest
import torch
from gymnasium import spaces
from soku_rl.rl.immediate_commands import (ImmediateController,ImmediateLockedPolicy,
    CONTINUE,RELEASE,CONTROL_INDEX)
from soku_rl.rl.danger_tokens import DangerBuilder,DangerLayout,DangerTokenFeatures
from soku_rl.policy.god.command_intents import SourceCommandCompiler
from test_teacher_continuous import teacher
from test_delayed_intents import state
from test_danger_tokens import native,obj


def test_every_recipe_owns_executor_until_completion_or_explicit_release():
    compiler=SourceCommandCompiler(teacher().package)
    c=ImmediateController(compiler)
    attack=next(i for i,e in enumerate(c.catalog) if e['name']=='5B')
    for index,entry in enumerate(c.catalog):
        if entry['kind'] in ('continue','release'):continue
        c.reset();c.select(index*4,state())
        for frame in range(80):
            if c.execution is None:break
            owner=c.execution
            with pytest.raises(RuntimeError):c.select(attack*4,state(frame))
            assert c.execution is owner
            c.select(CONTINUE*4,state(frame))
            c.tick(state(frame));c.observe((),0,state(frame+1))
            if frame==24 and entry['kind'] in ('hold','source_hold') and c.execution:
                c.select(RELEASE*4,state(frame+1));break
        assert c.execution is None,entry['name']
        assert not any(a['closed_by']=='REPLACED' for a in c.attempts)
        with pytest.raises(RuntimeError):c.select(index*4+1,state())


def test_completed_input_is_not_native_acceptance():
    c=ImmediateController(SourceCommandCompiler(teacher().package))
    index=next(i for i,e in enumerate(c.catalog) if e['name']=='623B')
    c.select(index*4,state())
    f=0
    while c.execution:
        c.tick(state(f));c.observe((),0,state(f+1));f+=1
    assert f>4
    assert c.attempts[-1]['closed_by']=='PROGRAM_END'
    assert c.attempts[-1]['native_action_accepted'] is False


def test_current_only_drops_history_and_objects_but_keeps_danger():
    layout=DangerLayout(0,combat_state=True,current_only=True)
    assert layout.width==1481 and layout.context_width==329
    public=np.zeros(1832,np.float32);n=native(objects=(obj(),))
    a=DangerBuilder(layout).build(public,n,segment=1,control=(0,0,0,0))
    public[:7*221]=42;public[-64:]=1
    b=DangerBuilder(layout).build(public,n,segment=1,control=(0,0,0,0))
    np.testing.assert_array_equal(a,b)
    assert a[-1152:].max()>0
    with pytest.raises(ValueError):DangerLayout(64,combat_state=True,current_only=True)


def test_mask_distribution_ppo_and_restore(tmp_path):
    torch.set_num_threads(1)
    policy=ImmediateLockedPolicy(spaces.Box(-np.inf,np.inf,(1481,),np.float32),spaces.Discrete(620),
        lambda _:3e-5,features_extractor_class=DangerTokenFeatures,
        features_extractor_kwargs=dict(special_slots=0,combat_state=True,current_only=True))
    x=torch.zeros(3,1481)
    catalog=ImmediateController(SourceCommandCompiler(teacher().package)).catalog
    finite=next(i for i,e in enumerate(catalog) if e['name']=='623B')
    held=next(i for i,e in enumerate(catalog) if e['name']=='hold5B')
    x[1,CONTROL_INDEX]=(finite+1)/155;x[2,CONTROL_INDEX]=(held+1)/155
    p=policy.get_distribution(x).distribution.probs
    assert torch.count_nonzero(p[0])==155
    assert torch.count_nonzero(p[1])==1 and p[1,CONTINUE*4]==1
    assert torch.count_nonzero(p[2])==2 and p[2,RELEASE*4]>0
    assert torch.count_nonzero(p[:,1::4])==0
    a,v,log=policy(x)
    vv,ll,entropy=policy.evaluate_actions(x,a)
    torch.testing.assert_close(log,ll);torch.testing.assert_close(v,vv)
    assert torch.isfinite(entropy).all()
    (-ll.mean()+vv.square().mean()).backward()
    assert all(torch.isfinite(p.grad).all() for p in policy.parameters() if p.grad is not None)
    policy.save(tmp_path/'policy.pt')
    restored=ImmediateLockedPolicy.load(tmp_path/'policy.pt',device='cpu')
    torch.testing.assert_close(policy.get_distribution(x).distribution.probs,restored.get_distribution(x).distribution.probs)
