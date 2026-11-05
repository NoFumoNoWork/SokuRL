from types import SimpleNamespace
import numpy as np
import pytest
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from test_command_supervision import Env
from soku_rl.rl.delayed_commands import (DelayedController,encode,decode,source_window_label,
    migrate_delay_student,tolerance_actions)
from soku_rl.rl.takeover_training import ActorBC
from soku_rl.rl.intent_commands import IntentController
from soku_rl.policy.god.command_intents import intent_catalog,SourceCommandCompiler
from test_teacher_continuous import teacher

def state(frame=0,**kwargs):
    return dict(dict(frame=frame,segment=1,facing=1,action=0,hitstop=0,frame_flags=0),**kwargs)

@pytest.mark.parametrize('delay',range(4))
def test_trigger_0_to_3_f_and_reset(delay):
    actor=teacher();c=DelayedController(SourceCommandCompiler(actor.package))
    command=next(i for i,e in enumerate(c.catalog) if e['name']=='22B')
    c.select(encode(command,delay),state())
    for f in range(4):
        c.tick(state(f))
        assert len(c.attempts)==int(f>=delay)
    assert c.attempts[0]['frame']==delay
    c.reset();assert c.pending is None and not c.attempts

@pytest.mark.parametrize('change',[dict(facing=-1),dict(segment=2),dict(action=150)])
def test_delayed_trigger_cancelled_at_real_boundary(change):
    actor=teacher();c=DelayedController(SourceCommandCompiler(actor.package))
    c.select(encode(30,3),state());c.tick(state())
    c.tick(state(1,**change));c.tick(state(3,**change))
    assert c.pending is None and not c.attempts
    assert c.delay_events[-1]['status']=='CANCELLED'

def test_original_623_entry_uses_past_observation_window_not_key_template():
    catalog=intent_catalog();command=next(i for i,e in enumerate(catalog) if e['name']=='623B')
    window=[dict(frame=i,source_intents=[[],[]],helper_active=[False,False],proposal_consumed=[True,True],
        states=[state(i),state(i)],consumed=[(0,)*8,(0,)*8]) for i in range(4)]
    window[2]['source_intents'][0]=[dict(choice=command,frame=2,helper='lvr623',arguments=[5])]
    result=source_window_label(window,0,state(4))
    assert result['valid'] and result['frame']==0 and result['delay']==2
    assert result['action']==encode(command,2) and not result['accepted']
    assert window[0]['source_intents'][0]==[]
    window[1]['states'][0]['facing']=-1
    assert not source_window_label(window,0,state(4))['valid']

def test_explicit_head_migration_preserves_command_marginals_and_values(tmp_path):
    oldenv=DummyVecEnv([Env])
    class DelayEnv(Env):
        from gymnasium import spaces
        action_space=spaces.Discrete(620)
    env=DummyVecEnv([DelayEnv])
    try:
        source=PPO('MlpPolicy',oldenv,n_steps=4,batch_size=4,device='cpu',seed=7)
        target=migrate_delay_student(source,env)
        x=torch.zeros((3,3))
        with torch.no_grad():
            p=source.policy.get_distribution(x).distribution.probs
            q=target.policy.get_distribution(x).distribution.probs.reshape(3,155,4).sum(-1)
            assert torch.allclose(p,q,atol=2e-8)
            assert torch.equal(source.policy.predict_values(x),target.policy.predict_values(x))
        assert target.policy.optimizer.state_dict()['state']=={}
        assert source.action_space.n==155
        source.save(tmp_path/'old')
        with pytest.raises(ValueError):PPO.load(tmp_path/'old.zip',env=env,device='cpu')
        target.save(tmp_path/'new')
        loaded=PPO.load(tmp_path/'new.zip',env=env,device='cpu')
        assert loaded.action_space.n==620 and loaded.delayed_action_contract==target.delayed_action_contract
        bc=ActorBC(target,.1,.01);labels=torch.tensor([encode(30,2)]*3)
        result=bc.step(x,labels,acceptable_actions=tolerance_actions(labels))
        assert result['updated'] and np.isfinite(result['nll'])
    finally:oldenv.close();env.close()

def test_action_codec_and_tolerance_never_change_command():
    for a in range(620):assert encode(*decode(a))==a
    a=torch.tensor([encode(50,0),encode(50,3)])
    assert tolerance_actions(a).tolist()==[[200,201,202,-1],[-1,201,202,203]]
    with pytest.raises(ValueError):decode(620)

def test_unknown_complex_helper_never_becomes_a_neutral_label():
    window=[dict(frame=i,source_intents=[[],[]],helper_active=[False,False],proposal_consumed=[True,True],
        states=[state(i),state(i)],consumed=[(0,)*8,(0,)*8]) for i in range(4)]
    window[2]['source_intents'][0]=[dict(choice=None,frame=2,helper='lvr2368')]
    result=source_window_label(window,0,state(4))
    assert not result['valid'] and result['reason']=='UNSUPPORTED_SOURCE_HELPER_NOT_MOVEMENT'

def test_movement_entry_has_its_own_subframe_offset():
    command=next(i for i,e in enumerate(intent_catalog()) if e['name']=='6D')
    window=[dict(frame=i,source_intents=[[],[]],helper_active=[False,False],proposal_consumed=[True,True],
        states=[state(i),state(i)],consumed=[(0,)*8,(0,)*8]) for i in range(4)]
    window[3]['source_intents'][0]=[dict(choice=command,frame=3,helper='key_on',arguments=[7],
        evidence_version='helper_call_effect_v2')]
    result=source_window_label(window,0,state(4))
    assert result['valid'] and result['action']==encode(command,3)

def test_past_entry_executor_context_matches_actual_delayed_student():
    actor=teacher();compiler=SourceCommandCompiler(actor.package)
    shadow=IntentController(compiler);student=DelayedController(compiler)
    cmd=next(i for i,e in enumerate(shadow.catalog) if e['name']=='623B')
    student.select(encode(cmd,2),state(0))
    for f in range(8):
        if f==2:shadow.select(cmd,state(f))
        shadow.tick(state(f));student.tick(state(f))
        shadow.observe([],0,state(f+1));student.observe([],0,state(f+1))
        assert shadow.context()==student.context()
    # Before the entry at2F neither observation contains that future choice.
    fresh=IntentController(compiler)
    assert fresh.context()==(0.,0.,0.,0.)


@pytest.mark.parametrize('helper',['lvr623','lvr22','lvr236'])
def test_original_helper_entry_is_recorded_before_full_input_exists(helper):
    from soku_rl.policy.god.executed_intents import RecordedGodActor
    from soku_rl.policy.god.shared_native import SharedNativeAPI
    from soku_rl.rl.cross_teaching import OriginalGodPolicy
    pinned=teacher();policy=OriginalGodPolicy(pinned.package,'01_marisa_main.ai').policy
    actor=RecordedGodActor(policy,17,api_type=SharedNativeAPI)
    actor.lua.execute(pinned.package.files['function_command.txt']);actor.install()
    g=actor.lua.globals();g[b'my_dir']=1;g[b'is_dir_front']=True
    # Synthetic scheduler fixture; the helper itself is unmodified community Lua.
    g[b'yield']=actor.lua.eval(b'function() coroutine.yield() end')
    run=actor.lua.eval(b'''function(f)
      local co=coroutine.create(function() f(5) end)
      return function() local ok,e=coroutine.resume(co);if not ok then error(e) end
        return coroutine.status(co)=='dead' end
    end''')(g[helper.encode()])
    actor.record_frame=2;run()
    keys=actor.api.inputs();entries=actor.intents(keys)
    assert len(entries)==1 and entries[0]['helper']==helper
    assert entries[0]['frame']==2 and entries[0]['command']==helper[3:]+'B'
    assert entries[0]['choice'] is not None
    assert not any(keys[2:5]) # no attack button yet; source intention is already known
    assert actor.active_choice(keys)==entries[0]['choice']
    for f in range(3,20):
        actor.record_frame=f;actor.entries=[]
        done=run();actor.api.inputs()
        assert not actor.entries # nested key_event is not a second action
        if done:break
    assert done and not actor.stack
