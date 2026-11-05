"""Synthetic receipts are not native evidence; source/helper contract tests."""
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
import torch
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.logger import configure

from soku_rl.rl.shadow_dagger import ShadowDAgger,source_choice,require_native_alignment
from soku_rl.rl.command_supervision import StudentTeacherPPO
from soku_rl.rl.delayed_commands import encode
from soku_rl.rl.storage import PackedObservation
from soku_rl.rl.takeover_training import ActorBC
from soku_rl.policy.god.command_intents import IntentSourceTeacher,intent_catalog
from soku_rl.policy.god.continuous import ExecutionReceipt
from soku_rl.env.observation.shared_native import SCHEMA,decode_shared
from test_teacher_continuous import teacher,packet,install_decision,MASK
from lupa.lua51 import LuaRuntime
from soku_rl.policy.god.api import ScriptAPI


def guide(**kwargs):
    actor=teacher()
    return ShadowDAgger(actor.package,dict(script='01_marisa_main.ai',instruction_limit=200000),
        actor.interface,seed=17,batch_size=4,**kwargs)


def test_no_current_key_continuation_wait_or_stale_label():
    catalog=intent_catalog();context=SimpleNamespace(catalog=catalog)
    actor=teacher()
    actor.api.observe(decode_shared(packet(0),schema=SCHEMA))
    advice=dict(frame=0,plan_id=1,training_label=0,command_intents=[])
    assert not source_choice(advice,actor,context)[1]
    choice=next(i for i,e in enumerate(catalog) if e['name']=='236B')
    entry=dict(valid=True,frame=0,plan_id=1,choice=choice)
    advice['command_intents']=[entry]
    assert source_choice(advice,actor,context)==(choice,True,'CAUSAL_SOURCE_ENTRY_DELAY_ZERO')
    advice['frame']=4
    assert source_choice(advice,actor,context)[2]=='STALE_SOURCE_ENTRY'
    advice.update(frame=0,command_intents=[entry,entry])
    assert not source_choice(advice,actor,context)[1]
    advice['command_intents']=[dict(entry,valid=False)]
    assert not source_choice(advice,actor,context)[1]
    advice['command_intents']=[entry]
    actor.api.observation.players[0]['act']=198
    assert source_choice(advice,actor,context)[2]=='CURRENT_EXECUTOR_INTERRUPTION_STATE'


@pytest.mark.parametrize('script',['01_marisa_main.ai','00_reimu_main.ai'])
def test_source_helper_matching_then_divergence_restarts_real_prefix(script):
    old=teacher(script)
    actor=IntentSourceTeacher(old.package,script,17,old.interface,
        initial_action=0,allow_hitstop_replan=True)
    install_decision(actor,b'key_reset();lvr623(ACT_B)')
    previous=None
    for frame in range(16):
        receipt=None if previous is None else ExecutionReceipt(frame-1,
            previous if frame%3 else (previous+10)%90,1,frame-1,True,
            interrupted=frame in (5,9))
        advice=actor.query(packet(frame,script,hitstop=int(frame==5)),schema=SCHEMA,
            receipt=receipt,trusted_boundary=True,legal_actions=MASK)
        previous=advice['training_label']
        assert previous is not None,advice
        if frame in (3,5,6,9,12,15):
            assert advice['command_intents'][0]['helper']=='lvr623'
        assert actor.memory[b'old_bt']==frame
    assert actor.counts['recoveries']>=5
    assert actor.report()['native_verified'] is False


class Env(gym.Env):
    observation_space=gym.spaces.Box(-1,1,(3,),np.float32)
    action_space=gym.spaces.Discrete(620)
    def reset(self,*,seed=None,options=None):return np.zeros(3,np.float32),{}
    def step(self,a):return np.zeros(3,np.float32),0.,False,False,{}


@pytest.mark.parametrize('limit,expected',[(1e-12,0),(.1,2)])
def test_bc_bounded_cumulative_kl_and_rejection_restores_weights(tmp_path,limit,expected):
    g=guide(max_bc_steps=2,max_kl=limit)
    env=DummyVecEnv([Env])
    model=StudentTeacherPPO('MlpPolicy',env,n_steps=4,batch_size=4,n_epochs=1,seed=7,device='cpu')
    model.set_logger(configure(str(tmp_path),[]));bc=ActorBC(model,1.,.1)
    g.probes=[PackedObservation.pack(np.zeros(3,np.float32))]
    g.samples=[dict(observation=g.probes[0],action=encode(10,0),
        context=dict(teacher_command='236B',actor_source='student',label_source='STUDENT_STATE_DAGGER')) for _ in range(4)]
    original={k:v.clone() for k,v in model.policy.state_dict().items()}
    try:
        r=g.finish_rollout(model,bc,g.metrics(model))
        assert r['bc_updates']==bc.updates==expected
        assert r['cumulative_kl']<=limit
        if not expected:
            assert r['stop_reason']=='CUMULATIVE_KL_LIMIT'
            assert all(torch.equal(v,model.policy.state_dict()[k]) for k,v in original.items())
        assert all(torch.equal(v,model.policy.state_dict()[k]) for k,v in original.items()
                   if k.startswith('value_net.') or k.startswith('mlp_extractor.value_net.'))
        assert not g.samples and len(g.replay)==4
    finally:env.close()


def test_causal_delay_zero_and_no_future_queries():
    g=guide()
    assert g.training_action(37)==148
    assert all(g.training_action(i)%4==0 for i in range(155))


@pytest.mark.parametrize('own,enemy',[(301,154),(302,154),(304,60)])
def test_original_cancel_node_first_yield_matches_unscoped_lua(own,enemy):
    """Exact pinned node bodies; NOT full original scheduler equivalence.

    Artificial node-entry variables and RNG states are identical in both hosts.
    No actual gameplay acceptance is inferred from their emitted keys.
    """
    old=teacher();package=old.package;source=package.files['01_marisa_main.ai']
    start=source.index(b'elseif my_act==301 and enemy_act>=150')
    end=source.index(b'elseif my_act==303',start)
    if own!=301:
        start=source.index(b'elseif (my_act==302 or my_act==304)')
        end=source.index(b'elseif my_act==306',start)
    node=b'if'+source[start+len(b'elseif'):end]+b' end'
    for seed in range(1,9):
        shadow=IntentSourceTeacher(package,'01_marisa_main.ai',seed,old.interface,initial_action=0,
            allow_hitstop_replan=True)
        lua=LuaRuntime(encoding=None,unpack_returned_tuples=True);api=ScriptAPI(lua,seed)
        lua.execute(package.api);lua.execute(package.files['function_command.txt'])
        lua.execute(package.files['def_clc.lua'])
        fields=dict(my_act=own,enemy_act=enemy,my_hitstop=2,is_dir_front=True,front=3,
            d_front=13,my_dir=1,my_frontside=120,dis=120,RnI_B=0,RnI_C=0,ey=0)
        shadow.mode(b'observation')
        for name,value in fields.items():
            shadow.env[name.encode()]=value;lua.globals()[name.encode()]=value
        fn=shadow.compile(b'return function() '+node+b' end',b'@pinned-node')()
        shadow.mode(b'decision');step=shadow.coroutine(fn);step()
        original=lua.execute(b'return function() '+node+b' end')
        step_original=lua.eval(b'coroutine.wrap')(original);step_original()
        assert shadow.api.inputs()==api.inputs()
        assert shadow.api.random_state==api.random_state
        assert shadow.intent_entries


def test_dagger_bounds_and_aggregate_survive_boundary_restore():
    g=guide();g.probes=[PackedObservation.pack(np.zeros(3,np.float32))]
    g.replay=[dict(observation=g.probes[0],action=4,context=dict(teacher_command='x'))]
    state=g.save_state();other=guide();other.restore_state(state)
    assert len(other.probes)==len(other.replay)==1 and not other.actors
    with pytest.raises(ValueError,match='contract'):
        guide(max_kl=.01).restore_state(state)


def test_unlabelled_continue_preserves_only_reconciled_execution():
    g=guide();catalog=intent_catalog()
    cont=next(i for i,e in enumerate(catalog) if e['kind']=='continue')
    controller=SimpleNamespace(execution=object(),catalog=catalog)
    g.trusted[0]=True;g.actors[0]=SimpleNamespace(pending=dict(candidate=1))
    g.advice[0]=dict(command_intents=[])
    assert g.adopted_plan(0,encode(cont,0),None,False,controller)
    g.trusted[0]=False
    assert not g.adopted_plan(0,encode(cont,0),None,False,controller)
    g.trusted[0]=True;g.advice[0]['command_intents']=[dict(new=True)]
    assert not g.adopted_plan(0,encode(cont,0),None,False,controller)


def test_matching_labels_alone_cannot_unlock_training():
    with pytest.raises(RuntimeError,match='BLOCKED'):
        require_native_alignment(dict(student_matches=6,accepted_frames=0))
    with pytest.raises(RuntimeError,match='generic attack'):
        require_native_alignment(dict(student_matches=6,accepted_frames=1))
    require_native_alignment(dict(student_matches=6,accepted_frames=1),intent_contract_verified=True)
