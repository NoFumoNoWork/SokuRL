"""Open attack requests have source evidence, not invented release/acceptance."""
import copy
import numpy as np
import pytest

from soku_rl.policy.god.command_intents import SourceCommandCompiler,intent_catalog,MOTIONS
from soku_rl.rl.source_attack import attack_request_choice,RAW,CHARGED,SCOPE
from soku_rl.rl.source_dataset import validate_source_rows
from soku_rl.rl.source_dagger import SourceDAgger
from soku_rl.env.observation.shared_native import SCHEMA
from test_teacher_continuous import teacher,packet,install_decision,MASK


@pytest.mark.parametrize('motion',MOTIONS)
@pytest.mark.parametrize('button',[5,6])
@pytest.mark.parametrize('facing',[-1,1])
@pytest.mark.parametrize('front',[False,True])
def test_charged_helpers_match_existing_compiler_and_open_tail(motion,button,facing,front):
    compiler=SourceCommandCompiler(teacher().package)
    call=dict(helper='lvr'+motion+'h',arguments=[button],requested=[0]*10,
              facing=facing,is_dir_front=front,frame=0,plan_id=1)
    target,reason=attack_request_choice([call],0,compiler)
    assert reason==CHARGED
    entry=intent_catalog()[target//4]
    expected=compiler.frames(call['helper'],button,facing,front,(0,)*10)
    assert compiler.canonical_frames(entry,facing)==expected
    assert expected[-1][button-2] and sum(expected[-1][2:])==1
    assert compiler.program(entry)[-1].frames==10000  # existing open tail, NOT a source duration


def raw_calls():
    k=[0]*10
    result=[]
    for helper,args,line in [('key_resetEX',[],51),('key_on',[1],1847),
                             ('key_on',[5],1848),('wait',[20],1849)]:
        result.append(dict(helper=helper,arguments=args,line=line,frame=0,plan_id=1,
            source='@community/01_marisa_main.ai',requested=k.copy(),facing=1,is_dir_front=True))
        if helper=='key_on':k[args[0]]=1
    return result


def test_raw_2b_fixed_wait_labels_only_initiation_and_reloads_strictly():
    compiler=SourceCommandCompiler(teacher().package);calls=raw_calls()
    target,reason=attack_request_choice(calls,0,compiler)
    assert reason==RAW and intent_catalog()[target//4]['name']=='hold2B'
    context=dict(lane=0,episode=1,frame=0,seat=0,valid=True,teacher_action=target,
        student_action=0,teacher_command='hold2B',actor_source='student',label_source='STUDENT_STATE_DAGGER',
        reason=reason,teacher_source_calls=calls,teacher_target_scope=SCOPE)
    x=np.zeros((1,3539),np.float32);y=np.array([target],np.int64)
    with pytest.raises(ValueError):validate_source_rows(x,y,[context],compiler,allow_wait_prefix=True)
    rows,stats=validate_source_rows(x,y,[context],compiler,allow_attack_requests=True)
    assert stats['student_disagreements']==1 and rows[0]['context']['teacher_target_scope']==SCOPE
    context['teacher_target_scope']='full_charge_and_release_verified'
    with pytest.raises(ValueError,match='attack initiation'):
        validate_source_rows(x,y,[context],compiler,allow_attack_requests=True)


@pytest.mark.parametrize('kind',['short','held','multi','card','offgrid','unknown','stale'])
def test_unsupported_attack_request_has_no_neutral_or_finite_replacement(kind):
    compiler=SourceCommandCompiler(teacher().package);calls=raw_calls();frame=0
    if kind=='short':calls[-1]['arguments']=[3]
    if kind=='held':calls[-2]['requested'][5]=1
    if kind=='multi':calls[-1]['requested'][6]=1
    if kind=='card':calls[-1]['requested'][9]=1
    if kind=='offgrid':frame=1
    if kind=='unknown':calls[-2]['helper']='unknown_press'
    if kind=='stale':calls[0]['frame']=4
    assert attack_request_choice(calls,frame,compiler)[0] is None


@pytest.mark.parametrize('code',[b'key_reset();lvr22h(ACT_B)',
    b'key_reset();key_on(ACT_DOWN);key_on(ACT_B);wait(20)'])
def test_student_rejection_keeps_attack_target_but_not_execution_plan(code):
    old=teacher();g=SourceDAgger(old.package,dict(script=old.script,instruction_limit=200000),
        old.interface,seed=17,max_bc_steps=0,query_schedule='student_boundary',attack_requests=True)
    actor=g.create_actor(old.package,old.script,17,old.interface,initial_action=0,
                         allow_hitstop_replan=True,input_proof_version=2)
    install_decision(actor,code)
    g.actors[0]=actor;g.trusted[0]=False;g.episodes[0]=1
    row=actor.query(packet(0),schema=SCHEMA,trusted_boundary=True,legal_actions=MASK)
    row=g._admit(0,row,True);target=row['finite_source_target']
    g.advice[0]=row
    view=__import__('types').SimpleNamespace(current=[packet(0)],
        venv=__import__('types').SimpleNamespace(players=[0]),
        controllers=[__import__('types').SimpleNamespace(catalog=intent_catalog(),execution=None)])
    actions=np.array([(target+4)%620]);before=actions.copy()
    g.begin_decision(view,actions,np.zeros((1,3539),np.float32))
    assert np.array_equal(actions,before) and g.samples[0]['action']==target
    assert g.samples[0]['context']['teacher_target_scope']==SCOPE
    assert actor.pending is None and not g.trusted[0]


def test_attack_feature_requires_explicit_schedule_and_restore_identity():
    old=teacher();args=(old.package,dict(script=old.script,instruction_limit=200000),old.interface)
    with pytest.raises(ValueError,match='explicit'):SourceDAgger(*args,seed=17,attack_requests=True)
    g=SourceDAgger(*args,seed=17,query_schedule='student_boundary',attack_requests=True)
    saved=g.save_state();saved['attack_requests']=False
    with pytest.raises(ValueError,match='attack request'):g.restore_state(saved)


def test_recorded_bc_targets_do_not_change_actor_update_or_count_disabled_loss():
    import torch
    from stable_baselines3.common.vec_env import DummyVecEnv
    from soku_rl.rl.command_supervision import StudentTeacherPPO
    from soku_rl.rl.takeover_training import ActorBC
    from soku_rl.rl.source_training import tree_equal
    from train_source_dagger import RecordedActorBC
    from test_source_training import Env
    torch.set_num_threads(1)
    env=DummyVecEnv([Env])
    try:
        a=StudentTeacherPPO('MlpPolicy',env,n_steps=4,batch_size=4,
                            policy_kwargs=dict(net_arch=[8]),device='cpu')
        b=StudentTeacherPPO('MlpPolicy',env,n_steps=4,batch_size=4,
                            policy_kwargs=dict(net_arch=[8]),device='cpu')
        b.policy.load_state_dict(a.policy.state_dict())
        recorded=RecordedActorBC(a,.1,.001);original=ActorBC(b,.1,.001)
        x=torch.zeros((2,3539));y=torch.tensor([120,244])
        recorded.step(x,y);original.step(x,y)
        assert tree_equal(a.policy.state_dict(),b.policy.state_dict())
        assert recorded.batch_targets==[[120,244]]
        disabled=RecordedActorBC(a,0.,.001);disabled.step(x,y)
        assert not disabled.batch_targets and not disabled.updates
    finally:env.close()


def test_offset_attack_boundary_requires_explicit_policy_evidence():
    compiler=SourceCommandCompiler(teacher().package);calls=raw_calls()
    for call in calls:call['frame']=2
    assert attack_request_choice(calls,2,compiler)[0] is None
    target,reason=attack_request_choice(calls,2,compiler,policy_boundary=True)
    assert reason==RAW
    context=dict(lane=0,episode=1,frame=2,seat=0,valid=True,teacher_action=target,
        student_action=0,teacher_command='hold2B',actor_source='student',label_source='STUDENT_STATE_DAGGER',
        reason=reason,teacher_source_calls=calls,teacher_target_scope=SCOPE)
    x=np.zeros((1,3539),np.float32);y=np.array([target],np.int64)
    with pytest.raises(ValueError):validate_source_rows(x,y,[context],compiler,allow_attack_requests=True)
    context['policy_boundary_contract']='actual_vecenv_decision_v1'
    rows,_=validate_source_rows(x,y,[context],compiler,allow_attack_requests=True)
    assert rows[0]['context']['frame']==2  # never round or relabel the native frame


def test_async_episode_end_keeps_other_lane_actual_decision_boundary():
    import gymnasium as gym
    from types import SimpleNamespace
    from stable_baselines3.common.vec_env import DummyVecEnv
    from soku_rl.rl.frame_decisions import FrameDecisionView
    from soku_rl.policy.god.continuous import ExecutionReceipt
    from soku_rl.env.observation.shared_native import decode_shared
    class E(gym.Env):
        observation_space=gym.spaces.Box(0,100,(1,),np.float32)
        action_space=gym.spaces.Discrete(90)
        def __init__(self,terminal):self.terminal=terminal
        def reset(self,*,seed=None,options=None):self.frame=0;return np.zeros(1,np.float32),{}
        def step(self,action):
            self.frame+=1
            return np.array([self.frame],np.float32),0.,self.terminal and self.frame==2,False,{}
    view=FrameDecisionView(DummyVecEnv([lambda:E(True),lambda:E(False)]),frames=4)
    old=teacher();guide=SourceDAgger(old.package,dict(script=old.script,instruction_limit=200000),
        old.interface,seed=17,query_schedule='student_boundary',attack_requests=True)
    try:
        view.reset();obs,_,done,infos=view.step(np.array([0,0]))
        assert done.tolist()==[True,False] and obs[:,0].tolist()==[0,4]
        assert [i['decision_native_frames'] for i in infos]==[2,4]
        native=decode_shared(packet(4),schema=SCHEMA)
        receipt=ExecutionReceipt(1,0,1,1,True,proof_version=2,sample_verified=True,sample_index=4)
        context=SimpleNamespace(supervision_boundary=True)
        assert guide.query_boundary_in_view(context,receipt,True,native)
        context.supervision_boundary=False
        assert not guide.query_boundary_in_view(context,receipt,True,native)
    finally:view.close()
