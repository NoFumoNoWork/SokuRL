"""Synthetic receipts and source-backed helper tests; not native acceptance."""
import numpy as np
import pytest
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from sokurl_platform.command_input import CommandPlayer
from soku_rl.policy.god.command_intents import IntentSourceTeacher, SourceCommandCompiler, intent_catalog
from soku_rl.policy.god.continuous import ExecutionReceipt
from soku_rl.rl.frame_decisions import NativeDurationCallback
from soku_rl.rl.intent_commands import CommandDecisionView, migrate_intent_student, load_command_student, IntentController
from test_teacher_continuous import teacher, packet, install_decision, MASK


def adapted():
    old=teacher()
    return IntentSourceTeacher(old.package,old.script,17,old.interface,initial_action=old.initial_action)


@pytest.mark.parametrize('motion',['236','623','214','421','22','66','44'])
@pytest.mark.parametrize('facing',[1,-1])
def test_source_program_runs_in_shared_executor(motion,facing):
    actor=adapted();compiler=actor.compiler
    name=motion if motion in ('66','44') else motion+'B'
    entry=next(e for e in intent_catalog() if e['name']==name)
    frames=compiler.canonical_frames(entry,facing)
    player=CommandPlayer(compiler.program(entry))
    actual=[player.next(frame,facing) for frame in range(len(frames))]
    assert actual==list(frames)
    assert player.done


def test_capture_does_not_change_original_source_inputs_or_rng():
    old=teacher();new=adapted()
    body=b'key_reset();lvr236(ACT_B);key_reset();lvr623(ACT_C)'
    install_decision(old,body);install_decision(new,body)
    previous=None;entries=[]
    for frame in range(18):
        receipt=None if previous is None else ExecutionReceipt(frame-1,previous,1,frame-1,True)
        a=old.query(packet(frame),schema='shared_current_native_v1',receipt=receipt,
                    trusted_boundary=True,legal_actions=MASK)
        b=new.query(packet(frame),schema='shared_current_native_v1',receipt=receipt,
                    trusted_boundary=True,legal_actions=MASK)
        assert a['training_label']==b['training_label'],b
        assert old.api.random_state==new.api.random_state
        previous=a['training_label'];entries.extend(b['command_intents'])
    valid=[e for e in entries if e['valid']]
    assert {'236B','623C'} <= {e['command'] for e in valid}
    assert all(e['helper']!='key_event' for e in valid)  # nested button calls are not new decisions
    assert new.counts['observations']==18


def test_rejection_and_source_hold_recovery():
    actor=adapted()
    install_decision(actor,b'key_reset();lvr236h(ACT_B)')
    result=actor.query(packet(0),schema='shared_current_native_v1',trusted_boundary=True,legal_actions=MASK)
    assert result['training_label'] is not None
    assert any(e['valid'] and e['command']=='236holdB' for e in result['command_intents'])
    install_decision(actor,b'key_reset();lvr236(ACT_B)')
    result=actor.query(packet(1),schema='shared_current_native_v1',trusted_boundary=True,legal_actions=MASK,
        receipt=ExecutionReceipt(0,(result['training_label']+10)%90,1,0,True))
    assert any(e['valid'] and e['command']=='236B' for e in result['command_intents'])
    assert actor.counts['recoveries']>=1
    assert actor.memory[b'old_bt']==1


def test_controller_continue_is_not_restart_and_facing_change_releases():
    actor=adapted();controller=IntentController(actor.compiler)
    index=actor.by_name['236B'];keep=actor.by_name['CONTINUE']
    state=dict(frame=0,facing=1,action=0,hitstop=0,segment=0)
    controller.select(index,state)
    first=controller.tick(state)
    controller.select(keep,state|dict(frame=1))
    second=controller.tick(state|dict(frame=1))
    assert first!=second
    controller.tick(state|dict(frame=2,facing=-1))
    assert controller.active is None
    assert controller.attempts[0]['closed_by']=='FACING_CHANGED'


@pytest.mark.parametrize('motion',['236','623','214','421','22','66','44'])
def test_direction_mapping_uses_actual_source_program(motion):
    actor=adapted()
    entry=dict(helper='lvr'+motion,arguments=[] if motion in ('66','44') else [5],
        requested=(0,)*10,facing=-1,is_dir_front=False)
    choice,reason=actor.map_entry(entry)
    assert choice is not None,reason
    expected=motion.translate(str.maketrans('12346789','32164987'))
    assert actor.catalog[choice]['name']==expected+('' if motion in ('66','44') else 'B')


def test_raw_press_is_explicit_open_hold_not_fixed_tap():
    actor=adapted()
    install_decision(actor,b'key_reset();key_on(ACT_B);yield();key_off(ACT_B);yield()')
    result=actor.query(packet(0),schema='shared_current_native_v1',trusted_boundary=True,legal_actions=MASK)
    assert any(e['valid'] and e['command']=='hold5B' for e in result['command_intents'])
    index=actor.by_name['hold5B']
    controller=IntentController(actor.compiler)
    state=dict(frame=0,facing=1,action=0,hitstop=0,segment=0)
    controller.select(index,state)
    for frame in range(6):controller.tick(state|dict(frame=frame))
    assert controller.execution is not None
    controller.select(actor.by_name['RELEASE'],state|dict(frame=6))
    assert controller.execution is None


def test_report_preserves_numpy_scalar_values_and_rejects_unknown():
    import json
    from smoke_command_intents import json_scalar
    assert json.loads(json.dumps({'count':np.int64(86)},default=json_scalar))=={'count':86}
    with pytest.raises(TypeError):json.dumps({'unknown':object()},default=json_scalar)


def test_unadopted_helper_replans_at_current_command_boundary():
    actor=adapted()
    install_decision(actor,b'key_reset();lvr236(ACT_B)')
    previous=None;plans=[]
    for frame in range(5):
        result=actor.query(packet(frame),schema='shared_current_native_v1',trusted_boundary=True,legal_actions=MASK,
            receipt=None if previous is None else ExecutionReceipt(frame-1,previous,1,frame-1,True),
            command_boundary=frame==4,executor_has_plan=False)
        previous=result['training_label'];plans.append(result['plan_id'])
    assert plans[4]>plans[3]
    assert any(e['valid'] and e['frame']==4 and e['command']=='236B' for e in result['command_intents'])
    assert actor.memory[b'old_bt']==4


def test_other_lane_terminal_does_not_move_command_or_observer_ticks():
    import gymnasium as gym
    from soku_rl.env.observation.shared_native import SHARED_FEATURES, SCHEMA, decode_shared

    class Toy(gym.Env):
        observation_space = gym.spaces.Box(-np.inf, np.inf, (SHARED_FEATURES,), np.float32)
        action_space = gym.spaces.Discrete(90)

        def __init__(self, limit):
            self.limit = limit
            self.inputs = []

        def reset(self, seed=None, options=None):
            self.frame = 0
            return packet(0), {}

        def step(self, action):
            self.inputs.append(int(action))
            self.frame += 1
            return packet(self.frame), 1., self.frame == self.limit, False, {}

    actor = adapted()
    def run(limit):
        env = DummyVecEnv([lambda: Toy(limit), lambda: Toy(100)])
        view = CommandDecisionView(env, actor.interface, actor.package)
        ticks = [[], []]
        def observe(lane, previous, following, done, info):
            ticks[lane].append(int(decode_shared(following, schema=SCHEMA).world['frame']))
        view.frame_observer = observe
        try:
            view.reset()
            for action in ('236B', 'RELEASE'):
                view.step([actor.by_name[action]] * 2)
            return ticks, [e.inputs for e in env.envs]
        finally:
            view.close()

    ticks, inputs = run(3)
    assert ticks == [[1, 2, 3, 1, 2, 3], list(range(1, 9))]
    assert len(inputs[0]) == 6
    assert inputs[1] == run(100)[1][1]


@pytest.mark.parametrize('lanes',[1,2])
def test_explicit_new_head_ppo_bc_save_restore(tmp_path,lanes):
    import gymnasium as gym
    from soku_rl.env.observation.shared_native import SHARED_FEATURES
    from soku_rl.rl.takeover_training import ActorBC
    actor=adapted()
    data=packet(0)
    class Toy(gym.Env):
        observation_space=gym.spaces.Box(-np.inf,np.inf,(SHARED_FEATURES,),np.float32)
        action_space=gym.spaces.Discrete(90)
        def reset(self,seed=None,options=None):
            self.t=0;return data,{}
        def step(self,action):
            self.t+=1
            return packet(self.t),float(action==42),self.t==9,False,{'segment':0,'learner_seat':0}
    view=CommandDecisionView(DummyVecEnv([Toy]*lanes),actor.interface,actor.package)
    source=PPO.load('rl/runs/teacher-lunatic-approved-20261019/execution/train/final.zip',device='cpu')
    source.n_steps=4;source.batch_size=4;source.n_epochs=1
    torch.set_num_threads(2)
    model=migrate_intent_student(source,view)
    assert model.action_space.n==len(intent_catalog())!=90
    assert model.observation_space.shape==(39702,)
    model.learn(4,callback=NativeDurationCallback())
    assert view.native_frames.tolist()==[13]*lanes  #4+4+1 terminal, then4
    assert model.rollout_buffer.durations.tolist()==[[n]*lanes for n in [4,4,1,4]]
    obs=view.reset()
    bc=ActorBC(model,1.,.001)
    rows=torch.as_tensor(np.repeat(obs,4,axis=0))
    labels=torch.full((len(rows),),actor.by_name['236B'],dtype=torch.long)
    before=bc.step(rows,labels)
    after=bc.step(rows,labels)
    assert after['nll']<before['nll']
    model.save(tmp_path/'intent.zip')
    restored=load_command_student(tmp_path/'intent.zip',device='cpu')
    assert np.array_equal(model.predict(obs,deterministic=True)[0],restored.predict(obs,deterministic=True)[0])
    from soku_rl.rl.takeover_training import Demonstrations,save_bundle,restore_bundle
    demos=Demonstrations(4,1000000,int(view.action_space.n))
    demos.add(obs[0],actor.by_name['236holdB'],actor_source='teacher',valid=True,context={'frame':0})
    state=dict(phase='evaluation',cycle=0,evaluations=[],demos=demos)
    manifest=save_bundle(tmp_path/'bundle',model,bc,state,{'test':'command-v2'})
    again,restored_bc,saved=restore_bundle(manifest,view,'cpu',{'test':'command-v2'},1.,.001,
                                          model_loader=load_command_student)
    assert saved['phase']=='evaluation' and saved['demos'].action_count==view.action_space.n
    assert saved['demos'].rows[0]['action']==actor.by_name['236holdB']
    assert restored_bc.updates==bc.updates
    assert np.array_equal(model.predict(obs,deterministic=True)[0],again.predict(obs,deterministic=True)[0])
    restored.command_contract['catalog'][0]['name']='wrong_command'
    restored.save(tmp_path/'mismatch.zip')
    with pytest.raises(ValueError,match='contract mismatch'):
        load_command_student(tmp_path/'mismatch.zip',device='cpu')
    with pytest.raises(ValueError,match='contract mismatch'):
        load_command_student('rl/runs/teacher-lunatic-approved-20261019/execution/train/final.zip',device='cpu')
