import numpy as np
import pytest

from soku_rl.rl.cross_teaching import NativeTeacherInput,TeacherInputAdapter,executed_command_label
from soku_rl.rl.intent_commands import IntentController
from soku_rl.env.encoding import decode_action
from soku_rl.policy.god.command_intents import SourceCommandCompiler
from soku_rl.policy.god.package import ScriptPackage
from pathlib import Path
from soku_rl.rl.cross_teaching import teaching_cycle


def test_teacher_tag_bypasses_only_input_mapping_not_learning_history():
    class Raw:
        def step(self,commands):
            assert commands=={0:{'p':42,'q':17}}
            return tuple({0:n} for n in range(5))
    class Transform:
        def step(self,commands,result):
            assert commands=={'p':42,'q':17};assert result==(0,1,2,3,4)
            return result
    class Interface:
        def command(self,action):return action+40
    class Learning:
        env=Raw();interface=Interface();transforms={0:Transform()}
    result=TeacherInputAdapter(Learning()).step({0:{'p':2,'q':NativeTeacherInput(17)}})
    assert result==tuple({0:n} for n in range(5))
    with pytest.raises(ValueError):NativeTeacherInput(-1)


def test_exact_labels_require_consecutive_same_segment_and_mask_ambiguity():
    root=Path(__file__).resolve().parents[2]
    directory=root/'third_party/th123_ai/package/th123ai/script'
    if not directory.exists():pytest.skip('external source package unavailable')
    compiler=SourceCommandCompiler(ScriptPackage(directory,root/'third_party/th123_ai/source/th123_ai/api.ai'))
    states=[dict(frame=i,segment=1,facing=1,action=0,hitstop=0,frame_flags=0x20) for i in range(9)]
    result=executed_command_label(compiler,states,[(0,)*8]*8,[[] for _ in range(8)])
    assert result['valid'] is False and result['reason']=='AMBIGUOUS'
    states[-1]=dict(states[-1],segment=2)
    with pytest.raises(ValueError,match='same-segment'):executed_command_label(compiler,states,[(0,)*8]*8,[[] for _ in range(8)])


@pytest.mark.parametrize('mode,cycle,expected',[('ppo',0,['PPO']),
    ('bc_then_ppo',0,['BC','PPO']),('bc_then_ppo',1,['PPO']),('alternating',0,['PPO','BC'])])
def test_teaching_modes_never_supply_teacher_rows_to_ppo(mode,cycle,expected):
    called=[]
    class Model:
        num_timesteps=0;_n_updates=0
        def learn(self,count,*,callback,reset_num_timesteps):
            assert count==16 and callback=='native' and not reset_num_timesteps
            called.append('PPO');self.num_timesteps+=count;self._n_updates+=1
    class BC:
        def step(self,obs,act):
            assert obs=='teacher-observation' and act=='actual-teacher-command'
            called.append('BC');return {'updated':True}
    result=teaching_cycle(Model(),BC(),mode=mode,cycle=cycle,ppo_decisions=16,
        bc_batches=[('teacher-observation','actual-teacher-command')],callback='native')
    assert called==expected==result['phases'] and result['student_decisions']==16


def test_demonstration_contract_integrity_and_learner_role(tmp_path):
    import json
    import hashlib
    from types import SimpleNamespace
    from train_cross_teaching import demonstration_rows
    from soku_rl.rl.danger_tokens import DangerLayout,SCHEMA
    layout=DangerLayout(64)
    data=tmp_path/'demonstrations.npz'
    np.savez(data,observations=np.zeros((2,layout.width),np.float32),actions=np.array([10,30]))
    report=dict(status='PASS_SELFPLAY_COLLECTION_NOT_FULL_LABEL_COVERAGE',ppo_samples=0,
        package_fingerprint='package',observation_schema=SCHEMA,special_slots=64,motion_sample_frames=4,
        danger=json.loads(json.dumps(layout.config.__dict__)),data_sha256=hashlib.sha256(data.read_bytes()).hexdigest(),
        labels=[dict(valid=True,character=1,action=10),dict(valid=True,character=0,action=30)])
    path=tmp_path/'report.json';path.write_text(json.dumps(report))
    x,y,identity=demonstration_rows(tmp_path,SimpleNamespace(fingerprint='package'),layout,1)
    assert x.shape==(1,layout.width) and y.tolist()==[10] and identity['rows']==1
    report['motion_sample_frames']=1;path.write_text(json.dumps(report))
    with pytest.raises(ValueError,match='source/schema'):demonstration_rows(tmp_path,SimpleNamespace(fingerprint='package'),layout,1)
    report['motion_sample_frames']=4;path.write_text(json.dumps(report));data.write_bytes(b'tampered')
    with pytest.raises(ValueError,match='source/schema'):demonstration_rows(tmp_path,SimpleNamespace(fingerprint='package'),layout,1)


def test_live_bc_requires_attacks_and_does_not_touch_ppo_buffer():
    from types import SimpleNamespace
    from soku_rl.rl.cross_teaching import LiveBCObserver
    model=SimpleNamespace(num_timesteps=0,_n_updates=0,rollout_buffer=SimpleNamespace(pos=0,full=False),device='cpu')
    class BC:
        def step(self,observations,actions):
            assert observations.shape==(4,3) and len(set(actions.tolist()))>=2
            return dict(updated=True,nll=1.)
    observer=LiveBCObserver(model,BC(),batch_size=4,new_rows=4,interval_frames=4,
        max_updates=2,attack_fraction=.5,seed=1)
    def label(frame,action):return dict(valid=True,reason='EXACT',action=action,
        frame=frame,available_frame=frame+8,seat=0,character=1)
    for f in range(4):observer(label(f*4,10),np.ones(3,np.float32))
    assert not observer.updates
    observer(label(16,30),np.ones(3,np.float32))
    assert len(observer.updates)==1 and observer.updates[0]['attack_rows']==1
    assert len(set(observer.updates[0]['row_ids']))==4
    model.num_timesteps=1
    with pytest.raises(RuntimeError,match='PPO rollout'):observer(label(20,30),np.ones(3,np.float32))
    observer.begin_episode();assert len(observer.buffer.rows)==5
    bad=label(0,30);bad['available_frame']=1
    with pytest.raises(ValueError,match='precedes'):observer(bad,np.ones(3,np.float32))


def test_cached_recipes_match_reference_across_facing_reaction_and_feedback():
    from soku_rl.rl.cross_teaching import reference_executed_command_label
    root=Path(__file__).resolve().parents[2]
    directory=root/'third_party/th123_ai/package/th123ai/script'
    if not directory.exists():pytest.skip('external source package unavailable')
    compiler=SourceCommandCompiler(ScriptPackage(directory,root/'third_party/th123_ai/source/th123_ai/api.ai'))
    rng=np.random.default_rng(2189)
    for case in range(100):
        facing=int(rng.choice([-1,1]))
        states=[dict(frame=70+i,segment=2,facing=facing,action=0,hitstop=int(rng.integers(0,9)),frame_flags=0x20) for i in range(9)]
        if case%3==0:
            for s in states[int(rng.integers(1,8)):]:s['facing']=-facing
        if case%4==0:states[int(rng.integers(1,8))]['action']=int(rng.choice([50,150,158,199]))
        event=dict(kind='ACTION_TRANSITION',attacker_seat=case%2,accepted=True,
            native_input_scope=1,lineage='DIRECT',action_after=400)
        events=[[event] for _ in range(8)]
        controller=IntentController(compiler);controller.select(int(rng.integers(0,len(controller.catalog))),states[0])
        keys=[]
        for i in range(8):
            keys.append(tuple(decode_action(controller.tick(states[i])).inputs));controller.observe(events[i],case%2,states[i+1])
        if case%5==0:keys[3]=(0,0,0,0,1,0,0,0)
        assert executed_command_label(compiler,states,keys,events,seat=case%2)==reference_executed_command_label(compiler,states,keys,events,seat=case%2)


def test_teacher_history_and_target_consumption_are_separate_guards():
    from soku_rl.rl.cross_teaching import consumption_mismatch
    records=[dict(proposal_consumed=[True,True]) for _ in range(24)]
    assert consumption_mismatch(records,8,0) is None
    records[2]['proposal_consumed'][0]=False
    assert consumption_mismatch(records,8,0)=='HISTORY_INPUT_NOT_CONSUMED'
    assert consumption_mismatch(records,8,1) is None
    records[9]['proposal_consumed'][0]=False
    assert consumption_mismatch(records,8,0)=='TEACHER_INPUT_NOT_CONSUMED'
    assert consumption_mismatch(records,0,1) is None
