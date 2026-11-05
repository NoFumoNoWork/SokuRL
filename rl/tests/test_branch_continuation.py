from copy import deepcopy
from types import SimpleNamespace as NS
import pytest
import numpy as np
from game_runtime.observation import ObservationReader
from sokurl_platform.batch import EngineBatch
from soku_rl.env.vector_env import TwoPlayerVectorEnv
from soku_rl.env.wrappers.learning import LearningVectorEnv


def reader():
    r=ObservationReader.__new__(ObservationReader)
    r.mode='animation';r.shared_teacher_context=True;r.native_combat=object()
    r.combat_events=NS(segment=3,frame=608,previous={'hp':123})
    r.previous_hp=(9000,8000);r.input_lineage=NS(segment=3,actions={(0,7):{7}})
    r.shared_reader=NS(segment=3,previous=[{'cards':(-1,-1)},{'cards':(-1,-1)}])
    r.passive_qualifier=NS(previous=(100.,200.))
    r.last_time_step=NS(frame=608,diagnostics=dict(segment=3,
        native_combat_events=[dict(segment=3,frame=608,attack_instance=7)]))
    return r


def test_reader_restores_without_emitting_damage_or_discarding_lineage():
    r=reader();state=r.save_branch_state()
    r.previous_hp=(1,2);r.input_lineage.actions.clear()
    result=r.restore_branch_state(state,NS(frameId=608,segmentId=9))
    assert r.previous_hp==(9000,8000) and r.input_lineage.actions=={(0,7):{7}}
    assert r.combat_events.segment==r.input_lineage.segment==9
    assert r.shared_reader.segment==9 and r.shared_reader.previous[0]['cards']==(-1,-1)
    assert result.diagnostics['native_combat_events'][0]['segment']==9
    assert state['input_lineage'].segment==3 and state['last_time_step'].diagnostics['segment']==3
    r.input_lineage.actions.clear()
    r.restore_branch_state(state,NS(frameId=608,segmentId=10))
    assert r.input_lineage.actions=={(0,7):{7}}


@pytest.mark.parametrize('field,value',[('mode','image'),('compact',True),('shared_teacher_context',False),('native_combat',None)])
def test_reader_rejects_unsupported_branch_modes(field,value):
    r=reader();setattr(r,field,value)
    with pytest.raises(RuntimeError):r.save_branch_state()


def test_reader_rejects_wrong_anchor():
    r=reader()
    with pytest.raises(RuntimeError,match='frame mismatch'):
        r.restore_branch_state(r.save_branch_state(),NS(frameId=609,segmentId=4))


def test_backend_restore_rejects_process_substitution():
    b=EngineBatch(10);b.branch_checkpoints[0]=(100,608,{})
    b.processes[0]=NS(pid=101)
    with pytest.raises(RuntimeError,match='identity'):b.restore_branch(0)


def test_vector_restore_preserves_episode_reward_history_and_rebases_epoch():
    e=TwoPlayerVectorEnv.__new__(TwoPlayerVectorEnv)
    e.closed=False;e.episodes={0:None}
    episode=NS(frame=608,reward=NS(segment=3,total=400),observation_history=NS(observations=lambda:np.array([2.])),
        _infos=lambda state,status:{'segment':state.diagnostics['segment']})
    e.branch_states={0:deepcopy(episode)}
    e.backend=NS(restore_branch=lambda _:NS(frame=608,diagnostics={'segment':9}))
    obs,info=e.restore_branch(0)
    assert e.episodes[0].reward.total==400 and e.episodes[0].reward.segment==9
    assert e.branch_states[0].reward.segment==3 and info['segment']==9 and obs[0]==2


def test_learning_restore_copies_history_and_keeps_current_interface():
    e=LearningVectorEnv.__new__(LearningVectorEnv);e.interface=object()
    e.env=NS(restore_branch=lambda _:({'p':1},{'segment':9}))
    class Transform:
        def __init__(self):self.interface=None;self.history=[1,2]
        def _observations(self,observations,infos):return list(self.history)
    e.branch_states={0:Transform()};e.transforms={}
    obs,info=e.restore_branch(0)
    assert obs==[1,2] and e.transforms[0].interface is e.interface
    e.transforms[0].history.append(3)
    assert e.branch_states[0].history==[1,2]
