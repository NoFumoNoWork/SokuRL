from types import SimpleNamespace
import numpy as np
import pytest
from soku_rl.env.encoding import AGENTS
import soku_rl.rl.pool_env as module


class Controller:
    def select(self,*args):pass
    def tick(self,*args):return 0
    def observe(self,*args):pass


class FakePool(module.LocalPoolVecEnv):
    def reset(self):
        self.node=dict(node_id='test');self.elapsed=0;self.segment=1
        self.controllers=[Controller(),Controller()]
        self.actors=[SimpleNamespace(act=lambda _:SimpleNamespace(command=0)) for _ in (0,1)]
        self.current={a:None for a in AGENTS};self.window_reward=np.zeros(2)
        return self._features()
    def _features(self):
        value=np.zeros((self.num_envs,1481),np.float32);value[:,0]=self.elapsed
        return value


@pytest.mark.parametrize('mode,seat,expected',[
    ('dual',0,()),('fixed_teacher',0,(1,)),('fixed_teacher',1,(0,))])
def test_restore_only_requests_teachers_that_will_continue(monkeypatch,mode,seat,expected):
    monkeypatch.setattr(module,'SourceCommandCompiler',lambda _:None)
    monkeypatch.setattr(module,'Action63Controller',lambda *a,**kw:Controller())
    calls=[]
    def restore(*args,**kwargs):
        calls.append(kwargs['teacher_seats'])
        return {},[None,None],1
    monkeypatch.setattr(module,'restore_prefix',restore)
    monkeypatch.setattr(module.LocalPoolVecEnv,'_features',lambda self:np.zeros((self.num_envs,1481),np.float32))
    env=module.LocalPoolVecEnv(None,None,{'game':{}},
        [dict(split='train',game_id='game',node_id='n',frame=180)],mode=mode,seat=seat)
    env.reset()
    assert calls==[expected]


def test_shared_physical_game_local_truncation_and_seat_rewards(monkeypatch):
    monkeypatch.setattr(module,'control_state',lambda *args:{})
    calls=[]
    def step(learning,commands):
        calls.append(commands)
        return ({0:{a:None for a in AGENTS}}, {0:{AGENTS[0]:1.,AGENTS[1]:-1.}},
            {0:{a:False for a in AGENTS}},{0:{a:False for a in AGENTS}},
            {0:{a:dict(native_combat_events=[]) for a in AGENTS}})
    monkeypatch.setattr(module,'step_native_commands',step)
    for mode,lanes in [('dual',2),('fixed_teacher',1)]:
        env=FakePool(None,None,{},[dict(split='train')],mode=mode)
        env.reset()
        for i in range(32):
            env.step_async(np.zeros(lanes,np.int64));obs,reward,done,infos=env.step_wait()
            assert np.array_equal(reward,np.asarray([4.,-4.][:lanes]))
        assert done.all() and env.physical_frames==128 and len(env.windows)==1
        assert env.elapsed==0 and (obs[:,0]==0).all()
        assert all(info['TimeLimit.truncated'] and info['terminal_observation'][0]==128 for info in infos)
        assert all(info['actor_source']=='student' for info in infos)
        assert all(info['decision_native_frames']==4 for info in infos)


def test_real_terminal_is_not_bootstrapped_as_window_timeout(monkeypatch):
    monkeypatch.setattr(module,'control_state',lambda *args:{})
    def step(learning,commands):
        return ({0:{a:None for a in AGENTS}},{0:{a:0. for a in AGENTS}},
            {0:{a:True for a in AGENTS}},{0:{a:False for a in AGENTS}},
            {0:{a:dict(native_combat_events=[]) for a in AGENTS}})
    monkeypatch.setattr(module,'step_native_commands',step)
    env=FakePool(None,None,{},[dict(split='train')]);env.reset()
    env.step_async(np.zeros(2,np.int64));_,_,done,infos=env.step_wait()
    assert done.all() and env.physical_frames==1
    assert all(not info['TimeLimit.truncated'] for info in infos)
    assert env.windows[0]['terminated'] and not env.windows[0]['truncated']


def test_single_anchor_reuse_does_not_replay_prefix(monkeypatch):
    calls=[]
    monkeypatch.setattr(module,'SourceCommandCompiler',lambda _:None)
    monkeypatch.setattr(module,'Action63Controller',lambda *a,**kw:Controller())
    monkeypatch.setattr(module.LocalPoolVecEnv,'_features',lambda self:np.zeros((2,1481),np.float32))
    def initial(self,row):
        calls.append('prefix');self.current={};self.actors=[None,None];self.segment=3
        self.branch_builders=module.deepcopy(self.builders)
    monkeypatch.setattr(module.LocalPoolVecEnv,'_restore_initial',initial)
    def restore(slot):
        calls.append('branch')
        return {},{AGENTS[0]:dict(segment=4)}
    env=module.LocalPoolVecEnv(SimpleNamespace(restore_branch=restore),None,{'g':{}},
        [dict(node_id='n',frame=608,game_id='g',split='train')],branch_reuse=True)
    env.reset();env.reset()
    assert calls==['prefix','branch'] and env.restores[-1]['prefix_frames']==0
    assert env.segment==4 and all(b.motion.segment==4 for b in env.builders)


@pytest.mark.parametrize('mode,nodes', [('fixed_teacher',1),('dual',2)])
def test_branch_reuse_rejects_unimplemented_teacher_or_multi_anchor(mode,nodes):
    with pytest.raises(ValueError,match='one explicit node'):
        module.LocalPoolVecEnv(None,None,{},[dict(split='train')]*nodes,mode=mode,branch_reuse=True)
