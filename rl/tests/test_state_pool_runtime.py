from types import SimpleNamespace
import pytest
from soku_rl.env.encoding import AGENTS
import soku_rl.rl.state_pool_runtime as module


def fixture_runtime(monkeypatch):
    state={'frame':0};calls=[]
    def observation():return {a:state['frame'] for a in AGENTS}
    class Learning:
        def reset(self,seeds):
            state['frame']=0
            return {0:observation()},{0:{a:dict(segment=7) for a in AGENTS}}
    def step(learning,commands):
        calls.append(commands);state['frame']+=1
        return ({0:observation()},None,{0:{a:False for a in AGENTS}},
            {0:{a:False for a in AGENTS}})
    monkeypatch.setattr(module,'step_native_commands',step)
    monkeypatch.setattr(module,'shared_projection',lambda obs:obs[AGENTS[0]])
    game=dict(world_seed=10,god_seed=20,records=[dict(proposed=[f,100+f]) for f in range(5)],
        references=[dict(digest=module.digest(f),projection=f) for f in range(6)])
    return Learning(),game,calls


def test_recorded_restore_never_constructs_teacher_and_checks_suffix(monkeypatch):
    learning,game,calls=fixture_runtime(monkeypatch)
    def forbidden(*args):raise AssertionError('Playback must not construct Lua')
    monkeypatch.setattr(module,'OriginalGodPolicy',forbidden)
    row={};warm=[]
    obs,actors,segment=module.restore_prefix(learning,game,dict(frame=3),None,row,
        on_observation=lambda obs,seg:warm.append((obs[AGENTS[0]],seg)),teacher_seats=())
    assert actors==[None,None] and segment==7
    assert row['teacher_queries']==0 and row['teacher_seats']==[]
    assert warm==[(0,7),(1,7),(2,7),(3,7)]
    assert module.verify_suffix(learning,obs,actors,game,dict(frame=3),frames=2)==2
    assert calls==[{0:dict(zip(AGENTS,r['proposed']))} for r in game['records']]


def test_only_continuing_opponent_is_reconstructed(monkeypatch):
    learning,game,_=fixture_runtime(monkeypatch);created=[];queries=[]
    class Policy:
        def __init__(self,*args):pass
        def spawn(self,seed):
            created.append(seed)
            def act(frame):
                queries.append(frame)
                return SimpleNamespace(command=100+frame)
            return SimpleNamespace(act=act)
    monkeypatch.setattr(module,'OriginalGodPolicy',Policy)
    row={}
    _,actors,_=module.restore_prefix(learning,game,dict(frame=3),None,row,teacher_seats=(1,))
    assert actors[0] is None and created==[21] and queries==[0,1,2]
    assert row['teacher_queries']==3 and row['teacher_seats']==[1]


def test_recorded_mode_still_rejects_native_state_mismatch(monkeypatch):
    learning,game,_=fixture_runtime(monkeypatch)
    game['references'][2]['digest']='wrong'
    row={}
    with pytest.raises(RuntimeError,match='PREFIX_STATE_PARITY_FAILED:2'):
        module.restore_prefix(learning,game,dict(frame=3),None,row,teacher_seats=())
    assert row['mismatch']['frame']==2


@pytest.mark.parametrize('seats',[(0,0),(2,),(-1,)])
def test_invalid_teacher_seats_rejected(monkeypatch,seats):
    learning,game,_=fixture_runtime(monkeypatch)
    with pytest.raises(ValueError,match='teacher seats'):
        module.restore_prefix(learning,game,dict(frame=3),None,{},teacher_seats=seats)
