from types import SimpleNamespace
from unittest.mock import patch
import unittest
import numpy as np
from soku_rl.play import factual_live as live


class Model:
    observation_space=SimpleNamespace(shape=(1547,))
    action_space=SimpleNamespace(n=63)
    def __init__(self):self.calls=[]
    def predict(self,obs,*,state,episode_start,deterministic):
        self.calls.append((obs.copy(),state,episode_start.copy()))
        return np.array([48]),len(self.calls)


class Controller:
    def __init__(self,*args):self.reset()
    def reset(self):self.ticks=[];self.choices=[]
    def context(self):return (0,0,0,0)
    def observe(self,*args):pass
    def select(self,action,state):self.choices.append(state['frame'])
    def tick(self,state):self.ticks.append(state['frame']);return 256


class Builder:
    def __init__(self,*args,**kwargs):pass
    def reset(self):pass
    def build(self,*args,**kwargs):return np.zeros(1481,np.float32)


class Shared:
    def __init__(self,frame):
        self.native=SimpleNamespace(world={'frame':frame},players=[dict(char=1,x=100.,y=0.,act=0,act_block=0,frame=frame)]*2)
    def __getitem__(self,key):return np.zeros(1832,np.float32)


class FactualLiveTests(unittest.TestCase):
    def setUp(self):
        self.patches=[patch.object(live,'FactualHistoryPPO',Model),patch.object(live,'Action63Controller',Controller),
            patch.object(live,'SourceCommandCompiler',lambda p:p),patch.object(live,'DangerBuilder',Builder),
            patch.object(live,'decode_shared',lambda s,**k:s.native),
            patch.object(live,'control_state',lambda s,segment:dict(frame=s.native.world['frame'],segment=segment))]
        for p in self.patches:p.start();self.addCleanup(p.stop)

    def test_lstm_four_frame_clock_and_every_frame_executor(self):
        model=Model();actor=live.FactualLiveActor(model,None)
        for f in range(9):actor.advance(Shared(f),segment=1)
        self.assertEqual(actor.controller.choices,[0,4,8])
        self.assertEqual(actor.controller.ticks,list(range(9)))
        self.assertEqual(len(actor.ring.rows),9)
        self.assertEqual([bool(c[2][0]) for c in model.calls],[True,False,False])
        self.assertEqual([c[1] for c in model.calls],[None,1,2])

    def test_match_reset_clears_ring_and_memory(self):
        model=Model();actor=live.FactualLiveActor(model,None)
        for f in range(7):actor.advance(Shared(f),segment=1)
        actor.advance(Shared(0),segment=2)
        self.assertEqual(len(actor.ring.rows),1)
        self.assertIsNone(model.calls[-1][1])
        self.assertTrue(model.calls[-1][2][0])

    def test_no_missing_or_duplicate_frames(self):
        for invalid in (0,2):
            actor=live.FactualLiveActor(Model(),None);actor.advance(Shared(0),segment=1)
            with self.assertRaises(RuntimeError):actor.advance(Shared(invalid),segment=1)
        actor=live.FactualLiveActor(Model(),None)
        with self.assertRaises(RuntimeError):actor.advance(Shared(4),segment=4)


if __name__=='__main__':unittest.main()
