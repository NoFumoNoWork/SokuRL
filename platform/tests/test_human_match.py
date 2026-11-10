import io
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest

from sokurl_platform.human_match import PolicyWorker, checked_keys, play_frames, wait_paused, KeyboardControls


class Bridge:
    pid=123
    def __init__(self):
        self.pending=[];self.submitted=[]
        self.s=types.SimpleNamespace(in_gameplay=True,run_state_name='PAUSED',game_frame=0,
            ack_seq=0,result_code=1,steps_remaining=0,latest=self.raw(0,1))
    def raw(self,frame,segment):
        inputs=types.SimpleNamespace(_fields_=[(n,int) for n in ('x','y','a','b','c','d','e','f')],
                                    x=0,y=0,a=0,b=0,c=0,d=0,e=0,f=0)
        return types.SimpleNamespace(frameId=frame,segmentId=segment,
            p1=types.SimpleNamespace(hp=10000,input=inputs,characterId=1),p2=types.SimpleNamespace(hp=10000,input=inputs,characterId=1))
    def snapshot(self):return self.s
    @property
    def block(self):return types.SimpleNamespace(currentFrame=self.s.game_frame,ackSeq=self.s.ack_seq,runState=1)
    def drain_frames(self):
        values=self.pending;self.pending=[];return values
    def step_with_inputs(self,p1,p2):
        self.submitted.append((p1,p2));self.s.game_frame+=1;self.s.ack_seq+=1
        self.s.latest=self.raw(self.s.game_frame,self.s.latest.segmentId)
        self.pending=[self.s.latest];return self.s.ack_seq
    def reset_episode(self,seed):return self.s.ack_seq+1
    def wait_for_reset(self,seq,segment,seed,timeout):
        self.s.game_frame=0;self.s.latest=self.raw(0,segment);return self.s


class Worker:
    def __init__(self):self.frames=[]
    def request(self,kind,**args):
        if kind=='attach':return {}
        if kind=='settle':return {}
        self.frames.append((args['segment'],args['frame']))
        return dict(keys=[-1,0,1,0,0,0,0,0],decision=args['frame']%4==0,action=5)


class Controls:
    def read(self,frame):return dict(keys=(1,0,0,1,0,0,0,0),focused=True,stop=False,pause=False,reset=False)


class HumanMatchTests(unittest.TestCase):
    def test_seat_isolation_and_native_frame_clock(self):
        for seat in (0,1):
            bridge=Bridge();worker=Worker()
            result=play_frames(bridge,worker,Controls(),seed=1,ai_seat=seat,max_frames=8)
            self.assertEqual(worker.frames,[(1,f) for f in range(8)])
            self.assertEqual(result['decisions'],2)
            for inputs in bridge.submitted:
                self.assertEqual(inputs[seat],(-1,0,1,0,0,0,0,0))
                self.assertEqual(inputs[1-seat],(1,0,0,1,0,0,0,0))

    def test_rematch_delivers_real_zero(self):
        worker=Worker()
        result=play_frames(Bridge(),worker,Controls(),seed=1,max_frames=8,smoke_round_frames=4)
        self.assertEqual(worker.frames,[(s,f) for s in (1,2) for f in range(4)])
        self.assertEqual(result['matches'],2)

    def test_ko_waits_for_explicit_rematch(self):
        class KOBridge(Bridge):
            def step_with_inputs(self,p1,p2):
                result=super().step_with_inputs(p1,p2)
                if len(self.submitted)==1:self.s.latest.p2.hp=0
                return result
        bridge=KOBridge();worker=Worker()
        class KOControls(Controls):
            calls=0
            def read(self,frame):
                self.calls+=1
                result=super().read(frame)
                result['reset']=self.calls==3
                return result
        controls=KOControls()
        result=play_frames(bridge,worker,controls,seed=1,max_frames=4)
        self.assertEqual(result['matches'],2)
        self.assertEqual(worker.frames,[(1,0),(2,0),(2,1),(2,2)])

    def test_wrong_initial_role_stops_before_policy_attach(self):
        from sokurl_platform.human_match import ModelCharacterMismatch
        bridge=Bridge();bridge.s.latest.p1.characterId=0;worker=Worker()
        with self.assertRaises(ModelCharacterMismatch):play_frames(bridge,worker,Controls(),seed=1,max_frames=4)
        self.assertEqual(worker.frames,[]);self.assertEqual(bridge.submitted,[])

    def test_role_rechecked_after_new_match(self):
        from sokurl_platform.human_match import ModelCharacterMismatch
        class WrongReset(Bridge):
            def wait_for_reset(self,*args):
                state=super().wait_for_reset(*args);state.latest.p1.characterId=5;return state
        bridge=WrongReset();worker=Worker()
        with self.assertRaises(ModelCharacterMismatch):
            play_frames(bridge,worker,Controls(),seed=1,max_frames=8,smoke_round_frames=4)
        self.assertEqual(worker.frames,[(1,f) for f in range(4)])
        self.assertEqual(len(bridge.submitted),4)

    def test_key_validation(self):
        for keys in [(0,)*7,(2,0,0,0,0,0,0,0),(0,0,-1,0,0,0,0,0),(False,)*8]:
            with self.assertRaises(ValueError):checked_keys(keys)

    def test_completed_snapshot_can_retain_request_remaining(self):
        bridge=Bridge();bridge.s.steps_remaining=1
        self.assertIs(wait_paused(bridge,0,frame=0,segment=1),bridge.s)

    def test_completed_physical_step_survives_replay_history_limit(self):
        bridge=Bridge();bridge.s.result_code=11
        self.assertIs(wait_paused(bridge,0,frame=0,segment=1),bridge.s)

    def test_closed_game_does_not_wait_for_focus(self):
        worker=Worker()
        self.assertEqual(play_frames(Bridge(),worker,Controls(),seed=1,alive=lambda:False)['frames'],0)
        self.assertEqual(worker.frames,[])

    def test_keyboard_focus_edges_and_simultaneous_buttons(self):
        import ctypes
        keyboard=KeyboardControls.__new__(KeyboardControls)
        class User:
            owner=55;held={0x27,0x5A,0x43,0x74}
            def GetForegroundWindow(self):return 1
            def GetWindowThreadProcessId(self,window,target):ctypes.cast(target,ctypes.POINTER(ctypes.c_ulong)).contents.value=self.owner
            def GetAsyncKeyState(self,key):return -32768 if key in self.held else 0
        keyboard.ctypes=ctypes;keyboard.user=User();keyboard.pid=55;keyboard.previous=set()
        first=keyboard.read(0);self.assertEqual(first['keys'],(1,0,1,0,1,0,0,0));self.assertTrue(first['reset'])
        self.assertFalse(keyboard.read(1)['reset'])
        keyboard.user.owner=9;unfocused=keyboard.read(2)
        self.assertFalse(unfocused['focused']);self.assertEqual(unfocused['keys'],(0,)*8)

    def test_external_worker_failure_and_close(self):
        source="import sys,json\nfor l in sys.stdin:\n r=json.loads(l);print(json.dumps({'id':r['id'],'ok':r['kind']!='fail','result':r['kind']}),flush=True)\n if r['kind']=='close':break\n"
        with tempfile.TemporaryFile(mode='w+',encoding='utf-8') as errors:
            worker=PolicyWorker([sys.executable,'-u','-c',source],errors,timeout=3)
            self.assertEqual(worker.request('hello'),'hello')
            with self.assertRaises(RuntimeError):worker.request('fail')
            worker.close()
            self.assertEqual(worker.process.returncode,0)


if __name__=='__main__':unittest.main()
