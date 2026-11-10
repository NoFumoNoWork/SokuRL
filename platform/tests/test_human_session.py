from dataclasses import replace
from types import SimpleNamespace
import unittest

from sokurl_platform.human_session import WIRE, MAGIC, VERSION, SIZE, decode_status, HumanMatchSnapshot
from sokurl_platform.human_match import play_matches
from test_human_match import Bridge, Worker, Controls


class SessionBridge(Bridge):
    def __init__(self,wrong_first=False):
        super().__init__();self.phase='menu';self.match=0;self.round=0;self.scores=(0,0)
        self.menus=0;self.calls=[];self.wrong_first=wrong_first
    def lifecycle(self):
        if self.phase=='menu':
            self.menus+=1
            if self.menus>=3:
                self.match+=1;self.phase='battle';self.round=0;self.scores=(0,0)
                self.s.game_frame=0;self.s.latest=self.raw(0,self.match)
                if self.wrong_first and self.match==1:self.s.latest.p1.characterId=0
        return HumanMatchSnapshot(5 if self.phase!='menu' else 3,self.phase,self.match,self.round,
                                  self.scores,7,8,self.s.game_frame,False)
    def step_with_inputs(self,p1,p2):
        result=super().step_with_inputs(p1,p2)
        if self.s.game_frame==2:self.s.latest.p2.hp=0
        if self.s.game_frame==3:self.round=1;self.scores=(1,0)
        if self.s.game_frame==5:
            self.s.latest.p2.hp=0;self.scores=(2,0);self.phase='postmatch'
        return result
    def release(self):self.calls.append('release');return self.s.ack_seq
    def run(self):
        self.calls.append('run');self.phase='menu';self.menus=0
        return self.s.ack_seq
    def wait_for_ack(self,sequence,timeout):return self.s


class SessionWorker(Worker):
    def __init__(self):super().__init__();self.calls=[]
    def request(self,kind,**args):
        self.calls.append((kind,args))
        if kind in ('begin_match','end_match'):return {}
        return super().request(kind,**args)


class HumanSessionTests(unittest.TestCase):
    def test_native_status_abi_and_scores(self):
        b=WIRE.pack(MAGIC,VERSION,SIZE,2,5,3,8,2,2,1,7,11,9000,0,0)
        s=decode_status(b)
        self.assertEqual(s.phase,'postmatch');self.assertEqual(s.scores,(2,1))
        self.assertEqual((s.match,s.round,s.frame,s.stage,s.music),(8,2,9000,7,11))
        self.assertFalse(s.cards_disabled)
    def test_native_status_rejects_wrong_or_partial_abi(self):
        values=[MAGIC,VERSION,SIZE,2,5,2,1,0,0,0,7,11,0,1,0]
        for index,value in ((0,0),(1,2),(2,128),(3,3),(5,4),(13,2),(14,1)):
            v=values.copy();v[index]=value
            with self.assertRaises(ValueError):decode_status(WIRE.pack(*v))
        with self.assertRaises(ValueError):decode_status(b'')
    def test_small_round_ko_continues_and_next_match_is_zero(self):
        b=SessionBridge();w=SessionWorker();events=[]
        result=play_matches(b,SimpleNamespace(snapshot=b.lifecycle),w,Controls(),ai_seat=0,max_frames=10,record=events.append)
        self.assertEqual(w.frames,[(s,f) for s in (1,2) for f in range(5)])
        self.assertEqual(result['matches'],2);self.assertEqual(result['frames'],10)
        self.assertEqual(len([x for x in events if x['kind']=='small_round_ko']),4)
        self.assertEqual([x['match'] for x in events if x['kind']=='takeover_started'],[1,2])
        self.assertEqual(b.calls,['release','run','release','run'])
        self.assertEqual(len([x for x in w.calls if x[0]=='end_match']),2)
        self.assertTrue(all(x[1]['settle'] for x in w.calls if x[0]=='end_match'))
    def test_no_policy_requests_in_menu(self):
        b=SessionBridge();w=SessionWorker()
        result=play_matches(b,SimpleNamespace(snapshot=b.lifecycle),w,Controls(),ai_seat=1,max_frames=1)
        self.assertEqual([x[0] for x in w.calls],['begin_match','frame','end_match'])
        self.assertEqual(b.submitted[0][1],(-1,0,1,0,0,0,0,0))
    def test_wrong_role_warns_and_releases_without_closing_game(self):
        b=SessionBridge(wrong_first=True);w=SessionWorker();warnings=[]
        result=play_matches(b,SimpleNamespace(snapshot=b.lifecycle),w,Controls(),ai_seat=0,max_frames=5,warn=warnings.append)
        self.assertEqual(len(warnings),1);self.assertEqual(result['matches'],1)
        self.assertEqual(w.frames,[(2,f) for f in range(5)])
        self.assertEqual(b.calls,['release','run','release','run'])
    def test_explicit_stop_in_selection_never_attaches(self):
        class Stop(Controls):
            def read(self,frame):return dict(super().read(frame),stop=True)
        b=SessionBridge();w=SessionWorker()
        result=play_matches(b,SimpleNamespace(snapshot=b.lifecycle),w,Stop(),ai_seat=0)
        self.assertEqual(result['frames'],0);self.assertEqual(w.calls,[])


if __name__=='__main__':unittest.main()
