"""Uncapped Lua attack choices and pre-input states, not animation inference."""
from collections import Counter, deque
import re

from soku_rl.rl.state_pool import digest

SCHEMA='god_attack_decisions_v1'
OFFSETS=(0,-3,-6,-9)
ATTACK_NAME=re.compile(r'(?:hold|tap)?[1-9]+(?:hold)?D?[ABC]')


def attack_choice(entry):
    helper=entry['helper'];args=entry.get('arguments',[])
    if helper=='key_on' and len(args)==1 and args[0] in (4,5,6):
        requested=entry.get('requested')
        if requested is None:return None,'MISSING_PRE_PRESS_KEYS'
        return (False,'ALREADY_HELD') if requested[args[0]] else (True,'LUA_NEW_ATTACK_PRESS')
    if helper=='key_event' and len(args)==1 and args[0] in (4,5,6):
        return True,'LUA_ATTACK_HELPER_ENTRY'
    if helper=='key_event2' and any(type(a) is int and a in (4,5,6) for a in args):
        return True,'LUA_COMPOUND_ATTACK_HELPER_ENTRY'
    if helper.startswith('lvr') and any(type(a) is int and a in (4,5,6) for a in args):
        return True,'LUA_MOTION_ATTACK_HELPER_ENTRY'
    if ATTACK_NAME.fullmatch(entry.get('command') or ''):
        return True,'MAPPED_LUA_ATTACK_HELPER_ENTRY'
    if entry.get('choice') is None and helper not in ('key_off','key_reset','key_resetEX'):
        return None,'UNRESOLVED_HELPER_NOT_AN_ATTACK_LABEL'
    return False,'NON_ATTACK_HELPER'


class AttackDecisions:
    def __init__(self,game_id,split,initial):
        self.game_id=game_id;self.split=split;self.frame=0
        self.history=deque([initial],maxlen=10)
        self.decisions=[];self.starts=[];self.unresolved=[];self.pending=[[],[]]
        self.seen=set();self.excluded=Counter()

    def close(self,seat,end,reason,complete=True):
        for decision in self.pending[seat]:
            decision['outcome'].update(end_input_frame_exclusive=end,end_reason=reason,
                interval_complete=complete)
            if not complete and not decision['outcome']['received_hit']:
                decision['outcome']['received_hit']=None
        self.pending[seat]=[]

    def append(self,record,following):
        frame=record['frame']
        if frame!=self.frame or following['frame']!=frame+1:
            raise ValueError('Decision index requires consecutive pre-input states')
        references={r['frame']:r for r in self.history}
        for seat,entries in enumerate(record.get('source_intents',())):
            chosen=[]
            for entry in entries:
                is_attack,evidence=attack_choice(entry)
                if is_attack is None:
                    self.unresolved.append(dict(frame=frame,seat=seat,entry=entry,reason=evidence));continue
                if not is_attack:self.excluded[evidence]+=1;continue
                if entry['frame']!=frame:raise ValueError('Attack helper is not from the current decision frame')
                segment=record['states'][seat]['segment']
                key=(segment,seat,entry['entry_id'])
                if key in self.seen:raise ValueError('Duplicate Lua decision identity')
                self.seen.add(key)
                identity=digest([self.game_id,*key])[:24]
                decision=dict(decision_id=identity,game_id=self.game_id,split=self.split,
                    seat=seat,frame=frame,segment=segment,source_entry=entry,evidence=evidence,
                    native_acceptance='NOT_INFERRED_FROM_DECISION',missing_offsets=[],
                    outcome=dict(received_hit=False,hit_count=0,hp_damage=0,first_hit_native_frame=None,
                        interval_complete=False,definition='ATTACKER_HIT_UNTIL_NEXT_OWN_ATTACK_DECISION_OR_KO',
                        causal_punish='NOT_PROVEN'))
                for offset in OFFSETS:
                    start=frame+offset
                    if start not in references:
                        decision['missing_offsets'].append(offset);continue
                    ref=references[start]
                    self.starts.append(dict(node_id=digest([identity,start])[:24],decision_id=identity,
                        game_id=self.game_id,split=self.split,seat=seat,category='attack_decision',
                        frame=start,decision_frame=frame,event_offset=offset,reference_digest=ref['digest'],
                        full_restore='INITIAL_SEED_AND_EXECUTED_PREFIX_REQUIRED',legality='UNKNOWN',
                        lstm_initialization='zero'))
                chosen.append(decision)
            if chosen:
                self.close(seat,frame,'NEXT_OWN_ATTACK_DECISION')
                self.pending[seat]=chosen
                for decision in chosen:
                    decision['same_frame_decision_count']=len(chosen)
                    self.decisions.append(decision)
        for event in record['events']:
            if event['kind']!='HIT_RESOLUTION':continue
            seat=event['defender_seat']
            for decision in self.pending[seat]:
                result=decision['outcome'];result['received_hit']=True;result['hit_count']+=1
                result['hp_damage']+=max(0,event['hp_before']-event['hp_after'])
                if result['first_hit_native_frame'] is None:result['first_hit_native_frame']=event['frame']
        self.history.append(following);self.frame+=1

    def finish(self,complete=True):
        for seat in (0,1):self.close(seat,self.frame,'NATIVE_KO' if complete else 'CAPTURE_INCOMPLETE',complete)
        return dict(schema=SCHEMA,game_id=self.game_id,frames=self.frame,
            decisions=self.decisions,starts=self.starts,unresolved_intents=self.unresolved,
            counts=dict(decisions=len(self.decisions),starts=len(self.starts),
                unique_start_frames=len({n['frame'] for n in self.starts}),
                received_hit=sum(d['outcome']['received_hit'] is True for d in self.decisions),
                no_received_hit=sum(d['outcome']['received_hit'] is False for d in self.decisions),
                unresolved_intents=len(self.unresolved),excluded=dict(self.excluded)),
            offsets=list(OFFSETS),selection='ALL_ATTACK_DECISIONS_NO_PER_GAME_CAP',
            timing='STATE_BEFORE_LUA_HELPER_CALL_AND_BEFORE_NATIVE_INPUT_CONSUMPTION',
            statistical_independence='NOT_CLAIMED; four starts share one decision identity')
