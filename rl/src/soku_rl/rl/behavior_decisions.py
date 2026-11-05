"""Index non-attack Lua choices alongside the unchanged attack-choice contract."""
from collections import Counter,deque
import re
from soku_rl.rl.attack_decisions import AttackDecisions,attack_choice,OFFSETS
from soku_rl.rl.state_pool import digest
from soku_rl.env.encoding import decode_action

SCHEMA='god_behavior_decisions_v1'


def nonattack_choice(entry):
    if attack_choice(entry)[0] is True:return None,'ATTACK_HANDLED_SEPARATELY'
    helper=entry['helper'];args=entry.get('arguments',[]);command=entry.get('command') or ''
    if helper=='key_on' and len(args)==1:
        key=args[0];before=entry.get('requested')
        if type(key) is int and before is not None and 0<=key<len(before) and before[key]:
            return None,'ALREADY_HELD_NOT_NEW_CHOICE'
    if command in ('44','66') or re.fullmatch(r'(?:tap)?[1-9]D',command):
        return 'd_movement','EXPLICIT_LUA_D_OR_DASH_INTENT'
    if re.fullmatch(r'[1-9]move',command):
        if command=='5move':return 'neutral','EXPLICIT_NEUTRAL_CHOICE'
        return ('defense' if command[0] in ('1','4') else 'movement'),'DIRECTION_INTENT_NOT_GUARD_SUCCESS'
    if helper in ('key_reset','key_resetEX'):
        if any(entry.get('requested',())):return 'neutral','EXPLICIT_RELEASE_OPERATION'
        return None,'UNCHANGED_RESET_MAINTENANCE'
    if helper in ('key_on','key_event') and len(args)==1 and type(args[0]) is int:
        key=args[0]
        if key==7:return 'd_movement','RAW_D_OPERATION_DIRECTION_UNRESOLVED'
        if key in (0,1,2,3,10,11,12,13):
            facing=entry.get('facing')
            if (key==2 and facing==1) or (key==3 and facing==-1):
                return 'defense','BACK_DIRECTION_OR_RETREAT_NOT_GUARD_SUCCESS'
            return 'movement','RAW_DIRECTION_OPERATION'
    if helper in ('lvr44','lvr66','lvr2368','lvr2148'):
        return 'd_movement','EXPLICIT_LUA_MOVEMENT_HELPER'
    return None,'UNRESOLVED_OR_MAINTENANCE_NOT_GUESSED'


class BehaviorDecisions:
    def __init__(self,game_id,split,initial):
        self.attacks=AttackDecisions(game_id,split,initial)
        self.game_id=game_id;self.split=split;self.frame=0
        self.history=deque([initial],maxlen=10)
        self.decisions=[];self.starts=[];self.pending=[[],[]];self.seen=set();self.handled=set()
        self.excluded=Counter()
        self.previous_inputs=[(0,)*8,(0,)*8]

    def close(self,seat,end,reason,complete=True):
        for decision in self.pending[seat]:
            decision['outcome'].update(end_input_frame_exclusive=end,end_reason=reason,interval_complete=complete)
            if not complete and not decision['outcome']['received_hit']:decision['outcome']['received_hit']=None
        self.pending[seat]=[]

    def append(self,record,following):
        self.attacks.append(record,following)
        frame=record['frame'];references={r['frame']:r for r in self.history}
        current_inputs=[tuple(decode_action(command).inputs) for command in record['proposed']]
        for seat,entries in enumerate(record.get('source_intents',())):
            chosen=[]
            attack_count=sum(attack_choice(e)[0] is True for e in entries)
            if attack_count:self.close(seat,frame,'NEXT_OWN_BEHAVIOR_DECISION')
            for entry in entries:
                category,evidence=nonattack_choice(entry)
                if category is None:
                    self.excluded[evidence]+=1
                    if evidence=='ALREADY_HELD_NOT_NEW_CHOICE':self.handled.add((frame,seat,entry['entry_id']))
                    continue
                if entry['helper'] in ('key_on','key_reset','key_resetEX'):
                    before=self.previous_inputs[seat];after=current_inputs[seat]
                    if category in ('movement','defense') and after[5]:
                        category='d_movement';evidence='COMPOSITE_DIRECTION_D_CONTROL_CHANGE'
                    if category=='neutral':
                        effective=any(before) and not any(after)
                    else:
                        effective=(before[0],before[1],before[5])!=(after[0],after[1],after[5])
                        if category=='d_movement':effective=effective and bool(after[5])
                        elif category=='defense':
                            effective=effective and not after[5] and after[0]*entry.get('facing',1)<0
                        elif category=='movement':effective=effective and bool(after[0] or after[1])
                    if not effective:
                        self.excluded['FRAME_KEY_MAINTENANCE_NOT_NEW_CHOICE']+=1
                        self.handled.add((frame,seat,entry['entry_id']));continue
                    combined=next((d for d in chosen if d.get('raw_control_signature')==list(after)),None)
                    if combined is not None:
                        combined['source_entries'].append(entry)
                        self.handled.add((frame,seat,entry['entry_id']));continue
                if entry['frame']!=frame:raise ValueError('Non-attack choice timestamp mismatch')
                segment=record['states'][seat]['segment'];key=(segment,seat,entry['entry_id'])
                if key in self.seen:raise ValueError('Duplicate non-attack decision')
                self.seen.add(key);self.handled.add((frame,seat,entry['entry_id']))
                identity=digest([self.game_id,*key])[:24]
                decision=dict(decision_id=identity,game_id=self.game_id,split=self.split,seat=seat,
                    frame=frame,segment=segment,category=category,evidence=evidence,source_entry=entry,
                    missing_offsets=[],native_acceptance='NOT_INFERRED',
                    tactical_purpose='DEFENSE_OR_RETREAT' if category=='defense' else 'NOT_INFERRED',
                    outcome=dict(received_hit=False,hit_count=0,hp_damage=0,block_count=0,
                        first_hit_native_frame=None,first_block_native_frame=None,interval_complete=False,
                        definition='UNTIL_NEXT_OWN_BEHAVIOR_DECISION_OR_KO',causal_attribution='NOT_PROVEN'))
                if entry['helper'] in ('key_on','key_reset','key_resetEX'):
                    decision.update(raw_control_signature=list(current_inputs[seat]),source_entries=[entry])
                for offset in OFFSETS:
                    start=frame+offset
                    if start not in references:decision['missing_offsets'].append(offset);continue
                    self.starts.append(dict(node_id=digest([identity,start])[:24],decision_id=identity,
                        game_id=self.game_id,split=self.split,seat=seat,category=category,frame=start,
                        decision_frame=frame,event_offset=offset,reference_digest=references[start]['digest'],
                        full_restore='INITIAL_SEED_AND_EXECUTED_PREFIX_REQUIRED',legality='UNKNOWN',lstm_initialization='zero'))
                chosen.append(decision)
            if chosen:
                self.close(seat,frame,'NEXT_OWN_BEHAVIOR_DECISION')
                self.pending[seat]=chosen
                for decision in chosen:
                    decision['same_frame_decision_count']=len(chosen)+attack_count;self.decisions.append(decision)
        for event in record['events']:
            if event['kind'] not in ('HIT_RESOLUTION','BLOCK_HIGH_RESOLUTION','BLOCK_LOW_RESOLUTION'):continue
            for decision in self.pending[event['defender_seat']]:
                result=decision['outcome']
                if event['kind']=='HIT_RESOLUTION':
                    result['received_hit']=True;result['hit_count']+=1
                    result['hp_damage']+=max(0,event['hp_before']-event['hp_after'])
                    if result['first_hit_native_frame'] is None:result['first_hit_native_frame']=event['frame']
                else:
                    result['block_count']+=1
                    if result['first_block_native_frame'] is None:result['first_block_native_frame']=event['frame']
        self.previous_inputs=current_inputs
        self.history.append(following);self.frame+=1

    def finish(self,complete=True):
        attacks=self.attacks.finish(complete=complete)
        for seat in (0,1):self.close(seat,self.frame,'NATIVE_KO' if complete else 'CAPTURE_INCOMPLETE',complete)
        for decision in attacks['decisions']:decision['category']='attack'
        for start in attacks['starts']:start['category']='attack'
        decisions=sorted(attacks['decisions']+self.decisions,key=lambda d:(d['frame'],d['seat'],d['source_entry']['entry_id']))
        starts=attacks['starts']+self.starts
        unresolved=[e for e in attacks['unresolved_intents'] if
            (e['frame'],e['seat'],e['entry']['entry_id']) not in self.handled]
        return dict(schema=SCHEMA,game_id=self.game_id,frames=self.frame,decisions=decisions,starts=starts,
            unresolved_intents=unresolved,offsets=list(OFFSETS),selection='ALL_RECOGNIZED_LUA_BEHAVIOR_CHOICES_NO_CAP',
            counts=dict(decisions=len(decisions),starts=len(starts),
                decisions_by_category=dict(Counter(d['category'] for d in decisions)),
                starts_by_category=dict(Counter(s['category'] for s in starts)),
                observed_block_intervals=sum(d['outcome'].get('block_count',0)>0 for d in decisions),
                unresolved_intents=len(unresolved),maintenance=dict(self.excluded)),
            caveats=['Defense means back/guard-or-retreat intent, not proof of tactical purpose or block.',
                'D movement intent does not prove graze or successful execution.',
                'Raw per-frame key reset/reassertion is maintenance unless submitted direction/D control changes.',
                'Outcomes are observed intervals, not causal credit; interval definition is per record.',
                'Raw Lua wait() callbacks are not exported by this capture; no wait decisions are invented.'])
