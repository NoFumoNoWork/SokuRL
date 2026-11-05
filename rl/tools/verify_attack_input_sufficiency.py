"""Finite input sufficiency counterfactuals using existing branch interfaces.

No game rule, native reader, reward or training update changes. Opponent inputs
are replayed exactly; each fork starts from the same verified native prefix.
"""
from pathlib import Path
from collections import defaultdict
from contextlib import contextmanager
import copy,gzip,json,os,runpy,time
import numpy as np
from soku_rl.env.encoding import AGENTS,encode_action,decode_action
from soku_rl.rl.cross_teaching import step_native_commands
from soku_rl.env.observation.shared_native import decode_shared,SCHEMA
from soku_rl.rl.state_pool import projection,digest
from soku_rl.rl.source_stream import atomic_json

NEUTRAL=encode_action((0,)*8)
def state_hash(observation):return digest(projection(decode_shared(observation,schema=SCHEMA)))
def attack_events(events,seat):
    return [e for e in events if e['kind']=='ACTION_TRANSITION' and e.get('attacker_seat')==seat and e.get('accepted') is True and e.get('native_input_scope') and e.get('lineage')=='DIRECT' and 300<=e.get('action_after',-1)<700]

class Capture:
    def __init__(self,raw,view):
        self.raw=raw;self.view=view;self.learning=raw.env.wrapped;self.engine=self.learning.env;self.cases=[];self.current={};self.enabled=True
        original_engine=self.engine.step
        def step(commands):
            if self.enabled:
                for slot,pair in commands.items():self.current[slot]['commands'].append([int(pair[a]) for a in AGENTS])
            return original_engine(commands)
        self.engine.step=step
        original_reset=view.reset;original_observe=view._observe_native
        def reset():
            obs=original_reset()
            for lane in range(view.num_envs):
                ctx=copy.deepcopy(raw.episode_context[lane]);info=raw.reset_infos[lane]
                c=dict(case_id=len(self.cases),lane=lane,segment=info['segment'],seat=raw.players[lane],world_seed=ctx['world_seed'],opponent_seed=ctx['opponent_seed'],commands=[],hashes=[state_hash(view.current[lane])],events=[])
                self.cases.append(c);self.current[lane]=c
            return obs
        def observe(observations,rewards,dones,infos):
            for lane,info in enumerate(infos):
                c=self.current[lane];observation=info['terminal_observation'] if dones[lane] else observations[lane]
                c['hashes'].append(state_hash(observation));c['events'].extend(copy.deepcopy(info['native_combat_events']))
            return original_observe(observations,rewards,dones,infos)
        view.reset=reset;view._observe_native=observe
    def publish(self,out):
        self.enabled=False
        for c in self.cases:
            assert len(c['hashes'])==len(c['commands'])+1
            with gzip.open(out/f"case-{c['case_id']:03d}.json.gz",'wt') as f:json.dump(c,f)

class Counterfactuals:
    def __init__(self,learning,out):self.learning=learning;self.out=Path(out);self.steps=0;self.anchor_case=None;self.anchor_start=None
    def step(self,c,f,*,keep=None,drop_attack_buttons=False):
        command=list(c['commands'][f])
        if keep is not None and f not in keep:command[c['seat']]=NEUTRAL
        if drop_attack_buttons:
            keys=list(decode_action(command[c['seat']]).inputs)
            keys[2:5]=[0,0,0]
            command[c['seat']]=encode_action(tuple(keys))
        result=step_native_commands(self.learning,{c['lane']:dict(zip(AGENTS,command))});self.steps+=1
        info=result[4][c['lane']][AGENTS[c['seat']]];h=state_hash(result[0][c['lane']][AGENTS[c['seat']]])
        return h,attack_events(info['native_combat_events'],c['seat']),any(result[2][c['lane']].values()) or any(result[3][c['lane']].values())
    def position(self,c,start):
        if self.anchor_case==c['case_id'] and self.anchor_start is not None and self.anchor_start>=1 and start>=self.anchor_start:
            obs,_=self.learning.restore_branch(c['lane']);observation=obs[AGENTS[c['seat']]];begin=self.anchor_start
        else:
            obs,_=self.learning.reset({c['lane']:c['world_seed']});observation=obs[c['lane']][AGENTS[c['seat']]];begin=0
        if state_hash(observation)!=c['hashes'][begin]:raise RuntimeError('Reset/previous anchor differs from recorded state')
        for f in range(begin,start):
            h,_,done=self.step(c,f)
            if h!=c['hashes'][f+1]:raise RuntimeError(f'Full prefix parity failed at {f+1}')
            if done:raise RuntimeError('Original prefix ended before anchor')
        metadata=self.learning.save_branch(c['lane']) if start>=1 else dict(frame=0,method='SAME_SEED_FRESH_RESET_FRAME0_EXISTING_SNAPSHOT_REQUIRES_FRAME1');self.anchor_case=c['case_id'];self.anchor_start=start;return metadata
    def trial(self,c,start,end,keep,*,verify_full=False,drop_attack_buttons=False):
        if start>=1:
            obs,_=self.learning.restore_branch(c['lane']);observation=obs[AGENTS[c['seat']]]
        else:
            obs,_=self.learning.reset({c['lane']:c['world_seed']});observation=obs[c['lane']][AGENTS[c['seat']]]
        if state_hash(observation)!=c['hashes'][start]:raise RuntimeError('Branch anchor projection mismatch')
        events=[]
        for f in range(start,end):
            options=dict(keep=keep)
            if drop_attack_buttons:options['drop_attack_buttons']=True
            h,ev,done=self.step(c,f,**options);events.extend(ev)
            if verify_full and h!=c['hashes'][f+1]:raise RuntimeError(f'Full-input branch parity failed at {f+1}')
            if done and f+1<end:return dict(events=events,ended_early=True)
        return dict(events=events,ended_early=False)
    def verify_case(self,c,ledger):
        targets=attack_events(c['events'],c['seat']);unique={e['attack_instance']:e for e in targets};assert len(unique)==len(targets)
        decisions=[d for d in ledger.decisions.values() if d['lane']==c['lane'] and d['segment']==c['segment']];decisions.sort(key=lambda d:d['frame'])
        frames=defaultdict(set)
        for row in ledger.frames:
            if row['lane']==c['lane'] and row['segment']==c['segment'] and row['decision_id'] is not None:
                f=row['input_frame'];assert encode_action(tuple(row['keys']))==c['commands'][f][c['seat']]
                frames[row['decision_id']].add(f)
        results=[]
        for number,event in enumerate(targets):
            end=event['frame'];indices=[i for i,d in enumerate(decisions) if d['frame']<end]
            if not indices:raise RuntimeError('Attack without any recorded originating decisions')
            latest=indices[-1];width=1;attempts=[];answer=None
            while True:
                first=max(0,latest-width+1);start=decisions[first]['frame'];anchor=self.position(c,start)
                full=self.trial(c,start,end,None,verify_full=True)
                hit=lambda result:any(e['frame']==end and e['action_after']==event['action_after'] for e in result['events'])
                if not hit(full):raise RuntimeError('Original full-input target absent at verified anchor')
                group=decisions[first:latest+1];keep=set().union(*(frames[d['decision_id']] for d in group))
                retained=self.trial(c,start,end,keep);empty=self.trial(c,start,end,set())
                attackless=self.trial(c,start,end,None,drop_attack_buttons=True)
                row=dict(first_decision=first,start_frame=start,kept_only_succeeds=hit(retained),no_learner_input_succeeds=hit(empty),no_attack_buttons_succeeds=hit(attackless),anchor=anchor)
                attempts.append(row)
                if row['kept_only_succeeds'] and not row['no_learner_input_succeeds'] and not row['no_attack_buttons_succeeds']:
                    # Remove whole issued program segments only; never shift keys.
                    selected=list(group);removals=[]
                    for decision in list(group):
                        candidate=keep-frames[decision['decision_id']];test=self.trial(c,start,end,candidate)
                        removable=hit(test)
                        if removable:
                            removable=not hit(self.trial(c,start,end,candidate,drop_attack_buttons=True))
                        removals.append(dict(decision_id=decision['decision_id'],removal_still_succeeds=hit(test),removable_with_ABC_control=removable))
                        if removable:keep=candidate;selected.remove(decision)
                    final=self.trial(c,start,end,keep)
                    if not hit(final):raise RuntimeError('Retained minimized program set did not reproduce target')
                    if hit(self.trial(c,start,end,keep,drop_attack_buttons=True)):
                        raise RuntimeError('Retained set still borrows attack input from the anchor')
                    answer=dict(native_attack_instance=event['attack_instance'],native_action=event['action_after'],native_activation_frame=end,anchor_frame=start,decision_ids=[d['decision_id'] for d in selected],decision_frames=[d['frame'] for d in selected],kept_input_frames=sorted(f for f in keep if start<=f<end),full_control=True,retained_only=True,no_learner_input=False,no_attack_buttons=False,removal_tests=removals,attempts=attempts,interpretation='Verified sufficient program set; both neutral-all and ABC-only deletion controls fail. Earlier native context remains explicit, not a unique input-buffer token.')
                    break
                if first==0:break
                width*=2
            if answer is None:answer=dict(native_attack_instance=event['attack_instance'],native_action=event['action_after'],native_activation_frame=end,status='FAIL_INPUT_SUFFICIENCY',attempts=attempts)
            results.append(answer);atomic_json(self.out/f"case-{c['case_id']:03d}-verification.json",dict(case_id=c['case_id'],targets=len(targets),processed=len(results),results=results,steps=self.steps))
            print('VERIFIED',c['case_id'],number+1,'/',len(targets),answer.get('decision_frames'),flush=True)
        return dict(case_id=c['case_id'],targets=len(targets),verified=sum(v.get('retained_only',False) for v in results),results=results)
