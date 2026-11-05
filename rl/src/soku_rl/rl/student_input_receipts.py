"""Opt-in decision/input provenance over existing public controller feedback.

No native field interpretation, command acceptance rules or PPO loss changes.
"""
from copy import deepcopy
from pathlib import Path
import gzip,json

class StudentDecisionLedger:
    def __init__(self):
        self.serial=0;self.decisions={};self.frames=[];self.active={};self.bindings={};self.last_choices=[];self.policy_rows=[];self.last_observations=None;self.rollout_starts=[]
    def begin(self,lane,segment,frame,action,forced,*,observation=None,log_prob=None):
        key=(lane,segment)
        if forced:
            if key not in self.active:raise ValueError('Forced continuation without originating decision')
            return self.active[key],False
        self.serial+=1;identity=f'{lane}:{segment}:{self.serial}'
        self.decisions[identity]=dict(decision_id=identity,lane=lane,segment=segment,frame=frame,action=int(action),observation=deepcopy(observation),log_prob=log_prob,submitted_frames=[],acceptance=[],closed_by=None)
        self.active[key]=identity;return identity,True
    def submit(self,lane,segment,frame,keys,program_active):
        identity=self.active.get((lane,segment)) if program_active else None
        row=dict(lane=lane,segment=segment,input_frame=frame,decision_id=identity,keys=list(keys),program_active=program_active)
        if identity is not None:
            d=self.decisions[identity]
            if frame<d['frame']:raise ValueError('Input precedes decision')
            if d['submitted_frames'] and frame<=d['submitted_frames'][-1]:raise ValueError('Duplicate or reversed input frame')
            d['submitted_frames'].append(frame)
        self.frames.append(row);return row
    def feedback(self,identity,attempt):
        d=self.decisions[identity];d['closed_by']=attempt['closed_by']
        for check in attempt['acceptance']:
            row=deepcopy(check)
            if row not in d['acceptance']:d['acceptance'].append(row)
            if check['status']=='MATCHED':
                key=(d['lane'],d['segment'],check['root']);old=self.bindings.get(key)
                if old is not None and old!=identity:raise ValueError('Native root attributed to multiple student decisions')
                self.bindings[key]=identity
    def policy_evidence(self,actions,log_probs,values,policy_hash,step):
        if len(actions)!=len(self.last_choices):raise ValueError('Policy lane count differs')
        for lane,(identity,new) in enumerate(self.last_choices):
            row=dict(step=step,lane=lane,decision_id=identity,new_decision=new,sampled_action=int(actions[lane]),old_log_prob=float(log_probs[lane]),value=float(values[lane]),policy_parameter_hash=policy_hash)
            if self.last_observations is not None:row['observation']=deepcopy(self.last_observations[lane])
            if new:
                d=self.decisions[identity]
                if d['action']!=row['sampled_action']:raise ValueError('Actual sampled action differs')
                if d['log_prob'] is not None:raise ValueError('Policy evidence recorded twice')
                d.update(log_prob=row['old_log_prob'],value=row['value'],policy_parameter_hash=policy_hash,policy_step=step)
            self.policy_rows.append(row)
    def summary(self):
        return dict(decisions=len(self.decisions),submitted_frames=len(self.frames),matched_roots=len(self.bindings),definition='Bindings inherit existing executor MATCHED feedback; generic acceptance alone is not upgraded. Not exclusive buffered-key consumption proof.')


def attach_student_receipts(view,folder):
    """Instrument existing method calls; do not replace command execution logic."""
    from soku_rl.env.encoding import decode_action
    from soku_rl.rl.intent_commands import control_state
    from soku_rl.env.observation.shared_native import decode_shared,SCHEMA
    from sokurl_platform.probe_replay_commands import logical
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=False)
    ledger=StudentDecisionLedger();output=gzip.open(folder/'frames.jsonl.gz','xt',encoding='utf-8');attempt_ids={};decision_step=0
    original_start=view._start_decision;original_observe=view._observe_native;original_close=view.close
    for lane,controller in enumerate(view.controllers):
        original=controller.tick
        def tick(state,_original=original,_lane=lane,_controller=controller):
            active=_controller.execution is not None;command=_original(state)
            ledger.submit(_lane,state['segment'],state['frame'],decode_action(command).inputs,active)
            return command
        controller.tick=tick
    def start(actions):
        nonlocal decision_step
        # Snapshot only policy-visible pre-action input; no future feedback.
        states=[control_state(view.current[i],view.venv.reset_infos[i].get('segment',0)) for i in range(view.num_envs)]
        before=[len(c.attempts) for c in view.controllers]
        forced=[c.attack_busy for c in view.controllers];original_start(actions)
        choices=[]
        for lane,(c,s) in enumerate(zip(view.controllers,states)):
            identity,new=ledger.begin(lane,s['segment'],s['frame'],int(actions[lane]),forced[lane],observation=view.policy_observations[lane].tolist())
            choices.append((identity,new))
            if new:
                if len(c.attempts)!=before[lane]+1:raise ValueError('Decision did not create exactly one input program')
                attempt_ids[id(c.attempts[-1])]=identity
        ledger.last_choices=choices;ledger.last_observations=view.policy_observations.tolist();decision_step+=1
    def observe(observations,rewards,dones,infos):
        attempts=[c.attempts for c in view.controllers];submitted=ledger.frames[-view.num_envs:];result=original_observe(observations,rewards,dones,infos)
        for lane,(rows,info) in enumerate(zip(attempts,infos)):
            for attempt in rows:
                identity=attempt_ids.get(id(attempt))
                if identity is not None:ledger.feedback(identity,attempt)
            candidates=[z for z in submitted if z['lane']==lane]
            if len(candidates)!=1:raise ValueError('Missing unique submitted frame for lane')
            frame=candidates[0];samples=[e for e in info['native_combat_events'] if e['kind']=='NATIVE_INPUT_SAMPLE' and e.get('attacker_seat')==info['learner_seat']]
            if len(samples)!=1:raise ValueError('Existing native input sample missing or duplicated')
            consumed=list(logical(samples[0]['native_inputs_before']));frame.update(learner_seat=info['learner_seat'],native_sample_keys=consumed,submitted_equals_sample=consumed==frame['keys'],sample_semantics='Existing end-frame NATIVE_INPUT_SAMPLE; not a unique buffer-consumption token',events=deepcopy(info['native_combat_events']))
            if info['frame']!=frame['input_frame']+1 or info['segment']!=frame['segment']:raise ValueError('Input/native feedback frame mismatch')
            output.write(json.dumps(frame)+'\n')
            info['student_decision_id']=frame['decision_id']
        return result
    def close():
        try:return original_close()
        finally:
            output.close();(folder/'rollout-starts.json').write_text(json.dumps(ledger.rollout_starts,indent=2));(folder/'policy-steps.json').write_text(json.dumps(ledger.policy_rows,indent=2));(folder/'decisions.json').write_text(json.dumps(list(ledger.decisions.values()),indent=2));(folder/'summary.json').write_text(json.dumps(ledger.summary(),indent=2));export_student_action_segments(folder)
    view._start_decision=start;view._observe_native=observe;view.close=close
    return ledger


from stable_baselines3.common.callbacks import BaseCallback
class StudentReceiptCallback(BaseCallback):
    def __init__(self,ledger):super().__init__();self.ledger=ledger
    def _on_rollout_start(self):
        from soku_rl.rl.ppo import parameter_hash
        self.hash=parameter_hash(self.model.policy)
        state=self.model._last_lstm_states
        self.ledger.rollout_starts.append(dict(policy_parameter_hash=self.hash,timesteps=self.model.num_timesteps,episode_starts=self.model._last_episode_starts.tolist(),actor=[v.detach().cpu().numpy().tolist() for v in state.pi],critic=[v.detach().cpu().numpy().tolist() for v in state.vf]))
    def _on_step(self):
        self.ledger.policy_evidence(self.locals['actions'].reshape(-1),self.locals['log_probs'].detach().cpu().numpy().reshape(-1),self.locals['values'].detach().cpu().numpy().reshape(-1),self.hash,self.model.num_timesteps)
        return True


def export_student_action_segments(folder):
    """Join emitted program ownership and existing native target checks offline.

    Release/buffered-frame associations retain a separate evidence type from
    executor MATCHED; this never rewrites native facts or PPO action identity.
    """
    from soku_rl.rl.event_dataset import native_target_matches
    folder=Path(folder);decisions={d['decision_id']:d for d in json.loads((folder/'decisions.json').read_text())}
    with gzip.open(folder/'frames.jsonl.gz','rt') as f:frames=[json.loads(s) for s in f]
    by_decision={k:[] for k in decisions}
    for row in frames:
        if row['decision_id'] is not None:by_decision[row['decision_id']].append(row)
    output=[];gaps=[];seen=set();brush_groups=[]
    policy_steps=json.loads((folder/'policy-steps.json').read_text())
    for row in frames:
        for e in row['events']:
            if not(e['kind']=='ACTION_TRANSITION' and e.get('attacker_seat')==row['learner_seat'] and e.get('accepted') is True and e.get('native_input_scope') and e.get('lineage')=='DIRECT' and 300<=e.get('action_after',-1)<700):continue
            key=(row['lane'],row['segment'],e['attack_instance'])
            if key in seen:continue
            seen.add(key)
            exact=[d for d in decisions.values() if d['lane']==row['lane'] and d['segment']==row['segment'] and any(c['root']==e['attack_instance'] and c['status']=='MATCHED' for c in d['acceptance'])]
            source=exact[0] if len(exact)==1 else None;evidence='EXISTING_EXECUTOR_MATCHED'
            if not exact:
                identity=row['decision_id'];d=decisions.get(identity)
                if d is not None and native_target_matches(d['action'],dict(action_id=e['action_after'])):
                    source=d;evidence='RECORDED_PROGRAM_OWNS_NATIVE_INPUT_FRAME_AND_MATCHES_EXISTING_TARGET'
            # Independently preserve the complete repeated-command decision group
            # across retired executors; never choose the closest member as cause.
            history=[v for v in policy_steps if v['lane']==row['lane'] and v['new_decision'] and decisions[v['decision_id']]['segment']==row['segment'] and decisions[v['decision_id']]['frame']<=row['input_frame']]
            group=[]
            for v in reversed(history):
                d=decisions[v['decision_id']]
                if not native_target_matches(d['action'],dict(action_id=e['action_after'])):break
                if group and d['action']!=group[-1]['action']:break
                if not any(any(f['keys'][2:5]) and f['submitted_equals_sample'] for f in by_decision[d['decision_id']] if f['input_frame']<=row['input_frame']):break
                group.append(d)
            if source is None and len(group)==1:
                source=group[0];evidence='UNIQUE_RETIRED_PROGRAM_GROUP_WITH_RECORDED_INPUT_SAMPLE_AGREEMENT_AND_MATCHING_TARGET'
            if len(exact)>1 or source is None:
                if len(group)>1:
                    brush_groups.append(dict(native_event=e,lane=row['lane'],segment=row['segment'],decision_ids=[d['decision_id'] for d in reversed(group)],decision_frames=[d['frame'] for d in reversed(group)],input_frames=[f for d in reversed(group) for f in by_decision[d['decision_id']] if f['input_frame']<=row['input_frame']],individual_decision_credit='NOT_UNIQUELY_ESTABLISHED_DO_NOT_PICK_LAST',evidence='RECORDED_CONTIGUOUS_SAME_COMMAND_BRUSH_GROUP'))
                else:gaps.append(dict(native_event=e,lane=row['lane'],segment=row['segment'],input_frame_owner=row['decision_id'],reason='NO_UNIQUE_EXISTING_PROGRAM_ASSOCIATION'))
                continue
            segment=by_decision[source['decision_id']]
            output.append(dict(decision_id=source['decision_id'],lane=row['lane'],segment=row['segment'],learner_seat=row['learner_seat'],action=source['action'],decision_frame=source['frame'],old_log_prob=source['log_prob'],value=source.get('value'),policy_parameter_hash=source.get('policy_parameter_hash'),native_event=e,input_segment=segment,evidence=evidence,exclusive_buffer_token_proof=False))
    result=dict(native_attacks=len(seen),associated=len(output),brush_group_associations=brush_groups,gaps=gaps,rows=output,definition='Recorded student decision/program segment associations; existing executor MATCHED and program-owner/target association remain distinct. No nearest-decision selection or PPO loss change.')
    (folder/'action-segments.json').write_text(json.dumps(result,indent=2));return result
