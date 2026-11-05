"""Read-only 4F student predictions during the two original teachers' game."""
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch

LABEL_FILTER='exclude_pure_5move_v1'


class SelfplayStudentObserver:
    """No game control. Each eligible aligned label immediately updates the Actor."""
    def __init__(self,model,bc,*,batch_size=1,character=1,out=None,delays=1,tolerance=2):
        if type(batch_size) is not int or batch_size!=1:
            raise ValueError('selfplay observer requires batch_size=1: one update per valid prediction')
        self.model,self.bc,self.batch_size,self.character=model,bc,batch_size,character
        if delays not in (1,4) or tolerance not in (0,1,2):raise ValueError('versioned delay/tolerance required')
        self.delays,self.tolerance=delays,tolerance
        self.out=Path(out) if out is not None else None
        self.counts=Counter();self.updates=[];self.attack_labels=0
        from soku_rl.policy.god.command_intents import intent_catalog
        self.catalog=intent_catalog();self.serial=0;self.prior_unfiltered_valid_labels=0
        self.prior_unverified_source_valid_labels=0
        self.pending={};self.queue=[];self.resolved=set()

    def _identity(self):
        m=self.model
        return m.num_timesteps,m._n_updates,m.rollout_buffer.pos,m.rollout_buffer.full

    def begin_episode(self):
        self.serial+=1;self.pending={};self.queue=[];self.resolved=set();self.identity=self._identity()

    def _guard(self):
        if self._identity()!=self.identity:raise RuntimeError('PPO changed during teacher-only observation')

    def _write(self,name,row):
        if self.out is not None:
            with (self.out/name).open('a',encoding='utf-8') as stream:stream.write(json.dumps(row)+'\n')

    def predict(self,context,observation):
        if context['character']!=self.character:return
        if self.queue:raise RuntimeError('previous valid prediction must update before the next prediction')
        self._guard();frame=context['frame'];key=(context['seat'],frame)
        if frame%4 or key in self.pending or key in self.resolved:raise ValueError('unique 4F pre-action decision required')
        values=np.array(observation,dtype=np.float32,copy=True)
        if not np.isfinite(values).all():raise ValueError('finite student observation required')
        self.model.policy.set_training_mode(False)
        # Diagnostic prediction cannot perturb the teachers' random stream.
        devices=[self.model.device.index or 0] if self.model.device.type=='cuda' else []
        with torch.random.fork_rng(devices=devices),torch.no_grad():
            tensor=torch.as_tensor(values[None],device=self.model.device)
            distribution=self.model.policy.get_distribution(tensor)
            probabilities=distribution.distribution.probs[0].cpu().numpy().copy()
            prediction=int(distribution.get_actions(deterministic=True).item())
        self.pending[key]=(values,probabilities,prediction)
        self.counts['predictions']+=1
        self._write('observer-decisions.jsonl',dict(context,episode=self.serial,student_prediction=prediction,
            actor_source='teacher',student_controls_game=False,student_prediction_source='PPO_POLICY_MODE'))
        # Deliberately no return value: a prediction is never a game command.

    def __call__(self,label,observation):
        if label['character']!=self.character:return
        self._guard();key=(label['seat'],label['frame'])
        if key not in self.pending:raise ValueError('label lacks its unique pre-execution prediction')
        if label['available_frame']<label['frame']+4:raise ValueError('label precedes execution verification')
        values,probabilities,prediction=self.pending.pop(key);self.resolved.add(key)
        if not np.array_equal(values,observation):raise ValueError('label observation does not match decision')
        self.counts['labels_resolved']+=1
        row=dict(label,episode=self.serial,student_prediction=prediction,actor_source='teacher',
                 student_prediction_source='PPO_POLICY_MODE',bc_eligible=False,bc_mask_reason='INVALID_SOURCE_LABEL')
        if label['valid']:
            action=label['action']
            if type(action) is not int or not 0<=action<len(probabilities):raise ValueError('invalid executed command')
            entry=self.catalog[action//self.delays]
            self.counts['source_valid_labels']+=1
            untrusted=('UNPROVEN_FALLBACK_SOURCE' if label.get('reason')=='CURRENT_DIRECTION_HOLD' else
                'INPUT_SUBMISSION_SAMPLE_MISMATCH' if label.get('input_consumption_verified') is False else
                'LEGACY_CONTINUE_WITHOUT_PLAN_PROOF' if label.get('reason')=='ORIGINAL_HELPER_CONTINUES'
                    and not label.get('source_plan_ids') else None)
            if untrusted:
                self.counts['masked_source_evidence']+=1
                self.counts['masked_source:'+untrusted]+=1
                row['bc_mask_reason']=untrusted
                self._write('observer-labels.jsonl',row)
                return
            if entry['name']=='5move' and entry['kind']=='movement':
                self.counts['masked_pure_5move']+=1
                row['bc_mask_reason']='PURE_5MOVE'
                self._write('observer-labels.jsonl',row)
                return
            row.update(bc_eligible=True,bc_mask_reason=None)
            self.counts['valid_labels']+=1;self.counts['correct']+=int(prediction==action)
            self.counts['per_label_valid_labels']+=1
            row['prediction_nll']=-float(np.log(max(float(probabilities[action]),1e-30)))
            self.counts['command_correct']+=int(prediction//self.delays==action//self.delays)
            self.counts['timing_tolerant_correct']+=int(prediction//self.delays==action//self.delays
                and abs(prediction%self.delays-action%self.delays)<=self.tolerance
                and prediction%self.delays in label.get('allowed_delays',range(self.delays)))
            attack=entry['kind'] in ('source','hold','source_hold') and entry['name'][-1] in 'ABC'
            self.attack_labels+=int(attack);self.queue.append((values,action,label.copy()))
            self._flush()
        else:self.counts['invalid:'+label['reason']]+=1
        self._write('observer-labels.jsonl',row)

    def _flush(self):
        if not self.queue:return
        self._guard();rows=self.queue
        if len(rows)!=1:raise RuntimeError('per-prediction BC must never accumulate a mini-batch')
        x=torch.as_tensor(np.stack([r[0] for r in rows]),device=self.model.device)
        y=torch.as_tensor([r[1] for r in rows],device=self.model.device,dtype=torch.long)
        if self.delays==4:
            from soku_rl.rl.delayed_commands import tolerance_actions
            acceptable=tolerance_actions(y,self.tolerance)
            for i,r in enumerate(rows):
                allowed=r[2].get('allowed_delays',range(4))
                for d in range(4):
                    if d not in allowed:acceptable[i,d]=-1
            result=self.bc.step(x,y,acceptable_actions=acceptable)
        else:result=self.bc.step(x,y)
        result.update(sample_presentations=len(rows),label_frames=[r[2]['frame'] for r in rows],
            teacher_only=True,episode=self.serial,available_frame=max(r[2]['available_frame'] for r in rows))
        self.counts['per_label_optimizer_updates']+=int(result['updated'])
        self.counts['per_label_zero_coefficient_skips']+=int(not result['updated'])
        self.updates.append(result);self.counts['sample_presentations']+=len(rows)
        self.queue=[];self._guard();self._write('observer-updates.jsonl',result)

    def finish_episode(self):
        self._flush()
        self.counts['unverified_tail']+=len(self.pending)
        self.pending.clear();self._guard()

    @property
    def valid_labels(self):return self.counts['valid_labels']

    def state(self):
        if self.pending or self.queue:raise ValueError('observer checkpoint requires completed teacher phase')
        return dict(counts=dict(self.counts),episode=self.serial,attack_labels=self.attack_labels,
                    delays=self.delays,tolerance=self.tolerance,update_cadence='each_valid_label',batch_size=1,
                    label_filter=LABEL_FILTER,prior_unfiltered_valid_labels=self.prior_unfiltered_valid_labels,
                    source_contract='strict_source_no_fallback_v2',
                    prior_unverified_source_valid_labels=self.prior_unverified_source_valid_labels)

    def restore(self,state):
        if state.get('delays',1)!=self.delays or state.get('tolerance',2)!=self.tolerance:
            raise ValueError('observer delay/tolerance contract mismatch')
        if state.get('label_filter') not in (None,LABEL_FILTER):
            raise ValueError('unknown observer label filter')
        if state.get('source_contract') not in (None,'strict_source_no_fallback_v2'):
            raise ValueError('unknown observer source contract')
        self.counts=Counter(state['counts']);self.serial=state['episode'];self.attack_labels=state['attack_labels']
        # Historical steps are retained, never relabeled as having used this filter.
        self.prior_unfiltered_valid_labels=state.get('prior_unfiltered_valid_labels',
            self.counts['valid_labels'] if state.get('label_filter') is None else 0)
        self.counts.setdefault('source_valid_labels',self.counts['valid_labels'])
        self.prior_unverified_source_valid_labels=state.get('prior_unverified_source_valid_labels',
            self.counts['valid_labels'] if state.get('source_contract') is None else 0)
