"""Opt-in causal student-state advice; no current-key or continuation targets."""
from collections import Counter
import copy
import json
import math
import time

import numpy as np
import torch

from soku_rl.rl.command_supervision import StudentCommandTeacher
from soku_rl.rl.delayed_commands import DelayedDangerView, encode, decode
from soku_rl.rl.storage import PackedObservation


def require_native_alignment(counts,*,intent_contract_verified=False):
    if min(counts.get('student_matches',0),counts.get('accepted_frames',0))<=0:
        raise RuntimeError('BLOCKED: matching-source native acceptance not established; no training allowed')
    if intent_contract_verified is not True:
        raise RuntimeError('BLOCKED: generic attack acceptance is not intended-command validation')


def source_choice(advice, actor, context):
    """Require one fresh, program-equivalent helper at this decision frame."""
    if advice.get('training_label') is None:
        return None, False, 'UNTRUSTED_PLAN'
    current=getattr(actor.api,'observation',None)
    if current is None:
        return None, False, 'NO_CURRENT_OBSERVATION'
    # Reuse the executor's existing interruption contract, not game legality.
    # Equal helper bytes cannot imply a runnable program in a state where that
    # same executor will immediately stop it on the first observed frame.
    if 50<=current.players[0]['act']<200:
        return None, False, 'CURRENT_EXECUTOR_INTERRUPTION_STATE'
    entries=advice.get('command_intents',())
    if not entries:
        return None, False, 'NO_NEW_SOURCE_DECISION'
    if any(not e['valid'] for e in entries):
        return None, False, 'UNSUPPORTED_SOURCE_EFFECT'
    if len(entries)!=1:
        return None, False, 'MULTIPLE_SOURCE_STARTS'
    entry=entries[0]
    if entry['frame']!=advice['frame'] or entry['plan_id']!=advice['plan_id']:
        return None, False, 'STALE_SOURCE_ENTRY'
    choice=entry['choice']
    if type(choice) is not int or not 0<=choice<len(context.catalog):
        return None, False, 'UNMAPPED_SOURCE_ENTRY'
    if context.catalog[choice]['kind'] not in ('source','source_hold','hold'):
        return None, False, 'NOT_A_NEW_EXECUTABLE_SOURCE_CHOICE'
    return choice, True, 'CAUSAL_SOURCE_ENTRY_DELAY_ZERO'


class ShadowDAgger(StudentCommandTeacher):
    """Real student controls only; immutable current-state targets use delay0.

    PPO is consumed before finish_rollout. BC uses bounded replay draws or one
    fresh epoch, with a cumulative fixed-observation distribution KL bound.
    """
    label_source='STUDENT_STATE_DAGGER'

    def __init__(self,*args,max_bc_steps=4,max_kl=.005,probe_capacity=128,
                 replay_capacity=2048,bc_schedule='bounded_replay',**kwargs):
        super().__init__(*args,**kwargs)
        if (type(max_bc_steps) is not int or max_bc_steps<0 or not math.isfinite(max_kl)
                or max_kl<=0 or min(probe_capacity,replay_capacity)<1):
            raise ValueError('finite positive KL/probe/replay bounds and finite step quota required')
        self.max_bc_steps,self.max_kl=max_bc_steps,max_kl
        if bc_schedule not in ('bounded_replay','fresh_once'):
            raise ValueError('explicit supported BC schedule required')
        self.bc_schedule=bc_schedule
        self.probe_capacity,self.replay_capacity=probe_capacity,replay_capacity
        self.probes=[];self.replay=[]
        self.timings=Counter()

    def select_label(self,advice,actor,context):
        return source_choice(advice,actor,context)

    def create_actor(self,*args,**kwargs):
        # Hitstop remains an interruption in the unchanged native feedback.
        # Only a fresh source-main evaluation is allowed, never stale progress.
        return super().create_actor(*args,allow_hitstop_replan=True,**kwargs)

    def query_boundary(self,receipt,boundary,native):
        # This proves only that a parser scope consumed the real keys. Original
        # Lua checks its own hitstop/cancel predicates; no move legality inferred.
        return bool(boundary or (receipt.consumed and native.players[0]['hitstop']
                                 and native.players[0]['hp']>0))

    def training_action(self,choice):
        return encode(int(choice),0)

    def label_context(self,advice):
        return dict(teacher_delay=0,teacher_entry=copy.deepcopy(advice.get('command_intents',())),
                    timing='current pre-decision observation; no future-frame labels')

    def adopted_plan(self,lane,student,target,valid,controller):
        if valid:
            return student==target
        # No NEW choice label is different from an untrusted execution plan.
        # A real CONTINUE decision may preserve an already reconciled prefix,
        # but never creates a BC target or adopts an off-grid fresh helper.
        command,_=decode(int(student))
        actor=self.actors[lane]
        return bool(self.trusted[lane] and controller.execution
            and controller.catalog[command]['kind']=='continue'
            and actor.pending is not None
            and not self.advice[lane].get('command_intents'))

    def begin_decision(self,view,actions,observations):
        started=time.perf_counter()
        for value in observations:
            if len(self.probes)<self.probe_capacity:
                self.probes.append(PackedObservation.pack(value))
        super().begin_decision(view,actions,observations)
        self.timings['decision_and_log_seconds']+=time.perf_counter()-started

    def observe(self,*args):
        started=time.perf_counter()
        try:
            return super().observe(*args)
        finally:
            self.timings['observe_and_log_seconds']+=time.perf_counter()-started

    def report(self):
        return dict(super().report(),timings=dict(self.timings),
            bc_schedule=self.bc_schedule,
            delay_label_support=[0],source_label_fallback=False,
            full_original_scheduler_parity=False)

    def save_state(self):
        return dict(super().save_state(),dagger_contract=dict(max_bc_steps=(self.max_bc_steps
            if self.bc_schedule=='bounded_replay' else None),
            max_kl=self.max_kl,probe_capacity=self.probe_capacity,replay_capacity=self.replay_capacity,
            bc_schedule=self.bc_schedule),
            fixed_probes=self.probes,replay_rows=self.replay)

    def restore_state(self,state):
        contract=dict(max_bc_steps=self.max_bc_steps if self.bc_schedule=='bounded_replay' else None,max_kl=self.max_kl,
            probe_capacity=self.probe_capacity,replay_capacity=self.replay_capacity,
            bc_schedule=self.bc_schedule)
        saved=dict(state.get('dagger_contract',{}))
        saved.setdefault('bc_schedule','bounded_replay')
        if saved!=contract:
            raise ValueError('DAgger bounds/probe/replay contract mismatch')
        if len(state['fixed_probes'])>self.probe_capacity or len(state['replay_rows'])>self.replay_capacity:
            raise ValueError('DAgger storage bounds exceeded')
        super().restore_state(state)
        self.probes=state['fixed_probes'];self.replay=state['replay_rows']

    def probabilities(self,model):
        model.policy.set_training_mode(False)
        with torch.no_grad():
            return torch.cat([model.policy.get_distribution(torch.as_tensor(
                np.stack([p.unpack() for p in self.probes[at:at+self.batch_size]]),
                device=model.device)).distribution.probs.detach().cpu()
                for at in range(0,len(self.probes),self.batch_size)])

    @staticmethod
    def kl(reference,current):
        tiny=torch.finfo(reference.dtype).tiny
        return float((reference*(reference.clamp_min(tiny).log()-current.clamp_min(tiny).log())).sum(1).mean())

    def bc_sample_weights(self,rows):
        return None

    def finish_rollout(self,model,bc,before):
        started=time.perf_counter()
        after_ppo=self.metrics(model)
        fresh=list(self.samples)
        if any(r['context'].get('actor_source')!='student' or
               r['context'].get('label_source')!='STUDENT_STATE_DAGGER' for r in fresh):
            raise RuntimeError('non-student diagnostic/demo row cannot enter DAgger BC')
        self.replay=(self.replay+fresh)[-self.replay_capacity:]
        if self.out:
            directory=self.out/f'dagger-data-{self.completed_rollouts:04d}'
            directory.mkdir(exist_ok=False)
            if fresh:
                np.savez_compressed(directory/'rows.npz',observations=np.stack([
                    r['observation'].unpack() for r in fresh]),actions=np.asarray([r['action'] for r in fresh]))
            (directory/'contexts.json').write_text(json.dumps([r['context'] for r in fresh],indent=2),encoding='utf-8')
        reference=self.probabilities(model) if self.probes else None
        steps=[];rejected=[];reason='STEP_QUOTA'
        kinds=[r['context']['teacher_command'] for r in self.replay]
        frequencies=Counter(kinds)
        # Bounded inverse-frequency sampling, without synthesizing missing classes.
        weights=np.asarray([min(4.,len(kinds)/max(1,len(frequencies)*frequencies[k])) for k in kinds])
        full_epoch=self.bc_schedule=='fresh_once'
        order=self.rng.permutation(len(fresh)) if full_epoch else None
        batches=([order[i:i+self.batch_size] for i in range(0,len(order),self.batch_size)]
                 if full_epoch else [None]*self.max_bc_steps)
        phase_policy=copy.deepcopy(model.policy.state_dict()) if full_epoch else None
        phase_optimizer=copy.deepcopy(bc.optimizer.state_dict()) if full_epoch else None
        phase_updates=bc.updates
        used=[];attempted=[];incomplete=False
        for indices in batches if bc.coefficient>0 else ():
            if not self.replay or reference is None:
                reason='NO_TRUSTED_LABELS_OR_FIXED_PROBES';incomplete=full_epoch;break
            if not full_epoch:
                indices=self.rng.choice(len(self.replay),size=min(self.batch_size,len(self.replay)),
                    replace=False,p=weights/weights.sum())
            rows=[(fresh if full_epoch else self.replay)[int(i)] for i in indices]
            x=torch.as_tensor(np.stack([r['observation'].unpack() for r in rows]),device=model.device)
            y=torch.as_tensor([r['action'] for r in rows],device=model.device)
            policy=copy.deepcopy(model.policy.state_dict())
            optimizer=copy.deepcopy(bc.optimizer.state_dict());updates=bc.updates
            sample_weights=self.bc_sample_weights(rows)
            step=bc.step(x,y) if sample_weights is None else bc.step(x,y,sample_weights=sample_weights)
            current=self.probabilities(model);divergence=self.kl(reference,current)
            if not torch.isfinite(current).all() or not math.isfinite(divergence) or divergence>self.max_kl:
                model.policy.load_state_dict(policy,strict=True)
                bc.optimizer.load_state_dict(optimizer);bc.updates=updates
                rejected.append(dict(kl=divergence,reason='CUMULATIVE_KL_LIMIT'))
                reason='CUMULATIVE_KL_LIMIT';incomplete=full_epoch;break
            steps.append(dict(**step,kl=divergence,rows=len(rows),
                boosted_rows=0 if sample_weights is None else sum(w>1 for w in sample_weights)))
            if full_epoch:used.extend(int(i) for i in indices)
        if full_epoch and not incomplete and bc.coefficient>0:
            if len(used)!=len(fresh) or sorted(used)!=list(range(len(fresh))):
                raise RuntimeError('fresh BC epoch coverage mismatch')
            reason='FRESH_EPOCH_COMPLETE'
        if incomplete:
            # Never publish a partially consumed epoch as successful coverage.
            attempted=steps
            model.policy.load_state_dict(phase_policy,strict=True)
            bc.optimizer.load_state_dict(phase_optimizer);bc.updates=phase_updates
            steps=[]
        final=self.probabilities(model) if reference is not None else None
        result=dict(rollout=self.completed_rollouts,rows=len(fresh),replay_rows=len(self.replay),
            before_ppo=before,after_ppo=after_ppo,after_bc=self.metrics(model),
            bc_updates=len(steps),sample_presentations=sum(s['rows'] for s in steps),
            steps=steps,rejected_steps=rejected,stop_reason=reason,
            cumulative_kl=None if final is None else self.kl(reference,final),max_kl=self.max_kl,
            class_counts=dict(frequencies),source='STUDENT_STATE_DAGGER',delay_targets=[0],
            optimizer_order='student PPO complete -> bounded Actor BC -> fresh student rollout')
        result.update(ppo_update_seconds=getattr(self,'last_ppo_seconds',None),
            bc_phase_seconds=time.perf_counter()-started,bc_schedule=self.bc_schedule,
            fresh_epoch_complete=bool(full_epoch and not incomplete and bc.coefficient>0),
            fresh_indices_used=used if full_epoch and not incomplete else [],
            attempted_steps=attempted,phase_rolled_back=incomplete)
        if self.out and reference is not None:
            np.savez_compressed(self.out/f'fixed-probe-{self.completed_rollouts:04d}.npz',
                observations=np.stack([p.unpack() for p in self.probes]),
                before=reference.numpy(),after=final.numpy())
        self.updates.append(result)
        if not incomplete:
            self.samples.clear();self.completed_rollouts+=1
        if self.out:
            with (self.out/'dagger-updates.jsonl').open('a',encoding='utf-8') as f:
                f.write(json.dumps(result)+'\n')
        model.logger.record('dagger/rows',result['rows'])
        model.logger.record('dagger/bc_updates',len(steps))
        if incomplete:
            raise RuntimeError('BLOCKED: fresh BC epoch incomplete; BC phase rolled back: '+reason)
        return result


class ShadowDangerView(DelayedDangerView):
    def __init__(self,*args,supervisor,**kwargs):
        self.supervisor=supervisor;self.subframe=0;self.supervision_boundary=False
        super().__init__(*args,**kwargs)
        self.frame_observer=lambda *values:self.supervisor.observe(self,*values)

    def _encode(self,observations):
        result=super()._encode(observations);self.policy_observations=result.copy()
        return result

    def reset(self):
        self.supervisor.reset()
        return super().reset()

    def _start_decision(self,actions):
        if self.immediate_locked and any(not c.allows(int(a)) for c,a in zip(self.controllers,actions)):
            raise RuntimeError('masked action rejected before teacher routing')
        self.subframe=0
        self.supervisor.begin_decision(self,actions,self.policy_observations)
        super()._start_decision(actions)

    def _native_actions(self,actions):
        self.subframe+=1
        return super()._native_actions(actions)

    def _observe_native(self,observations,rewards,dones,infos):
        self.supervision_boundary=self.subframe>=self.frames or bool(np.any(dones))
        super()._observe_native(observations,rewards,dones,infos)
