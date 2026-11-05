"""Student-state command advice, with Actor BC only after a complete PPO update."""
from collections import Counter
from types import SimpleNamespace
import json
import time
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO

from soku_rl.env.encoding import encode_action
from soku_rl.env.observation.shared_native import SCHEMA,decode_shared
from soku_rl.policy.god.command_intents import IntentSourceTeacher
from soku_rl.policy.god.native_feedback import NativeTeacherFeedback
from soku_rl.rl.danger_commands import DangerCommandView
from soku_rl.rl.intent_commands import teacher_choice
from soku_rl.rl.storage import PackedObservation


class StudentCommandTeacher:
    """Query only. Never supplies or replaces a game action or changes weights."""
    label_source='teacher_advice'
    actor_source='student'
    def __init__(self,package,spec,interface,*,seed,batch_size=32,epochs=1,out=None):
        if min(batch_size,epochs)<1 or spec['script']!='01_marisa_main.ai':
            raise ValueError('positive BC batches/epochs and Marisa learner teacher required')
        self.package,self.spec,self.interface=package,spec,interface
        self.seed,self.batch_size,self.epochs=seed,batch_size,epochs
        self.out=Path(out) if out is not None else None
        self.actors={};self.joins={};self.advice={};self.trusted={};self.episodes=Counter()
        self.counts=Counter();self.reasons=Counter();self.samples=[];self.updates=[]
        self.closed=[];self.rng=np.random.default_rng(seed)
        self.completed_rollouts=0
        self.mask=tuple(i%10 not in (5,6) for i in range(90))

    def reset(self):
        self.actors.clear();self.joins.clear();self.advice.clear();self.trusted.clear()

    def select_label(self,advice,actor,context):
        return teacher_choice(advice,actor,context)

    def training_action(self,choice):
        return int(choice)

    def create_actor(self,*args,**kwargs):
        return IntentSourceTeacher(*args,**kwargs)

    def query_boundary(self,receipt,boundary,native):
        return bool(boundary)

    def _start(self,view,lane):
        value=view.current[lane];native=decode_shared(value,schema=SCHEMA)
        if native.world['frame']!=0 or native.players[0]['char']!=1:
            raise ValueError('online teacher must start at a real Marisa episode frame zero')
        self.episodes[lane]+=1
        actor=self.create_actor(self.package,self.spec['script'],
            self.seed+1009*lane+7919*self.episodes[lane],self.interface,
            initial_action=self.interface.action(encode_action((0,)*8)),
            instruction_limit=self.spec['instruction_limit'])
        self.actors[lane]=actor;self.trusted[lane]=False
        self.joins[lane]=NativeTeacherFeedback(self.interface,view.venv.players[lane],
            view.venv.reset_infos[lane]['segment'],initial_facing=int(native.players[0]['dir']))
        self.advice[lane]=actor.query(value,schema=SCHEMA,trusted_boundary=True,legal_actions=self.mask,
            command_boundary=True,executor_has_plan=False)

    def begin_decision(self,view,actions,observations):
        """Save advice for obs_t before executing student a_t, even on disagreement."""
        for lane,student in enumerate(actions):
            if lane not in self.actors:self._start(view,lane)
            actor=self.actors[lane];controller=view.controllers[lane]
            controller.teacher_plan_trusted=self.trusted[lane]
            # An unrelated student program must not manufacture a CONTINUE label.
            context=controller if self.trusted[lane] else SimpleNamespace(
                execution=None,catalog=controller.catalog,teacher_plan_trusted=False)
            choice,valid,reason=self.select_label(self.advice[lane],actor,context)
            target=self.training_action(choice) if valid else None
            native=decode_shared(view.current[lane],schema=SCHEMA)
            self.counts['decision_queries']+=1
            row=dict(lane=lane,episode=self.episodes[lane],frame=int(native.world['frame']),
                seat=int(view.venv.players[lane]),character=int(native.players[0]['char']),
                student_action=int(student),teacher_action=target,
                valid=bool(valid),reason=reason,label_source=self.label_source,actor_source=self.actor_source,
                plan_id=int(actor.serial),teacher_reason=self.advice[lane]['reason'])
            row['state']=dict(own_action=int(native.players[0]['act']),
                enemy_action=int(native.players[1]['act']),hitstop=int(native.players[0]['hitstop']),
                own_hp=int(native.players[0]['hp']),enemy_hp=int(native.players[1]['hp']))
            row.update(self.label_context(self.advice[lane]))
            if valid:
                if not 0<=int(choice)<len(controller.catalog):raise ValueError('invalid command label')
                entry=controller.catalog[int(choice)]
                row['teacher_command']=entry['name']
                self.samples.append(dict(observation=PackedObservation.pack(observations[lane]),
                    action=target,context=row.copy()))
                self.counts['valid_labels']+=1
                self.counts['student_matches']+=int(student==target)
                self.counts['label:'+controller.catalog[choice]['kind']]+=1
                self.counts['attack_labels']+=int(entry['kind'] in ('source','hold','source_hold')
                    and entry['name'][-1] in 'ABC')
            else:
                self.reasons[reason+':'+self.advice[lane]['reason']]+=1
            self.trusted[lane]=self.adopted_plan(lane,student,target,valid,controller)
            if not self.trusted[lane]:actor.invalidate('STUDENT_COMMAND_NOT_ADOPTED')
            if self.out:
                with (self.out/'student-teacher-decisions.jsonl').open('a',encoding='utf-8') as f:
                    f.write(json.dumps(row)+'\n')

    def label_context(self,advice):
        return {}

    def adopted_plan(self,lane,student,target,valid,controller):
        return bool(valid and student==target)

    def observe(self,view,lane,previous,following,done,info):
        actor=self.actors[lane];native=decode_shared(following,schema=SCHEMA)
        submitted=int(view.last_primitive_actions[lane])
        expected=None if actor.pending is None else actor.pending['candidate']
        receipt,boundary,evidence=self.joins[lane].observe(int(native.world['frame']),
            info.get('native_combat_events',()),submitted,actor,native)
        self.counts['native_frames']+=1;self.counts['consumed_frames']+=int(receipt.consumed)
        self.counts['accepted_frames']+=int(receipt.accepted)
        self.counts['intent_matched_frames']+=int(evidence.get('intent_status')=='MATCHED')
        if self.out:
            row=dict(lane=lane,episode=self.episodes[lane],frame=int(native.world['frame'])-1,
                actor_source=self.actor_source,submitted_primitive=submitted,
                expected_teacher_primitive=expected,consumed=bool(receipt.consumed),
                interrupted=bool(receipt.interrupted),
                native_button_action_accepted=bool(receipt.accepted),
                teacher_plan_accepted=evidence.get('intent_status')=='MATCHED',evidence=evidence)
            with (self.out/'student-teacher-frames.jsonl').open('a',encoding='utf-8') as f:
                f.write(json.dumps(row)+'\n')
        if not receipt.consumed or receipt.interrupted or expected!=submitted:
            self.trusted[lane]=False
        if evidence.get('intent_status')=='MISMATCH':
            # Preserve the real setAction event, but never commit tactical
            # state or resume the rejected hypothetical command's coroutine.
            self.trusted[lane]=False
            actor.invalidate('NATIVE_INTENT_MISMATCH')
        controller=view.controllers[lane]
        controller.teacher_plan_trusted=self.trusted[lane]
        owns=bool(self.trusted[lane] and controller.execution)
        self.advice[lane]=actor.query(following,schema=SCHEMA,receipt=receipt,
            trusted_boundary=self.query_boundary(receipt,boundary,native),legal_actions=self.mask,terminal=done,
            command_boundary=view.supervision_boundary,executor_has_plan=owns)
        if done:
            self.closed.append(dict(lane=lane,episode=self.episodes[lane],report=actor.report()))
            del self.actors[lane]
            self.counts['episode_resets']+=1

    def metrics(self,model):
        if not self.samples:return dict(rows=0)
        model.policy.set_training_mode(False)
        correct=0;loss=probability=0.
        with torch.no_grad():
            for at in range(0,len(self.samples),self.batch_size):
                rows=self.samples[at:at+self.batch_size]
                x=torch.as_tensor(np.stack([r['observation'].unpack() for r in rows]),device=model.device)
                y=torch.as_tensor([r['action'] for r in rows],device=model.device)
                distribution=model.policy.get_distribution(x)
                logp=distribution.log_prob(y)
                correct+=int((distribution.mode()==y).sum())
                loss+=float(-logp.sum());probability+=float(logp.exp().sum())
        n=len(self.samples)
        return dict(rows=n,accuracy=correct/n,nll=loss/n,teacher_probability=probability/n)

    def finish_rollout(self,model,bc,before):
        """Every valid row is used each epoch, after PPO has consumed its rollout."""
        after_ppo=self.metrics(model);steps=[];used=[]
        n=len(self.samples)
        for epoch in range(self.epochs if bc.coefficient>0 else 0):
            indices=self.rng.permutation(n)
            for at in range(0,n,self.batch_size):
                selected=indices[at:at+self.batch_size]
                rows=[self.samples[int(i)] for i in selected]
                x=torch.as_tensor(np.stack([r['observation'].unpack() for r in rows]),device=model.device)
                y=torch.as_tensor([r['action'] for r in rows],device=model.device)
                steps.append(bc.step(x,y));used.extend(int(i) for i in selected)
        result=dict(rollout=self.completed_rollouts,rows=n,batch_size=self.batch_size,epochs=self.epochs,
            bc_updates=len(steps),sample_presentations=len(used),before_ppo=before,after_ppo=after_ppo,
            after_bc=self.metrics(model),coefficient=bc.coefficient,query_counts=dict(self.counts),
            invalid_reasons=dict(self.reasons),scope='teacher labels on student-executed states; Actor BC after PPO')
        if bc.coefficient>0 and len(used)!=n*self.epochs:raise RuntimeError('BC coverage mismatch')
        self.updates.append(result);self.samples.clear();self.completed_rollouts+=1
        if self.out:
            with (self.out/'student-teacher-updates.jsonl').open('a',encoding='utf-8') as f:
                f.write(json.dumps(result)+'\n')
        for key in ('rows','bc_updates','sample_presentations'):
            model.logger.record('student_teacher/'+key,result[key])
        return result

    def report(self):
        return dict(counts=dict(self.counts),invalid_reasons=dict(self.reasons),
            coverage=self.counts['valid_labels']/max(1,self.counts['decision_queries']),
            student_agreement=self.counts['student_matches']/max(1,self.counts['valid_labels']),
            completed_updates=self.completed_rollouts,pending_untrained_labels=len(self.samples),
            teachers=[dict(lane=i,report=a.report()) for i,a in self.actors.items()],
            closed=self.closed,semantics='advice only, not teacher-executed demonstrations',
            acceptance_scope='accepted_frames counts button-attributed native actions, NOT intended command success or all student actions; intent_matched_frames is separate',
            input_mask='90 primitive representability/card mask, NOT complete native move legality')

    def save_state(self):
        return dict(schema=1,batch_size=self.batch_size,epochs=self.epochs,
            episodes=dict(self.episodes),counts=dict(self.counts),reasons=dict(self.reasons),
            sampler_rng=self.rng.bit_generator.state,completed_rollouts=self.completed_rollouts,
            discarded_partial_labels=len(self.samples),
            boundary='fresh native episode and teacher; never resume a stale coroutine or PPO rollout')

    def restore_state(self,state):
        if (state['schema']!=1 or state['batch_size']!=self.batch_size or state['epochs']!=self.epochs):
            raise ValueError('online supervision contract mismatch')
        self.reset();self.samples.clear()
        self.episodes=Counter(state['episodes']);self.counts=Counter(state['counts']);self.reasons=Counter(state['reasons'])
        self.rng.bit_generator.state=state['sampler_rng']
        self.completed_rollouts=state['completed_rollouts']


class SupervisedDangerView(DangerCommandView):
    def __init__(self,*args,supervisor,**kwargs):
        self.supervisor=supervisor;self.subframe=0;self.supervision_boundary=False
        super().__init__(*args,**kwargs)
        self.frame_observer=lambda *values:self.supervisor.observe(self,*values)

    def _encode(self,observations):
        result=super()._encode(observations)
        self.policy_observations=result.copy()
        return result

    def reset(self):
        self.supervisor.reset()
        return super().reset()

    def _start_decision(self,actions):
        self.subframe=0
        self.supervisor.begin_decision(self,actions,self.policy_observations)
        super()._start_decision(actions)

    def _native_actions(self,actions):
        self.subframe+=1
        return super()._native_actions(actions)

    def _observe_native(self,observations,rewards,dones,infos):
        self.supervision_boundary=self.subframe>=self.frames or bool(np.any(dones))
        super()._observe_native(observations,rewards,dones,infos)


class StudentTeacherPPO(PPO):
    def train(self):
        supervisor,bc=self.command_supervision
        before=supervisor.metrics(self)
        started=time.perf_counter()
        super().train()
        supervisor.last_ppo_seconds=time.perf_counter()-started
        supervisor.finish_rollout(self,bc,before)

    def _excluded_save_params(self):
        return super()._excluded_save_params()+['command_supervision']
