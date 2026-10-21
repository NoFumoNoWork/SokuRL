"""Read-only 4F student predictions during the two original teachers' game."""
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch


class SelfplayStudentObserver:
    """No input/step interface. Delayed verified labels train every row once."""
    def __init__(self,model,bc,*,batch_size=32,character=1,out=None):
        if type(batch_size) is not int or batch_size<1:raise ValueError('positive BC batch required')
        self.model,self.bc,self.batch_size,self.character=model,bc,batch_size,character
        self.out=Path(out) if out is not None else None
        self.counts=Counter();self.updates=[];self.attack_labels=0
        from soku_rl.policy.god.command_intents import intent_catalog
        self.catalog=intent_catalog();self.serial=0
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
        self._guard();frame=context['frame'];key=(context['seat'],frame)
        if frame%4 or key in self.pending or key in self.resolved:raise ValueError('unique 4F pre-action decision required')
        values=np.array(observation,dtype=np.float32,copy=True)
        if not np.isfinite(values).all():raise ValueError('finite student observation required')
        self.model.policy.set_training_mode(False)
        # Diagnostic prediction cannot perturb the teachers' random stream.
        devices=[self.model.device.index or 0] if self.model.device.type=='cuda' else []
        with torch.random.fork_rng(devices=devices),torch.no_grad():
            tensor=torch.as_tensor(values[None],device=self.model.device)
            distribution=self.model.policy.get_distribution(tensor).distribution
            probabilities=distribution.probs[0].cpu().numpy().copy()
        prediction=int(probabilities.argmax())
        self.pending[key]=(values,probabilities,prediction)
        self.counts['predictions']+=1
        self._write('observer-decisions.jsonl',dict(context,episode=self.serial,student_prediction=prediction,
            actor_source='teacher',student_controls_game=False))
        # Deliberately no return value: a prediction is never a game command.

    def __call__(self,label,observation):
        if label['character']!=self.character:return
        self._guard();key=(label['seat'],label['frame'])
        if key not in self.pending:raise ValueError('label lacks its unique pre-execution prediction')
        if label['available_frame']<label['frame']+4:raise ValueError('label precedes execution verification')
        values,probabilities,prediction=self.pending.pop(key);self.resolved.add(key)
        if not np.array_equal(values,observation):raise ValueError('label observation does not match decision')
        self.counts['labels_resolved']+=1
        row=dict(label,episode=self.serial,student_prediction=prediction,actor_source='teacher')
        if label['valid']:
            action=label['action']
            if type(action) is not int or not 0<=action<len(probabilities):raise ValueError('invalid executed command')
            self.counts['valid_labels']+=1;self.counts['correct']+=int(prediction==action)
            row['prediction_nll']=-float(np.log(max(float(probabilities[action]),1e-30)))
            entry=self.catalog[action]
            attack=entry['kind'] in ('source','hold','source_hold') and entry['name'][-1] in 'ABC'
            self.attack_labels+=int(attack);self.queue.append((values,action,label.copy()))
            if len(self.queue)>=self.batch_size:self._flush()
        else:self.counts['invalid:'+label['reason']]+=1
        self._write('observer-labels.jsonl',row)

    def _flush(self):
        if not self.queue:return
        self._guard();rows=self.queue
        x=torch.as_tensor(np.stack([r[0] for r in rows]),device=self.model.device)
        y=torch.as_tensor([r[1] for r in rows],device=self.model.device,dtype=torch.long)
        result=self.bc.step(x,y)
        result.update(sample_presentations=len(rows),label_frames=[r[2]['frame'] for r in rows],
            teacher_only=True,episode=self.serial,available_frame=max(r[2]['available_frame'] for r in rows))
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
        return dict(counts=dict(self.counts),episode=self.serial,attack_labels=self.attack_labels)

    def restore(self,state):
        self.counts=Counter(state['counts']);self.serial=state['episode'];self.attack_labels=state['attack_labels']
