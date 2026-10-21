"""Original-source god-AI control, exact command labels and disjoint PPO/BC.

Teachers control their own independent games, never a student PPO rollout.
NativeTeacherInput is an explicit full-key transport adapter for opponents only;
the student's action space remains the existing155 choices.
"""
from dataclasses import dataclass
from functools import lru_cache
from types import SimpleNamespace

import numpy as np

from soku_rl.env.encoding import AGENTS,decode_action
from soku_rl.env.observation.shared_native import SCHEMA,decode_shared,sanitize_native
from soku_rl.policy.god.runtime import GodPolicy,GodActor
from soku_rl.policy.god.shared_native import SharedNativeAPI
from soku_rl.rl.intent_commands import IntentController
from soku_rl.rl.takeover_training import ActorBC,Demonstrations


@dataclass(frozen=True)
class NativeTeacherInput:
    command: int

    def __post_init__(self):decode_action(self.command)


def step_native_commands(learning_env,commands):
    """Reuse existing raw-command environment and learning history/reward adapter.

    This is the existing LearningVectorEnv.step path AFTER its90-action mapping.
    It accepts explicit teacher commands, not a new decoder or native scheduler.
    """
    result=learning_env.env.step(commands)
    rows={slot:learning_env.transforms[slot].step(commands[slot],tuple(v[slot] for v in result)) for slot in commands}
    return tuple({slot:r[i] for slot,r in rows.items()} for i in range(5))


class TeacherInputAdapter:
    """Allow explicitly tagged opponent inputs; learner integers still use90map."""
    def __init__(self,env):self.wrapped=env
    def __getattr__(self,name):return getattr(self.wrapped,name)
    def step(self,actions):
        commands={slot:{agent:(action.command if isinstance(action,NativeTeacherInput)
            else self.wrapped.interface.command(action)) for agent,action in pair.items()} for slot,pair in actions.items()}
        return step_native_commands(self.wrapped,commands)


class OriginalGodPolicy:
    """No source splitting or rejected-plan replanning: this actor owns control."""
    def __init__(self,package,script):
        self.policy=GodPolicy('original-source-opponent',package,script,
            SimpleNamespace(observation_mode='privileged_state',decision_frames=1,latency_frames=0))
        self.name='original-source-opponent'
        self.fingerprint=self.policy.fingerprint
    def spawn(self,seed):return OriginalGodActor(self.policy,seed)


class OriginalGodActor:
    def __init__(self,policy,seed):self.actor=GodActor(policy,seed,api_type=SharedNativeAPI)
    def act(self,observation):
        current=decode_shared(observation,schema=SCHEMA)
        return NativeTeacherInput(self.actor.act_observation(sanitize_native(current)))


def consumption_mismatch(records,start,seat,*,window=8,history=8):
    """Require native consumption for target keys AND deployed own-input history."""
    if seat not in (0,1) or start<0 or start+window>len(records):
        raise ValueError('complete teacher verification interval required')
    if not all(r['proposal_consumed'][seat] for r in records[start:start+window]):
        return 'TEACHER_INPUT_NOT_CONSUMED'
    if not all(r['proposal_consumed'][seat] for r in records[max(0,start-history):start]):
        return 'HISTORY_INPUT_NOT_CONSUMED'
    return None


def reference_executed_command_label(compiler,states,keys,events,*,minimum_frames=4,seat=0):
    """Unique exact finite-command match, not actionID inference or intent guess.

    Caller must provide actual consumed keys and pre-frame states, all from one
    segment. Future keys may VERIFY a label, never enter its decision observation.
    Ambiguous/unsupported labels remain masked. A hold label verifies only the
    next decision interval, not an inferred charge duration or accepted attack.
    CONTINUE and source-hold recipes still require a proven preceding plan.
    """
    if len(keys)<minimum_frames or len(states)!=len(keys)+1:raise ValueError('complete aligned verification window required')
    if len({s['segment'] for s in states})!=1 or any(states[i+1]['frame']!=states[i]['frame']+1 for i in range(len(keys))):
        raise ValueError('consecutive same-segment command verification required')
    matches=[];catalog=IntentController(compiler).catalog
    for index,entry in enumerate(catalog):
        if entry['kind'] not in ('source','movement','release','hold'):continue
        controller=IntentController(compiler);controller.select(index,states[0]);count=minimum_frames
        if entry['kind']=='source':count=max(count,sum(s.frames for s in compiler.program(entry)))
        if count>len(keys):continue
        generated=[]
        for i in range(count):
            generated.append(tuple(decode_action(controller.tick(states[i])).inputs))
            controller.observe(events[i],seat,states[i+1])
        if generated==[tuple(k) for k in keys[:count]]:matches.append(index)
    return dict(action=matches[0] if len(matches)==1 else None,valid=len(matches)==1,
        candidates=matches,reason='UNIQUE_EXECUTED_RECIPE' if len(matches)==1 else 'AMBIGUOUS' if matches else 'UNSUPPORTED_OR_MISALIGNED',
        unsupported=['unproven prior active plan','complete charge duration','off-grid command onset'])


@lru_cache(maxsize=32)
def _command_recipes(compiler,length,minimum_frames,facing):
    """Cache actual executor output, never hand-written motion key sequences."""
    from sokurl_platform.command_input import Keys
    catalog=IntentController(compiler).catalog
    recipes=[];choices=[];counts=[]
    for index,entry in enumerate(catalog):
        if entry['kind'] not in ('source','movement','release','hold'):continue
        count=minimum_frames
        if entry['kind']=='source':
            program=compiler.program(entry)
            if any(not isinstance(stage,Keys) for stage in program):
                raise NotImplementedError('cached label matching requires finite key-only recipes')
            count=max(count,sum(stage.frames for stage in program))
        if count>length:continue
        controller=IntentController(compiler)
        def state(frame):return dict(frame=frame,segment=0,facing=facing,action=0,hitstop=0,frame_flags=0)
        controller.select(index,state(0));frames=[]
        for frame in range(length):
            frames.append(decode_action(controller.tick(state(frame))).inputs)
            controller.observe([],0,state(frame+1))
        recipes.append(frames);choices.append(index);counts.append(count)
    return np.asarray(recipes,np.int8),np.asarray(choices),np.asarray(counts)


def executed_command_label(compiler,states,keys,events,*,minimum_frames=4,seat=0):
    """Vector match cached executor recipes with exact facing/interruption gates.

    Key-only recipes have no native-event-dependent waits. Acceptance feedback
    does not change their inputs; real facing changes or reaction entry do stop
    them, exactly as in IntentController/CommandExecution. Reference matcher stays
    available for differential tests. This does not broaden label eligibility.
    """
    length=len(keys)
    if type(minimum_frames) is not int or minimum_frames<1 or length<minimum_frames or len(states)!=length+1 or len(events)!=length:
        raise ValueError('complete aligned verification window required')
    if seat not in (0,1):raise ValueError('two-player seat required')
    if len({s['segment'] for s in states})!=1 or any(states[i+1]['frame']!=states[i]['frame']+1 for i in range(length)):
        raise ValueError('consecutive same-segment command verification required')
    expected=np.asarray(keys)
    if (expected.shape!=(length,8) or not np.isfinite(expected).all()
            or not np.isin(expected[:,:2],[-1,0,1]).all() or not np.isin(expected[:,2:],[0,1]).all()):
        raise ValueError('normalized actually consumed keys required')
    facing=states[0]['facing']
    if facing not in (-1,1):raise ValueError('known initial facing required')
    recipes,choices,counts=_command_recipes(compiler,length,minimum_frames,facing)
    equal=(recipes==expected[None]).all(axis=2)
    stop=next((i for i in range(1,length) if states[i]['facing']!=facing or 50<=states[i]['action']<200),length)
    if stop<length:equal[:,stop:]=(expected[stop:]==0).all(axis=1)
    needed=np.arange(length)[None]<counts[:,None]
    matches=choices[(equal|~needed).all(axis=1)].tolist()
    return dict(action=matches[0] if len(matches)==1 else None,valid=len(matches)==1,
        candidates=matches,reason='UNIQUE_EXECUTED_RECIPE' if len(matches)==1 else 'AMBIGUOUS' if matches else 'UNSUPPORTED_OR_MISALIGNED',
        unsupported=['unproven prior active plan','complete charge duration','off-grid command onset'])


def alternate_update(model,*,ppo_decisions,bc_batches,bc_coef,bc_learning_rate,callback):
    """PPO completes first; BC never edits its rewards/advantages or action source."""
    if type(ppo_decisions) is not int or ppo_decisions<1:raise ValueError('positive on-policy quota required')
    bc=ActorBC(model,bc_coef,bc_learning_rate)
    result=teaching_cycle(model,bc,mode='alternating',cycle=0,ppo_decisions=ppo_decisions,
        bc_batches=bc_batches,callback=callback)
    return dict(ppo_decisions=result['student_decisions'],bc_updates=result['bc_updates'],
        next_cycle='collect fresh student rollout after BC; never reuse previous PPO buffer')


def teaching_cycle(model,bc,*,mode,cycle,ppo_decisions,bc_batches,callback):
    """One complete PPO rollout/update and separate actor-only BC phase.

    Caller owns data selection, coefficient schedule and boundary checkpointing.
    Pretraining runs only before cycle zero; alternating BC always follows PPO.
    No teacher trajectory enters learn() or the PPO rollout buffer.
    """
    if mode not in ('ppo','bc_then_ppo','alternating') or type(cycle) is not int or cycle<0:
        raise ValueError('explicit supported teaching mode and cycle required')
    if type(ppo_decisions) is not int or ppo_decisions<1:
        raise ValueError('positive student-only rollout budget required')
    start=model.num_timesteps;updates=model._n_updates;results=[];phases=[]
    def supervise():
        phases.append('BC')
        for observations,actions in bc_batches:results.append(bc.step(observations,actions))
    if mode=='bc_then_ppo' and cycle==0:supervise()
    phases.append('PPO')
    model.learn(ppo_decisions,callback=callback,reset_num_timesteps=False)
    if mode=='alternating':supervise()
    return dict(phases=phases,student_decisions=model.num_timesteps-start,
        ppo_updates=model._n_updates-updates,bc_updates=results)


class LiveBCObserver:
    """Bounded reusable teacher buffer; optimize only at acknowledged frame stops.

    All valid rows are retained, but each optimization batch needs attack labels.
    Sampling never repeats a row within a batch or fabricates an absent attack.
    This object has no game-action or PPO-rollout write interface.
    """
    def __init__(self,model,bc,*,batch_size,new_rows,interval_frames,max_updates,
                 attack_fraction,seed,capacity=4096,max_bytes=64*1024*1024):
        if (any(type(v) is not int or v<1 for v in (batch_size,new_rows,interval_frames,max_updates))
                or not np.isfinite(attack_fraction) or not 0<attack_fraction<=1):
            raise ValueError('explicit bounded incremental BC schedule required')
        self.model,self.bc=model,bc
        self.batch_size,self.new_rows,self.interval=batch_size,new_rows,interval_frames
        self.max_updates,self.attack_fraction=max_updates,attack_fraction
        self.rng=np.random.default_rng(seed)
        self.buffer=Demonstrations(capacity,max_bytes,action_count=155)
        from soku_rl.policy.god.command_intents import intent_catalog
        self.catalog=intent_catalog()
        self.total_labels=self.valid_labels=self.attack_labels=0
        self.reasons={};self.updates=[]
        self.begin_episode()

    def begin_episode(self):
        self.last_update_frame=-self.interval;self.episode_updates=0;self.new_since_update=0
        self.ppo_identity=self._ppo_identity()

    def _ppo_identity(self):
        model=self.model
        return (model.num_timesteps,model._n_updates,model.rollout_buffer.pos,model.rollout_buffer.full)

    def __call__(self,label,observation):
        if self._ppo_identity()!=self.ppo_identity:
            raise RuntimeError('PPO rollout/update changed inside teacher-only phase')
        self.total_labels+=1
        reason=label['reason'];self.reasons[reason]=self.reasons.get(reason,0)+1
        if not label['valid']:return
        if label['available_frame']<label['frame']+4:
            raise ValueError('teacher label precedes its actual execution verification')
        entry=self.catalog[label['action']]
        attack=entry['kind'] in ('source','hold','source_hold') and entry['name'][-1] in 'ABC'
        self.buffer.add(observation,int(label['action']),actor_source='teacher',valid=True,
                        context=dict(label,attack=attack))
        self.valid_labels+=1;self.attack_labels+=int(attack);self.new_since_update+=1
        frame=label['available_frame']
        if (self.episode_updates>=self.max_updates or self.new_since_update<self.new_rows
                or frame-self.last_update_frame<self.interval or len(self.buffer.rows)<self.batch_size):return
        rows=list(self.buffer.rows)
        attacks=[i for i,r in enumerate(rows) if r['context']['attack']]
        others=[i for i,r in enumerate(rows) if not r['context']['attack']]
        if not attacks:return # no movement-only optimization disguised as attack teaching
        count=min(len(attacks),max(1,int(np.ceil(self.batch_size*self.attack_fraction))))
        chosen=list(self.rng.choice(attacks,size=count,replace=False))
        rest=self.batch_size-len(chosen)
        chosen.extend(self.rng.choice(others,size=min(rest,len(others)),replace=False).tolist())
        if len(chosen)<self.batch_size:
            remaining=[i for i in attacks if i not in chosen]
            chosen.extend(self.rng.choice(remaining,size=self.batch_size-len(chosen),replace=False).tolist())
        selected=[rows[int(i)] for i in chosen]
        import torch
        observations=torch.as_tensor(np.stack([r['obs'].unpack() for r in selected]),device=self.model.device)
        actions=torch.as_tensor([r['action'] for r in selected],device=self.model.device,dtype=torch.long)
        result=self.bc.step(observations,actions)
        result.update(available_frame=frame,label_frames=[r['context']['frame'] for r in selected],
            row_ids=[r['id'] for r in selected],attack_rows=sum(r['context']['attack'] for r in selected),
            teacher_only=True)
        self.updates.append(result);self.episode_updates+=1;self.new_since_update=0;self.last_update_frame=frame
        if self._ppo_identity()!=self.ppo_identity:
            raise RuntimeError('teacher BC polluted student PPO counters or rollout buffer')
