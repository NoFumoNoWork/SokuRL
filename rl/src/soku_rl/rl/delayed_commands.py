"""Explicit 620-choice contract: command*4+0..3 native-frame trigger delay."""
import copy
import math
import numpy as np
import torch
from gymnasium import spaces
from stable_baselines3 import PPO

from soku_rl.rl.danger_commands import DangerCommandView
from soku_rl.rl.intent_commands import IntentController,command_contract
from soku_rl.policy.god.command_intents import SourceCommandCompiler,intent_catalog

DELAYS=4

def encode(command,delay):
    if type(command) is not int or not 0<=command<len(intent_catalog()) or type(delay) is not int or not 0<=delay<4:
        raise ValueError('explicit155command and0..3Fdelay required')
    return command*4+delay

def decode(action):
    if type(action) is not int or not 0<=action<620:raise ValueError('explicit620action required')
    return divmod(action,4)

def delayed_contract(slots=64):
    return dict(base=command_contract(slots),schema='source_intent_delay_4f_v1',actions=620,
        encoding='command*4+delay',delays=[0,1,2,3],waiting='previous executor continues; idle stays neutral',
        labels='original helper entry, not native acceptance',timing_tolerance=2)

class DelayedController(IntentController):
    def reset(self):
        super().reset();self.pending=None;self.delay_events=[]

    def select(self,index,state):
        command,delay=decode(index)
        self.pending=None
        if not delay or self.catalog[command]['kind']=='continue':
            return super().select(command,state)
        self.pending=dict(command=command,due=state['frame']+delay,start=dict(state))
        self.delay_events.append(dict(command=command,selected=state['frame'],due=self.pending['due'],status='PENDING'))

    def tick(self,state):
        if self.pending:
            p=self.pending;s=p['start']
            reason=('SEGMENT_CHANGED' if state['segment']!=s['segment'] else
                'FACING_CHANGED' if state['facing']!=s['facing'] else
                'INTERRUPTED' if 50<=state['action']<200 and state['action']!=s['action'] else None)
            if reason:
                self.delay_events[-1].update(status='CANCELLED',reason=reason);self.pending=None
            elif state['frame']>=p['due']:
                self.pending=None;super().select(p['command'],state)
                self.delay_events[-1].update(status='TRIGGERED',frame=state['frame'])
        return super().tick(state)

class DelayedDangerView(DangerCommandView):
    def __init__(self,venv,interface,package,immediate_locked=False,**kwargs):
        super().__init__(venv,interface,package,**kwargs)
        self.immediate_locked=immediate_locked
        if immediate_locked:
            if not self.danger_layout.current_only:raise ValueError('locked controller requires current-only policy contract')
            from soku_rl.rl.immediate_commands import ImmediateController
            controller=ImmediateController
        else:controller=DelayedController
        self.controllers=[controller(SourceCommandCompiler(package)) for _ in range(self.num_envs)]
        self.action_space=spaces.Discrete(620)

    def _start_decision(self,actions):
        if self.immediate_locked and any(not c.allows(int(a)) for c,a in zip(self.controllers,actions)):
            raise RuntimeError('masked action rejected BEFORE teacher or executor side effects')
        super()._start_decision(actions)

    def observation_contract(self):
        return dict(super().observation_contract(),action_contract='immediate_nonreplacing_4f_v1' if self.immediate_locked else 'source_intent_delay_4f_v1',
                    **(dict(enabled_delays=[0],effective_actions=155,overwrite=False) if self.immediate_locked else {}))

def migrate_delay_student(source,env):
    """Explicit new head/optimizer; preserve155command marginals and all other weights."""
    if source.action_space.n!=155 or env.action_space.n!=620 or source.observation_space!=env.observation_space:
        raise ValueError('explicit matching155->620 migration only')
    kwargs=dict(learning_rate=source.learning_rate,n_steps=source.n_steps,batch_size=source.batch_size,
        n_epochs=source.n_epochs,gamma=source.gamma,gae_lambda=source.gae_lambda,clip_range=source.clip_range,
        ent_coef=source.ent_coef,vf_coef=source.vf_coef,max_grad_norm=source.max_grad_norm,
        policy_kwargs=copy.deepcopy(source.policy_kwargs),rollout_buffer_class=source.rollout_buffer_class,
        device=source.device,seed=source.seed)
    target=PPO(source.policy_class,env,**kwargs)
    old=source.policy.state_dict();new=target.policy.state_dict()
    for name,value in old.items():
        if name=='action_net.weight':value=value.repeat_interleave(4,dim=0)
        elif name=='action_net.bias':value=value.repeat_interleave(4,dim=0)-math.log(4)
        if name not in new or new[name].shape!=value.shape:raise ValueError('unmapped model parameter: '+name)
        new[name]=value.clone()
    target.policy.load_state_dict(new,strict=True)
    target.num_timesteps=source.num_timesteps;target._n_updates=source._n_updates
    target.delayed_action_contract=delayed_contract()
    return target

def tolerance_actions(actions,tolerance=2):
    if tolerance not in (0,1,2):raise ValueError('bounded0..2F tolerance required')
    offsets=torch.arange(4,device=actions.device)[None,:]
    cmd=actions[:,None]//4;delay=actions[:,None]%4
    return torch.where((offsets-delay).abs()<=tolerance,cmd*4+offsets,-1)

def source_window_label(window,seat,final):
    """Future entry is a TARGET only; observation remains immutable at window[0]."""
    start=window[0]['frame'];catalog=intent_catalog();names={e['name']:i for i,e in enumerate(catalog)}
    base=dict(valid=False,action=None,reason='UNKNOWN_SOURCE_INTENT',frame=start,available_frame=final['frame'],
              label_source='ORIGINAL_EXECUTED_HELPER_ENTRY',accepted=None)
    first=window[0]['states'][seat]
    if any('proposal_consumed' not in r for r in window):
        return dict(base,reason='MISSING_INPUT_EXECUTION_EVIDENCE')
    if any(not r['proposal_consumed'][seat] for r in window):
        return dict(base,reason='INPUT_SUBMISSION_SAMPLE_MISMATCH')
    base['allowed_delays']=[d for d in range(4) if all(
        r['states'][seat]['segment']==first['segment'] and r['states'][seat]['facing']==first['facing']
        and not (50<=r['states'][seat]['action']<200 and r['states'][seat]['action']!=first['action'])
        for r in window[:d+1])]
    all_entries=[e for r in window for e in r['source_intents'][seat]]
    raw_helpers=('key_on','key_off','key_reset','key_resetEX')
    if any(e['helper'] in raw_helpers and e.get('evidence_version')!='helper_call_effect_v2' for e in all_entries):
        return dict(base,reason='LEGACY_INPUT_EFFECT_NOT_CAPTURED')
    if any(e['choice'] is None and e['helper'] in raw_helpers and e.get('reason') not in
           ('SOURCE_INPUT_NO_CHANGE','SOURCE_INPUT_EFFECT_SUPERSEDED_BEFORE_FLUSH')
           for e in all_entries):
        return dict(base,reason='UNSUPPORTED_OR_SUPERSEDED_SOURCE_INPUT_EFFECT')
    if any(e['choice'] is None and (e['helper'].startswith('lvr')
            or e['helper'] in ('command','key_event','key_event2')) for e in all_entries):
        return dict(base,reason='UNSUPPORTED_SOURCE_HELPER_NOT_MOVEMENT')
    entries=[e for e in all_entries if e['choice'] is not None]
    meaningful=[e for e in entries if catalog[e['choice']]['kind'] in ('source','source_hold','hold','release')]
    if not meaningful:
        movements={(e['frame'],e['choice']):e for e in entries if catalog[e['choice']]['kind']=='movement'}
        if len({e['choice'] for e in movements.values()})>1:
            return dict(base,reason='MULTIPLE_DIRECTION_CHANGES_WITHIN_ONE_DECISION')
        meaningful=list(movements.values())[:1]
    if len(meaningful)>1:return dict(base,reason='MULTIPLE_SOURCE_STARTS_WITHIN_ONE_DECISION')
    if meaningful:
        e=meaningful[0];delay=e['frame']-start;command=e['choice']
        states=[r['states'][seat] for r in window[:delay+1]]
        first=states[0]
        if any(s['segment']!=first['segment'] or s['facing']!=first['facing']
               or (50<=s['action']<200 and s['action']!=first['action']) for s in states):
            return dict(base,reason='INTERRUPTED_BEFORE_SOURCE_ENTRY')
        return dict(base,valid=True,action=encode(command,delay),command=command,delay=delay,
            reason='ORIGINAL_SOURCE_ENTRY',entry=e)
    if (any(r.get('helper_unknown',[False,False])[seat] for r in window)
            or any(e['choice'] is None and (e['helper'].startswith('lvr')
                or e['helper'] in ('command','key_event','key_event2')) for e in all_entries)):
        return dict(base,reason='UNSUPPORTED_SOURCE_HELPER_NOT_MOVEMENT')
    plans=[set(r.get('active_plan_ids',[[],[]])[seat]) for r in window]
    if (all(r['helper_active'][seat] for r in window) and set.intersection(*plans)):
        return dict(base,valid=True,action=encode(names['CONTINUE'],0),command=names['CONTINUE'],delay=0,
                    reason='ORIGINAL_HELPER_CONTINUES',source_plan_ids=sorted(set.intersection(*plans)))
    # No source call or proven ongoing plan means NO label, even for empty keys.
    return dict(base,reason='NO_PROVEN_SOURCE_INTENT_FALLBACK_DISABLED')
