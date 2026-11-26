"""Versioned fresh-head PPO path. Existing155/620 checkpoints remain separate."""
import copy
import numpy as np
import torch
from gymnasium import spaces
from stable_baselines3.common.policies import ActorCriticPolicy
from soku_rl.policy.action63 import ACTIONS,CATALOG,INDEX,HAS_ATTACK,Action63Compiler,character_mask,contract
from soku_rl.policy.god.command_intents import SourceCommandCompiler
from soku_rl.env.v3c import CommandExecution
from soku_rl.env.observation.shared_native import decode_shared,SCHEMA
from soku_rl.rl.intent_commands import IntentController,control_state
from soku_rl.rl.danger_commands import DangerCommandView
from soku_rl.rl.danger_contract import (FIGHTER_WIDTH, NUMERIC,
    ACTION63_CHARACTER_INDEX as CHARACTER_INDEX, ACTION63_CONTROL_INDEX as CONTROL_INDEX)
from soku_rl.rl.command_feedback import CommandFeedback
from soku_rl.rl.attack_entry_reward import AttackEntryReward

class Action63Controller(IntentController):
    def __init__(self,source,*,audit_feedback=False,interruption_mode='reaction_transition_v2'):
        self.audit_feedback=audit_feedback
        self.interruption_mode=interruption_mode
        self.compiler=Action63Compiler(source);self.catalog=CATALOG;self.reset()

    def reset(self):
        self._close_feedback('EPISODE_RESET')
        super().reset()
        self.command_feedback=None

    def _sync_feedback(self):
        if self.command_feedback is not None:
            self.attempts[-1]['feedback']=self.command_feedback.snapshot(
                self.attempts[-1]['submitted_frames'])

    def _close_feedback(self,reason):
        feedback=getattr(self,'command_feedback',None)
        if feedback is not None:
            feedback.close(reason);self._sync_feedback()

    def tick(self,state):
        action=super().tick(state)
        if self.command_feedback is not None:
            if self.attempts[-1]['closed_by']=='FACING_CHANGED':
                self._close_feedback('FACING_CHANGED')
            self._sync_feedback()
        return action

    def observe(self,events,seat,state):
        execution=self.execution
        events=tuple(events)
        super().observe(events,seat,state)
        if execution is not None and self.command_feedback is not None:
            self.command_feedback.row.update(input_interruption_mode=self.interruption_mode,
                input_interruption_reason=execution.interruption_reason)
            self.command_feedback.observe(execution,events,seat,state)
            if self.execution is None:
                self.command_feedback.close(self.attempts[-1]['closed_by'])
            self._sync_feedback()

    @property
    def attack_busy(self):return self.execution is not None and self.execution.is_attack

    def allows(self,index,character):
        if type(index) is not int or not 0<=index<63 or not character_mask(character)[index]:return False
        return not self.attack_busy or index==INDEX['5move']

    def _program(self,name,state):
        return self.compiler.program(name)

    def select(self,index,state):
        if not self.allows(index,state['character']):raise RuntimeError('Masked character command or protected attack input')
        if self.attack_busy:return  # Forced executor continuation, not a new neutral input.
        self._close_feedback('NEXT_COMMAND_WITHOUT_FURTHER_ATTRIBUTION')
        if self.execution:self.attempts[-1]['closed_by']='MOVEMENT_INTERRUPTED'
        name=ACTIONS[index]
        self.execution=CommandExecution(self._program(name,state),state,intent=name,
            interruption_mode=self.interruption_mode)
        self.active,self.facing,self.elapsed=index,state['facing'],0
        self.attempts.append(dict(choice=index,command=name,frame=state['frame'],submitted_frames=0,
            accepted=False,native_action_accepted=False,acceptance=[],closed_by=None))
        self.command_feedback=(CommandFeedback(len(self.attempts),name,state)
                               if self.audit_feedback else None)
        self._sync_feedback()


class Action63Policy(ActorCriticPolicy):
    """Character candidate mask plus zero-gradient forced busy continuation."""
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        if self.action_space.n!=63 or self.observation_space.shape!=(1481,) or not self.share_features_extractor:
            raise ValueError('Action63 requires fresh63 head/current-only1481/shared features')

    def action_masks(self,obs):
        character=obs[:,CHARACTER_INDEX].round().long()
        if torch.any((character<0)|(character>1)):raise ValueError('Unsupported learner character')
        candidate=torch.as_tensor(np.stack([character_mask(0),character_mask(1)]),device=obs.device)[character]
        active=(obs[:,CONTROL_INDEX]*63).round().long()-1
        attacks=torch.as_tensor(HAS_ATTACK,device=obs.device)
        busy=(active>=0)&attacks[active.clamp(0,62)]
        forced=torch.arange(63,device=obs.device)[None,:]==INDEX['5move']
        return candidate & (~busy[:,None]|forced)

    def _distribution(self,obs,latent):
        return self.action_dist.proba_distribution(action_logits=self.action_net(latent).masked_fill(~self.action_masks(obs),float('-inf')))

    def forward(self,obs,deterministic=False):
        pi,vf=self.mlp_extractor(self.extract_features(obs));d=self._distribution(obs,pi)
        a=d.get_actions(deterministic=deterministic)
        return a.reshape((-1,*self.action_space.shape)),self.value_net(vf),d.log_prob(a)

    def get_distribution(self,obs):
        f=super().extract_features(obs,self.pi_features_extractor)
        return self._distribution(obs,self.mlp_extractor.forward_actor(f))

    def evaluate_actions(self,obs,actions):
        pi,vf=self.mlp_extractor(self.extract_features(obs));d=self._distribution(obs,pi)
        return self.value_net(vf),d.log_prob(actions),d.entropy()

    def _get_action_dist_from_latent(self,latent_pi):raise RuntimeError('Current observation required for Action63 mask')


class Action63View(DangerCommandView):
    def __init__(self,*args,supervisor=None,audit_feedback=False,attack_entry_reward=None,**kwargs):
        kwargs.update(special_slots=0,combat_state=True,current_only=True)
        super().__init__(*args,**kwargs)
        self.audit_feedback=audit_feedback
        self.attack_entry_config=attack_entry_reward
        self.attack_entry_ledgers=([AttackEntryReward(attack_entry_reward) for _ in range(self.num_envs)]
                                   if attack_entry_reward is not None else [])
        self.controllers=[Action63Controller(SourceCommandCompiler(self.controllers[0].compiler.package),
                          audit_feedback=audit_feedback)
                          for _ in range(self.num_envs)]
        self.catalog=CATALOG;self.action_space=spaces.Discrete(63)
        self.supervisor=supervisor;self.supervision_boundary=False;self.subframe=0
        self.frame_observer=(lambda *values:self.supervisor.observe(self,*values)) if supervisor else None

    def reset(self):
        if self.supervisor:self.supervisor.reset()
        for ledger in self.attack_entry_ledgers:ledger.reset()
        return super().reset()

    def _encode(self,observations):
        result=super()._encode(observations);self.policy_observations=result.copy();return result

    def _start_decision(self,actions):
        self.subframe=0;states=[];self.forced=[]
        previous=[c.attempts[-1] if c.attempts else None for c in self.controllers] if self.audit_feedback else []
        for lane,action in enumerate(actions):
            state=control_state(self.current[lane],self.venv.reset_infos[lane].get('segment',0))
            state['character']=int(decode_shared(self.current[lane],schema=SCHEMA).players[0]['char'])
            controller=self.controllers[lane]
            if not controller.allows(int(action),state['character']):raise RuntimeError('Invalid Action63 proposal')
            states.append(state);self.forced.append(controller.attack_busy)
        if self.supervisor:self.supervisor.begin_decision(self,actions,self.policy_observations)
        for controller,action,state in zip(self.controllers,actions,states):controller.select(int(action),state)
        for lane,ledger in enumerate(self.attack_entry_ledgers):
            ledger.decision(attack=HAS_ATTACK[int(actions[lane])],forced=self.forced[lane])
        self.previous_feedback=[copy.deepcopy(row['feedback']) if row is not None else None
                                for row in previous]

    def _native_actions(self,actions):
        self.subframe+=1;return super()._native_actions(actions)

    def _observe_native(self,observations,rewards,dones,infos):
        self.supervision_boundary=self.subframe>=self.frames or bool(np.any(dones))
        for lane,info in enumerate(infos):info['forced_input_continuation']=self.forced[lane]
        # Keep references across the base class's automatic episode reset.
        attempts=[controller.attempts for controller in self.controllers] if self.audit_feedback else []
        result=super()._observe_native(observations,rewards,dones,infos)
        for lane,ledger in enumerate(self.attack_entry_ledgers):
            info=infos[lane]
            part=ledger.step(info['native_combat_events'],info['learner_seat'],
                info['frame'],info['segment'])
            rewards[lane]+=part['normalized_reward']
            info['attack_entry_reward']=part
            if dones[lane]:
                summary=ledger.summary()
                info['attack_entry_reward_summary']=summary
                info['episode']=dict(info['episode'],r=info['episode']['r']+summary['normalized_reward'])
                info['combat_reward_summary']=dict(info['combat_reward_summary'],
                    attack_choice_cost=summary['attempt_cost_hp'],
                    attack_entry_bonus=summary['entry_reward_hp'],
                    attack_attempts=summary['attempts'],attack_animation_entries=summary['entries'])
                ledger.reset()
        for lane,rows in enumerate(attempts):
            updates=[]
            if self.subframe==1 and self.previous_feedback[lane] is not None:
                updates.append(self.previous_feedback[lane])
            if rows:updates.append(copy.deepcopy(rows[-1]['feedback']))
            infos[lane]['command_feedback_updates']=updates
        return result

    def observation_contract(self):return dict(super().observation_contract(),actions=contract())
