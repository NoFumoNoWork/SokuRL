"""Immediate starts with an explicit non-replacing executor/policy contract.

The legacy 620 indices remain stable, but only command*4 is selectable. This
is a new observation/policy contract, NOT an equivalent old-checkpoint load.
"""
import numpy as np
import torch
from stable_baselines3.common.policies import ActorCriticPolicy

from soku_rl.policy.god.command_intents import intent_catalog
from soku_rl.rl.delayed_commands import decode
from soku_rl.rl.intent_commands import IntentController

CATALOG = intent_catalog()
CONTINUE = next(i for i,e in enumerate(CATALOG) if e['kind']=='continue')
RELEASE = next(i for i,e in enumerate(CATALOG) if e['kind']=='release')
HOLD_COMMANDS = tuple(i for i,e in enumerate(CATALOG) if e['kind'] in ('hold','source_hold'))
CONTROL_INDEX = 8+2*142+7


class ImmediateController(IntentController):
    def allows(self, action):
        command, delay = decode(int(action))
        if delay:
            return False
        if self.execution is None:
            return True
        return command==CONTINUE or (command==RELEASE and self.active in HOLD_COMMANDS)

    def select(self, action, state):
        if not self.allows(action):
            raise RuntimeError('blocked delayed/replacing command; policy and executor must agree')
        return super().select(decode(int(action))[0], state)


class ImmediateLockedPolicy(ActorCriticPolicy):
    """Use the same observation-dependent mask in sampling, PPO and Actor BC."""
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        if self.action_space.n!=620 or self.observation_space.shape!=(1481,) or not self.share_features_extractor:
            raise ValueError('current-only1481/shared features/legacy620 immediate contract required')

    def action_masks(self, obs):
        active = torch.round(obs[:,CONTROL_INDEX]*len(CATALOG)).long()-1
        busy = obs[:,CONTROL_INDEX]>0
        held = torch.zeros_like(busy)
        for command in HOLD_COMMANDS:
            held |= active==command
        choices = torch.arange(620,device=obs.device)[None,:]
        return (choices%4==0) & (~busy[:,None] | (choices==CONTINUE*4) |
                                (held[:,None] & (choices==RELEASE*4)))

    def _distribution(self, obs, latent):
        logits=self.action_net(latent).masked_fill(~self.action_masks(obs),float('-inf'))
        return self.action_dist.proba_distribution(action_logits=logits)

    def forward(self, obs, deterministic=False):
        pi,vf=self.mlp_extractor(self.extract_features(obs))
        distribution=self._distribution(obs,pi)
        actions=distribution.get_actions(deterministic=deterministic)
        return actions.reshape((-1,*self.action_space.shape)),self.value_net(vf),distribution.log_prob(actions)

    def get_distribution(self, obs):
        features=super().extract_features(obs,self.pi_features_extractor)
        return self._distribution(obs,self.mlp_extractor.forward_actor(features))

    def evaluate_actions(self, obs, actions):
        pi,vf=self.mlp_extractor(self.extract_features(obs))
        distribution=self._distribution(obs,pi)
        return self.value_net(vf),distribution.log_prob(actions),distribution.entropy()

    def _get_action_dist_from_latent(self, latent_pi):
        raise RuntimeError('current observation required for execution-state action mask')
