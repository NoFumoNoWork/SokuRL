"""Opt-in1547/65 recurrent policy and RL command adapter, fresh schema only.

Main spatial/current features retain visible enemy action IDs. Current and
history Actor residuals replace their exact enemy-ID embeddings with learned
missing vectors; geometry, action stages and coarse combat hints are retained.
Optional segment masking uses -1 only at enemy ID fields and is explicit input
data, not stochastic model dropout. Store the masked observations in rollouts.
No automatic63-weight/Adam migration, auxiliary-loss integration, or training.
"""
from collections import deque
from dataclasses import dataclass
import numpy as np
import torch
from torch import nn
from gymnasium import spaces
from sb3_contrib import RecurrentPPO
from sb3_contrib.common.recurrent.policies import RecurrentActorCriticPolicy
from sb3_contrib.common.recurrent.type_aliases import RNNStates

from soku_rl.policy import action65
from soku_rl.env.encoding import decode_action, encode_action
from soku_rl.env.v3c import CommandExecution
from soku_rl.policy.god.command_intents import SourceCommandCompiler
from soku_rl.rl.action63 import Action63Controller, Action63View
from soku_rl.rl.danger_contract import NUMERIC, FIGHTER_WIDTH, ACTION63_CONTROL_INDEX, ACTION63_CHARACTER_INDEX
from soku_rl.rl.factual_history_ppo import CurrentFeatures1547
from soku_rl.rl.action_state_history_bc import FactualHistoryEncoder
from soku_rl.rl.state_residual import NormalizedCurrentStateBranch
from soku_rl.rl.recurrent_action63 import RecurrentAction63Policy, RecurrentDurationBuffer, recurrent_policy_kwargs

ENEMY_ID = 8+FIGHTER_WIDTH+len(NUMERIC)+1
HISTORY_ENEMY_IDS = tuple(1481+10*i+7 for i in range(6))


def segment_enemy_id_mask(observations, segment_ids, masked_segments):
    """Deterministic whole-segment proposal; caller fixes membership before rollout.

    Segment IDs must identify one lane/match/round globally, never a reused local
    round number across workers. Reuse exactly the same mask set on every chunk.
    Invalid history stays zero; real action0 is never used as the missing token.
    """
    x = np.asarray(observations)
    ids = np.asarray(segment_ids)
    if x.ndim != 2 or x.shape[1] != 1547 or ids.shape != (len(x),) or not np.isfinite(x).all():
        raise ValueError('Finite1547 rows and one segment identifier per row required')
    masked = set(masked_segments)
    result = x.copy()
    for row, key in enumerate(ids):
        if key in masked:
            result[row,ENEMY_ID] = -1
            for j,index in enumerate(HISTORY_ENEMY_IDS):
                if result[row,1541+j] == 1:
                    result[row,index] = -1
    return result


class CardFeatures1547(CurrentFeatures1547):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.missing_enemy_id = nn.Parameter(torch.empty(self.features_dim))
        nn.init.normal_(self.missing_enemy_id,std=.02)

    def forward(self, obs):
        ids = obs[:,ENEMY_ID]
        if not ((ids == ids.round()) & (ids >= -1) & (ids < 2048)).all():
            raise ValueError('Invalid enemy ID or missing token')
        missing = ids == -1
        visible = obs.clone()
        visible[:,ENEMY_ID] = ids.clamp_min(0)
        # Preserve the pretrained numeric executor feature for the original63
        # commands. Masks still consume the actual65-normalized input.
        visible[:,ACTION63_CONTROL_INDEX] *= 65/63
        return super().forward(visible) + missing[:,None]*self.missing_enemy_id


class NoEnemyIDCurrentResidual(NormalizedCurrentStateBranch):
    def __init__(self,scale):
        super().__init__(scale)
        self.network[-1] = nn.Linear(64,65)
        nn.init.zeros_(self.network[-1].weight);nn.init.zeros_(self.network[-1].bias)
        self.missing_enemy_id = nn.Parameter(torch.empty(16))
        nn.init.normal_(self.missing_enemy_id,std=.02)

    def inputs(self,obs):
        safe = obs.clone();safe[:,ENEMY_ID] = 0
        safe[:,ACTION63_CONTROL_INDEX] *= 65/63
        encoded = super().inputs(safe)
        # Each fighter:15 numeric +2 stages +64 flags +4 character +16 action.
        enemy_embedding = 2*(15+2+64+4+16)-16
        encoded[:,enemy_embedding:enemy_embedding+16] = self.missing_enemy_id
        return encoded


class NoEnemyIDHistoryResidual(FactualHistoryEncoder):
    def __init__(self):
        super().__init__()
        self.missing_enemy_id = nn.Parameter(torch.empty(16))
        nn.init.normal_(self.missing_enemy_id,std=.02)

    def forward(self,history):
        if history.ndim != 2 or history.shape[1] != 66 or not torch.isfinite(history).all():
            raise ValueError('Finite factual66 history required')
        valid = history[:,60:]
        h = history[:,:60].reshape(-1,6,2,5)
        if not (((valid==0)|(valid==1)).all() and (valid[:,0]==1).all()):
            raise ValueError('Binary history validity with present0F required')
        if (h*(1-valid[:,:,None,None])).any():
            raise ValueError('Missing history must be zero')
        ids = h[...,2]
        if not ((ids==ids.round()) & (ids>=-1) & (ids<2048)).all() or (ids[:,:,0]<0).any():
            raise ValueError('Invalid history action IDs')
        stages = h[...,3:]
        if not ((stages==stages.round()) & (stages>=0)).all():
            raise ValueError('Nonnegative integer history stages required')
        own = self.action_embedding(ids[:,:,0].long())
        enemy = self.missing_enemy_id.expand_as(own)
        coords = h[...,:2].reshape(-1,6,4)/1280.
        stages = (stages/history.new_tensor([256.,7200.])).reshape(-1,6,4)
        features = torch.cat((coords,own,enemy,stages),dim=-1)*valid[:,:,None]
        return self.network(torch.cat((features,valid[:,:,None]),dim=-1).flatten(1))


def policy_kwargs():
    result = recurrent_policy_kwargs()
    result['features_extractor_class'] = CardFeatures1547
    return result


class CardFactualPolicy(RecurrentActorCriticPolicy):
    def __init__(self,observation_space,action_space,lr_schedule,**kwargs):
        for key,value in policy_kwargs().items():
            kwargs.setdefault(key,value)
        super().__init__(observation_space,action_space,lr_schedule,**kwargs)
        if (observation_space.shape != (1547,) or action_space.n != 65
                or type(self.features_extractor) is not CardFeatures1547
                or not self.share_features_extractor or self.shared_lstm
                or self.lstm_critic is None or self.lstm_actor.hidden_size != 256
                or self.lstm_actor.num_layers != 1 or self.features_dim != 128
                or self.optimizer_class is not torch.optim.Adam):
            raise ValueError('Explicit1547/65/shared features/separate LSTM256/Adam required')
        self.state_branch = NoEnemyIDCurrentResidual(self.features_extractor.context_scale)
        self.history_encoder = NoEnemyIDHistoryResidual()
        branch = list(self.state_branch.parameters());ids={id(p) for p in branch}
        self.optimizer = self.optimizer_class([
            dict(params=[p for p in self.parameters() if id(p) not in ids],group_name='main'),
            dict(params=branch,group_name='state_residual_no_enemy_id',eps=1e-8)],
            lr=lr_schedule(1),**self.optimizer_kwargs)

    @staticmethod
    def action_masks(obs):
        chars = obs[:,ACTION63_CHARACTER_INDEX]
        if not ((chars==chars.round()) & (chars>=0) & (chars<=1)).all():
            raise ValueError('Supported learner character required')
        code = obs[:,ACTION63_CONTROL_INDEX]*65
        if not (torch.isfinite(code).all() and ((code-code.round()).abs()<1e-4).all()
                and (code>=0).all() and (code<=65).all()):
            raise ValueError('Executor context must use explicit65 normalization')
        active = code.round().long()-1
        protected = torch.as_tensor(action65.PROTECTED,device=obs.device)[active.clamp(0,64)] & (active>=0)
        candidates = torch.as_tensor(np.stack([action65.character_mask(0),action65.character_mask(1)]),
                                     device=obs.device)[chars.long()]
        neutral = torch.arange(65,device=obs.device)[None,:] == action65.INDEX['5move']
        return candidates & (~protected[:,None] | neutral)

    def _distribution(self,obs,latent):
        logits = self.action_net(latent)+self.state_branch(obs)
        mask = self.action_masks(obs)
        # New card heads express log odds against the existing legal-action
        # partition. Absolute old BC logits have an arbitrary offset: constant
        # new logits otherwise made card exploration ~1e-6 after migration.
        # Differentiable normalization preserves the old63 conditional policy;
        # the new heads freely learn their probability mass through PPO.
        partition = torch.logsumexp(logits[:,:63].masked_fill(~mask[:,:63],-torch.inf),dim=1,keepdim=True)
        logits = torch.cat((logits[:,:63],logits[:,63:]+partition),dim=1)
        return self.action_dist.proba_distribution(action_logits=logits.masked_fill(~mask,-torch.inf))

    def _latents(self,obs,states,starts):
        pi,vf,next_states = RecurrentAction63Policy._latents(self,obs,states,starts)
        return pi+self.history_encoder(obs[:,1481:]),vf,next_states

    def replay_episode_state(self, observations, initial):
        """Replay one uninterrupted lane from its already zeroed initial state."""
        features = self.extract_features(observations).unsqueeze(1)
        _, actor = self.lstm_actor(features, initial.pi)
        _, critic = self.lstm_critic(features, initial.vf)
        return RNNStates(actor, critic)

    def get_distribution(self,obs,states,starts):
        features = self.extract_features(obs)
        latent,following = self._process_sequence(features,states,starts,self.lstm_actor)
        pi = self.mlp_extractor.forward_actor(latent)+self.history_encoder(obs[:,1481:])
        return self._distribution(obs,pi),following

    def evaluate_actions(self,obs,actions,lstm_states,episode_starts):
        padded = (obs==0).all(dim=1)
        if padded.any():
            obs=obs.clone();obs[padded,1541]=1
        return RecurrentAction63Policy.evaluate_actions(self,obs,actions,lstm_states,episode_starts)

    forward = RecurrentAction63Policy.forward
    _get_action_dist_from_latent = RecurrentAction63Policy._get_action_dist_from_latent


class CardFactualPPO(RecurrentPPO):
    """Fresh65 checkpoint class; measured-duration callback required for learn()."""
    def _setup_model(self):
        super()._setup_model()
        if type(self.policy) is not CardFactualPolicy or self.gamma != 1:
            raise ValueError('Explicit CardFactualPolicy/gamma1 required; no old-model conversion')
        self.card_contract = action65.contract()
        self.rollout_buffer = RecurrentDurationBuffer(self.n_steps,self.observation_space,self.action_space,
            (self.n_steps,1,self.n_envs,256),self.device,gamma=self.gamma,gae_lambda=self.gae_lambda,n_envs=self.n_envs)


FORWARD_BUFFER_VERSION = 'grounded_236_pending_v2'
FORWARD_BUFFER_GAP = 15


@dataclass(frozen=True)
class Pending236:
    index: int
    character: int
    request_frame: int
    start_frame: int
    button_frame: int
    segment: int
    facing: int


class Action65Controller(Action63Controller):
    def __init__(self,source,*,forward_buffer_guard=False,forward_buffer_gap=FORWARD_BUFFER_GAP,**kwargs):
        if forward_buffer_gap not in (13,14,15):
            raise ValueError('bounded 13/14/15F prior-forward-to-button probe gap required')
        self.forward_buffer_guard=forward_buffer_guard
        self.forward_buffer_gap=forward_buffer_gap
        super().__init__(source,**kwargs)
        self.compiler=action65.Action65Compiler(source);self.catalog=action65.CATALOG

    def reset(self):
        super().reset()
        self.submitted_directions=deque(maxlen=16)
        self.pending_236 = None

    def _valid_pending(self, state):
        pending = self.pending_236
        if pending and (pending.facing != state['facing'] or pending.segment != state['segment']):
            self.pending_236 = None
        return self.pending_236

    def _schedule_236(self, index, state):
        pending = self._valid_pending(state)
        if pending and pending.index == index:
            return True
        frame, segment, facing = state['frame'], state['segment'], state['facing']
        last_forward = next((f for f, s, x in reversed(self.submitted_directions)
                             if s == segment and x == facing and f < frame), None)
        # The base 236 program submits 2 and 3 on the two frames before B/C.
        if last_forward is None or last_forward + self.forward_buffer_gap <= frame + 2:
            return False
        button_frame = last_forward + self.forward_buffer_gap
        if self.execution is not None:
            self.attempts[-1]['closed_by'] = 'MOVEMENT_INTERRUPTED'
            self.execution = None
            self.active = None
        self.pending_236 = Pending236(index, state['character'], frame, button_frame - 2,
                                     button_frame, segment, facing)
        return True

    def tick(self, state):
        pending = self._valid_pending(state)
        if pending and (state['frame'] >= pending.start_frame or state['airborne']):
            self.pending_236 = None
            super().select(pending.index, dict(state, character=pending.character))
            self.attempts[-1]['request_frame'] = pending.request_frame
            pending = None
        # Until the motion starts, a waiting request holds down-back.
        action = (encode_action((-state['facing'], 1, 0, 0, 0, 0, 0, 0))
                  if pending else super().tick(state))
        if self.forward_buffer_guard:
            horizontal=decode_action(action).inputs[0]
            if horizontal:
                self.submitted_directions.append((state['frame'],state['segment'],horizontal))
        return action

    @property
    def attack_busy(self):
        return self.execution is not None and (self.execution.is_attack or self.active in (63,64))

    def allows(self,index,character):
        return (type(index) is int and 0<=index<65 and bool(action65.character_mask(character)[index])
                and (not self.attack_busy or index==action65.INDEX['5move']))

    def select(self,index,state):
        if self.forward_buffer_guard and not self.attack_busy and self.allows(index, state['character']):
            if (action65.ACTIONS[index].startswith('236') and not state['airborne']
                    and self._schedule_236(index, state)):
                return
            self.pending_236 = None
        if index<63:
            return super().select(index,state)
        if not self.allows(index,state['character']):
            raise RuntimeError('Masked card command or protected input program')
        self._close_feedback('NEXT_COMMAND_WITHOUT_FURTHER_ATTRIBUTION')
        if self.execution:self.attempts[-1]['closed_by']='MOVEMENT_INTERRUPTED'
        name=action65.ACTIONS[index]
        self.execution=CommandExecution(self.compiler.program(name),state,intent=name,
                                        interruption_mode=self.interruption_mode)
        self.active,self.facing,self.elapsed=index,state['facing'],0
        self.command_feedback=None
        self.attempts.append(dict(choice=index,command=name,frame=state['frame'],submitted_frames=0,
            accepted=False,native_action_accepted=False,acceptance=[],closed_by=None))


class Action65View(Action63View):
    """Existing RL executor with65 vocabulary; wrap in FactualHistoryView next."""
    def __init__(self,*args,forward_buffer_guard=False,forward_buffer_gap=FORWARD_BUFFER_GAP,**kwargs):
        if any(kwargs.get(k) for k in ('supervisor','audit_feedback','attack_entry_reward')):
            raise ValueError('Legacy63 supervision/feedback/reward adapters need explicit65 integration')
        super().__init__(*args,**kwargs)
        self.forward_buffer_guard=forward_buffer_guard
        self.forward_buffer_gap=forward_buffer_gap
        source=SourceCommandCompiler(self.controllers[0].compiler.source.package)
        self.controllers=[Action65Controller(source,forward_buffer_guard=forward_buffer_guard,
                                              forward_buffer_gap=forward_buffer_gap)
                          for _ in range(self.num_envs)]
        self.catalog=action65.CATALOG;self.action_space=spaces.Discrete(65)

    def observation_contract(self):
        contract=dict(super().observation_contract(),actions=action65.contract())
        if self.forward_buffer_guard:
            contract['forward_buffer_guard']=dict(version=FORWARD_BUFFER_VERSION,
                                                  min_gap_frames=self.forward_buffer_gap)
        return contract
