"""Opt-in LSTM256 Action63 PPO and causal sequence BC, not feedforward resume."""
import numpy as np
import torch
from sb3_contrib import RecurrentPPO
from sb3_contrib.common.recurrent.policies import RecurrentActorCriticPolicy
from sb3_contrib.common.recurrent.buffers import RecurrentRolloutBuffer
from sb3_contrib.common.recurrent.type_aliases import RNNStates

from soku_rl.rl.action63 import Action63Policy
from soku_rl.rl.state_residual import NormalizedCurrentStateBranch
from soku_rl.rl.danger_tokens import DangerTokenFeatures,DangerLayout
from soku_rl.rl.frame_decisions import DurationRolloutBuffer


CONTRACT=dict(schema='action63_lstm256_v1',observation_width=1481,actions=63,
    actor_lstm=[128,256,1],critic_lstm=[128,256,1],shared_spatial_encoder=True,
    actor_residual='actor_current_state_residual_v2',decision_frames=4,
    bc='causal_sequence_actor_only',initialization='fresh_only',
    recurrent_state='separate per lane; reset on episode_start')


class RecurrentAction63Policy(RecurrentActorCriticPolicy):
    """Separate Actor/Critic LSTMs avoid detached shared-LSTM value gradients."""
    def __init__(self,observation_space,action_space,lr_schedule,residual_gate_radius=None,**kwargs):
        kwargs.setdefault('lstm_hidden_size',256)
        kwargs.setdefault('n_lstm_layers',1)
        kwargs.setdefault('shared_lstm',False)
        kwargs.setdefault('enable_critic_lstm',True)
        super().__init__(observation_space,action_space,lr_schedule,**kwargs)
        if (self.action_space.n!=63 or self.observation_space.shape!=(1481,)
                or not self.share_features_extractor or self.shared_lstm
                or self.lstm_critic is None or self.lstm_actor.hidden_size!=256
                or self.lstm_actor.num_layers!=1 or self.features_dim!=128
                or self.optimizer_class is not torch.optim.Adam
                or not isinstance(self.features_extractor,DangerTokenFeatures)
                or self.features_extractor.layout!=DangerLayout(0,combat_state=True,current_only=True)):
            raise ValueError('Explicit Action63/current1481/separate single-layer LSTM256 contract required')
        with torch.random.fork_rng(devices=[]):
            self.state_branch=NormalizedCurrentStateBranch(self.features_extractor.context_scale,gate_radius=residual_gate_radius)
        branch=list(self.state_branch.parameters());ids={id(p) for p in branch}
        self.optimizer=self.optimizer_class([
            dict(params=[p for p in self.parameters() if id(p) not in ids],group_name='main'),
            dict(params=branch,group_name='state_residual_v2',eps=1e-8),
        ],lr=lr_schedule(1),**self.optimizer_kwargs)

    action_masks=Action63Policy.action_masks

    def _distribution(self,obs,latent):
        logits=self.action_net(latent)+self.state_branch(obs)
        return self.action_dist.proba_distribution(action_logits=logits.masked_fill(~self.action_masks(obs),-torch.inf))

    def _latents(self,obs,states,starts):
        features=self.extract_features(obs)
        pi,next_pi=self._process_sequence(features,states.pi,starts,self.lstm_actor)
        vf,next_vf=self._process_sequence(features,states.vf,starts,self.lstm_critic)
        return (self.mlp_extractor.forward_actor(pi),self.mlp_extractor.forward_critic(vf),
                RNNStates(next_pi,next_vf))

    def forward(self,obs,lstm_states,episode_starts,deterministic=False):
        pi,vf,next_states=self._latents(obs,lstm_states,episode_starts)
        distribution=self._distribution(obs,pi)
        actions=distribution.get_actions(deterministic=deterministic)
        return actions,self.value_net(vf),distribution.log_prob(actions),next_states

    def get_distribution(self,obs,lstm_states,episode_starts):
        features=self.extract_features(obs)
        latent,states=self._process_sequence(features,lstm_states,episode_starts,self.lstm_actor)
        return self._distribution(obs,self.mlp_extractor.forward_actor(latent)),states

    def evaluate_actions(self,obs,actions,lstm_states,episode_starts):
        pi,vf,_=self._latents(obs,lstm_states,episode_starts)
        distribution=self._distribution(obs,pi)
        return self.value_net(vf),distribution.log_prob(actions),distribution.entropy()

    def _get_action_dist_from_latent(self,latent_pi):
        raise RuntimeError('Recurrent Action63 distribution requires current observation for mask/residual')


class RecurrentDurationBuffer(RecurrentRolloutBuffer):
    def reset(self):
        super().reset()
        self.durations=np.zeros((self.buffer_size,self.n_envs),np.int64)
        self.pending_durations=None

    def add(self,*args,**kwargs):
        if self.pending_durations is None:
            raise RuntimeError('duration callback required; refusing assumed4F samples')
        duration=np.asarray(self.pending_durations)
        if duration.shape!=(self.n_envs,) or duration.dtype.kind not in 'iu' or np.any(duration<1):
            raise ValueError('invalid native durations')
        self.durations[self.pos]=duration
        super().add(*args,**kwargs)
        self.pending_durations=None

    # Same native-duration GAE as the feedforward path.
    compute_returns_and_advantage=DurationRolloutBuffer.compute_returns_and_advantage


class Action63RecurrentPPO(RecurrentPPO):
    def _setup_model(self):
        super()._setup_model()
        if type(self.policy) is not RecurrentAction63Policy or self.gamma!=1:
            raise ValueError('Recurrent Action63 policy and gamma1 required; no feedforward fallback')
        shape=(self.n_steps,1,self.n_envs,256)
        self.rollout_buffer=RecurrentDurationBuffer(self.n_steps,self.observation_space,
            self.action_space,shape,self.device,gamma=self.gamma,gae_lambda=self.gae_lambda,n_envs=self.n_envs)


def causal_actor_distribution(policy,observations,state,starts):
    """Reset the first state explicitly so contiguous BC uses a fused LSTM.

    Internal episode boundaries still go through SB3's ordinary reset path.
    This helper is not used by PPO rollout or PPO gradient evaluation.
    """
    if starts[0]==1:
        state=tuple(torch.zeros_like(value) for value in state)
        starts=starts.clone();starts[0]=0
    if observations.is_cuda:
        # cuDNN's fused TF32 kernel otherwise differs from the FP32 step path.
        with torch.backends.cudnn.flags(allow_tf32=False):
            return policy.get_distribution(observations,state,starts)
    return policy.get_distribution(observations,state,starts)


class SequenceActorBC:
    """One contiguous sequence per step; recompute burn-in after weight changes.

    Input sequences must begin at a real episode boundary or provide the
    complete preceding episode prefix. Invalid labels do not remove time steps.
    Teacher-controlled trajectories never enter the PPO rollout buffer.
    """
    def __init__(self,model,coefficient=.1,learning_rate=.001,*,observation_width=1481,actor_modules=None):
        if actor_modules is None:
            if not isinstance(model,Action63RecurrentPPO) or observation_width!=1481:
                raise ValueError('Original recurrent1481 model required')
        elif (not isinstance(model,RecurrentPPO) or observation_width!=1506
                or model.observation_space.shape!=(observation_width,) or model.action_space.n!=63):
            raise ValueError('Explicit1506 recurrent Actor module contract required')
        if not np.isfinite(coefficient) or coefficient<0 or not np.isfinite(learning_rate) or learning_rate<=0:
            raise ValueError('Finite BC coefficient/rate required')
        self.model=model;self.coefficient=coefficient;self.updates=0;self.observation_width=observation_width
        p=model.policy
        modules=((p.features_extractor,p.lstm_actor,p.mlp_extractor.policy_net,p.action_net,p.state_branch)
                 if actor_modules is None else tuple(actor_modules))
        self.parameters=list({id(v):v for m in modules for v in m.parameters()}.values())
        critic_ids={id(v) for m in (p.value_net,p.lstm_critic,p.mlp_extractor.value_net) for v in m.parameters()}
        if not self.parameters or any(id(v) in critic_ids for v in self.parameters):
            raise ValueError('Actor BC cannot update Critic-exclusive parameters')
        self.optimizer=torch.optim.SGD(self.parameters,lr=learning_rate,momentum=0.)

    def step(self,observations,actions,valid,episode_starts,*,prefix=None,prefix_starts=None,
             acceptable_actions=None,soft_targets=None):
        p=self.model.policy;device=self.model.device
        obs=torch.as_tensor(observations,dtype=torch.float32,device=device)
        actions=torch.as_tensor(actions,device=device)
        valid=torch.as_tensor(valid,device=device)
        starts=torch.as_tensor(episode_starts,dtype=torch.float32,device=device)
        if (obs.ndim!=2 or obs.shape[1]!=self.observation_width or not len(obs)
                or actions.shape!=(len(obs),) or actions.dtype!=torch.long
                or valid.shape!=actions.shape or valid.dtype!=torch.bool
                or starts.shape!=actions.shape or not ((starts==0)|(starts==1)).all()
                or not torch.isfinite(obs).all()):
            raise ValueError('Aligned chronological observations/actions/masks/episode starts required')
        state=(torch.zeros((1,1,256),device=device),torch.zeros((1,1,256),device=device))
        if prefix is None:
            if starts[0]!=1:raise ValueError('Episode start or complete burn-in prefix required')
        else:
            if prefix_starts is None:raise ValueError('Explicit burn-in episode starts required')
            pre=torch.as_tensor(prefix,dtype=torch.float32,device=device)
            ps=torch.as_tensor(prefix_starts,dtype=torch.float32,device=device)
            if (pre.ndim!=2 or pre.shape[1]!=self.observation_width or not len(pre) or ps.shape!=(len(pre),)
                    or ps[0]!=1 or not ((ps==0)|(ps==1)).all() or not torch.isfinite(pre).all()):
                raise ValueError('Complete episode-prefix burn-in required')
            with torch.no_grad():_,state=causal_actor_distribution(p,pre,state,ps)
        count=int(valid.sum())
        if not count or self.coefficient==0:return dict(updated=False,valid=count)
        if soft_targets is not None:
            if acceptable_actions is not None:raise ValueError('Choose set or soft supervision, not both')
            soft=torch.as_tensor(soft_targets,dtype=torch.float32,device=device)
            if (soft.shape!=(len(obs),63) or not torch.isfinite(soft).all()
                    or (soft<0).any() or soft[~valid].any()
                    or not torch.allclose(soft[valid].sum(1),torch.ones(count,device=device),atol=1e-5,rtol=0)):
                raise ValueError('Finite normalized soft targets on valid rows only')
            soft=soft[valid];targets=soft>0
        elif acceptable_actions is None:
            labels=actions[valid]
            if ((labels<0)|(labels>=63)).any():
                raise ValueError('Supervised teacher actions must be legal Action63 labels; no neutral substitution')
            targets=torch.nn.functional.one_hot(labels,63).bool()
        else:
            targets=torch.as_tensor(acceptable_actions,device=device)
            if targets.dtype!=torch.bool or targets.shape!=(len(obs),63):
                raise ValueError('Explicit chronological boolean Action63 target sets required')
            if targets[~valid].any():
                raise ValueError('Unsupervised steps cannot carry hidden targets')
            targets=targets[valid]
            if not targets.any(dim=1).all():raise ValueError('Empty supervised action set')
        if (targets & ~p.action_masks(obs[valid])).any():
            raise ValueError('Supervised teacher actions must be legal Action63 labels; no neutral substitution')
        self.model.policy.optimizer.zero_grad(set_to_none=True)
        self.optimizer.zero_grad(set_to_none=True)
        p.set_training_mode(True)
        distribution,_=causal_actor_distribution(p,obs,state,starts)
        logp=distribution.distribution.logits[valid]
        if soft_targets is None:
            loss=-torch.logsumexp(logp.masked_fill(~targets,-torch.inf),dim=1).mean()
        else:
            from soku_rl.rl.reference_retention import equivalence_loss
            loss=equivalence_loss(logp,soft)
        if not torch.isfinite(loss):raise RuntimeError('Nonfinite recurrent BC loss')
        (self.coefficient*loss).backward()
        norm=torch.nn.utils.clip_grad_norm_(self.parameters,self.model.max_grad_norm,error_if_nonfinite=True)
        self.optimizer.step();self.updates+=1
        return dict(updated=True,valid=count,nll=float(loss.detach()),gradient_norm=float(norm))


def recurrent_policy_kwargs():
    return dict(net_arch=[128,128],features_extractor_class=DangerTokenFeatures,
        features_extractor_kwargs=dict(special_slots=0,combat_state=True,current_only=True,
            width=64,heads=4,features_dim=128),lstm_hidden_size=256,n_lstm_layers=1,
        shared_lstm=False,enable_critic_lstm=True)
