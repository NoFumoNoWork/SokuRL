"""ID-preserving physical prediction alongside the existing recurrent PPO.

Future observations/actions are supervised targets/conditioning for a training-
only head. They never enter policy inference, masks, rewards, GAE or the Critic.
The original action/state/history channels remain available without corruption.
"""
from collections import namedtuple
from copy import deepcopy

import numpy as np
import torch
from torch import nn
from sb3_contrib import RecurrentPPO

from .factual_history_ppo import FactualHistoryPolicy, FactualHistoryPPO
from .response_window_ppo import ResponseBuffer, ResponsePPO, Samples

CONTRACT = 'id_preserving_physical_prediction_v1'
EXTRAS = ('ground_targets', 'ground_valid', 'ground_actions', 'ground_durations', 'ground_prefix')
GroundSamples = namedtuple('GroundSamples', Samples._fields + EXTRAS)


class PhysicalHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.commands = nn.Embedding(63, 16)
        # Actor recurrent/history128 + current-state64, three actual commands,
        # their measured durations and valid-prefix bits. No future observation.
        self.network = nn.Sequential(nn.Linear(192 + 48 + 6, 128), nn.GELU(), nn.Linear(128, 82))

    def forward(self, latent, commands, durations, prefix):
        emb = self.commands(commands.long()) * prefix[..., None]
        features = torch.cat((latent[:, None, :].expand(-1, 2, -1), emb.flatten(-2),
                              durations / 12., prefix), dim=-1)
        return self.network(features)


class GroundedPolicy(FactualHistoryPolicy):
    def __init__(self, observation_space, action_space, lr_schedule, **kwargs):
        super().__init__(observation_space, action_space, lr_schedule, **kwargs)
        self.physical_head = PhysicalHead()
        self.optimizer.add_param_group(dict(params=self.physical_head.parameters(),
                                            group_name='physical_prediction', lr=lr_schedule(1)))
        self._physical_latent = None

    def _latents(self, obs, states, starts):
        pi, vf, following = super()._latents(obs, states, starts)
        if self.training:
            branch = self.state_branch
            # The same existing branch representation, before its action head.
            hidden = branch.hidden_norm(branch.network[:-1](branch.inputs(obs[:, :1481])))
            if hidden.shape[-1] != 64:
                raise ValueError('Existing current-state hidden width changed')
            self._physical_latent = torch.cat((pi, hidden), dim=-1)
        return pi, vf, following


class GroundedBuffer(ResponseBuffer):
    def reset(self):
        super().reset()
        self.grounding = None
        self.grounding_flat = None

    def get(self, batch_size=None):
        if self.grounding is None:
            raise RuntimeError('Physical targets must be built before PPO flattening')
        if self.grounding_flat is None:
            self.grounding_flat = {k: self.swap_and_flatten(v) for k, v in self.grounding.items()}
        yield from super().get(batch_size)

    def _get_samples(self, batch_inds, env_change, env=None):
        data = super()._get_samples(batch_inds, env_change, env)
        values = []
        for key in EXTRAS:
            v = self.grounding_flat[key][batch_inds]
            values.append(self.pad(v).reshape((-1,) + v.shape[1:]))
        return GroundSamples(*data, *values)


class GroundedPPO(RecurrentPPO):
    """Explicit checkpoint class; never silently load it as ordinary factual PPO."""
    def __init__(self, *args, grounding_coefficient=.1, grounding_gradient_ratio=.25,
                 critic_gae_lambda=None, **kwargs):
        self.grounding_coefficient = grounding_coefficient
        self.grounding_gradient_ratio = grounding_gradient_ratio
        self.critic_gae_lambda = critic_gae_lambda
        self.grounding_contract = CONTRACT
        super().__init__(*args, **kwargs)

    def _setup_model(self):
        super()._setup_model()
        if type(self.policy) is not GroundedPolicy or self.gamma != 1:
            raise ValueError('Explicit grounded1547 policy and inherited gamma1 required')
        if not (0 < self.grounding_coefficient <= 1 and 0 < self.grounding_gradient_ratio <= 1):
            raise ValueError('Bounded positive physical loss and gradient budget required')
        self.rollout_buffer = GroundedBuffer(self.n_steps, self.observation_space, self.action_space,
            (self.n_steps, 1, self.n_envs, 256), self.device,
            gamma=self.gamma, gae_lambda=self.gae_lambda, n_envs=self.n_envs)
        if self.critic_gae_lambda is not None:
            self.rollout_buffer.critic_gae_lambda = self.critic_gae_lambda

    @classmethod
    def from_factual(cls, path, env=None, seed=20261111):
        """Copy every old tensor/Adam state/counter; add only a training-only head."""
        base = FactualHistoryPPO.load(path, env=env, device='cpu', force_reset=True)
        old_state = deepcopy(base.policy.state_dict())
        old_adam = deepcopy(base.policy.optimizer.state_dict())
        model = cls(GroundedPolicy, base.get_env(), _init_setup_model=False)
        model.__dict__.update(base.__dict__)
        model.policy_class = GroundedPolicy
        model.grounding_coefficient = .1
        model.grounding_gradient_ratio = .25
        model.grounding_contract = CONTRACT
        # Auxiliary initialization must not perturb the caller's action RNG.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            model._setup_model()
        incompatible = model.policy.load_state_dict(old_state, strict=False)
        if incompatible.unexpected_keys or any(not k.startswith('physical_head.') for k in incompatible.missing_keys):
            raise RuntimeError('Only the new physical head may be absent in the parent')
        fresh = model.policy.optimizer.state_dict()
        if len(fresh['param_groups']) != len(old_adam['param_groups']) + 1:
            raise RuntimeError('Unexpected optimizer groups')
        for old, new in zip(old_adam['param_groups'], fresh['param_groups']):
            if old['params'] != new['params']:
                raise RuntimeError('Parent optimizer parameter ordering changed')
        fresh['state'] = old_adam['state']
        fresh['param_groups'][:-1] = old_adam['param_groups']
        model.policy.optimizer.load_state_dict(fresh)
        for name, value in old_state.items():
            if not torch.equal(value, model.policy.state_dict()[name]):
                raise RuntimeError('Parent policy tensor changed during conversion')
        model.num_timesteps = base.num_timesteps
        model._n_updates = base._n_updates
        return model

    def representation_loss(self, data, *, actor_objective):
        from .grounding_targets import physical_loss
        latent = self.policy._physical_latent
        if latent is None or len(latent) != len(data.observations):
            raise RuntimeError('Auxiliary latent must be from this exact recurrent minibatch')
        prediction = self.policy.physical_head(latent, data.ground_actions,
                                              data.ground_durations, data.ground_prefix)
        valid = data.ground_valid * (data.mask > 1e-8)[:, None, None]
        raw, groups = physical_loss(prediction, data.ground_targets, valid)
        weighted = self.grounding_coefficient * raw
        shared = [p for n, p in self.policy.named_parameters()
                  if p.requires_grad and not n.startswith(('physical_head.', 'lstm_critic.',
                       'value_net.', 'mlp_extractor.value_net.'))]
        pg = torch.autograd.grad(actor_objective, shared, retain_graph=True, allow_unused=True)
        ag = torch.autograd.grad(weighted, shared, retain_graph=True, allow_unused=True)
        pn = torch.sqrt(sum((g.square().sum() for g in pg if g is not None), weighted.new_zeros(())))
        an = torch.sqrt(sum((g.square().sum() for g in ag if g is not None), weighted.new_zeros(())))
        # Actor-objective gradient only: Critic loss must not inflate the budget.
        # This caps raw gradients, not Adam's transformed step or policy KL.
        # No round/frame decay. The combined loss uses the existing Adam update.
        cap = torch.clamp(self.grounding_gradient_ratio * pn.detach() / an.detach().clamp_min(1e-12), max=1.)
        dot = sum(((a*b).sum() for a,b in zip(pg,ag) if a is not None and b is not None), weighted.new_zeros(()))
        self._ground_metrics.append(dict(loss=float(raw.detach()), ppo_grad=float(pn.detach()),
            auxiliary_grad=float(an.detach()), scale=float(cap),
            cosine=float((dot.detach()/(pn.detach()*an.detach()).clamp_min(1e-12))),
            **{k:float(v.detach()) for k,v in groups.items()}))
        return weighted * cap

    def train(self):
        from .grounding_targets import build_targets
        b = self.rollout_buffer
        if not b.full or b.generator_ready:
            raise RuntimeError('New full chronological rollout required')
        b.grounding = build_targets(b.observations, b.actions, b.episode_starts, b.durations)
        modules = dict(encoder=self.policy.features_extractor, actor_lstm=self.policy.lstm_actor,
                       actor_head=self.policy.action_net, current_state=self.policy.state_branch,
                       history=self.policy.history_encoder, critic_lstm=self.policy.lstm_critic,
                       critic_head=self.policy.value_net)
        before = {key: [p.detach().clone() for p in module.parameters()] for key,module in modules.items()}
        self._ground_metrics = []
        ResponsePPO.train(self)
        changes = {}
        for key, module in modules.items():
            squared = sum(float((p.detach()-old).square().sum()) for p,old in zip(module.parameters(),before[key]))
            count = sum(p.numel() for p in module.parameters())
            changes[key+'_delta_rms'] = (squared/count)**.5
            self.logger.record('train/grounding_'+key+'_delta_rms', changes[key+'_delta_rms'])
        for key in self._ground_metrics[0] if self._ground_metrics else ():
            self.logger.record('train/grounding_'+key, float(np.mean([r[key] for r in self._ground_metrics])))
        self.logger.record('train/grounding_valid_fraction', float(b.grounding['ground_valid'].mean()))
        self.policy._physical_latent = None
        self.grounding_last = dict(minibatches=len(self._ground_metrics),
            **changes, **{k:float(np.mean([r[k] for r in self._ground_metrics])) for k in self._ground_metrics[0]}) if self._ground_metrics else {}
        self._ground_metrics = []
