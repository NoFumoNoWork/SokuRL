"""Observe real PPO pre-clip gradients and actual Adam changes without a loss."""

from collections import defaultdict
from contextlib import contextmanager
import json
from unittest.mock import patch

import numpy as np
import torch


def group(name):
    if name.startswith('card.'):
        return 'card_' + ('lstm' if '.lstm.' in name else 'features' if '.features.' in name else 'head')
    if 'lstm_actor' in name:
        return 'ordinary_lstm'
    if 'features_extractor' in name:
        return 'ordinary_features'
    if 'lstm_critic' in name or 'value_net' in name:
        return 'critic'
    return 'ordinary_head'


@contextmanager
def audit_gradients(model):
    names = dict(model.policy.named_parameters())
    metrics = defaultdict(list)
    original = torch.nn.utils.clip_grad_norm_
    before = {}

    def clip(parameters, *args, **kwargs):
        parameters = list(parameters)
        if {id(p) for p in parameters} != {id(p) for p in names.values()}:
            return original(parameters, *args, **kwargs)
        sums, sizes = defaultdict(float), defaultdict(int)
        for name, parameter in names.items():
            if parameter.grad is not None:
                g = parameter.grad.detach()
                if not torch.isfinite(g).all():
                    raise RuntimeError(f'Nonfinite PPO gradient: {name}')
                sums[group(name)] += g.float().square().sum().item()
                sizes[group(name)] += g.numel()
        for key in sums:
            metrics[key + '_preclip_rms'].append((sums[key] / sizes[key]) ** .5)
        norm = original(parameters, *args, **kwargs)
        metrics['global_preclip_norm'].append(float(norm))
        return norm

    def pre(optimizer, args, kwargs):
        before.update({name: p.detach().clone() for name,p in names.items() if p.grad is not None})

    def post(optimizer, args, kwargs):
        sums, sizes = defaultdict(float), defaultdict(int)
        for name, old in before.items():
            delta = names[name].detach() - old
            if not torch.isfinite(delta).all():
                raise RuntimeError(f'Nonfinite PPO update: {name}')
            sums[group(name)] += delta.float().square().sum().item()
            sizes[group(name)] += delta.numel()
        for key in sums:
            metrics[key + '_update_rms'].append((sums[key] / sizes[key]) ** .5)
        before.clear()

    a = model.policy.optimizer.register_step_pre_hook(pre)
    b = model.policy.optimizer.register_step_post_hook(post)
    result = {}
    try:
        with patch('torch.nn.utils.clip_grad_norm_', clip):
            yield result
    finally:
        a.remove()
        b.remove()
        result.update({key: dict(n=len(values), mean=float(np.mean(values)),
                                median=float(np.median(values)), max=max(values))
                       for key,values in metrics.items()})


def direction_metrics(god, passive, delta):
    god_norm = float(torch.linalg.vector_norm(god))
    passive_norm = float(torch.linalg.vector_norm(passive))
    dot = float(torch.dot(god, passive))
    return dict(god_norm=god_norm, passive_norm=passive_norm,
                passive_over_god=passive_norm/god_norm if god_norm else None,
                cosine=dot/(god_norm*passive_norm) if god_norm and passive_norm else None,
                god_dot_adam_delta=float(torch.dot(god, delta)),
                passive_dot_adam_delta=float(torch.dot(passive, delta)))


class OpponentGradientAudit:
    """Measure role-attributed losses on the optimizer's recurrent minibatches."""

    roles = ('MarisaGod', 'MarisaPassive')

    def __init__(self, model, path, lane_roles):
        self.model = model
        self.path = path
        self.lane_roles = tuple(lane_roles)
        if len(lane_roles) != model.rollout_buffer.n_envs or set(lane_roles) - set(self.roles):
            raise ValueError('Opponent labels must describe the active rollout lanes')
        named = [(name, p) for name, p in model.policy.named_parameters() if p.requires_grad]
        self.params = [p for _, p in named]
        self.groups = {'all': list(range(len(named)))}
        for i, (name, _) in enumerate(named):
            self.groups.setdefault(group(name), []).append(i)
        self.rows = []

    def gradients(self, loss):
        return tuple(torch.zeros_like(p) if g is None else g.detach()
                     for p, g in zip(self.params, torch.autograd.grad(
                         loss, self.params, retain_graph=True, allow_unused=True), strict=True))

    def capture(self, data, actor, valid, advantages, ratio, clip, entropy, logp, prediction):
        d = self.model
        policy = -torch.minimum(advantages*ratio, advantages*ratio.clamp(1-clip,1+clip))
        ent = -entropy if entropy is not None else logp
        value = (data.returns-prediction).square()
        actor_count = actor.sum().clamp_min(1)
        value_count = valid.sum()
        by_role = {}
        self.policy_gradients = []
        self.full_gradients = []
        for index, role in enumerate(self.roles):
            actor_rows = actor & (self.minibatch_roles == index)
            value_rows = valid & (self.minibatch_roles == index)
            count = int(actor_rows.sum())
            policy_loss = policy[actor_rows].sum()/actor_count
            full = policy_loss + d.ent_coef*ent[actor_rows].sum()/actor_count
            full = full + d.vf_coef*value[value_rows].sum()/value_count
            by_role[role] = dict(decisions=int(value_rows.sum()), eligible=count,
                                 raw_adv_rms=float(data.advantages[actor_rows].square().mean().sqrt()) if count else None,
                                 normalized_adv_rms=float(advantages[actor_rows].square().mean().sqrt()) if count else None,
                                 clip_fraction=float(((ratio[actor_rows]-1).abs()>clip).float().mean()) if count else None,
                                 policy_loss=float(policy_loss.detach()))
            self.policy_gradients.append(self.gradients(policy_loss))
            self.full_gradients.append(self.gradients(full))
        self.row = dict(roles=by_role)

    def before_step(self):
        actual = torch.cat([(p.grad.detach() if p.grad is not None else torch.zeros_like(p)).flatten()
                            for p in self.params])
        split = torch.cat([(g+p).flatten() for g, p in zip(*self.full_gradients, strict=True)])
        error = torch.linalg.vector_norm(actual-split)/torch.linalg.vector_norm(actual).clamp_min(1e-10)
        self.row.update(preclip_norm=float(torch.linalg.vector_norm(actual)), relative_split_error=float(error))
        if not np.isfinite(float(error)) or error > 1e-4:
            raise RuntimeError(f'Per-opponent gradients did not reconstruct PPO gradient: {float(error):.3g}')
        self.before = [p.detach().clone() for p in self.params]

    def after_step(self):
        delta = [p.detach()-old for p, old in zip(self.params, self.before, strict=True)]
        by_loss = {}
        for kind, (god, passive) in [('policy', self.policy_gradients), ('full_loss', self.full_gradients)]:
            layers = {}
            for name, indices in self.groups.items():
                g,p,d = (torch.cat([vec[i].flatten() for i in indices]) for vec in (god,passive,delta))
                layers[name] = direction_metrics(g,p,d)
            by_loss[kind] = layers
        self.row.update(metrics=by_loss)
        self.rows.append(self.row)

    @contextmanager
    def observe(self):
        d = self.model
        buffer = d.rollout_buffer
        role_ids = np.broadcast_to([self.roles.index(role) for role in self.lane_roles],
                                   (buffer.buffer_size, buffer.n_envs)).copy()
        rewards = {}
        for index, role in enumerate(self.roles):
            selected = buffer.rewards[role_ids == index]
            rewards[role] = dict(count=int(selected.size), nonzero=int(np.count_nonzero(selected)),
                                 sum=float(selected.sum()), absolute_sum=float(np.abs(selected).sum()))
        flat_roles = buffer.swap_and_flatten(role_ids)
        get_samples = buffer._get_samples
        start_updates = d._n_updates
        def labeled_samples(batch_indices, env_change, env=None):
            data = get_samples(batch_indices, env_change, env)
            self.minibatch_roles = buffer.pad_and_flatten(flat_roles[batch_indices])
            return data
        with (patch.object(buffer, '_get_samples', labeled_samples),
              patch.object(d, 'opponent_gradient_audit', self, create=True)):
            yield
        if not self.rows:
            raise RuntimeError('No optimizer minibatches were seen by the opponent audit')
        record = dict(schema='bbbc_opponent_gradient_audit_v1', transitions=d.num_timesteps,
                      before_updates=start_updates, after_updates=d._n_updates,
                      lane_roles=self.lane_roles, epoch=0, rewards=rewards, mini_batches=self.rows)
        with self.path.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(record, allow_nan=False)+'\n')
