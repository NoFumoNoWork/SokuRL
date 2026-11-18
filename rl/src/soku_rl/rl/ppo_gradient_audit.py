"""Observe real PPO pre-clip gradients and actual Adam changes without a loss."""

from collections import defaultdict
from contextlib import contextmanager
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
