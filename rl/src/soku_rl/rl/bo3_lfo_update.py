"""Independent, stateless card-Actor SGD; no native I/O or runner integration.

update_card_actor(policy, batch, *, learning_rate, max_grad_norm=1.) -> metrics

batch has exactly prefixes, labels, accepted, legal_masks, receipt. Each prefix
is [T,1547], starting at the true match start and ending AT its label, containing
every policy observation in order (not every native frame). No internal reset,
future observations, teacher keys/intents/logits, or truncated burn-in is allowed.
Executor fields299:303 and327:329 must already be zeroed at the observation-only
export boundary. Numeric arrays cannot prove provenance or prefix completeness.

labels:63=E,64=F,'not_E'=retain selected card,'not_F'=leave unused. Rejected rows
may use -1 and never become negatives. Negatives supervise complement probability,
not a guessed old action. receipt is exactly schema/provenance/supported_labels/
audited_negative_labels; schema='bo3_lfo_calibration_receipt_v1'. Provenance is a
nonempty external receipt identifier; only the producer can verify its evidence.

All frozen features and full-prefix actor LSTM are replayed under eval/no_grad.
Only action_net rows63:65 receive stateless SGD. Critic/shared features/residuals,
existing gradients, and PPO Adam state remain untouched. Caller must serialize
updates with PPO, use a rollout boundary, and checkpoint the resulting policy.
No old rollout may be trained after this changes the behavior policy. Legal masks
are intersected with the policy's existing executor mask, not native legality.
Metrics use this masked distribution, recomputed through the real policy before
and after. This bounded head-only update cannot teach new recurrent features.
"""
from collections.abc import Mapping
import math

import numpy as np
import torch
from torch.nn import functional as F

from .factual65_policy import CardFactualPolicy


LABELS = (63, 64, 'not_E', 'not_F')
FIELDS = {'prefixes', 'labels', 'accepted', 'legal_masks', 'receipt'}


def _flags(value, shape, name):
    x = np.asarray(value)
    if x.shape != shape or x.dtype.kind not in 'biuf' or not np.isin(x, (0, 1)).all():
        raise ValueError(f'{name}: binary {shape} required')
    return x.astype(bool)


def _samples(batch):
    if not isinstance(batch, Mapping) or set(batch) != FIELDS:
        raise ValueError('Exact batch allowlist required; no teacher future/keys/audit truth')
    receipt = batch['receipt']
    if (not isinstance(receipt, Mapping) or set(receipt) != {
            'schema', 'provenance', 'supported_labels', 'audited_negative_labels'}
            or receipt['schema'] != 'bo3_lfo_calibration_receipt_v1'
            or not isinstance(receipt['provenance'], str) or not receipt['provenance'].strip()):
        raise ValueError('External calibration receipt required')
    supported, audited = receipt['supported_labels'], receipt['audited_negative_labels']
    if (not isinstance(supported, (list, tuple)) or not isinstance(audited, (list, tuple))
            or any(x not in LABELS for x in supported)
            or any(x not in ('not_E', 'not_F') for x in audited)):
        raise ValueError('Explicit supported labels and audited negatives required')
    prefixes, labels = batch['prefixes'], batch['labels']
    n = len(prefixes)
    if not 1 <= n <= 256 or len(labels) != n:
        raise ValueError('One to256 aligned samples required')
    accepted = _flags(batch['accepted'], (n,), 'accepted')
    legal = _flags(batch['legal_masks'], (n, 65), 'legal_masks')
    result = []
    for i in np.flatnonzero(accepted):
        label = labels[i]
        if label not in LABELS or label not in supported:
            raise ValueError('Accepted label lacks calibration support')
        if label in ('not_E', 'not_F') and label not in audited:
            raise ValueError('Negative label lacks explicit audit support')
        x = np.asarray(prefixes[i])
        if (x.ndim != 2 or x.shape[1] != 1547 or not 1 <= len(x) <= 32768
                or x.dtype.kind not in 'biuf' or not np.isfinite(x).all()
                or (np.abs(x) > np.finfo(np.float32).max).any()):
            raise ValueError('Finite complete causal prefix[T,1547] required')
        if x[:, 299:303].any() or x[:, 327:329].any():
            raise ValueError('Teacher executor fields must be removed at export')
        result.append((x.astype(np.float32, copy=True), label, legal[i]))
    if not result:
        raise ValueError('No accepted labels; no fallback update')
    return result


def _replay(policy, samples):
    """Use the policy's actual distribution, capturing only its final head input."""
    device = policy.action_net.weight.device
    latents, logits, masks = [], [], []
    captured = []
    hook = policy.action_net.register_forward_pre_hook(
        lambda module, args: captured.append(args[0][-1:].detach()))
    try:
        with torch.no_grad():
            for prefix, label, legal in samples:
                states = tuple(torch.zeros(1, 1, 256, device=device) for _ in range(2))
                for offset in range(0, len(prefix), 256):
                    x = torch.as_tensor(prefix[offset:offset+256], device=device)
                    starts = torch.zeros(len(x), device=device)
                    if offset == 0:
                        starts[0] = 1
                    captured.clear()
                    distribution, states = policy.get_distribution(x, states, starts)
                mask = policy.action_masks(x[-1:])[0] & torch.as_tensor(legal, device=device)
                action = 63 if label in (63, 'not_E') else 64
                if not mask[action] or int(mask.sum()) < 2:
                    raise ValueError('Supervised card and an alternative must be legal')
                latents.append(captured[-1])
                logits.append(distribution.distribution.logits[-1:])
                masks.append(mask)
    finally:
        hook.remove()
    return torch.cat(latents), torch.cat(logits), torch.stack(masks)


def _objective(logits, masks, samples):
    logp = logits.masked_fill(~masks, -torch.inf).log_softmax(-1)
    values = []
    for i, (_, label, _) in enumerate(samples):
        action = 63 if label in (63, 'not_E') else 64
        if label in (63, 64):
            values.append(logp[i, action])
        else:
            other = masks[i].clone()
            other[action] = False
            values.append(torch.logsumexp(logp[i, other], dim=0))
    target_logp = torch.stack(values)
    return -target_logp.mean(), target_logp.exp()


def update_card_actor(policy, batch, *, learning_rate, max_grad_norm=1.):
    """One mean-NLL SGD step; returns finite real before/after metrics.

    probability metrics refer to E/F or its explicitly supervised complement.
    Rejected/unsupported data never supplies a fallback target. The external
    receipt's claims are validated structurally, not independently authenticated.
    """
    if type(policy) is not CardFactualPolicy:
        raise ValueError('Existing CardFactualPolicy1547/65 required')
    if (not math.isfinite(learning_rate) or not 0 < learning_rate <= .1
            or not math.isfinite(max_grad_norm) or max_grad_norm <= 0):
        raise ValueError('Finite learning_rate in(0,.1] and positive gradient cap required')
    samples = _samples(batch)
    modes = [(module, module.training) for module in policy.modules()]
    original = [p[63:65].detach().clone() for p in (policy.action_net.weight, policy.action_net.bias)]
    changed = False
    try:
        policy.eval()
        latent, base, masks = _replay(policy, samples)
        rows = [p.clone().requires_grad_() for p in original]
        delta = F.linear(latent, rows[0]-original[0], rows[1]-original[1])
        logits = torch.cat((base[:, :63], base[:, 63:]+delta), dim=1)
        loss, before = _objective(logits, masks, samples)
        if not torch.isfinite(loss):
            raise ValueError('Nonfinite NLL')
        gradients = torch.autograd.grad(loss, rows)
        norm = torch.sqrt(sum(g.square().sum() for g in gradients))
        if not torch.isfinite(norm) or norm <= 0:
            raise ValueError('Finite nonzero card gradient required')
        factor = min(1., max_grad_norm/float(norm))
        proposed = [p-learning_rate*factor*g for p, g in zip(original, gradients)]
        if not all(torch.isfinite(p).all() for p in proposed):
            raise ValueError('Nonfinite proposed card rows')
        update_norm = torch.sqrt(sum((p-o).square().sum() for p,o in zip(proposed, original)))
        if update_norm <= 0:
            raise ValueError('SGD step rounded to zero')
        with torch.no_grad():
            policy.action_net.weight[63:65].copy_(proposed[0])
            policy.action_net.bias[63:65].copy_(proposed[1])
        changed = True
        _, actual, actual_masks = _replay(policy, samples)
        after_loss, after = _objective(actual, actual_masks, samples)
        if not torch.isfinite(after_loss):
            raise ValueError('Nonfinite updated NLL')
        return dict(accepted_samples=len(samples), before_nll=float(loss.detach()),
                    after_nll=float(after_loss), before_probability=float(before.detach().mean()),
                    after_probability=float(after.mean()), gradient_norm=float(norm),
                    applied_gradient_norm=float(norm)*factor, update_norm=float(update_norm),
                    before_probabilities=before.detach().cpu().tolist(),
                    after_probabilities=after.cpu().tolist())
    except BaseException:
        if changed:
            with torch.no_grad():
                policy.action_net.weight[63:65].copy_(original[0])
                policy.action_net.bias[63:65].copy_(original[1])
        raise
    finally:
        for module, training in modes:
            module.training = training
