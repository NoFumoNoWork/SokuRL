"""Training-only physical targets for the existing raw factual1547 observation.

No native reads, ID-derived labels, input corruption, policy inputs, PPO rewards,
returns or advantages are changed here. Future *observed own commands* condition
only the auxiliary predictor; they are not counterfactual plans or HIT labels.
HP differences include weather, healing and other non-contact changes.

Layout (danger_contract.NUMERIC/FIGHTER_WIDTH, danger_tokens.DangerBuilder):
own fighter starts at 8, enemy at 150; the three 16x24 object-coverage maps occupy
329:1481. They do not contain fighter melee hitboxes. Factual history is untouched.
The maps' three projection channels are retained at each future decision, rather
than being confused with the two auxiliary decision horizons (1, 3).
"""
from __future__ import annotations

import numpy as np
import torch
from torch.nn import functional as F

from .danger_contract import FIGHTER_WIDTH, NUMERIC


HORIZONS = (1, 3)
TARGET_WIDTH = 82
GROUPS = {
    "geometry": slice(0, 6),
    "hp": slice(6, 8),
    "spirit": slice(8, 10),
    "danger": slice(10, 82),
}
_OWN = 8
_ENEMY = _OWN + FIGHTER_WIDTH
_XY = (_OWN, _OWN + 1, _ENEMY, _ENEMY + 1)
_HP = (_OWN + NUMERIC.index("hp"), _ENEMY + NUMERIC.index("hp"))
_SPIRIT = (_OWN + NUMERIC.index("rei"), _ENEMY + NUMERIC.index("rei"))
_MAP = slice(329, 1481)


def _numeric(value, name):
    value = np.asarray(value)
    if value.dtype.kind not in "iuf" or not np.isfinite(value).all():
        raise ValueError(f"{name} must contain finite real numbers")
    return value


def _integers(value, name, shape, minimum, maximum):
    value = _numeric(value, name)
    if value.shape != shape:
        raise ValueError(f"{name} must have shape {shape}")
    if value.size and (value.min().item() < minimum or value.max().item() > maximum
                       or np.any(value != np.floor(value))):
        raise ValueError(f"{name} must contain integers in [{minimum}, {maximum}]")
    return value.astype(np.int64)


def _observations(observations):
    obs = _numeric(observations, "observations")
    if obs.ndim != 3 or obs.shape[-1] != 1547:
        raise ValueError("observations must have shape [T,N,1547]")
    maps = obs[..., _MAP]
    if np.any((maps < 0) | (maps > 1)):
        raise ValueError("raw danger occupancy must be in [0,1]")
    return obs


def _pool_maps(obs):
    # [channel, coarse row, cell row, coarse column, cell column].
    # Each of the 72 values is an arithmetic mean of a fixed 4x4 cell.
    shape = obs.shape[:-1]
    maps = obs[..., _MAP].reshape(*shape, 3, 4, 4, 6, 4)
    return maps.mean(axis=(-3, -1), dtype=np.float64).reshape(*shape, 72)


def build_targets(observations, actions, episode_starts, durations):
    """Return exactly five arrays, in chronological [time, environment] order.

    Inputs: observations [T,N,1547] (raw, not VecNormalize-transformed), actions
    [T,N,1] (integral Action63 commands 0..62), episode_starts [T,N] (bool or
    binary), durations [T,N] (positive integral native frames). Integral float
    actions/durations are accepted; durations need not equal 4 or be multiples
    of 4. Duration[t] and action[t] describe the transition obs[t] -> obs[t+1].

    Outputs:
      ground_targets / ground_valid: float32 [T,N,2,82], validity is binary.
      ground_actions / ground_durations: int64 [T,N,2,3].
      ground_prefix: float32 [T,N,2,3], binary. All padding is zero, including
        actions (safe for Embedding(63,...)); the prefix mask identifies padding.

    Target order: own dx,dy, enemy dx,dy, final enemy-minus-own x,y (all /1280);
    own/enemy HP delta (/10000); own/enemy spirit delta (/1000); future pooled
    maps (channel-major, row-major). Deltas compare obs[t+h] with obs[t].
    Prefixes are actions/durations[t:t+h], NOT [t+1:t+h+1]. Actual horizon
    native frames = ground_durations.sum(-1), never an assumed h*4.

    A horizon is valid only if t+h<T and no episode start occurs in (t,t+h].
    A start at t is allowed. No terminal successor is supplied by this API:
    terminal-crossing and buffer-tail windows are discarded in full, even when
    a terminal transition would have useful HP changes. Invalid windows have
    zero targets, validity and prefixes. Finite spirit outside [0,1000] at
    either endpoint masks only that fighter's spirit delta; it is never cast
    from unsigned to signed or silently clamped. Intermediate spirit is not
    needed for an endpoint delta. Non-finite input is rejected. Inputs unchanged.
    """
    obs = _observations(observations)
    t_count, n_envs = obs.shape[:2]
    shape = (t_count, n_envs)
    actions = _integers(actions, "actions", (*shape, 1), 0, 62)[..., 0]
    durations = _integers(durations, "durations", shape, 1,
                          np.iinfo(np.int64).max // max(HORIZONS))
    starts = np.asarray(episode_starts)
    if starts.dtype.kind == "b":
        starts = starts.astype(np.int64)
    starts = _integers(starts, "episode_starts", shape, 0, 1).astype(bool)

    targets = np.zeros((*shape, 2, TARGET_WIDTH), np.float32)
    valid = np.zeros_like(targets)
    commands = np.zeros((*shape, 2, 3), np.int64)
    frames = np.zeros_like(commands)
    prefix = np.zeros(commands.shape, np.float32)
    xy = obs[..., list(_XY)].astype(np.float64)
    hp = obs[..., list(_HP)].astype(np.float64)
    spirit = obs[..., list(_SPIRIT)].astype(np.float64)
    spirit_ok = (spirit >= 0) & (spirit <= 1000)
    pooled = _pool_maps(obs)

    for hi, horizon in enumerate(HORIZONS):
        length = t_count - horizon
        if length <= 0:
            continue
        complete = np.ones((length, n_envs), bool)
        for step in range(1, horizon + 1):
            complete &= ~starts[step:step + length]
        now, future = slice(0, length), slice(horizon, t_count)
        values = np.concatenate((
            (xy[future] - xy[now]) / 1280.,
            (xy[future, :, 2:] - xy[future, :, :2]) / 1280.,
            (hp[future] - hp[now]) / 10000.,
            (spirit[future] - spirit[now]) / 1000.,
            pooled[future],
        ), axis=-1)
        component_ok = np.broadcast_to(complete[..., None], values.shape).copy()
        component_ok[..., 8:10] &= spirit_ok[now] & spirit_ok[future]
        values = np.where(component_ok, values, 0.)
        if not np.isfinite(values).all() or np.any(np.abs(values) > np.finfo(np.float32).max):
            raise ValueError("normalized targets must be finite float32 values")
        targets[:length, :, hi] = values
        valid[:length, :, hi] = component_ok
        for step in range(horizon):
            commands[:length, :, hi, step] = np.where(complete, actions[step:step + length], 0)
            frames[:length, :, hi, step] = np.where(complete, durations[step:step + length], 0)
            prefix[:length, :, hi, step] = complete

    return dict(ground_targets=targets, ground_valid=valid, ground_actions=commands,
                ground_durations=frames, ground_prefix=prefix)


def physical_loss(pred, target, valid):
    """Masked group-mean smooth-L1 (Huber beta=1) for a JOINT PPO update.

    pred/target/valid must have matching [...,2,82] shapes with at least one
    batch dimension; pred is a floating Torch Tensor. Targets and binary masks
    may be NumPy arrays or Tensors and are detached. For each of geometry, hp,
    spirit, danger, average over its valid elements across batches AND horizons;
    the loss is the arithmetic mean of those four group losses. A group with
    no valid elements contributes differentiable zero. No map-count weighting,
    HP balancing, PPG step, teacher KL or modification of PPO targets occurs.

    Return (scalar loss, {geometry,hp,spirit,danger: detached scalar Tensors}).
    Masked values may be non-finite, but valid predictions/targets must be finite.
    """
    if not isinstance(pred, torch.Tensor) or not pred.is_floating_point():
        raise ValueError("pred must be a floating Torch Tensor")
    target = torch.as_tensor(target, device=pred.device, dtype=pred.dtype).detach()
    valid = torch.as_tensor(valid, device=pred.device).detach()
    if pred.ndim < 3 or pred.shape[-2:] != (2, TARGET_WIDTH) or target.shape != pred.shape or valid.shape != pred.shape:
        raise ValueError("pred, target and valid must have matching [...,2,82] shapes")
    if not torch.all((valid == 0) | (valid == 1)):
        raise ValueError("valid must contain binary flags")
    mask = valid.bool()
    if not torch.isfinite(pred[mask]).all() or not torch.isfinite(target[mask]).all():
        raise ValueError("valid predictions and targets must be finite")
    safe_pred = torch.where(mask, pred, 0.)
    safe_target = torch.where(mask, target, 0.)
    element = F.smooth_l1_loss(safe_pred, safe_target, reduction="none", beta=1.)
    groups = {name: element[..., indices].sum() / mask[..., indices].sum().clamp_min(1)
              for name, indices in GROUPS.items()}
    return torch.stack(list(groups.values())).mean(), {k: v.detach() for k, v in groups.items()}


def target_statistics(observations, batch, *, reference_mean=None):
    """Offline/held-out diagnostics, separate from the five-array buffer API.

    Returns component count/mean/population variance [2,82] and per-group,
    per-horizon counts and MSE baselines [2]. Zero predicts all zeros. Static
    predicts zero deltas, current enemy-minus-own position and current pooled
    maps. Optional reference_mean [2,82] must be fitted on TRAIN data, not this
    held-out batch; its MSE is reported separately. The reported held-out mean
    is descriptive, not an independently fitted baseline. Empty cells/groups
    have zero statistics and count=0 (not evidence of perfect prediction).
    This function does not perform a dataset split or claim policy improvement.
    """
    obs = _observations(observations)
    shape = (*obs.shape[:2], 2, TARGET_WIDTH)
    targets = _numeric(batch["ground_targets"], "ground_targets").astype(np.float64)
    mask = _numeric(batch["ground_valid"], "ground_valid")
    if targets.shape != shape or mask.shape != shape or np.any((mask != 0) & (mask != 1)):
        raise ValueError("batch targets/valid must match observations and binary validity")
    mask = mask.astype(bool)
    count = mask.sum(axis=(0, 1))
    denominator = np.maximum(count, 1)
    mean = np.where(mask, targets, 0.).sum(axis=(0, 1)) / denominator
    variance = np.where(mask, (targets - mean) ** 2, 0.).sum(axis=(0, 1)) / denominator
    static = np.zeros(shape, np.float64)
    xy = obs[..., list(_XY)].astype(np.float64)
    static[..., 4:6] = ((xy[..., 2:] - xy[..., :2]) / 1280.)[..., None, :]
    static[..., 10:] = _pool_maps(obs)[..., None, :]
    baselines = {"zero": np.zeros((2, TARGET_WIDTH)), "static": static}
    if reference_mean is not None:
        reference_mean = _numeric(reference_mean, "reference_mean")
        if reference_mean.shape != (2, TARGET_WIDTH):
            raise ValueError("reference_mean must have shape [2,82]")
        baselines["train_mean"] = reference_mean
    groups = {}
    for name, indices in GROUPS.items():
        active = mask[..., indices]
        group_count = active.sum(axis=(0, 1, 3))
        group = {"count": group_count}
        for label, baseline in baselines.items():
            error = (targets[..., indices] - baseline[..., indices]) ** 2
            group[label + "_mse"] = np.where(active, error, 0.).sum(axis=(0, 1, 3)) / np.maximum(group_count, 1)
        groups[name] = group
    return dict(count=count, mean=mean, variance=variance, groups=groups)
