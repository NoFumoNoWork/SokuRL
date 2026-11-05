"""Explicit observation-only checkpoint expansion with a fresh PPO optimizer."""
import copy

import torch

from soku_rl.rl.combat_context import STATE_NAMES
from soku_rl.rl.danger_tokens import DangerTokenFeatures
from soku_rl.rl.frame_decisions import DurationRolloutBuffer


def migrate_combat_student(source, env):
    old_features = source.policy.features_extractor
    if (not isinstance(old_features, DangerTokenFeatures) or old_features.layout.combat_state
            or env.observation_space.shape != (source.observation_space.shape[0]+len(STATE_NAMES),)
            or source.action_space != env.action_space or source.action_space.n != 620):
        raise ValueError('explicit legacy danger-token to combat-context migration required')
    policy_kwargs = copy.deepcopy(source.policy_kwargs)
    policy_kwargs.setdefault('features_extractor_kwargs', {})['combat_state'] = True
    target = type(source)(source.policy_class, env, learning_rate=source.learning_rate,
        n_steps=source.n_steps, batch_size=source.batch_size, n_epochs=source.n_epochs,
        gamma=source.gamma, gae_lambda=source.gae_lambda, clip_range=source.clip_range,
        clip_range_vf=source.clip_range_vf, normalize_advantage=source.normalize_advantage,
        ent_coef=source.ent_coef, vf_coef=source.vf_coef, max_grad_norm=source.max_grad_norm,
        use_sde=source.use_sde, sde_sample_freq=source.sde_sample_freq,
        target_kl=source.target_kl, seed=source.seed, device=source.device,
        policy_kwargs=policy_kwargs, rollout_buffer_class=DurationRolloutBuffer)
    original = source.policy.state_dict()
    expanded = target.policy.state_dict()
    changed = []
    for name, value in original.items():
        if name not in expanded:
            raise ValueError('unmapped checkpoint parameter: '+name)
        if value.shape != expanded[name].shape:
            if (not name.endswith('.context.0.weight') or value.ndim != 2
                    or expanded[name].shape != (value.shape[0], value.shape[1]+len(STATE_NAMES))):
                raise ValueError('unexpected checkpoint parameter expansion: '+name)
            expanded[name].zero_()
            expanded[name][:, :value.shape[1]] = value
            changed.append(name)
        else:
            expanded[name] = value.clone()
    if set(original) != set(expanded) or not changed:
        raise ValueError('checkpoint parameter coverage mismatch')
    target.policy.load_state_dict(expanded, strict=True)
    target.num_timesteps, target._n_updates = source.num_timesteps, source._n_updates
    target.combat_migration = dict(
        source_width=source.observation_space.shape[0], target_width=env.observation_space.shape[0],
        new_features=list(STATE_NAMES), expanded_parameters=changed,
        initialization='old weights retained; new context columns zero',
        optimizer='fresh PPO optimizer; old moments intentionally not transferred',
        counters='historical counters retained, not new training')
    return target
