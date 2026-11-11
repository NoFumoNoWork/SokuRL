"""Frozen causal-history sensitivity and exact Transformer attention diagnostics.

Interventions measure dependence, not teacher correctness or proof of overfit.
No updates, teacher queries, new native fields, or recurrent-state shortcuts.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from analyze_pressure_retention import contexts, groups
from soku_rl.rl.danger_contract import FIGHTER_WIDTH, NUMERIC
from soku_rl.rl.factual_history_ppo import FactualHistoryPPO
from soku_rl.rl.recurrent_action63 import causal_actor_distribution

MAP_START, MAP_END = 329, 1481
ENEMY_ID = 8 + FIGHTER_WIDTH + len(NUMERIC) + 1
HISTORY_ENEMY_IDS = np.arange(1488, 1541, 10)
VARIANTS = ('danger_zero', 'danger_mirror', 'danger_lag24',
            'enemy_id_zero', 'enemy_id_history_zero', 'both_zero')


def intervene(observations, variant):
    result = observations.copy()
    if variant in ('danger_zero', 'both_zero'):
        result[:, MAP_START:MAP_END] = 0
    elif variant == 'danger_mirror':
        result[:, MAP_START:MAP_END] = observations[:, MAP_START:MAP_END].reshape(-1, 3, 16, 24)[:, :, :, ::-1].reshape(-1, 1152)
    elif variant == 'danger_lag24':
        frames = observations[:, 8+2*FIGHTER_WIDTH]
        source = np.maximum(np.searchsorted(frames, frames-24, side='right')-1, 0)
        result[:, MAP_START:MAP_END] = observations[source, MAP_START:MAP_END]
    if variant in ('enemy_id_zero', 'enemy_id_history_zero', 'both_zero'):
        result[:, ENEMY_ID] = 0
    if variant in ('enemy_id_history_zero', 'both_zero'):
        result[:, HISTORY_ENEMY_IDS] = 0
    if variant not in VARIANTS:
        raise ValueError('Explicit intervention required')
    return result


def attention_forward(spatial, tokens, mask):
    """Reconstruct eval-mode norm-first encoder; retain unaveraged heads."""
    if spatial.training:
        raise ValueError('Frozen eval mode required')
    x = tokens
    weights = []
    for layer in spatial.layers:
        if not layer.norm_first or layer.dropout.p != 0:
            raise ValueError('Unexpected encoder contract')
        normalized = layer.norm1(x)
        attended, w = layer.self_attn(normalized, normalized, normalized,
                                     key_padding_mask=mask, need_weights=True,
                                     average_attn_weights=False)
        x = x + layer.dropout1(attended)
        normalized = layer.norm2(x)
        x = x + layer.dropout2(layer.linear2(layer.dropout(layer.activation(layer.linear1(normalized)))))
        weights.append(w)
    return spatial.norm(x) if spatial.norm is not None else x, torch.stack(weights, dim=1)


def distributions(policy, observations, starts):
    state = tuple(torch.zeros(1, 1, 256) for _ in range(2))
    pieces = []
    with torch.no_grad():
        for at in range(0, len(observations), 128):
            d, state = causal_actor_distribution(policy, torch.from_numpy(observations[at:at+128]),
                state, torch.from_numpy(starts[at:at+128].astype(np.float32)))
            pieces.append(d.distribution.probs.numpy())
    return np.concatenate(pieces)


def statistics(base, changed, mask):
    if not mask.any():
        return None
    p, q = base[mask], changed[mask]
    kl = np.sum(p * (np.log(np.maximum(p, 1e-30))-np.log(np.maximum(q, 1e-30))), axis=1)
    tv = np.abs(p-q).sum(1)/2
    return dict(samples=int(mask.sum()), top1_change=float(np.mean(p.argmax(1) != q.argmax(1))),
                mean_kl=float(kl.mean()), mean_tv=float(tv.mean()), p95_tv=float(np.quantile(tv, .95)))


def audit(args):
    if args.output.exists():
        raise ValueError('Fresh output required')
    args.output.mkdir(parents=True)
    torch.set_num_threads(1)
    if getattr(args, 'loader', 'factual') == 'grounded':
        from soku_rl.rl.grounded_ppo import GroundedPPO
        loader = GroundedPPO
    else:
        loader = FactualHistoryPPO
    model = loader.load(args.checkpoint, device='cpu')
    model.policy.set_training_mode(False)
    policy = model.policy
    feature = policy.features_extractor
    if feature.layout.context_width != MAP_START or feature.layout.special_slots != 0 or feature.patch_count != 24:
        raise ValueError('Unexpected token layout')
    checkpoint_hash = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    records = []
    captured = []
    parity_errors = []

    def capture(module, inputs, kwargs, output):
        exact, weights = attention_forward(module, inputs[0], kwargs.get('src_key_padding_mask'))
        error = float((exact-output).abs().max())
        if error > 2e-5:
            raise AssertionError(f'Attention reconstruction changes encoder output: {error}')
        parity_errors.append(error)
        captured.append(weights[:, :, :, 0, :].cpu().numpy())

    report = dict(status='RUNNING', checkpoint=str(args.checkpoint), checkpoint_sha256=checkpoint_hash,
                  started=time.time(), training_updates=0, records=records,
                  token_order=['context', 'self_fighter', 'enemy_fighter', '24 row-major danger patches'],
                  limitations=['Attention mass is not causal influence;24/27 tokens are danger patches.',
                               'All interventions are diagnostic and may create input distribution shift.',
                               'Zero enemy ID retains coarse action-derived hints, animation stages and geometry.',
                               'No teacher labels; no accuracy or optimality claim.'])
    def save():
        (args.output/'report.json').write_text(json.dumps(report, indent=2), encoding='utf8')
    save()
    for folder in args.context:
        folder_key = folder.parent.name
        for game, terminal, data, events in contexts(folder):
            obs = data['obs'].astype(np.float32)
            starts = data['episode_starts']
            assert starts[0] and not starts[1:].any(), 'Whole uninterrupted match required'
            captured.clear()
            handle = feature.spatial.register_forward_hook(capture, with_kwargs=True)
            try:
                base = distributions(policy, obs, starts)
            finally:
                handle.remove()
            attention = np.concatenate(captured)
            same = np.array_equal(base.argmax(1), data['actions'])
            if not same:
                raise AssertionError('Frozen checkpoint must reproduce all recorded actions')
            masks = groups(obs)
            risk = obs[:, MAP_START:MAP_END].reshape(-1, 3, 16, 24)
            nonzero = risk.max((1, 2, 3)) > 0
            masks.update(danger_present=nonzero & masks['autonomous'],
                         danger_empty=~nonzero & masks['autonomous'])
            frames = obs[:, 8+2*FIGHTER_WIDTH]
            incoming = np.array([e['frame'] for e in events if e.get('defender_seat') == terminal['seat']
                                 and e.get('hit_or_block') == 'HIT'])
            hit_soon = np.zeros(len(obs), bool)
            for frame in incoming:
                hit_soon |= (frames < frame) & (frames >= frame-12)
            masks['before_received_hit12F'] = hit_soon & masks['autonomous']
            row = dict(source=str(folder), game=game, terminal=terminal,
                       samples=len(obs), original_actions_reproduced=True,
                       danger_present_fraction=float(nonzero.mean()),
                       danger_empty_before_hit_fraction=float((~nonzero[hit_soon]).mean()) if hit_soon.any() else None,
                       attention={}, interventions={})
            for name, mask in masks.items():
                if not mask.any(): continue
                a = attention[mask]
                row['attention'][name] = dict(samples=int(mask.sum()),
                    mean_cls_to_token=a.mean(0).tolist(),
                    mean_normalized_entropy=(-(a*np.log(np.maximum(a, 1e-30))).sum(-1)/np.log(27)).mean(0).tolist(),
                    danger_group_mass=a[:, :, :, 3:].sum(-1).mean(0).tolist(),
                    danger_per_token_density=a[:, :, :, 3:].mean(-1).mean(0).tolist())
            arrays = dict(base=base, attention=attention, frame=frames, actions=data['actions'],
                          nonzero=nonzero, autonomous=masks['autonomous'])
            for variant in VARIANTS:
                q = distributions(policy, intervene(obs, variant), starts)
                row['interventions'][variant] = {name: statistics(base, q, mask) for name, mask in masks.items() if mask.any()}
                arrays[variant] = q
            np.savez_compressed(args.output/f'{folder_key}-{game}.npz', **arrays)
            records.append(row)
            report['maximum_attention_output_error'] = max(parity_errors)
            save()
    if hashlib.sha256(args.checkpoint.read_bytes()).hexdigest() != checkpoint_hash:
        raise AssertionError('Protected checkpoint changed')
    report.update(status='PASS_FROZEN_CAUSAL_DIAGNOSTICS', finished=time.time())
    save()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--loader', choices=('factual', 'grounded'), default='factual')
    parser.add_argument('--context', type=Path, nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    audit(parser.parse_args())
