"""Fit and verify a reversible attention-free migration of factual PPO5000."""

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import time

import gymnasium as gym
import numpy as np
import torch
from sb3_contrib.common.recurrent.type_aliases import RNNStates

from soku_rl.rl.event_dataset import sha256
from soku_rl.rl.factual_history_ppo import FactualHistoryPPO
from soku_rl.rl.factual_no_attention import NoAttentionFeatures, NoAttentionPolicy, NoAttentionPPO, SpatialPool, transfer
from soku_rl.rl.source_stream import atomic_json


def records(rows):
    for row in rows:
        for seat in range(2):
            name = f'teacher-seat{seat}.npz'
            path = Path(row['source'])/name
            if sha256(path) != row['source_hashes'][name]:
                raise ValueError(f'Changed archived observation {path}')
            with np.load(path, allow_pickle=False) as source:
                yield row['seed'], seat, source['observations']


@torch.no_grad()
def fit(policy, training):
    xs, ys = [], []
    rng = np.random.default_rng(20261117)
    pool = SpatialPool(64)

    def capture(_, args, value):
        xs.append(pool.inputs(args[0]).double())
        ys.append(value[:, 0].double())

    with policy.features_extractor.spatial.register_forward_hook(capture):
        for _, _, obs in records(training):
            sample = torch.from_numpy(obs[rng.choice(len(obs), min(256, len(obs)), replace=False)])
            policy.extract_features(sample)
    x, y = torch.cat(xs), torch.cat(ys)
    mean = x.mean(dim=0)
    scale = x.std(dim=0).clamp_min(.01)
    centered = (x-mean) / scale
    covariance = centered.T @ centered / len(x)
    weights = torch.linalg.solve(covariance + .002*torch.eye(x.shape[1], dtype=x.dtype),
                                 centered.T @ (y-y.mean(dim=0))/len(x)) / scale[:, None]
    offset = y.mean(dim=0) - mean @ weights
    pool.output.weight.copy_(weights.T)
    pool.output.bias.copy_(offset)
    return pool, dict(observations=len(x), rms=float((x @ weights + offset - y).square().mean().sqrt()))


def initialize(source, pool):
    env = gym.Env()
    env.observation_space, env.action_space = source.observation_space, source.action_space
    keys = ('learning_rate', 'n_steps', 'batch_size', 'n_epochs', 'gamma', 'gae_lambda', 'clip_range',
            'clip_range_vf', 'normalize_advantage', 'ent_coef', 'vf_coef', 'max_grad_norm', 'target_kl',
            'critic_gae_lambda', 'seed')
    settings = {k: getattr(source, k) for k in keys}
    policy_kwargs = dict(source.policy_kwargs, features_extractor_class=NoAttentionFeatures)
    target = NoAttentionPPO(NoAttentionPolicy, env, device='cpu', policy_kwargs=policy_kwargs, **settings)
    return target, transfer(source, target, pool)


def evaluate(policy, obs):
    zero = tuple(torch.zeros(policy.lstm_hidden_state_shape) for _ in range(2))
    states = RNNStates(zero, zero)
    probabilities, values = [], []
    start = time.perf_counter()
    for left in range(0, len(obs), 128):
        x = torch.from_numpy(obs[left:left+128])
        starts = x.new_zeros(len(x))
        starts[0] = left == 0
        pi, vf, states = policy._latents(x, states, starts)
        probabilities.append(policy._distribution(x, pi).distribution.probs)
        values.append(policy.value_net(vf))
    return torch.cat(probabilities), torch.cat(values), time.perf_counter()-start


def categories(folder, seed, seat):
    with gzip.open(folder/str(seed)/'events.json.gz', 'rt', encoding='utf-8') as stream:
        evidence = json.load(stream)
    roots = {root for chain in evidence['settlements']['chains'] if chain['attacker_seat'] == seat
             for root in chain['attack_instances'][1:]}
    result = {name: set() for name in ('attack', 'defense', 'mobility', 'combo')}
    for event in evidence['labels']:
        if event['seat'] != seat or event.get('anchor') is None:
            continue
        row = event['anchor']//4
        if event['kind'] == 'defense_contact':
            result['defense'].add(row)
        if event.get('category') == 'mobility':
            result['mobility'].add(row)
        if event['kind'] == 'transition' and event['direct'] and 300 <= event['action_id'] < 600:
            result['attack'].add(row)
            if event['root'] in roots:
                result['combo'].add(row)
    return result


@torch.no_grad()
def compare(original, candidate, validation, folder):
    sums, counts, different = Counter(), Counter(), Counter()
    for seed, seat, obs in records(validation):
        before, v1, t1 = evaluate(original, obs)
        after, v2, t2 = evaluate(candidate, obs)
        x = torch.from_numpy(obs)
        if not torch.equal(original.action_masks(x), candidate.action_masks(x)):
            raise ValueError('Migration changed the executor action mask')
        if not torch.isfinite(after).all() or not torch.isfinite(v2).all():
            raise ValueError('Migration produced nonfinite output')
        changed = before.argmax(dim=1) != after.argmax(dim=1)
        groups = dict(all=torch.arange(len(obs)))
        groups.update({k: torch.tensor(sorted(v), dtype=torch.int64) for k, v in categories(folder, seed, seat).items()})
        for name, rows in groups.items():
            counts[name] += len(rows)
            different[name] += int(changed[rows].sum())
        sums['tv'] += float((before-after).abs().sum()/2)
        sums['critic_abs'] += float((v1-v2).abs().sum())
        sums['original_seconds'] += t1
        sums['pool_seconds'] += t2
    return dict(mean_tv=sums['tv']/counts['all'], mean_critic_absolute=sums['critic_abs']/counts['all'],
                top1={k: dict(n=n, changed=different[k]) for k, n in counts.items()},
                original_seconds=sums['original_seconds'], pool_seconds=sums['pool_seconds'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('export', 'source', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    args.output.mkdir()
    path = args.output/'report.json'
    data = json.loads((args.export/'report.json').read_bytes())
    if data['status'] != 'COMPLETE':
        raise ValueError('Require the verified complete archive')
    rng = np.random.default_rng(20261117)
    training, validation = (rng.permutation([r for r in data['sources'] if r['split'] == split]).tolist()[:limit]
                             for split, limit in (('train', 24), ('validation', 8)))
    torch.set_num_threads(2)
    source_sha = sha256(args.source)
    source = FactualHistoryPPO.load(args.source, device='cpu')
    source.policy.set_training_mode(False)
    report = dict(status='FITTING', source=str(args.source), source_sha256=source_sha,
                  seeds=dict(train=[r['seed'] for r in training], validation=[r['seed'] for r in validation]))
    atomic_json(path, report)
    pool, report['fit'] = fit(source.policy, training)
    target, report['transfer'] = initialize(source, pool)
    target.policy.set_training_mode(False)
    report['frozen'] = compare(source.policy, target.policy, validation, args.export)
    checkpoint = args.output/'initial.zip'
    target.save(checkpoint)
    restored = NoAttentionPPO.load(checkpoint, device='cpu')
    if (any(not torch.equal(v, restored.policy.state_dict()[k]) for k, v in target.policy.state_dict().items())
            or len(restored.policy.optimizer.state) != len(target.policy.optimizer.state)
            or sha256(args.source) != source_sha):
        raise ValueError('Migrated checkpoint, optimizer or original source verification failed')
    report.update(status='COMPLETE', checkpoint=str(checkpoint.resolve()), checkpoint_sha256=sha256(checkpoint))
    atomic_json(path, report)


if __name__ == '__main__':
    main()
