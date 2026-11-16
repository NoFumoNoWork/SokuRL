"""Compare unweighted and class-weighted E/F learning on real BO3 sequences."""

import argparse
from collections import defaultdict
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from soku_rl.rl.card_hand_residual import RecurrentCardResidual
from soku_rl.rl.event_dataset import sha256
from soku_rl.rl.factual_history_ppo import FactualHistoryPPO
from soku_rl.rl.full_bo3_card_data import load_sequences
from soku_rl.rl.source_stream import atomic_json


BLOCK = 128
WEIGHTS = (.5, .25, .25)


def observations(seq, begin, end, device):
    return tuple(torch.as_tensor(value[begin:end], device=device) for value in (seq.observations, seq.history))


def checked_sequences(root, uses, seeds):
    for seed in seeds:
        for seq in load_sequences(root, seed, uses.get(seed)):
            yield seed, seq


def blocks(head, seq, device):
    state = None
    for start in range(0, len(seq.frames), BLOCK):
        last = min(start + BLOCK, len(seq.frames))
        logits, state = head(*observations(seq, start, last, device), state)
        yield start, last, logits


@torch.no_grad()
def validate(head, sequences, device):
    sums = defaultdict(float)
    for _, seq in sequences:
        for left, right, card in blocks(head, seq, device):
            target = torch.as_tensor(seq.teacher[left:right], device=device).long()
            logits = F.pad(card, (1, 0))
            probs = logits.softmax(dim=1)
            for index, name in enumerate(('ordinary', 'change', 'use')):
                matches = target == index
                sums[name+'_n'] += matches.sum().item()
                sums[name+'_top1'] += ((probs.argmax(dim=1) == index) & matches).sum().item()
                sums[name+'_loss'] += -probs[matches, index].clamp_min(1e-12).log().sum().item()
            invalid = torch.as_tensor(seq.unavailable[left:right], device=device)
            sums['unavailable_n'] += invalid.sum().item()
            sums['unavailable_f_probability'] += probs[invalid, 2].sum().item()
            sums['teacher_use_f_probability'] += probs[target == 2, 2].sum().item()
            sums['ordinary_f_probability'] += probs[target == 0, 2].sum().item()
    return dict(sums)


def groups(head):
    return dict(transformer=list(head.features.spatial.parameters()), lstm=list(head.lstm.parameters()),
                hand_to_lstm=list(head.hand_to_lstm.parameters()), output=list(head.output.parameters()))


def rms(values):
    return float(torch.cat([value.detach().float().reshape(-1) for value in values]).square().mean().sqrt())


def train_arm(origin, training, validation, balanced, device, report, path, penalty, passes):
    head = deepcopy(origin)
    head.lstm.flatten_parameters()
    optimizer = torch.optim.Adam(head.parameters(), lr=1e-4)
    tracked = groups(head)
    for _ in range(passes):
        for seed, seq in training:
            targets = np.flatnonzero(seq.teacher == 2)
            if not len(targets):
                continue
            left = max(int(targets[len(targets)//2]) - 96, 0)
            right = min(left+BLOCK, len(seq.frames))
            state = None
            with torch.no_grad():
                for start in range(0, left, BLOCK):
                    _, state = head(*observations(seq, start, min(left, start+BLOCK), device), state)
            card, _ = head(*observations(seq, left, right, device), state)
            logits = F.pad(card, (1, 0))
            target = torch.as_tensor(seq.teacher[left:right], device=device).long()
            invalid = torch.as_tensor(seq.unavailable[left:right], device=device)
            losses = F.cross_entropy(logits, target, ignore_index=-1, reduction='none')
            counts = [(target == i).sum().item() for i in range(3)]
            present = [i for i in range(3) if counts[i]]
            coefficients = (WEIGHTS if balanced else counts)
            loss = sum(coefficients[i]*losses[target == i].mean() for i in present) / sum(coefficients[i] for i in present)
            if invalid.any():
                not_use = torch.logsumexp(logits[invalid, :2], dim=1)
                loss = loss + penalty*F.softplus(logits[invalid, 2] - not_use).mean()
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite card training loss')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            before = {name: [param.detach().clone() for param in params] for name, params in tracked.items()}
            gradient = {name: rms([param.grad for param in params if param.grad is not None])
                        for name, params in tracked.items()}
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            update = {name: rms([param - old for param, old in zip(params, before[name], strict=True)])
                      for name, params in tracked.items()}
            report['updates'].append(dict(seed=seed, counts=counts, loss=float(loss.detach()),
                                          gradient_rms=gradient, update_rms=update))
            atomic_json(path, report)
    report['validation'] = validate(head, validation, device)
    checkpoint = path.with_suffix('.pt')
    torch.save(head.state_dict(), checkpoint)
    report['head_sha256'] = sha256(checkpoint)
    report['status'] = 'COMPLETE'
    atomic_json(path, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('export', 'verified_use', 'checkpoint', 'output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--train-matches', type=int, default=4)
    parser.add_argument('--validation-matches', type=int, default=2)
    parser.add_argument('--spread', action='store_true', help='Select reproducible complete seeds across the archive')
    parser.add_argument('--balanced-only', action='store_true')
    parser.add_argument('--availability-penalty', type=float, default=.1)
    parser.add_argument('--passes', type=int, default=3)
    args = parser.parse_args()
    args.output.mkdir()
    source = json.loads((args.export/'report.json').read_bytes())
    if source['status'] != 'COMPLETE' or len(source['sources']) != source['target']:
        raise ValueError('Require the completed export receipt')
    uses = {row['seed']: row for row in json.loads(args.verified_use.read_bytes())['trials']}
    selected = {}
    rng = np.random.default_rng(20261117)
    for split, limit in (('train', args.train_matches), ('validation', args.validation_matches)):
        eligible = (row for row in source['sources'] if row['split'] == split and row['seed'] in uses)
        eligible = sorted(eligible, key=lambda row: (row['frames'], row['seed']))
        if not 1 <= limit <= len(eligible):
            raise ValueError(f'Invalid {split} probe budget')
        selected[split] = ([eligible[i]['seed'] for i in rng.choice(len(eligible), size=limit, replace=False)]
                           if args.spread else [row['seed'] for row in eligible[:limit]])
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.set_num_threads(2)
    torch.manual_seed(20261117)
    signature = sha256(args.checkpoint)
    base = FactualHistoryPPO.load(args.checkpoint, device='cpu').policy
    head = RecurrentCardResidual(base).to(device)
    training, validation = [list(checked_sequences(args.export, uses, selected[split]))
                            for split in ('train', 'validation')]
    baseline = validate(head, validation, device)
    modes = ['balanced'] if args.balanced_only else ['unweighted', 'balanced']
    for mode in modes:
        report = dict(status='RUNNING', mode=mode, seeds=selected, device=device,
                      checkpoint_sha256=signature, baseline=baseline, updates=[], passes=args.passes,
                      availability_penalty=args.availability_penalty)
        train_arm(head, training, validation, mode == 'balanced', device, report, args.output/f'{mode}.json',
                  args.availability_penalty, args.passes)
    if sha256(args.checkpoint) != signature:
        raise RuntimeError('PPO5000 file changed during the probe')
    atomic_json(args.output/'report.json', dict(status='COMPLETE', seeds=selected, device=device, arms=modes))


if __name__ == '__main__':
    main()
