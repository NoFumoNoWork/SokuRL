"""One corpus pass of recurrent E/F BC over a frozen PPO5000 ordinary actor."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from probe_full_bo3_card_bc import BLOCK, WEIGHTS, groups, observations, rms, validate
from soku_rl.rl.card_hand_residual import RecurrentCardResidual
from soku_rl.rl.event_dataset import sha256
from soku_rl.rl.factual_history_ppo import FactualHistoryPPO
from soku_rl.rl.full_bo3_card_data import load_sequences
from soku_rl.rl.source_stream import atomic_json


PENALTY = 8.


def load_matches(export, rows, uses):
    def load(row):
        seed = row['seed']
        return seed, list(load_sequences(export, seed, uses.get(seed)))

    with ThreadPoolExecutor(max_workers=4) as pool:
        for start in range(0, len(rows), 4):
            yield from pool.map(load, rows[start:start+4])


def training_blocks(seq, seed):
    rng = np.random.default_rng(seed)
    change_only, ordinary_only, selected = [], [], set()
    for left in range(0, len(seq.frames), BLOCK):
        labels = seq.teacher[left:left+BLOCK]
        if (labels == 2).any():
            selected.add(left)
        elif (labels == 1).any():
            change_only.append(left)
        elif (labels == 0).any():
            ordinary_only.append(left)
    for positions, quota in ((change_only, 3), (ordinary_only, 4)):
        if positions:
            selected.update(rng.choice(positions, min(quota, len(positions)), replace=False).tolist())
    return selected


def fit_match(head, optimizer, seed, sequences, device, report, *, sample_offset=0):
    head.train()
    counts = Counter()
    last = None
    for seat, seq in enumerate(sequences):
        train = training_blocks(seq, 2*seed + seat + sample_offset)
        candidates = int((seq.teacher == 2).sum())
        accepted = 0
        state = None
        for left in range(0, len(seq.frames), BLOCK):
            right = min(left+BLOCK, len(seq.frames))
            x, used = observations(seq, left, right, device)
            if left not in train:
                with torch.no_grad():
                    _, state = head(x, used, state)
                continue
            scores, state = head(x, used, state)
            state = tuple(t.detach() for t in state)
            logits = F.pad(scores, (1, 0))
            y = torch.as_tensor(seq.teacher[left:right], device=device).long()
            invalid = torch.as_tensor(seq.unavailable[left:right], device=device)
            loss_by_row = F.cross_entropy(logits, y, ignore_index=-1, reduction='none')
            occurrences = [(y == i).sum().item() for i in range(3)]
            accepted += occurrences[2]
            present = [i for i in range(3) if occurrences[i]]
            loss = sum(WEIGHTS[i]*loss_by_row[y == i].mean() for i in present) / sum(WEIGHTS[i] for i in present)
            if invalid.any():
                loss = loss + PENALTY*F.softplus(logits[invalid, 2] - torch.logsumexp(logits[invalid, :2], 1)).mean()
            if not torch.isfinite(loss):
                raise RuntimeError(f'Nonfinite loss in {seed}/{seat}/{left}')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            tracking = groups(head) if last is None or (occurrences[2] and not last['use']) else {}
            gradients = {name: rms([p.grad for p in params]) for name, params in tracking.items()}
            before = {name: [p.detach().clone() for p in params] for name, params in tracking.items()}
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            if tracking:
                last = dict(loss=float(loss.detach()), use=occurrences[2], gradient_rms=gradients,
                            update_rms={name: rms([p - old for p, old in zip(params, before[name], strict=True)])
                                        for name, params in tracking.items()})
            counts.update(dict(updates=1, ordinary=occurrences[0], change=occurrences[1], use=occurrences[2],
                               unavailable=int(invalid.sum().item())))
        if candidates != accepted:
            raise ValueError(f'Lost verified Use windows in {seed}/{seat}')
    report['matches'].append(dict(seed=seed, counts=counts, measured_update=last))


def save(head, optimizer, report, folder):
    latest = report['matches'][-1]['seed']
    path = folder/f'checkpoint-{len(report["matches"]):04d}.pt'
    pending = path.with_suffix('.pending')
    torch.save(dict(head=head.state_dict(), optimizer=optimizer.state_dict(), matches=report['matches'],
                    inputs=report['inputs']), pending)
    pending.replace(path)
    report['checkpoint'] = dict(path=str(path.resolve()), sha256=sha256(path), last_seed=latest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('export', 'verified_use', 'checkpoint', 'output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    raw_report = args.export/'report.json'
    raw = json.loads(raw_report.read_bytes())
    if raw['status'] != 'COMPLETE' or len(raw['sources']) != raw['target'] or raw['target'] > 1000:
        raise ValueError('Require a complete archive of at most 1000 BO3s')
    inputs = {str(path.resolve()): sha256(path) for path in (raw_report, args.verified_use, args.checkpoint)}
    uses = {item['seed']: item for item in json.loads(args.verified_use.read_bytes())['trials']}
    torch.manual_seed(20261117)
    torch.set_num_threads(2)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    base = FactualHistoryPPO.load(args.checkpoint, device='cpu').policy
    base.set_training_mode(False)
    base.requires_grad_(False)
    head = RecurrentCardResidual(base).to(device)
    head.lstm.flatten_parameters()
    inherited = list(head.features.parameters()) + list(head.lstm.parameters())
    new = [p for p in head.parameters() if id(p) not in {id(q) for q in inherited}]
    optimizer = torch.optim.Adam([dict(params=inherited, lr=1e-4), dict(params=new, lr=3e-4)])
    rows = {split: [r for r in raw['sources'] if r['split'] == split] for split in ('train', 'validation')}
    args.output.mkdir(exist_ok=args.resume)
    path = args.output/'report.json'
    report = dict(status='RUNNING', inputs=inputs, matches=[], device=device, class_weights=WEIGHTS,
                  unavailable_penalty=PENALTY, counts={split: len(entries) for split, entries in rows.items()})
    if args.resume:
        prior = json.loads(path.read_bytes())
        checkpoint = Path(prior['checkpoint']['path'])
        if prior['inputs'] != inputs or sha256(checkpoint) != prior['checkpoint']['sha256']:
            raise ValueError('Run inputs or checkpoint changed')
        saved = torch.load(checkpoint, map_location=device, weights_only=False)
        head.load_state_dict(saved['head'])
        optimizer.load_state_dict(saved['optimizer'])
        report.update(matches=saved['matches'], checkpoint=prior['checkpoint'])
        if [m['seed'] for m in saved['matches']] != [r['seed'] for r in rows['train'][:len(saved['matches'])]]:
            raise ValueError('Checkpoint training roster mismatch')
    atomic_json(path, report)
    try:
        for seed, sequences in load_matches(args.export, rows['train'][len(report['matches']):], uses):
            fit_match(head, optimizer, seed, sequences, device, report)
            if len(report['matches']) == 1 or len(report['matches']) % 20 == 0:
                save(head, optimizer, report, args.output)
            atomic_json(path, report)
        save(head, optimizer, report, args.output)
        atomic_json(path, report)
        holdout = ((seed, seq) for seed, seqs in load_matches(args.export, rows['validation'], uses) for seq in seqs)
        report['validation'] = validate(head.eval(), holdout, device)
        report['status'] = 'COMPLETE'
    except BaseException as error:
        report.update(status='FAILED', error=f'{type(error).__name__}: {error}')
        raise
    finally:
        atomic_json(path, report)


if __name__ == '__main__':
    main()
