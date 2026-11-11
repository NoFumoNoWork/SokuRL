"""Compare two verified BO3 receipts and summarize observed runtime evidence."""

import argparse
import json
from pathlib import Path

import numpy as np

from train_bo3_cards import check


def delta_summary(before, after):
    if before.shape != after.shape:
        raise ValueError('Policy parameter shape changed during training')
    diff = np.abs(after - before)
    return dict(size=int(diff.size), changed=int(np.count_nonzero(diff)),
                rms=float(np.sqrt(np.mean(diff**2))),
                p95=float(np.quantile(diff, .95)), max=float(diff.max()),
                relative_l2=float(np.linalg.norm(diff)/max(np.linalg.norm(before), 1e-12)))


def review(report_path):
    import torch
    from soku_rl.rl.factual65_policy import CardFactualPPO

    report = json.loads(report_path.read_text(encoding='utf-8'))
    first, last = report['checkpoints'][0], report['checkpoints'][-1]
    if first['path'] == last['path']:
        raise ValueError('No updated checkpoint to compare')
    for entry in (first, last):
        check(Path(entry['path']), entry['sha256'])
    torch.set_num_threads(1)
    models = [CardFactualPPO.load(entry['path'], device='cpu') for entry in (first, last)]
    before, after = [dict(model.policy.named_parameters()) for model in models]
    if before.keys() != after.keys():
        raise ValueError('Checkpoint policy keys do not match')
    groups = {}
    for name, param in before.items():
        group = name.split('.', 1)[0]
        a, b = [value.detach().cpu().numpy().astype(np.float64) for value in (param, after[name])]
        if not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError(f'Nonfinite checkpoint parameter: {name}')
        if group == 'action_net':
            for label, rows in [('original_actions', slice(0, 63)), ('card_actions', slice(63, 65))]:
                groups.setdefault(label, []).append((a[rows].ravel(), b[rows].ravel()))
        else:
            groups.setdefault(group, []).append((a.ravel(), b.ravel()))
    cycles = [cycle for cycle in report['cycles'] if cycle.get('full_rollout')]
    return dict(status=report['status'], completed=report['cumulative_completed'],
                checkpoint_match_count=last['completed_games'], first_sha256=first['sha256'], last_sha256=last['sha256'],
                ppo_updates=models[1]._n_updates-models[0]._n_updates,
                transitions=models[1].num_timesteps-models[0].num_timesteps,
                adam_state_entries=[len(model.policy.optimizer.state) for model in models],
                parameter_groups={name: delta_summary(*[np.concatenate(parts) for parts in zip(*pairs)])
                                  for name, pairs in groups.items()},
                lfo_updates=report.get('lfo', {}).get('updates'),
                native=dict(closed=report.get('native_closed'), dll_restored=report.get('dll_restored'),
                            runtime=report.get('fast_runtime'), resets=report.get('engineering_gate'),
                            error=report.get('error')),
                last_full_cycle=cycles[-1] if cycles else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(review(args.report), ensure_ascii=False, allow_nan=False, indent=2))


if __name__ == '__main__':
    main()
