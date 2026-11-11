"""Compare frozen CLS attention with/without map content, preserving all histories."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from analyze_pressure_retention import contexts, groups
from audit_danger_attention import attention_forward, distributions, intervene
from soku_rl.rl.factual_history_ppo import FactualHistoryPPO


def occupied_patches(maps):
    """Same row-major 4x4 patch ordering used by DangerTokenFeatures."""
    return maps.reshape(-1, 3, 4, 4, 6, 4).max(axis=(1, 3, 5)).reshape(-1, 24) > 0


def main(args):
    if args.output.exists():
        raise ValueError('Fresh output required')
    args.output.mkdir(parents=True)
    torch.set_num_threads(1)
    model = FactualHistoryPPO.load(args.checkpoint, device='cpu')
    model.policy.set_training_mode(False)
    report = dict(status='RUNNING', records=[], training_updates=0)
    for folder in args.context:
        for index, (game, terminal, data, _) in enumerate(contexts(folder)):
            if index >= 4:
                break
            obs = data['obs'].astype(np.float32)
            active = groups(obs)['autonomous']
            original = np.load(args.audit / f'{folder.parent.name}-{game}.npz')
            captured = []

            def capture(module, inputs, kwargs, output):
                exact, weights = attention_forward(module, inputs[0], kwargs.get('src_key_padding_mask'))
                assert float((exact-output).abs().max()) < 2e-5
                captured.append(weights[:, :, :, 0, :].cpu().numpy())

            handle = model.policy.features_extractor.spatial.register_forward_hook(capture, with_kwargs=True)
            try:
                prob = distributions(model.policy, intervene(obs, 'danger_zero'), data['episode_starts'])
            finally:
                handle.remove()
            assert np.max(abs(prob-original['danger_zero'])) < 2e-5
            zero = np.concatenate(captured)[active]
            baseline = original['attention'][active]
            patch_activity = occupied_patches(obs[active, 329:1481])
            # Active-patch mass / uniform patch selection, averaged only on
            # nonempty maps. This measures attention targeting, not utility.
            any_active = patch_activity.any(1)
            conditional = baseline[:, :, :, 3:]
            conditional = conditional / conditional.sum(-1, keepdims=True)
            active_mass = (conditional * patch_activity[:, None, None, :]).sum(-1)
            uniform_mass = patch_activity.mean(-1)
            report['records'].append(dict(source=str(folder), game=game, samples=int(active.sum()),
                attention_tv=np.abs(baseline-zero).sum(-1).mean(0).tolist(),
                top_attention_token_changed=(baseline.argmax(-1)!=zero.argmax(-1)).mean(0).tolist(),
                active_patch_samples=int(any_active.sum()),
                active_patch_mass=active_mass[any_active].mean(0).tolist(),
                uniform_active_patch_mass=float(uniform_mass[any_active].mean()),
                original_mean=baseline.mean(0).tolist(), zero_map_mean=zero.mean(0).tolist()))
            # TV uses the conventional one-half factor.
            report['records'][-1]['attention_tv']=(np.array(report['records'][-1]['attention_tv'])/2).tolist()
            (args.output/'report.json').write_text(json.dumps(report, indent=2), encoding='utf8')
    report['status']='PASS_FROZEN_ATTENTION_CONTENT'
    (args.output/'report.json').write_text(json.dumps(report, indent=2), encoding='utf8')


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--context',type=Path,nargs='+',required=True)
    p.add_argument('--audit',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    main(p.parse_args())
