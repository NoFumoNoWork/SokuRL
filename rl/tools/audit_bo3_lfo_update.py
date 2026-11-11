"""Offline one-step LfO acceptance; no PPO/native processes or source overwrite.

python -B rl/run.py audit_bo3_lfo_update --manifest manifest.json --sha SHA256
    --checkpoint model.zip --output NEW_DIRECTORY [--formal] [--synthetic]

The manifest is verified by load_lfo_dataset; --formal selects its formal gate.
--synthetic explicitly marks fixture evidence, never native calibration acceptance.
Outputs report.json and updated.zip (an audit artifact, not a training resume).
One stateless SGD step uses the runner's current default1e-3 unless overridden.
Same-prefix probability improvement is fitting evidence, not held-out skill gain.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from soku_rl.rl.bo3_lfo_dataset import load_lfo_dataset
from soku_rl.rl.bo3_lfo_update import update_card_actor
from soku_rl.rl.factual65_policy import CardFactualPPO


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def state_sha(value):
    """Typed, deterministic exact-byte digest (including tensor signed zeros)."""
    h = hashlib.sha256()

    def add(blob):
        h.update(len(blob).to_bytes(8, 'little')); h.update(blob)

    def visit(x):
        add(type(x).__name__.encode())
        if isinstance(x, torch.Tensor):
            add(str(x.dtype).encode()); add(str(tuple(x.shape)).encode())
            add(x.detach().cpu().contiguous().numpy().tobytes())
        elif isinstance(x, np.ndarray):
            add(x.dtype.str.encode()); add(str(x.shape).encode()); add(x.tobytes())
        elif isinstance(x, dict):
            for key in sorted(x, key=repr):
                visit(key); visit(x[key])
        elif isinstance(x, (tuple, list)):
            for item in x: visit(item)
        else:
            add(repr(x).encode())
    visit(value)
    return h.hexdigest()


def protected_state(policy):
    # Stronger than Critic-only: every tensor except the two allowed head rows.
    return {k: v[:63] if k in ('action_net.weight', 'action_net.bias') else v
            for k,v in policy.state_dict().items()}


def critic_state(policy):
    return {k:v for k,v in policy.state_dict().items() if k.startswith((
        'features_extractor.', 'vf_features_extractor.', 'lstm_critic.',
        'mlp_extractor.value_net.', 'value_net.'))}


def measure(policy, batch):
    """Independent actual Actor+Critic replay from zero on each full prefix."""
    policy.eval()
    device = policy.device
    probabilities, native_probabilities, values, all_logp = [], [], [], []
    with torch.no_grad():
        for prefix, label, legal in zip(batch['prefixes'], batch['labels'], batch['legal_masks'], strict=True):
            pi = tuple(torch.zeros(1,1,256,device=device) for _ in range(2))
            vf = tuple(torch.zeros(1,1,256,device=device) for _ in range(2))
            # predict_values does not return recurrent states. Process Critic
            # features explicitly with its existing sequence implementation.
            for offset in range(0, len(prefix), 256):
                x = torch.as_tensor(prefix[offset:offset+256],device=device)
                starts = torch.zeros(len(x),device=device)
                if offset == 0: starts[0] = 1
                dist, pi = policy.get_distribution(x, pi, starts)
                features = policy.extract_features(x)
                latent, vf = policy._process_sequence(features,vf,starts,policy.lstm_critic)
                value = policy.value_net(policy.mlp_extractor.forward_critic(latent))[-1]
            logp = dist.distribution.logits[-1]
            mask = policy.action_masks(x[-1:])[0] & torch.as_tensor(legal,device=device)
            masked = logp.masked_fill(~mask,-torch.inf).log_softmax(-1)
            probabilities.append(float(masked[label].exp()))
            native_probabilities.append(float(logp[label].exp()))
            values.append(value.cpu().numpy())
            all_logp.append(masked.cpu().numpy())
    probs = np.asarray(probabilities)
    if not np.isfinite(probs).all() or (probs <= 0).any():
        raise ValueError('Nonfinite/zero supervised probability')
    return dict(probabilities=probabilities, policy_probabilities=native_probabilities,
                mean_probability=float(probs.mean()), nll=float(-np.log(probs).mean()),
                critic_outputs_sha256=state_sha(np.stack(values)),
                distribution_sha256=state_sha(np.stack(all_logp)))


def audit(manifest, expected_sha, checkpoint, output, *, formal=False,
          synthetic=False, learning_rate=1e-3):
    manifest, checkpoint, output = map(lambda p: Path(p).resolve(), (manifest,checkpoint,output))
    if output.exists():
        raise ValueError('Fresh output directory required; refusing overwrite')
    source_sha = file_sha(checkpoint)
    batch, evidence = load_lfo_dataset(manifest, expected_sha, formal=formal)
    if evidence.get('synthetic') is True and not synthetic:
        raise ValueError('Synthetic bundle requires explicit --synthetic')
    output.mkdir(parents=True)
    report = dict(schema='bo3_lfo_update_audit_v1', status='FAILED',
                  synthetic=bool(synthetic), evidence_kind='synthetic' if synthetic else 'supplied_bundle',
                  manifest=str(manifest), manifest_sha256=expected_sha,
                  data_sha256=evidence['data_sha256'], accepted_for=evidence['accepted_for'],
                  source_checkpoint=str(checkpoint), source_sha256=source_sha,
                  learning_rate=learning_rate, lfo_steps=0, ppo_updates=0, native_games=0,
                  labels=batch['labels'], prefix_lengths=[len(x) for x in batch['prefixes']],
                  prefix_sha256=[state_sha(x) for x in batch['prefixes']])
    try:
        torch.set_num_threads(1)
        model = CardFactualPPO.load(checkpoint,device='cpu')
        policy = model.policy
        counters = (model.num_timesteps, model._n_updates)
        before = measure(policy,batch)
        before_hashes = dict(policy=state_sha(policy.state_dict()),
                             protected=state_sha(protected_state(policy)),
                             critic=state_sha(critic_state(policy)),
                             adam=state_sha(policy.optimizer.state_dict()))
        metrics = update_card_actor(policy,batch,learning_rate=learning_rate)
        report['lfo_steps'] = 1
        after = measure(policy,batch)
        after_hashes = dict(policy=state_sha(policy.state_dict()),
                            protected=state_sha(protected_state(policy)),
                            critic=state_sha(critic_state(policy)),
                            adam=state_sha(policy.optimizer.state_dict()))
        saved = output/'updated.zip'
        model.save(saved)
        restored = CardFactualPPO.load(saved,device='cpu')
        roundtrip = measure(restored.policy,batch)
        checks = dict(
            mean_supervision_probability_rose=after['mean_probability'] > before['mean_probability'],
            supervision_nll_fell=after['nll'] < before['nll'],
            protected_parameters_bit_identical=before_hashes['protected'] == after_hashes['protected'],
            critic_parameters_bit_identical=before_hashes['critic'] == after_hashes['critic'],
            critic_outputs_bit_identical=before['critic_outputs_sha256'] == after['critic_outputs_sha256'],
            adam_bit_identical=before_hashes['adam'] == after_hashes['adam'],
            roundtrip_policy_bit_identical=after_hashes['policy'] == state_sha(restored.policy.state_dict()),
            roundtrip_adam_bit_identical=after_hashes['adam'] == state_sha(restored.policy.optimizer.state_dict()),
            roundtrip_same_prefix_identical=after == roundtrip,
            counters_unchanged=counters == (model.num_timesteps,model._n_updates)
                == (restored.num_timesteps,restored._n_updates),
            finite_nonzero_gradient=bool(np.isfinite(metrics['gradient_norm']) and metrics['gradient_norm'] > 0),
            helper_measurement_matches=bool(np.allclose(metrics['before_probabilities'], before['probabilities'],atol=1e-7,rtol=1e-6)
                and np.allclose(metrics['after_probabilities'],after['probabilities'],atol=1e-7,rtol=1e-6)))
        rose = np.asarray(after['probabilities']) > np.asarray(before['probabilities'])
        report.update(before=before, after=after, roundtrip=roundtrip, metrics=metrics,
                      before_hashes=before_hashes, after_hashes=after_hashes, checks=checks,
                      targets_improved=int(rose.sum()), all_targets_improved=bool(rose.all()),
                      updated_checkpoint=str(saved), updated_sha256=file_sha(saved))
        report['status'] = 'PASS' if all(checks.values()) else 'FAIL'
    except Exception as error:
        report['error'] = f'{type(error).__name__}: {error}'
    finally:
        report['source_unchanged'] = file_sha(checkpoint) == source_sha
        report['bundle_unchanged'] = (file_sha(manifest) == expected_sha
            and file_sha(manifest.parent/evidence['data_file']) == evidence['data_sha256'])
        if not report['source_unchanged'] or not report['bundle_unchanged']:
            report['status'] = 'FAIL'
        (output/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',required=True,type=Path)
    p.add_argument('--sha',required=True,help='Manifest SHA256, not checkpoint SHA')
    p.add_argument('--checkpoint',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--formal',action='store_true')
    p.add_argument('--synthetic',action='store_true',help='Mark fixture-only evidence explicitly')
    p.add_argument('--learning-rate',type=float,default=1e-3)
    args = p.parse_args()
    result = audit(args.manifest,args.sha,args.checkpoint,args.output,
                   formal=args.formal,synthetic=args.synthetic,learning_rate=args.learning_rate)
    print(json.dumps(dict(status=result['status'],report=str(args.output/'report.json'))))
    raise SystemExit(0 if result['status'] == 'PASS' else 1)


if __name__ == '__main__':
    main()
