"""Approved two-pass complete BC fromBC1600, no native deployment or PPO."""
import argparse
from collections import Counter, defaultdict
import copy
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time
import numpy as np
import torch
from train_hit_guard import Data, DATASET, FEATURES
from soku_rl.rl.action_state_history_bc import (
    initialize, optimizer_for, step, save_actor, load_actor, SOURCE_SHA, SCHEMA, WIDTH,
    parameter_groups, distribution_at)
from soku_rl.rl.factual_history_training import (
    FactualData, candidate, select_replay, command_of, score, RARE)
from soku_rl.rl.recurrent_action63 import causal_actor_distribution
from soku_rl.rl.combat_branch_bc import GROUPS
from soku_rl.rl.source_stream import atomic_json
from soku_rl.rl.settlement_labels import sha256, check_file
from soku_rl.rl.source_training import tree_equal

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT/'rl/config/factual_history_bc.json'


def pin_sources(out):
    paths = {Path(__file__).resolve(), CONFIG}
    unbacked = []
    for module in list(sys.modules.values()):
        value = getattr(module, '__file__', None)
        if value:
            path = Path(value).resolve()
            if path.is_relative_to(ROOT) and path.suffix == '.py' and not path.is_relative_to(ROOT/'.venv'):
                if path.is_file():
                    paths.add(path)
                else:
                    unbacked.append(dict(module=getattr(module, '__name__', None), advertised_file=str(value)))
    result = {}
    for path in sorted(paths):
        key = path.relative_to(ROOT).as_posix()
        result[key] = sha256(path)
        target = out/'code'/key; target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    def git(*args):
        value = subprocess.run(['git', *args], cwd=ROOT, capture_output=True, text=True)
        return dict(returncode=value.returncode, stdout=value.stdout.strip(), stderr=value.stderr.strip())
    receipt = dict(files=result, rl_head=git('rev-parse', 'HEAD'), branch=git('branch', '--show-current'),
        rl_dirty=git('status', '--short', '--', 'rl'), platform_ref=git('rev-parse', 'platform'),
        platform_dirty=git('status', '--short', '--', 'platform'),
        platform_note='Sibling local source; platform branch ref is not proof of clean checkout. Imported files are individually pinned.',
        python=sys.version, torch=torch.__version__, numpy=np.__version__, command=sys.argv,
        pid=os.getpid(), started=time.time(), generated_modules_without_backing_files=unbacked)
    atomic_json(out/'identity.json', receipt)
    return result


def macro(metric):
    return float(np.mean([metric['groups'][g]['nll'] for g in GROUPS]))


def train(args):
    config = json.loads(CONFIG.read_text())
    # The code intentionally implements one fixed approved recipe, not a search interface.
    if config['epochs'] != 2 or config['actor_learning_rate'] != .001 or config['state_learning_rate'] != .0005:
        raise ValueError('Approved fixed recipe differs')
    out = args.output.resolve()
    if not out.is_relative_to(ROOT/'rl/runs') or out.exists():
        raise ValueError('Fresh independent project run required')
    out.mkdir(parents=True)
    for name in ('TEMP', 'TMP', 'MPLCONFIGDIR', 'TORCH_HOME', 'CUDA_CACHE_PATH'):
        path = out/name; path.mkdir(); os.environ[name] = str(path)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required, no silent device replacement')
    torch.set_num_threads(1); torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(config['seed']); np.random.seed(config['seed']); random.seed(config['seed'])
    device = 'cuda'; source = ROOT/config['source']; check_file(source, SOURCE_SHA)
    raw = Data(); inventory = raw.inventory()
    data = FactualData(raw, args.prepared.resolve(), smoke=args.smoke)
    games = raw.train[:1] if args.smoke else list(raw.train)
    validation = raw.validation[:1] if args.smoke else list(raw.validation)
    rng = np.random.default_rng(config['seed'])
    probes = games if args.smoke else sorted(rng.choice(games, 16, replace=False).tolist())
    orders = [rng.permutation(games).tolist() for _ in range(1 if args.smoke else 2)]
    actor = initialize(source, device); optimizer = optimizer_for(actor)
    frozen = {k: v.detach().cpu().clone() for k, v in actor.base.state_dict().items()
              if not k.startswith(('lstm_actor.', 'mlp_extractor.policy_net.', 'action_net.', 'state_branch.'))}
    pins = pin_sources(out)
    effective = dict(config, prepared=str(args.prepared.resolve()), prepared_sha256=sha256(args.prepared/'report.json'),
        dataset_sha256=sha256(DATASET), feature_report_sha256=sha256(FEATURES/'report.json'),
        training_games=games, validation_games=validation, probes=probes, inventory=inventory, smoke=args.smoke)
    atomic_json(out/'config.json', effective)
    report = dict(status='PREPARING', schema=SCHEMA, pid=os.getpid(), started=time.time(),
        source_sha256=SOURCE_SHA, epochs=1 if args.smoke else 2, games_completed=0,
        updates=0, base_labels=0, extra_labels=0, metrics=[], epochs_completed=[],
        smoke=args.smoke, sealed_used=False, observation_width=WIDTH, no_warmup=True,
        optimizer_groups=[{k: v for k, v in g.items() if k != 'params'} for g in optimizer.param_groups])
    best = float('inf'); bestpath = None; baseline = {}; trainbaseline = {}
    gradient_log = (out/'gradient-steps.jsonl').open('x', encoding='utf-8')
    coverage_log = (out/'game-coverage.jsonl').open('x', encoding='utf-8')

    def checkpoint(name, epoch, next_game):
        progress = dict(config=effective, epoch=epoch, next_game=next_game, orders=orders,
            numpy_rng=rng.bit_generator.state, torch_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state_all(), report=copy.deepcopy(report),
            baseline=baseline, trainbaseline=trainbaseline, best_score=best, best_path=bestpath,
            source_files=pins, boundary='complete game with all planned replay consumed')
        save_actor(out/name, actor, source, optimizer, progress)
        atomic_json(out/(name+'.receipt.json'), dict(path=name, sha256=sha256(out/name),
            source_sha256=SOURCE_SHA, epoch=epoch, next_game=next_game, updates=report['updates']))

    def verify_frozen():
        current = actor.base.state_dict()
        if any(not torch.equal(v, current[k].detach().cpu()) for k, v in frozen.items()):
            raise RuntimeError('Frozen encoder/Critic changed')

    def validate(epoch, index):
        nonlocal baseline, trainbaseline, best, bestpath
        report['status'] = 'FIXED_VALIDATION'; atomic_json(out/'report.json', report)
        val, nodes = score(actor, data, validation, device, baseline or None)
        tr, trnodes = score(actor, data, probes, device, trainbaseline or None)
        if not baseline:
            baseline, trainbaseline = nodes, trnodes
        value = macro(val)
        item = dict(epoch=epoch, games=index, validation=val, train_probe=tr, macro_nll=value,
                    updates=report['updates'], base_labels=report['base_labels'], extra_labels=report['extra_labels'])
        report['metrics'].append(item)
        name = 'initial.pt' if epoch == 0 else f'epoch-{epoch}-game-{index:03d}.pt'
        if value < best:
            best, bestpath = value, name
        report.update(best_checkpoint=bestpath, best_macro_nll=best)
        checkpoint(name, epoch, index)
        verify_frozen()
        print('VALIDATED', epoch, index, value, flush=True)

    try:
        ep = next(data.episodes(games[0])); x = torch.as_tensor(ep['obs'][:128], device=device)
        starts = x.new_zeros(len(x)); starts[0] = 1
        zero = lambda: tuple(torch.zeros(1, 1, 256, device=device) for _ in range(2))
        actor.set_training_mode(False)
        with torch.no_grad():
            old = causal_actor_distribution(actor.base, x[:, :1481], zero(), starts)[0].distribution.probs
            new = causal_actor_distribution(actor, x, zero(), starts)[0].distribution.probs
        if not torch.equal(old, new):
            raise RuntimeError('Zero-output history migration changed BC1600 initial policy')
        report['initial_policy_identity'] = True
        validate(0, 0)
        for epoch, order in enumerate(orders, 1):
            epoch_base, epoch_extra = Counter(), Counter()
            for number, game in enumerate(order, 1):
                started = time.perf_counter(); candidates = []; base_count = 0
                report['status'] = 'TRAINING'
                def update(ep, at, end, group, indices, stream):
                    audit = report['updates'] % 100 == 0
                    before = ({name: [p.detach().clone() for p in ps]
                               for name, ps in parameter_groups(actor).items()} if audit else None)
                    row = step(actor, optimizer, ep, at, end, indices, device)
                    if row is None:
                        raise RuntimeError('An admitted label did not update')
                    report['updates'] += 1
                    if audit:
                        delta = {}
                        for name, ps in parameter_groups(actor).items():
                            squared = sum(float(((p.detach()-b)**2).sum()) for p, b in zip(ps, before[name]))
                            count = sum(p.numel() for p in ps)
                            delta[name] = dict(L2=squared**.5, RMS=(squared/count)**.5)
                        with torch.no_grad():
                            obs, st, starts = distribution_at(actor, ep, at, end, device)
                            dist, _ = causal_actor_distribution(actor, obs, st, starts)
                            target = torch.as_tensor(ep['acceptable_actions'][indices], device=device)
                            lp = dist.distribution.logits[torch.as_tensor(np.asarray(indices)-at, device=device)]
                            post = -torch.logsumexp(lp.masked_fill(~target, -torch.inf), 1).mean()
                        row['functional_update'] = dict(parameter_delta=delta, before_nll=row['nll'],
                            after_nll=float(post), note='Same real window with updated complete causal prefix; diagnostic only')
                    gradient_log.write(json.dumps(dict(update=report['updates'], epoch=epoch,
                        game=game, stream=stream, group=group, start=at, **row))+'\n')
                    return row
                for ep in data.episodes(game):
                    for at in range(0, len(ep['obs']), 256):
                        end = min(at+256, len(ep['obs']))
                        for group in GROUPS:
                            ids = np.flatnonzero(ep['branch_masks'][group][at:end])+at
                            if not len(ids):
                                continue
                            row = update(ep, at, end, group, ids, 'base')
                            wrong = set(row['incorrect_indices'])
                            base_count += len(ids); epoch_base[group] += len(ids)
                            for i in ids:
                                if int(i) in wrong or command_of(ep['contexts'][i]) in RARE:
                                    candidates.append(candidate(ep, int(i), group))
                chosen = select_replay(candidates, base_count//4, rng)
                lookup = defaultdict(lambda: defaultdict(list))
                for c in chosen:
                    lookup[(c['phase'], c['seat'])][(c['index']//256*256, c['group'])].append(c['index'])
                consumed = 0
                if chosen:
                    for ep in data.episodes(game):
                        for (at, group), ids in sorted(lookup.get((ep['phase'], ep['seat']), {}).items()):
                            update(ep, at, min(at+256, len(ep['obs'])), group, sorted(ids), 'replay')
                            epoch_extra[group] += len(ids); consumed += len(ids)
                if consumed != len(chosen) or consumed > base_count//4:
                    raise RuntimeError('Replay quota or actual label consumption mismatch')
                report['games_completed'] += 1
                report['base_labels'] += base_count; report['extra_labels'] += consumed
                report.update(epoch=epoch, game_in_epoch=number, last_game_seconds=time.perf_counter()-started,
                              epoch_base=dict(epoch_base), epoch_extra=dict(epoch_extra))
                coverage_log.write(json.dumps(dict(epoch=epoch, game=game, base_labels=base_count,
                    replay=chosen, replay_labels=consumed, quota=base_count//4))+'\n')
                gradient_log.flush(); coverage_log.flush(); verify_frozen()
                if args.smoke or number == 20 or number % 100 == 0 or number == len(order):
                    validate(epoch, number)
                if number % 20 == 0 or number == len(order):
                    checkpoint('latest.pt', epoch, number)
                if number % 100 == 0 or number == len(order):
                    for path, digest in pins.items():
                        check_file(ROOT/path, digest)
                atomic_json(out/'report.json', report)
                print('TRAINED', epoch, number, game, report['updates'], flush=True)
            if not args.smoke and sum(epoch_base.values()) != 180957:
                raise RuntimeError('A full original training epoch omitted/duplicated labels')
            report['epochs_completed'].append(dict(epoch=epoch, base=dict(epoch_base), extra=dict(epoch_extra)))
        checkpoint('final.pt', len(orders), len(games))
        restored, payload = load_actor(out/'final.pt', device)
        restored_opt = optimizer_for(restored); restored_opt.load_state_dict(payload['optimizer'])
        if not tree_equal(optimizer.state_dict(), restored_opt.state_dict()):
            raise RuntimeError('Adam state restore mismatch')
        if any(not torch.equal(v, restored.state_dict()[k]) for k, v in actor.state_dict().items()):
            raise RuntimeError('Policy state restore mismatch')
        verify_frozen(); check_file(source, SOURCE_SHA)
        report.update(status='PASS_FACTUAL_HISTORY_BC_SMOKE' if args.smoke else 'PASS_FACTUAL_HISTORY_BC',
                      finished=time.time(), checkpoint_restore=True, frozen_verified=True)
    except BaseException as error:
        import traceback
        report.update(status='FAIL', error=repr(error), traceback=traceback.format_exc())
        raise
    finally:
        gradient_log.close(); coverage_log.close()
        atomic_json(out/'report.json', report)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--prepared', type=Path, required=True)
    p.add_argument('--smoke', action='store_true')
    train(p.parse_args())
