"""First-stage attack/defense/movement BC on the existing factual1547 Actor."""
import argparse
from collections import Counter
import copy
import json
import os
from pathlib import Path
import time
import traceback

import numpy as np
import torch

from train_hit_guard import Data
from train_factual_history_bc import pin_sources
from soku_rl.rl.action_state_history_bc import (
    load_actor, optimizer_for, save_actor, parameter_groups,
)
from soku_rl.rl.factual_history_training import FactualData, score
from soku_rl.rl.first_stage_bc import FirstStageData, GROUPS, CONTRACT, balanced_step
from soku_rl.rl.recurrent_action63 import causal_actor_distribution
from soku_rl.rl.settlement_labels import check_file, sha256
from soku_rl.rl.source_stream import atomic_json
from soku_rl.rl.source_training import tree_equal
from soku_rl.rl.bc_time_jitter import AttemptSchedule, JitterData

ROOT = Path(__file__).resolve().parents[2]
INITIAL = ROOT / "rl/runs/protected-checkpoints/261104_3680/BC_261104_3680.pt"
INITIAL_SHA = "e98aaef3d0751e28587c58d143175dd36a1107764000d1668d70346de0549b95"
PREPARED = ROOT / "rl/runs/action-state-bc-20261103/prepared"
SUPPLEMENT = ROOT / "rl/runs/defense-credit-labels-20261105/corpus"


def train(args):
    out = args.output.resolve()
    if (not out.is_relative_to(ROOT / "rl/runs") and not out.is_relative_to(Path('P:/SokuRL/runs'))) or out.exists():
        raise ValueError("Fresh project-local output required")
    out.mkdir(parents=True)
    for name in ("TEMP", "TMP", "MPLCONFIGDIR", "TORCH_HOME", "CUDA_CACHE_PATH"):
        path = out / name
        path.mkdir()
        os.environ[name] = str(path)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    device = "cuda"
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(20261105)
    rng = np.random.default_rng(20261105)
    initial = args.initial.resolve() if args.initial else INITIAL
    initial_sha = sha256(initial) if args.initial else INITIAL_SHA
    check_file(initial, initial_sha)
    if args.materials:
        from soku_rl.rl.expanded_bc_data import ExpandedData
        folder=args.materials.resolve();raw=ExpandedData(folder)
        data=FirstStageData(FactualData(raw,folder/'history'),folder/'defense',
                            expected_training_counts=raw.training_counts)
    else:
        raw = Data()
        data = FirstStageData(FactualData(raw, PREPARED), SUPPLEMENT)
    games = raw.train[:1] if args.smoke else list(raw.train)
    validation = raw.validation[:1] if args.smoke else list(raw.validation)
    probes = games if args.smoke else sorted(rng.choice(games, 16, replace=False).tolist())
    if not 1<=args.passes<=2:raise ValueError('Approved budget at most two passes')
    orders = [rng.permutation(games).tolist() for _ in range(1 if args.smoke else args.passes)]
    jitter = None
    if args.observation_jitter:
        label_budget = len(orders) * sum(sum(data.counts[g].values()) for g in games)
        jitter = JitterData(data, games, np.random.default_rng(20261106),
                            schedule=AttemptSchedule(label_budget, args.jitter_maximum))
    training_data = jitter if jitter is not None else data
    actor, initial_payload = load_actor(initial, device)
    source = Path(initial_payload["source"])
    optimizer = optimizer_for(actor)
    frozen = {key: value.detach().cpu().clone() for key, value in actor.base.state_dict().items()
              if not key.startswith(("lstm_actor.", "mlp_extractor.policy_net.", "action_net.", "state_branch."))}
    pins = pin_sources(out)
    config = dict(contract=CONTRACT, initial=str(initial), initial_sha256=initial_sha,
        actor_schema="factual_action_history_actor_bc1547_v1",
        train_games=games, validation_games=validation, train_probes=probes,
        epochs=len(orders), sequence_length=256, seed=20261105,
        training_counts=data.training_counts, class_weights=data.class_weights,
        window_normalizer=data.window_normalizer,
        objective="sum(class_inventory_weight * node_NLL) / fixed_mean_labels_per_nonempty_window",
        supplementary_report_sha256=data.report_sha256, extra_replay=False,
        teacher_counter_records="diagnostic metadata only; no signed loss",
        learning_rates={group["group_name"]: group["lr"] for group in optimizer.param_groups},
        selection="lowest fixed74 macro NLL across attack/defense/movement, including initial",
        fresh_optimizer=True, early_stopping=False, reflection=False, sealed_test_used=False)
    config['observation_jitter'] = (dict(enabled=True, initial=jitter.state_dict(),
        maximum_shift_frames=2, validation_augmented=False,
        labels_and_weights_unchanged=True) if jitter is not None else dict(enabled=False))
    atomic_json(out / "config.json", config)
    report = dict(status="PREPARING", contract=CONTRACT, pid=os.getpid(), started=time.time(),
        smoke=args.smoke, games_completed=0, updates=0, labels=0, class_visits={},
        metrics=[], epochs_completed=[], best_macro_nll=None, best_checkpoint=None)
    best = float("inf")
    baseline = None

    def verify_frozen():
        if any(not torch.equal(value, actor.base.state_dict()[key].detach().cpu())
               for key, value in frozen.items()):
            raise RuntimeError("Frozen spatial encoder/Critic changed")

    def checkpoint(name, epoch, cursor):
        progress = dict(config=config, report=copy.deepcopy(report), orders=orders, epoch=epoch,
            next_game=cursor, numpy_rng=rng.bit_generator.state, torch_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state_all(), source_files=pins,
            initial_checkpoint_sha256=initial_sha, complete_game_boundary=True)
        if jitter is not None:
            progress['observation_jitter'] = jitter.state_dict()
        save_actor(out / name, actor, source, optimizer, progress)
        atomic_json(out / (name + ".receipt.json"), dict(sha256=sha256(out / name),
            epoch=epoch, game=cursor, updates=report["updates"], contract=CONTRACT))

    def validate(epoch, cursor):
        nonlocal best, baseline
        report["status"] = "FIXED_VALIDATION"
        atomic_json(out / "report.json", report)
        val, nodes = score(actor, data, validation, device, baseline)
        probe, _ = score(actor, data, probes, device)
        if baseline is None:
            baseline = nodes
        macro = float(np.mean([val["groups"][g]["nll"] for g in GROUPS]))
        name = "initial.pt" if epoch == 0 else f"epoch-{epoch}-game-{cursor:03d}.pt"
        report["metrics"].append(dict(epoch=epoch, game=cursor, updates=report["updates"],
            validation=val, train_probe=probe, macro_nll=macro))
        if macro < best:
            best = macro
            report.update(best_macro_nll=best, best_checkpoint=name)
        checkpoint(name, epoch, cursor)
        verify_frozen()
        atomic_json(out / "report.json", report)
        print("VALIDATED", epoch, cursor, macro, flush=True)

    log = (out / "updates.jsonl").open("x")
    try:
        ep = next(data.episodes(games[0]))
        reference, _ = load_actor(initial, device)
        actor.set_training_mode(False)
        reference.set_training_mode(False)
        x = torch.tensor(ep["obs"][:128], device=device)
        starts = x.new_zeros(len(x))
        starts[0] = 1
        zero = lambda: tuple(torch.zeros(1, 1, 256, device=device) for _ in range(2))
        with torch.no_grad():
            actual = causal_actor_distribution(actor, x, zero(), starts)[0].distribution.probs
            expected = causal_actor_distribution(reference, x, zero(), starts)[0].distribution.probs
        if not torch.equal(actual, expected):
            raise RuntimeError("Initial BC3680 policy changed")
        del reference
        report["initial_policy_exact"] = True
        validate(0, 0)
        for epoch, order in enumerate(orders, 1):
            visits = Counter()
            for cursor, game in enumerate(order, 1):
                report["status"] = "TRAINING"
                atomic_json(out / "report.json", report)
                game_visits = Counter()
                for ep in training_data.episodes(game):
                    for start in range(0, len(ep["obs"]), 256):
                        end = min(start + 256, len(ep["obs"]))
                        step = jitter.balanced_step if jitter is not None else balanced_step
                        result = step(actor, optimizer, ep, start, end,
                                               data.class_weights, data.window_normalizer, device)
                        if result is None:
                            continue
                        report["updates"] += 1
                        report["labels"] += result["labels"]
                        for group, values in result["groups"].items():
                            visits[group] += values["labels"]
                            game_visits[group] += values["labels"]
                        if jitter is not None or report["updates"] % 100 == 0:
                            log.write(json.dumps(dict(update=report["updates"], game=game,
                                epoch=epoch, **result)) + chr(10))
                            log.flush()
                if game_visits != data.counts[game]:
                    raise RuntimeError("A game lost or duplicated supervised targets")
                report["games_completed"] += 1
                report["class_visits"] = dict(visits)
                if cursor % 20 == 0 or cursor == len(order):
                    verify_frozen()
                    checkpoint("latest.pt", epoch, cursor)
                if cursor == 20 or cursor % 100 == 0 or cursor == len(order):
                    validate(epoch, cursor)
                atomic_json(out / "report.json", report)
                print("TRAINED", epoch, cursor, report["updates"], flush=True)
            if not args.smoke and visits != Counter(data.training_counts):
                raise RuntimeError("Full-pass class coverage mismatch")
            report["epochs_completed"].append(dict(epoch=epoch, class_visits=dict(visits)))
        checkpoint("final.pt", len(orders), len(games))
        restored, payload = load_actor(out / "final.pt", device)
        restored_optimizer = optimizer_for(restored)
        restored_optimizer.load_state_dict(payload["optimizer"])
        if not tree_equal(optimizer.state_dict(), restored_optimizer.state_dict()):
            raise RuntimeError("Adam restore mismatch")
        if any(not torch.equal(value, restored.state_dict()[key])
               for key, value in actor.state_dict().items()):
            raise RuntimeError("Actor restore mismatch")
        if jitter is not None:
            restored_jitter = JitterData(data, games, np.random.default_rng(0),
                schedule=AttemptSchedule(jitter.schedule.ramp_labels, args.jitter_maximum))
            restored_jitter.load_state_dict(payload['progress']['observation_jitter'])
            if not tree_equal(jitter.state_dict(), restored_jitter.state_dict()):
                raise RuntimeError('Observation jitter restore mismatch')
            if jitter.schedule.consumed_labels != report['labels']:
                raise RuntimeError('Observation jitter label counter mismatch')
        for path, digest in pins.items():
            check_file(ROOT / path, digest)
        check_file(initial, initial_sha)
        verify_frozen()
        report.update(status="PASS_SMOKE" if args.smoke else "PASS_BC",
            finished=time.time(), frozen_verified=True, checkpoint_restore=True)
    except BaseException as error:
        report.update(status="FAIL", error=repr(error), traceback=traceback.format_exc())
        raise
    finally:
        log.close()
        atomic_json(out / "report.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument('--materials',type=Path)
    parser.add_argument('--initial',type=Path)
    parser.add_argument('--passes',type=int,default=2)
    parser.add_argument('--observation-jitter', action='store_true',
                        help='Opt in to bounded individual observation replacement; labels unchanged')
    parser.add_argument('--jitter-maximum', type=float, default=.8)
    train(parser.parse_args())
