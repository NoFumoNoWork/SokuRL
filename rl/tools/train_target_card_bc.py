"""Fresh slot-targeted aBC from the zero-PPO attention-free migration of PPO5000."""

import argparse
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
import subprocess

import numpy as np
import torch
from torch.nn import functional as F

from probe_full_bo3_card_bc import BLOCK, observations, rms
from train_full_bo3_card_bc import load_matches
from soku_rl.rl.card_hand_residual import (HAND_START, RecurrentTargetCardResidual,
                                           SharedTargetCardResidual, shared_actor_features)
from soku_rl.rl.event_dataset import sha256
from soku_rl.rl.factual_history_ppo import FactualHistoryPPO
from soku_rl.rl.factual_no_attention import NoAttentionPPO
from soku_rl.rl.source_stream import atomic_json
from soku_rl.rl.target_card_bc import target_card_labels
from soku_rl.rl.factual65_policy import FORWARD_BUFFER_VERSION


CLASSES = ("prepare_none", "prepare_slot", "cast_none", "cast_slot")
SEED = 20261117
SHARED_ARCHITECTURE = 'target_card_shared_ppo5000'


class SharedActorBC(torch.nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base.eval().requires_grad_(False)
        self.residual = SharedTargetCardResidual()

    def train(self, mode=True):
        super().train(mode)
        self.base.eval()
        return self

    @torch.no_grad()
    def encode(self, observations, state):
        if state is None:
            state = tuple(observations.new_zeros(self.base.lstm_hidden_state_shape) for _ in range(2))
        return shared_actor_features(self.base, observations, state,
                                     observations.new_zeros(len(observations)))


@dataclass
class CachedCardSeat:
    labels: np.ndarray
    hand: np.ndarray
    actor: np.ndarray
    used: np.ndarray


def shared_matches(head, cache, archive, rows, uses, device, *, supervised_epochs=0):
    """Compute the frozen Actor over every frame once, then keep only labeled rows."""
    for start in range(0, len(rows), 4):
        group = rows[start:start+4]
        missing = [row for row in group if row['seed'] not in cache]
        for seed, seats in load_matches(archive, missing, uses):
            rngs = [np.random.default_rng([seed, epoch]) for epoch in range(1, supervised_epochs + 1)]
            match = []
            for seq in seats:
                labels = np.stack([choose_targets(seq, rng) for rng in rngs] if rngs else
                                  [target_card_labels(seq)])
                keep = (labels >= 0).any(axis=(0, 2))
                actors, state = [], None
                for left in range(0, len(keep), 512):
                    right = min(left + 512, len(keep))
                    obs = torch.as_tensor(seq.observations[left:right], device=device)
                    actor, state = head.encode(obs, state)
                    actors.append(actor.cpu().numpy()[keep[left:right]])
                match.append(CachedCardSeat(labels[:, keep].astype(np.int8),
                                            seq.observations[keep, HAND_START:HAND_START+10],
                                            np.concatenate(actors), seq.history[keep]))
            cache[seed] = match
        for row in group:
            yield row['seed'], cache[row['seed']]


def trainable_head(head):
    return head.residual if isinstance(head, SharedActorBC) else head


def read(path):
    return json.loads(Path(path).read_bytes())


def choose_targets(seq, rng):
    y = target_card_labels(seq)
    visible = (seq.observations[:, HAND_START:HAND_START + 10:2] >= 0).sum(axis=1)
    keep = y > 0
    for head, region, budget in (
        (0, visible >= 2, 48), (1, (visible > 0) & ~seq.unavailable, 32),
        (1, (visible > 0) & seq.unavailable, 16),
    ):
        indices = np.flatnonzero(region & (y[:, head] == 0))
        keep[rng.choice(indices, min(budget, len(indices)), replace=False), head] = True
    y[~keep] = -1
    return y


def accumulate(head, seats, device, optimizer=None, rng=None, *, epoch=1):
    shared = isinstance(head, SharedActorBC)
    if shared:
        y = [seq.labels[epoch-1] for seq in seats]
    else:
        y = [choose_targets(seq, rng) if optimizer is not None else target_card_labels(seq) for seq in seats]
    counts = [sum(int((a[:, h] > 0 if positive else a[:, h] == 0).sum()) for a in y)
              for h in range(2) for positive in (False, True)]
    totals = Counter(dict(zip(CLASSES, counts, strict=True)))
    training = optimizer is not None and any(counts)
    if training:
        optimizer.zero_grad(set_to_none=True)
    head.train(training)
    for seq, labels in zip(seats, y, strict=True):
        state = None
        block = 4096 if shared else BLOCK
        for left in range(0, len(labels), block):
            right = min(left + block, len(labels))
            targets = torch.as_tensor(labels[left:right], device=device, dtype=torch.long)
            update = training and bool((labels[left:right] >= 0).any())
            with torch.set_grad_enabled(update):
                if shared:
                    values = tuple(torch.as_tensor(part[left:right], device=device)
                                   for part in (seq.hand, seq.actor, seq.used))
                    scores = head.residual.from_hand(*values)
                else:
                    scores, state = head(*observations(seq, left, right, device), state)
                logits = F.pad(scores, (1, 0))
                losses = []
                for i, name in enumerate(CLASSES):
                    col = i // 2
                    chosen = targets[:, col] > 0 if i % 2 else targets[:, col] == 0
                    if not chosen.any():
                        continue
                    x, labels_at_head = logits[chosen, col], targets[chosen, col]
                    loss = F.cross_entropy(x, labels_at_head, reduction="sum")
                    if not torch.isfinite(loss):
                        raise ValueError(f"Nonfinite loss in {name}")
                    totals[name + "_nll_sum"] += float(loss.detach())
                    totals[name + "_top1"] += int((x.argmax(1) == labels_at_head).sum())
                    if i % 2:
                        for slot in labels_at_head.unique().tolist():
                            matching = labels_at_head == slot
                            totals[f"{name}_{slot}_n"] += int(matching.sum())
                            totals[f"{name}_{slot}_top1"] += int((matching & (x.argmax(1) == slot)).sum())
                    if update:
                        losses.append((.3 if i % 2 else .7) * loss / counts[i] / 2)
                if losses:
                    torch.stack(losses).sum().backward()
            if state is not None:
                state = tuple(t.detach() for t in state)
    if training:
        grad = [p.grad for p in head.parameters() if p.grad is not None]
        totals["gradient_rms"] = rms(grad)
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        totals["updates"] = 1
    return totals


def validation(head, matches, device):
    total = Counter()
    for _, seats in matches:
        total.update(accumulate(head, seats, device))
    metrics = {name: dict(n=total[name], top1=total[name + "_top1"],
                          nll=total[name + "_nll_sum"] / total[name]) for name in CLASSES}
    metrics["balanced_nll"] = sum(metrics[name]["nll"] for name in CLASSES) / 4
    metrics["slots"] = {name: {str(i): dict(n=total[f"{name}_{i}_n"], top1=total[f"{name}_{i}_top1"])
                                for i in range(1, 6)} for name in ("prepare_slot", "cast_slot")}
    return metrics


def save(path, head, optimizer, report):
    pending = path.with_suffix(".pending")
    torch.save(dict(head=trainable_head(head).state_dict(), optimizer=optimizer.state_dict(), report=report), pending)
    pending.replace(path)
    return dict(path=str(path.resolve()), sha256=sha256(path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "verified_use", "migration", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--bbbc", action="store_true",
                        help="Use PPO5000 identity.json as the source and train a shared Actor card head")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    raw_path = args.archive / "report.json"
    raw, source_record = read(raw_path), read(args.migration)
    if args.bbbc:
        base = original = Path(source_record['selected_checkpoint'])
        if sha256(base) != source_record['sha256'] or source_record['checkpoint_updates'] != 28936:
            raise ValueError('Verified PPO5000 required for bBBC')
    else:
        base, original = Path(source_record['checkpoint']), Path(source_record['source'])
        if (source_record['status'] != 'COMPLETE' or sha256(base) != source_record['checkpoint_sha256']
                or sha256(original) != source_record['source_sha256']):
            raise ValueError('Unverified PPO5000 migration')
    if raw['status'] != 'COMPLETE':
        raise ValueError('Unverified BO3 archive')
    inputs = {str(p.resolve()): sha256(p) for p in (raw_path, args.verified_use, args.migration, base, original)}
    uses = {item["seed"]: item for item in read(args.verified_use)["trials"]}
    train, holdout = ([r for r in raw["sources"] if r["split"] == name] for name in ("train", "validation"))
    if args.pilot:
        train, holdout = (train[:4], holdout[:4]) if args.bbbc else (train[:48], holdout[:16])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    if args.bbbc:
        base_policy = FactualHistoryPPO.load(base, device='cpu').policy
        head = SharedActorBC(base_policy).to(device)
        head.base.lstm_actor.flatten_parameters()
    else:
        head = RecurrentTargetCardResidual(NoAttentionPPO.load(base, device='cpu').policy).to(device)
        head.lstm.flatten_parameters()
    optimizer = torch.optim.Adam(trainable_head(head).parameters(), lr=3e-4)
    args.output.mkdir(exist_ok=args.resume)
    ledger = args.output / "report.json"
    source = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    source_files = (Path(__file__), *(Path(__file__).parents[1] / "src/soku_rl/rl" / name for name in
                   ("target_card_bc.py", "full_bo3_card_data.py", "card_hand_residual.py")))
    source_hashes = {str(p.resolve()): sha256(p) for p in source_files}
    report = dict(status="RUNNING", source=source, source_hashes=source_hashes, inputs=inputs, pilot=args.pilot, device=device,
                  epochs=[], epoch=1, matches=[], baseline=None, train_bo3=len(train), heldout_bo3=len(holdout))
    if args.bbbc:
        report.update(name='bBBC', architecture=SHARED_ARCHITECTURE, base=str(base.resolve()),
                      input_executor=FORWARD_BUFFER_VERSION)
    epochs = 1 if args.pilot else 3
    train_cache, holdout_cache = {}, {}

    def matches(rows, *, training=False):
        if not args.bbbc:
            return load_matches(args.archive, rows, uses)
        return shared_matches(head, train_cache if training else holdout_cache,
                              args.archive, rows, uses, device, supervised_epochs=epochs if training else 0)
    if args.resume:
        prior = read(ledger)
        resume = prior["progress"]
        if (prior["status"] == "COMPLETE" or prior["inputs"] != inputs
                or prior["source_hashes"] != source_hashes or prior["pilot"] != args.pilot
                or (prior.get('name') == 'bBBC') != args.bbbc):
            raise ValueError("Cannot resume this run")
        if sha256(resume["path"]) != resume["sha256"]:
            raise ValueError("Resume checkpoint changed")
        saved = torch.load(resume["path"], map_location=device, weights_only=True)
        trainable_head(head).load_state_dict(saved["head"])
        optimizer.load_state_dict(saved["optimizer"])
        report.update(saved["report"], status="RUNNING", progress=resume)
    atomic_json(ledger, report)
    try:
        if report["baseline"] is None:
            report["baseline"] = validation(head, matches(holdout), device)
            atomic_json(ledger, report)
        for epoch in range(report["epoch"], epochs + 1):
            report["epoch"] = epoch
            if [m["seed"] for m in report["matches"]] != [r["seed"] for r in train[:len(report["matches"])]]:
                raise ValueError("Checkpoint roster mismatch")
            for seed, seats in matches(train[len(report["matches"]):], training=True):
                counts = accumulate(head, seats, device, optimizer, np.random.default_rng([seed, epoch]), epoch=epoch)
                report["matches"].append(dict(seed=seed, counts=dict(counts)))
                n = len(report["matches"])
                if n == 1 or n % 40 == 0 or n == len(train):
                    report["progress"] = save(args.output / f"resume-{epoch}-{n:04}.pt", head, optimizer, report)
                    atomic_json(ledger, report)
            counts = Counter()
            for match in report["matches"]:
                counts.update(match["counts"])
            metrics = validation(head, matches(holdout), device)
            name = 'bBBC' if args.bbbc else 'aBC'
            checkpoint = save(args.output / f"{name}-epoch{epoch}.pt", head, optimizer, report)
            report["epochs"].append(dict(epoch=epoch, counts=dict(counts), metrics=metrics, checkpoint=checkpoint))
            report["selected"] = min(report["epochs"], key=lambda row: row["metrics"]["balanced_nll"])
            report.update(epoch=epoch+1, matches=[])
            report["progress"] = save(args.output / f"resume-after-{epoch}.pt", head, optimizer, report)
            atomic_json(ledger, report)
        best = report["selected"]["checkpoint"]
        trainable_head(head).load_state_dict(torch.load(best["path"], map_location=device, weights_only=True)["head"], strict=True)
        if (sha256(best["path"]) != best["sha256"]
                or any(sha256(p) != digest for p, digest in (inputs | source_hashes).items())):
            raise ValueError("Selected checkpoint or source archives changed")
        report["status"] = "COMPLETE"
    except BaseException as error:
        report.update(status="FAILED", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        atomic_json(ledger, report)


if __name__ == "__main__":
    main()
