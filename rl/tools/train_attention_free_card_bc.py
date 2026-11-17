"""Train the attention-free E/F head on causal full-BO3 sequences."""

import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
import time

import torch

from train_full_bo3_card_bc import PENALTY, WEIGHTS, fit_match, load_matches, validate
from soku_rl.rl.card_hand_residual import RecurrentCardResidual
from soku_rl.rl.event_dataset import sha256
from soku_rl.rl.factual_no_attention import NoAttentionPPO, SpatialPool
from soku_rl.rl.source_stream import atomic_json


def read(path):
    return json.loads(path.read_bytes())


def evaluate(head, export, rows, uses, device):
    holdout = ((seed, seq) for seed, seqs in load_matches(export, rows, uses) for seq in seqs)
    metrics = validate(head.eval(), holdout, device)
    losses = [metrics[f"{name}_loss"] / metrics[f"{name}_n"] for name in ("ordinary", "change", "use")]
    return dict(metrics, balanced_nll=sum(w * loss for w, loss in zip(WEIGHTS, losses, strict=True)))


def save(head, optimizer, report, path):
    payload = dict(head=head.state_dict(), optimizer=optimizer.state_dict(), inputs=report["inputs"],
                   epoch=report["epoch"], matches=report["matches"], validation=report["validation"],
                   baseline=report["baseline"])
    pending = path.with_suffix(".pending")
    torch.save(payload, pending)
    pending.replace(path)
    return dict(path=str(path.resolve()), sha256=sha256(path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("export", "verified_use", "base", "migration", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    started = time.perf_counter()
    raw_path = args.export / "report.json"
    raw, migration = read(raw_path), read(args.migration)
    if raw["status"] != "COMPLETE" or len(raw["sources"]) != raw["target"] or raw["target"] > 1000:
        raise ValueError("Require the complete verified BO3 archive")
    initial = Path(migration["checkpoint"])
    paths = (raw_path, args.verified_use, args.base, args.migration, initial)
    inputs = {str(path.resolve()): sha256(path) for path in paths}
    if (migration["status"] != "COMPLETE" or inputs[str(initial.resolve())] != migration["checkpoint_sha256"]
            or not all(inputs[str(p.resolve())] in migration["inputs"].values() for p in paths[:3])):
        raise ValueError("Base, archive or migrated head differs from its verified receipt")
    uses = {item["seed"]: item for item in read(args.verified_use)["trials"]}
    train, holdout = ([r for r in raw["sources"] if r["split"] == split] for split in ("train", "validation"))
    if args.pilot:
        train, holdout = train[:2], holdout[:2]
    max_epochs = 1 if args.pilot else 3
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(20261117)
    torch.set_num_threads(2)
    base = NoAttentionPPO.load(args.base, device="cpu").policy
    head = RecurrentCardResidual(base)
    head.load_state_dict(torch.load(initial, map_location="cpu", weights_only=True)["head"], strict=True)
    if not (isinstance(base.features_extractor.spatial, SpatialPool)
            and isinstance(head.features.spatial, SpatialPool)):
        raise ValueError("Require attention-free ordinary and card branches")
    head.to(device)
    head.lstm.flatten_parameters()
    inherited = list(head.features.parameters()) + list(head.lstm.parameters())
    inherited_ids = {id(p) for p in inherited}
    new = [p for p in head.parameters() if id(p) not in inherited_ids]
    optimizer = torch.optim.Adam([dict(params=inherited, lr=1e-4), dict(params=new, lr=3e-4)])
    args.output.mkdir(exist_ok=args.resume)
    ledger = args.output / "report.json"
    source_paths = (Path(__file__), Path(__file__).with_name("train_full_bo3_card_bc.py"))
    source = {p.name: sha256(p) for p in source_paths}
    report = dict(status="RUNNING", model="aBC", inputs=inputs, source=source, pilot=args.pilot,
                  git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                  device=device, epoch=1, max_epochs=max_epochs, class_weights=WEIGHTS,
                  unavailable_penalty=PENALTY, train_bo3=len(train), holdout_bo3=len(holdout),
                  matches=[], validation=[], baseline=None)
    if args.resume:
        prior = read(ledger)
        resume = prior["progress_checkpoint"]
        path = Path(resume["path"])
        if (prior["status"] == "COMPLETE" or prior["inputs"] != inputs or prior["pilot"] != args.pilot
                or prior["source"] != source or sha256(path) != resume["sha256"]):
            raise ValueError("Cannot resume from altered inputs, code, mode or completed run")
        saved = torch.load(path, map_location=device, weights_only=True)
        head.load_state_dict(saved["head"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        report.update({k: saved[k] for k in ("epoch", "matches", "validation", "baseline")})
        report["progress_checkpoint"] = resume

    atomic_json(ledger, report)
    try:
        if report["baseline"] is None:
            report["baseline"] = evaluate(head, args.export, holdout, uses, device)
            atomic_json(ledger, report)
        for epoch in range(report["epoch"], max_epochs + 1):
            history = report["validation"]
            if history and history[-1]["metrics"]["balanced_nll"] > min(
                    row["metrics"]["balanced_nll"] for row in history):
                break
            report["epoch"] = epoch
            if [m["seed"] for m in report["matches"]] != [r["seed"] for r in train[:len(report["matches"])]]:
                raise ValueError("Checkpoint training roster mismatch")
            for seed, sequences in load_matches(args.export, train[len(report["matches"]):], uses):
                fit_match(head, optimizer, seed, sequences, device, report, sample_offset=epoch * 1000000)
                measurement = report["matches"][-1]["measured_update"]
                measurement["gradient_rms"]["pool"] = measurement["gradient_rms"].pop("transformer")
                measurement["update_rms"]["pool"] = measurement["update_rms"].pop("transformer")
                n = len(report["matches"])
                if n == 1 or n % 40 == 0 or n == len(train):
                    report["progress_checkpoint"] = save(head, optimizer, report, args.output / f"resume-{epoch}-{n:04}.pt")
                    atomic_json(ledger, report)
            totals = Counter()
            for match in report["matches"]:
                totals.update(match["counts"])
            metrics = evaluate(head, args.export, holdout, uses, device)
            checkpoint = save(head, optimizer, report, args.output / f"aBC-epoch{epoch}.pt")
            report["validation"].append(dict(epoch=epoch, counts=totals, metrics=metrics, checkpoint=checkpoint))
            best = min(report["validation"], key=lambda row: row["metrics"]["balanced_nll"])
            report["selected"] = best
            report["matches"] = []
            report["epoch"] += 1
            report["progress_checkpoint"] = save(head, optimizer, report, args.output / f"resume-after-{epoch}.pt")
            atomic_json(ledger, report)
            if best["epoch"] != epoch:
                break
        best = min(report["validation"], key=lambda row: row["metrics"]["balanced_nll"])
        path = Path(best["checkpoint"]["path"])
        saved = torch.load(path, map_location="cpu", weights_only=True)
        restored = RecurrentCardResidual(base).eval()
        restored.load_state_dict(saved["head"], strict=True)
        if (sha256(path) != best["checkpoint"]["sha256"] or
                not all(sha256(Path(name)) == digest for name, digest in inputs.items())):
            raise ValueError("Selected checkpoint or source files changed")
        report.update(status="COMPLETE", selected=best, wall_seconds=time.perf_counter() - started)
    except BaseException as error:
        report.update(status="FAILED", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        atomic_json(ledger, report)


if __name__ == "__main__":
    main()
