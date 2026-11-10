"""Causal defense overlays and fixed class-normalized first-stage Actor BC."""
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from .action_state_history_bc import distribution_at, parameter_groups
from .recurrent_action63 import causal_actor_distribution
from .settlement_labels import check_file, read_json, sha256

GROUPS = ("attack", "defense", "movement")
CONTRACT = "factual1547_first_stage_three_class_bc_v1"


class FirstStageData:
    def __init__(self, factual, supplement, *, expected_training_counts=None):
        self.factual = factual
        self.base = factual.base
        self.folder = Path(supplement)
        report = read_json(self.folder / "report.json")
        expected = set(self.base.train + self.base.validation)
        if report["status"] != "PASS" or report["target_games"] != len(expected):
            raise ValueError("Complete train/validation supplement required")
        self.supplements = {}
        self.counts = {}
        self.windows = {}
        self.hashes = {}
        for item in report["files"]:
            path = self.folder / item["path"]
            check_file(path, item["sha256"])
            extra = read_json(path)
            game = extra["game_id"]
            if game not in expected or game in self.supplements:
                raise ValueError("Duplicate, missing, or sealed game")
            original = self.base.shard(game)
            entry = self.base.entries[game]
            if extra["labels_sha256"] != entry["labels_sha256"]:
                raise ValueError("Supplement uses different original labels")
            labels = {(label["seat"], label["frame"]): label for label in original["labels"]}
            defense = {(row["seat"], row["frame"]): row for row in extra["defense"]}
            if len(defense) != len(extra["defense"]):
                raise ValueError("Duplicate defense onset")
            counts = Counter()
            keys = set(labels) | set(defense)
            for key in keys:
                if key in defense:
                    row = defense[key]
                    if key in labels and row["action"] not in labels[key]["acceptable_actions"]:
                        raise ValueError("Conflicting defense target")
                    counts["defense"] += 1
                else:
                    counts["attack" if labels[key]["group"] == "attack" else "movement"] += 1
            windows = {(seat, frame % 4, frame // 4 // 256) for seat, frame in keys}
            self.counts[game] = counts
            self.windows[game] = len(windows)
            self.supplements[game] = defense
            self.hashes[str(path)] = item["sha256"]
        if set(self.supplements) != expected:
            raise ValueError("Train/validation membership changed")
        totals = Counter()
        for game in self.base.train:
            totals.update(self.counts[game])
        inventory = (Counter(attack=138978, defense=28664, movement=41979)
                     if expected_training_counts is None else Counter(expected_training_counts))
        if set(inventory) != set(GROUPS) or any(v <= 0 for v in inventory.values()) or totals != inventory:
            raise ValueError("Unexpected complete first-stage inventory")
        self.training_counts = dict(totals)
        total = sum(totals.values())
        self.class_weights = {group: total / (len(GROUPS) * totals[group]) for group in GROUPS}
        self.window_normalizer = total / sum(self.windows[g] for g in self.base.train)
        self.report_sha256 = sha256(self.folder / "report.json")

    def episodes(self, game):
        extra = self.supplements[game]
        visited = set()
        for original in self.factual.episodes(game):
            episode = dict(original)
            targets = original["acceptable_actions"].copy()
            actions = original["actions"].copy()
            contexts = list(original["contexts"])
            groups = np.full(len(targets), "unlabelled", dtype="<U12")
            for index in np.flatnonzero(original["valid"]):
                label = contexts[index]
                groups[index] = "attack" if label["group"] == "attack" else "movement"
            for key, row in extra.items():
                seat, frame = key
                if seat != original["seat"] or frame % 4 != original["phase"]:
                    continue
                index = frame // 4
                if not 0 <= index < len(targets):
                    raise ValueError("Supplement frame outside feature sequence")
                if targets[index].any() and not targets[index, row["action"]]:
                    raise ValueError("Defense conflicts at feature attachment")
                targets[index, row["action"]] = True
                actions[index] = row["action"]
                contexts[index] = dict(row, group="defense", training_group="defense",
                                       acceptable_actions=[row["action"]])
                groups[index] = "defense"
                visited.add(key)
            episode.update(acceptable_actions=targets, actions=actions, valid=targets.any(1),
                           contexts=contexts, branch_groups=groups,
                           branch_masks={g: groups == g for g in GROUPS})
            yield episode
        if visited != set(extra):
            raise ValueError("Defense overlay lost a frame or seat")


def balanced_step(actor, optimizer, episode, start, end, weights, normalizer, device):
    """One Adam step; summed class-weighted losses with a fixed window scale.

    Across a full pass each class sums to the same objective coefficient.
    Weights and normalizer depend only on the frozen training inventory.
    """
    indices = np.flatnonzero(episode["valid"][start:end]) + start
    if not len(indices):
        return None
    obs, state, starts = distribution_at(actor, episode, start, end, device)
    actor.set_training_mode(True)
    targets = torch.as_tensor(episode["acceptable_actions"][indices], device=device)
    local = torch.as_tensor(indices - start, device=device)
    if (targets & ~actor.action_masks(obs[local])).any():
        raise ValueError("Supervised target outside character vocabulary")
    dist, _ = causal_actor_distribution(actor, obs, state, starts)
    logp = dist.distribution.logits[local]
    losses = -torch.logsumexp(logp.masked_fill(~targets, -torch.inf), dim=1)
    names = episode["branch_groups"][indices]
    factors = losses.new_tensor([weights[str(group)] for group in names])
    loss = (losses * factors).sum() / normalizer
    if not torch.isfinite(loss):
        raise RuntimeError("Nonfinite first-stage loss")
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    norms = {name: float(torch.nn.utils.clip_grad_norm_(params, .5, error_if_nonfinite=True))
             for name, params in parameter_groups(actor).items()}
    optimizer.step()
    correct = targets[torch.arange(len(indices), device=device), logp.argmax(1)]
    groups = {}
    for group in GROUPS:
        chosen = torch.as_tensor(names == group, device=device)
        if chosen.any():
            groups[group] = dict(labels=int(chosen.sum()), nll=float(losses[chosen].detach().mean()),
                                 correct=int(correct[chosen].sum()))
    return dict(labels=len(indices), loss=float(loss.detach()), groups=groups, gradient_norms=norms)
