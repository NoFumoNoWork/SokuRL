"""Attack-stratified use of the existing train-only GodAI action sets."""
from collections import Counter

import numpy as np
import torch

from soku_rl.policy.action63 import ACTIONS, HAS_ATTACK
from .settlement_labels import check_file, read_json
from .teacher_churn import TeacherChurnBatch


FAMILIES = {}
for action, name in enumerate(ACTIONS):
    if HAS_ATTACK[action]:
        family = name.removesuffix("_24").removesuffix("_48")
        FAMILIES.setdefault(family, []).append(action)


class AttackChurnIndex:
    families_per_rollout = 3
    attempts_per_family = 6

    def __init__(self, data, folder, bank_sha):
        self.data = data
        report = read_json(folder / "report.json")
        self.games = report["selected"]["train"]
        if (report["status"] != "PASS_OFFLINE_RETRIEVAL_MEASUREMENT"
                or report["sealed_test_used"] or set(self.games) != set(data.train)
                or len(self.games) != len(data.train)
                or set(self.games).intersection(data.validation)):
            raise ValueError("Attack Churn requires the exact admitted training split")
        check_file(folder / "train.npz", bank_sha)
        with np.load(folder / "train.npz", allow_pickle=False) as bank:
            self.targets = bank["targets"]
            self.game = bank["game"]
            self.seat = bank["seat"]
            self.frame = bank["frame"]
            self.chain = bank["chain"]
            self.group = bank["group"]
        self.rows = {name: np.flatnonzero(self.targets[:, ids].any(axis=1))
                     for name, ids in FAMILIES.items()}
        self.order = sorted((name for name, rows in self.rows.items() if len(rows)),
                            key=lambda name: (len(self.rows[name]), name))
        if not self.order:
            raise ValueError("No admitted attack reference targets")
        self.inventory = {ACTIONS[i]: int(self.targets[:, i].sum())
                          for ids in FAMILIES.values() for i in ids}

    def batch(self, config, seed, rollout):
        start = rollout * self.families_per_rollout
        families = [self.order[i % len(self.order)]
                    for i in range(start, start + min(len(self.order), self.families_per_rollout))]
        rng = np.random.default_rng(np.random.SeedSequence([seed, rollout, 0x4154544B]))
        return AttackChurnBatch(self, config, families, rng)

    def candidates(self, family, config, rng):
        pool = self.rows[family]
        tried_groups = set()
        for _ in range(self.attempts_per_family):
            if not len(pool):
                break
            groups = set(np.unique(self.group[pool]))
            group = rng.choice(sorted(groups - tried_groups or groups))
            tried_groups.add(group)
            row = int(rng.choice(pool[self.group[pool] == group]))
            game_id, seat, frame = int(self.game[row]), int(self.seat[row]), int(self.frame[row])
            game, phase = self.games[game_id], frame % 4
            start = (frame // 4) // config.window * config.window
            same_window = pool[(self.game[pool] == game_id) & (self.seat[pool] == seat)
                               & (self.frame[pool] % 4 == phase)
                               & (self.frame[pool] // (4 * config.window) == start // config.window)]
            rows = [row]
            chains = {self.chain[row]}
            for other in rng.permutation(same_window):
                if len(rows) >= config.max_nodes:
                    break
                if self.chain[other] not in chains:
                    chains.add(self.chain[other])
                    rows.append(int(other))
            rows.sort(key=lambda i: self.frame[i])
            indices = self.frame[rows] // 4
            episode = next((ep for ep in self.data.episodes(game)
                            if ep["seat"] == seat and ep["phase"] == phase), None)
            if (episode is None or not episode["valid"][indices].all()
                    or not np.array_equal(episode["acceptable_actions"][indices], self.targets[rows])):
                raise ValueError("Attack bank and causal source targets differ")
            end = min(start + config.window, len(episode["obs"]))
            source = dict(game=game, seat=seat, phase=phase, indices=indices.tolist(),
                          family=family, center_group=str(group))
            yield TeacherChurnBatch(config, episode["obs"][:end], start, indices,
                                   self.targets[rows], source)
            pool = pool[self.game[pool] != game_id]


class AttackChurnBatch:
    """Equal weight per selected attack family, only on initially agreed nodes."""

    def __init__(self, index, config, families, rng):
        self.index = index
        self.config = config
        self.families = families
        self.rng = rng
        self.attempts = {}
        self.selected = []
        self.sampled_types = Counter()

    def begin(self, policy):
        if self.attempts:
            raise RuntimeError("Attack Churn batch already used")
        for family in self.families:
            tried = self.attempts[family] = []
            for batch in self.index.candidates(family, self.config, self.rng):
                batch.begin(policy)
                self.sampled_types.update({ACTIONS[i]: int(n) for i, n in enumerate(batch.teacher_sets.sum(axis=0)) if n})
                tried.append(dict(batch.source, sampled=len(batch.indices), protected=len(batch.baseline)))
                if len(batch.baseline):
                    self.selected.append(batch)
                    break

    def loss(self, policy):
        if not self.attempts:
            raise RuntimeError("Capture attack Churn baseline first")
        if not self.selected:
            return None
        return torch.stack([batch.loss(policy) for batch in self.selected]).mean()

    def audit(self, policy):
        selected = [batch.audit(policy) for batch in self.selected]
        protected_types = Counter()
        for batch in self.selected:
            targets = batch.teacher_sets[batch.agreed.cpu().numpy()]
            protected_types.update({ACTIONS[i]: int(n) for i, n in enumerate(targets.sum(axis=0)) if n})
        attempts = [attempt for group in self.attempts.values() for attempt in group]
        return dict(sampled=sum(x["sampled"] for x in attempts),
                    protected=sum(x["protected"] for x in selected),
                    max_log_mass_drop=max((x["max_log_mass_drop"] for x in selected), default=0.),
                    violations=sum(x["violations"] for x in selected),
                    changed_to_non_teacher=sum(x["changed_to_non_teacher"] for x in selected),
                    attempted_families=list(self.attempts), protected_families=[x["family"] for x in selected],
                    attempts=self.attempts, windows=selected, teacher_types=dict(self.sampled_types),
                    protected_types=dict(protected_types))
