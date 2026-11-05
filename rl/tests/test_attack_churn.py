import numpy as np
import torch

from soku_rl.rl.attack_churn import AttackChurnBatch, AttackChurnIndex, FAMILIES
from soku_rl.rl.teacher_churn import TeacherChurnConfig
from soku_rl.policy.action63 import ACTIONS


def test_attack_rotation_covers_all_families_and_keeps_charge_equivalence():
    index = AttackChurnIndex.__new__(AttackChurnIndex)
    index.order = sorted(FAMILIES)
    config = TeacherChurnConfig(.5)
    first_sweep = [index.batch(config, 7, step).families
                   for step in range((len(index.order) + 2) // 3)]
    assert set().union(*first_sweep) == set(index.order)
    assert all(len(set(batch)) == len(batch) == 3 for batch in first_sweep)
    assert [ACTIONS[i] for i in FAMILIES["hold2B"]] == ["hold2B_24", "hold2B_48"]
    assert "6move" not in FAMILIES and "7D" not in FAMILIES


def test_only_agreed_attack_windows_enter_loss_and_attempts_are_counted():
    class Window:
        def __init__(self, family, agreed, penalty):
            self.source = dict(family=family)
            self.indices = [0]
            self.agreed = torch.tensor([agreed])
            self.penalty = penalty
            self.teacher_sets = np.zeros((1, 63), dtype=bool)
            self.teacher_sets[0, FAMILIES[family]] = True

        def begin(self, _):
            self.baseline = torch.zeros(int(self.agreed.sum()))

        def loss(self, _):
            assert self.agreed.any()
            return torch.tensor(float(self.penalty))

        def audit(self, _):
            return dict(self.source, protected=1, violations=0, changed_to_non_teacher=0,
                        max_log_mass_drop=0.)

    class Index:
        def candidates(self, family, *_):
            yield Window(family, False, 99.)
            if family != "623B":
                yield Window(family, True, 1. if family == "hold2B" else 3.)

    batch = AttackChurnBatch(Index(), TeacherChurnConfig(.5), ["hold2B", "66A", "623B"], None)
    batch.begin(None)
    assert batch.loss(None).item() == 2.
    audit = batch.audit(None)
    assert audit["sampled"] == 5 and audit["protected"] == 2
    assert audit["teacher_types"]["623B"] == 1 and "623B" not in audit["protected_types"]
    assert audit["protected_types"]["hold2B_24"] == audit["protected_types"]["hold2B_48"] == 1
