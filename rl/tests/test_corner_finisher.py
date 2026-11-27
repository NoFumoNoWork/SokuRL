import json
import sys
from types import SimpleNamespace

import pytest
import torch
from torch.distributions import Categorical

from soku_rl.rl.corner_finisher import CornerFinisher
from soku_rl.rl.danger_contract import FIGHTER_WIDTH
from soku_rl.rl.target_card_ppo import OBSERVATION_WIDTH


class CountingPolicy(torch.nn.Module):
    lstm_hidden_state_shape = (1, 1, 1)

    def get_distribution(self, obs, states, starts):
        step = int(states[0].item())
        categorical = Categorical(probs=torch.eye(4)[step % 4].unsqueeze(0))
        categorized = SimpleNamespace(distribution=categorical, log_prob=categorical.log_prob)
        return categorized, tuple(s + 1 for s in states)


def select(router, slots, positions, starts=None):
    obs = torch.zeros(len(slots), OBSERVATION_WIDTH)
    for row, (hp, own, target) in zip(obs, positions):
        row[8], row[8 + FIGHTER_WIDTH], row[12 + FIGHTER_WIDTH] = own, target, hp
    actions = torch.full((len(slots),), -1)
    logp = torch.full((len(slots),), -10.0)
    router.apply(slots, obs, torch.tensor(starts or [False] * len(slots)), actions, logp)
    assert torch.equal(actions == -1, logp == -10.0)
    return actions.tolist()


def test_thresholds_and_physical_lane_state():
    router = CornerFinisher(CountingPolicy(), 123)
    assert select(router, [1, 4, 5], [(501, 100, 100), (500, 260, 100), (500, 1019, 1180)]) == [-1, 0, -1]
    assert select(router, [4, 5], [(300, 400, 600), (500, 1020, 1180)]) == [1, 0]
    assert select(router, [5, 4], [(300, 600, 600), (0, 200, 100)]) == [1, -1]
    assert select(router, [5], [(100, 100, 100)], [True]) == [0]
    assert select(router, [4], [(1, 100, 100)]) == [0]
    assert router.counts == {"entries": 4, "expert_decisions": 6}


def test_duplicate_lanes_rejected():
    router = CornerFinisher(CountingPolicy(), 123)
    with pytest.raises(ValueError, match="distinct active lane"):
        select(router, [1, 1], [(500, 100, 100)] * 2)


def test_receipt_checked_before_opening_native_game(tmp_path, monkeypatch):
    import evaluate_corner_transfer as evaluate

    (tmp_path / "manifest.json").write_text(json.dumps({
        "architecture": evaluate.SHARED_TARGET_CARD_ARCHITECTURE}))
    receipt = tmp_path / "corner.json"
    receipt.write_text("{}")
    output = tmp_path / "trial"
    monkeypatch.setattr(sys, "argv", ["evaluate_corner_transfer", str(tmp_path), "bridge", str(output),
                        "--corner-checkpoint", str(receipt), "--corner-checkpoint-sha", "0"*64,
                        "--initial-checkpoint", "general.json", "--bridge-sha", "0"*64,
                        "--single-role", "MarisaPassive", "--seed", "23"])
    with pytest.raises(SystemExit) as error:
        evaluate.main()
    assert error.value.code == 2 and not output.exists()
