"""Offline continuity/provenance checks for stage-two sequence input."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from train_hit_guard import Data
from soku_rl.rl.factual_history_training import FactualData
from soku_rl.rl.settlement_labels import read_json, sha256
from soku_rl.rl.source_stream import atomic_json
from soku_rl.rl.transition_bc import TransitionData

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--holds", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    if not out.is_relative_to(ROOT / "rl/runs") or out.exists():
        raise ValueError("Fresh project-local output required")
    raw = Data()
    factual = FactualData(raw, ROOT / "rl/runs/action-state-bc-20261103/prepared")
    data = TransitionData(factual, ROOT / "rl/runs/transition-bc-labels-20261105", args.holds)
    totals, results = Counter(), []
    for game in data.hold_cases:
        records, holds = data.records(game)
        episodes = list(data.episodes(game))
        seen, counts = set(), Counter()
        for ep, original in zip(episodes, factual.episodes(game), strict=True):
            assert np.array_equal(ep["obs"], original["obs"])
            assert ep["obs"].shape[1] == 1547
            assert np.all(np.diff(ep["frames"]) == 4)
            assert np.array_equal(ep["valid"], ep["acceptable_actions"].any(1))
            for i in np.flatnonzero(ep["valid"]):
                assert ep["acceptable_actions"][i, ep["actions"][i]]
                role = ep["supervision_roles"][i]
                counts[role] += 1
                if role == "new_choice":
                    token = ep["supervision_group_ids"][i]
                    assert token not in seen
                    seen.add(token)
            counts["observations"] += len(ep["obs"])
        assert seen == {n["id"] for n in records["nodes"]}
        for clip in data.clips(game):
            assert len(clip["obs"]) == len(clip["frames"])
            assert np.all(np.diff(clip["frames"]) == 4)
            begin = len(clip["burn_in_obs"])
            assert clip["frames"][0] == clip["phase"] + begin * 4
            counts["clips"] += 1
            counts["clips_with_post_decision_observations"] += len(clip["obs"]) > 1
            counts["clips_with_multiple_new_choices"] += np.count_nonzero(clip["roles"] == "new_choice") > 1
        counts["runs_with_multiple_choices"] = sum(len(r["nodes"]) > 1 for r in records["runs"])
        counts["defense_holds_over_4F"] = sum(s["category"] == "defense" and s["maintenance_frames"] > 4 for s in holds["spans"])
        counts = Counter({key: int(value) for key, value in counts.items()})
        totals.update(counts)
        results.append(dict(game=game, counts=counts))
    assert totals["clips_with_post_decision_observations"] > 0
    assert totals["clips_with_multiple_new_choices"] > 0
    assert totals["defense_holds_over_4F"] > 0
    atomic_json(out, dict(status="PASS", games=results, counts=totals,
        modules={str(p): sha256(p) for p in (Path(__file__), ROOT / "rl/src/soku_rl/rl/transition_bc.py")},
        sealed_test_read=False, model_updates=0,
        phase_rule="Independent chronological 4F streams; never interleave phases into a 1F recurrent stream"))
    print(dict(totals), flush=True)


if __name__ == "__main__":
    main()
