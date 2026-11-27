"""Recompute the recorded opponent-gradient and match summaries."""

import json
from collections import Counter
from pathlib import Path
from statistics import median


ROOT = Path(__file__).resolve().parent


def summarize(name):
    report = json.loads((ROOT / f"{name}-report.json").read_text(encoding="utf-8"))
    with (ROOT / f"{name}-gradient.jsonl").open(encoding="utf-8") as stream:
        rollouts = [json.loads(line) for line in stream]
    batches = [row for rollout in rollouts for row in rollout["mini_batches"]]
    print(name, "matches", dict(Counter(game["role"] for game in report["games"])),
          "rollouts", len(rollouts), "minibatches", len(batches))
    for layer in ("all", "ordinary_lstm"):
        metrics = [batch["metrics"]["policy"][layer] for batch in batches]
        paired = [row for row in metrics if row["cosine"] is not None]
        print(layer, "paired", len(paired),
              "cosine_median", median(row["cosine"] for row in paired),
              "passive_over_god_median", median(row["passive_over_god"] for row in paired))


if __name__ == "__main__":
    summarize("passive4")
    summarize("god4")
