"""Independently check recorded PPO targets using forward-time TD sums."""

import argparse
import json
from pathlib import Path

import numpy as np


def errors(path):
    with np.load(path, allow_pickle=False) as audit:
        values = audit["values"].astype(np.float64)
        rewards = audit["rewards"].astype(np.float64)
        durations = audit["durations"]
        starts = audit["episode_starts"].astype(bool)
        dones = audit["bootstrap_dones"]
        gamma = float(audit["gamma"])
        if gamma != 1:
            raise ValueError("This audit expects undiscounted within-decision rewards")
        actual_advantage = audit["advantages"]
        actual_return = audit["returns"]
        actor_lambda = float(audit["gae_lambda"])
        critic_lambda = float(audit["critic_gae_lambda"])
        following = np.vstack((values[1:], audit["bootstrap_values"]))
        live = ~np.vstack((starts[1:], dones))
        delta = rewards + following * live - values
        actor_delta = (audit["actor_rewards"].astype(np.float64) + following * live - values
                       if "actor_rewards" in audit else delta)
        local_credit = audit["actor_local_credit"] if "actor_local_credit" in audit else np.zeros_like(live)
        cut = audit["actor_trace_cut"] if "actor_trace_cut" in audit else np.zeros_like(live)
        advantage = np.empty_like(values)
        returns = values.copy()
        for lane in range(values.shape[1]):
            boundaries = np.flatnonzero(~live[:, lane]).tolist()
            if not boundaries or boundaries[-1] != len(values) - 1:
                boundaries.append(len(values) - 1)
            begin = 0
            clock = np.r_[0, np.cumsum(durations[:, lane])]
            cut_points = np.flatnonzero(cut[:, lane])
            for end in boundaries:
                for step in range(begin, end + 1):
                    elapsed = clock[step:end + 1] - clock[step]
                    future = delta[step:end + 1, lane]
                    next_cut = np.searchsorted(cut_points, step)
                    actor_end = min(end, cut_points[next_cut]) if next_cut < len(cut_points) else end
                    actor_elapsed = clock[step:actor_end + 1] - clock[step]
                    advantage[step, lane] = (actor_delta[step, lane] if local_credit[step, lane] else
                                             np.dot(actor_lambda ** actor_elapsed, actor_delta[step:actor_end + 1, lane]))
                    returns[step, lane] += np.dot(critic_lambda ** elapsed, future)
                begin = end + 1
    return dict(file=str(path), rows=int(values.size),
                advantage_error=float(np.abs(advantage - actual_advantage).max()),
                return_error=float(np.abs(returns - actual_return).max()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rollouts", nargs="+", type=Path)
    args = parser.parse_args()
    rows = [errors(path) for path in args.rollouts]
    passed = all(max(row["advantage_error"], row["return_error"]) < 1e-5 for row in rows)
    print(json.dumps(dict(passed=passed, rollouts=rows), indent=2, allow_nan=False))
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
