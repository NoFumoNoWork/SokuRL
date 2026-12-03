"""Read-only tracing of existing cast penalties through a completed PPO buffer."""

from collections import Counter
import json

import numpy as np

from .frame_decisions import duration_advantages


def record_card_credit(buffer, rows, path, transitions):
    penalties = np.zeros_like(buffer.rewards)
    for row in rows:
        penalties[row['step'],row['lane']] += row['penalty']
    decision_gae = getattr(buffer, 'gae_per_decision', False)
    rebuilt, _ = duration_advantages(buffer.rewards,buffer.values,buffer.episode_starts,buffer.durations,
                                     buffer.bootstrap_values,buffer.bootstrap_dones,buffer.gamma,buffer.gae_lambda,
                                     lambda_per_decision=decision_gae)
    adjustment = getattr(buffer, 'pressure_adjustment', 0.)
    if not np.allclose(rebuilt + adjustment,buffer.advantages,atol=1e-6):
        raise RuntimeError('Card audit did not reproduce actual Actor GAE')
    without, _ = duration_advantages(buffer.rewards+penalties,buffer.values,buffer.episode_starts,buffer.durations,
                                     buffer.bootstrap_values,buffer.bootstrap_dones,buffer.gamma,buffer.gae_lambda,
                                     lambda_per_decision=decision_gae)
    without += adjustment
    counts = Counter()
    with path.open('a',encoding='utf-8') as stream:
        for row in rows:
            index=(row['step'],row['lane'])
            entry=dict(row,transitions=transitions,reward=float(buffer.rewards[index]),
                       raw_advantage=float(buffer.advantages[index]),
                       advantage_without_rejection_penalties=float(without[index]),
                       actor_eligible=bool(buffer.actor_keep[index]))
            counts[row['rejection'] or 'submitted'] += 1
            if row['penalty']:
                counts['penalized'] += 1
                counts['penalized_positive_raw_advantage'] += entry['raw_advantage'] > 0
                if without[index] + 1e-6 < buffer.advantages[index] + row['penalty']:
                    raise RuntimeError('Rejection penalty did not lower raw Actor advantage')
            stream.write(json.dumps(entry)+'\n')
    return dict(counts)
