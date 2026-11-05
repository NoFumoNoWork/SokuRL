"""Bounded train-only replay and heldout retention metrics for factual BC."""
from collections import Counter, defaultdict
import numpy as np
import torch
from .action_state_history_bc import attach_records, SCHEMA
from .settlement_labels import read_json, check_file
from .combat_branch_bc import GROUPS
from .event_choice import ChoiceMetrics
from .recurrent_action63 import causal_actor_distribution
from soku_rl.policy.action63 import ACTIONS

RARE = frozenset(('6B', 'hold6C', '214C'))


class FactualData:
    def __init__(self, data, folder, *, smoke=False):
        self.base, self.folder = data, folder
        report = read_json(folder/'report.json')
        if report['status'] != 'PASS_FACTUAL_HISTORY_PREPARATION' or report['schema'] != SCHEMA:
            raise ValueError('Unfinished factual history preparation')
        self.cases = {g['game_id']: g for g in report['games']}
        expected = set(data.train[:1]+data.validation[:1]) if smoke else set(data.train+data.validation)
        if set(self.cases) != expected:
            raise ValueError('Exact train/validation membership required, no sealed set')
        for game, case in self.cases.items():
            original = data.cases[game]
            if (case['frames'] != original['frames'] or
                    case['source_sha256'] != original['sha256'] or
                    case['split'] != data.entries[game]['split']):
                raise ValueError('Historical state source differs from admitted original features')

    def episodes(self, game):
        c = self.cases[game]; path = self.folder/c['sidecar']
        check_file(path, c['sha256'])
        with np.load(path) as z:
            records = z['records']
        for ep in self.base.episodes(game):
            yield attach_records(ep, records)


def command_of(label):
    return label['command'] if label['command'] is not None else label['charge_family']


def candidate(ep, i, group):
    label = ep['contexts'][i]
    chain = (label['attack_context']['execution']['chain_id'] if label['group'] == 'attack'
             else 'movement:'+str(label['frame']))
    return dict(phase=int(ep['phase']), seat=int(ep['seat']), index=int(i), group=group,
                command=command_of(label), chain=chain, frame=int(label['frame']))


def select_replay(candidates, budget, rng):
    """Each real node at most once extra; at most2 nodes from a same-seat chain.

    Selection uses training errors/rare commands only. No validation difficulty,
    future combat results, relabeling, or command replacement is consulted.
    """
    keys = [(c['phase'], c['seat'], c['frame']) for c in candidates]
    if len(keys) != len(set(keys)) or budget < 0:
        raise ValueError('Unique training candidates and nonnegative quota required')
    if not candidates or not budget:
        return []
    weights = np.asarray([4. if c['command'] in RARE else 1. for c in candidates])
    order = rng.choice(len(candidates), len(candidates), replace=False, p=weights/weights.sum())
    chosen, chains = [], Counter()
    for i in order:
        c = candidates[i]; key = (c['seat'], c['chain'])
        if chains[key] >= 2:
            continue
        chosen.append(c); chains[key] += 1
        if len(chosen) == budget:
            break
    return chosen


def score(actor, data, games, device, baseline=None):
    metric, wrong, predictions = ChoiceMetrics(), {}, Counter()
    targets_count, near5b, near_n = Counter(), 0, 0
    with torch.no_grad():
        actor.set_training_mode(False)
        for game in games:
            for ep in data.episodes(game):
                x = ep['obs']; state = tuple(torch.zeros(1, 1, 256, device=device) for _ in range(2))
                parts = []
                for at in range(0, len(x), 512):
                    obs = torch.as_tensor(x[at:at+512], device=device)
                    s = obs.new_zeros(len(obs)); s[0] = int(at == 0)
                    dist, state = causal_actor_distribution(actor, obs, state, s)
                    parts.append(dist.distribution.logits.cpu().numpy())
                lp = np.concatenate(parts)
                metric.add(dict(ep, obs=x[:, :1481], objective_groups=ep['branch_groups']), lp)
                for i in np.flatnonzero(ep['valid']):
                    pred = int(lp[i].argmax()); target = ep['acceptable_actions'][i]
                    group = str(ep['branch_groups'][i]); cmd = command_of(ep['contexts'][i])
                    key = game+':'+str(ep['seat'])+':'+str(ep['contexts'][i]['frame'])
                    wrong[key] = dict(correct=bool(target[pred]), group=group, command=cmd,
                                      prediction=ACTIONS[pred])
                    predictions[ACTIONS[pred]] += 1; targets_count[cmd] += 1
                    row = x[i]; act = row[29]
                    if (row[9] == 0 and row[151] == 0 and abs(row[8]-row[150]) < 100 and
                            not (50 <= act <= 166 or 300 <= act < 700)):
                        near_n += 1; near5b += int(ACTIONS[pred] == '5B')
    result = metric.result()
    result.update(predicted_commands=dict(predictions), target_commands=dict(targets_count),
                  both_ground_near_other=dict(labels=near_n, predicted_5B=near5b))
    if baseline is not None:
        if set(baseline) != set(wrong):
            raise RuntimeError('Heldout node identities changed')
        groups = defaultdict(Counter)
        for key, v in wrong.items():
            old = baseline[key]
            if (old['group'], old['command']) != (v['group'], v['command']):
                raise RuntimeError('Heldout target/group changed')
            r = groups[v['group']]
            r['labels'] += 1; r['original_correct'] += old['correct']
            r['lost_original_correct'] += int(old['correct'] and not v['correct'])
            r['gained_original_wrong'] += int(not old['correct'] and v['correct'])
        result['retention'] = {k: dict(v) for k, v in groups.items()}
    return result, wrong
