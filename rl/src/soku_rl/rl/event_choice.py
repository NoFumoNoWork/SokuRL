"""Explicit situation-choice objective over retained native event evidence.

This is an RL training selection, not a new game-state interpreter. Full
chronology and original targets remain intact; deferred labels are counted.
"""
from collections import Counter, defaultdict

import numpy as np

from soku_rl.rl.danger_contract import NUMERIC, FIGHTER_WIDTH

SCHEMA = 'native_event_situation_choice_v1'
OBJECTIVES = ('execution_heads', 'native_decisions')
CORRECTED_SCHEMA = 'native_event_decision_choice_v2'
ACTIVE = {'attack_initiation', 'attack_decision', 'recorded_movement'}
DEFERRED = {'deferred_native_followup', 'deferred_execution_continuation'}


def objective_schema(objective):
    if objective not in OBJECTIVES:
        raise ValueError('Explicit supported BC objective required')
    return SCHEMA if objective == 'execution_heads' else CORRECTED_SCHEMA


def objective_group(label, objective='execution_heads'):
    objective_schema(objective)
    if label['training_group'] == 'movement':
        if label['attack_root'] is not None or label['group'] != 'movement':
            raise ValueError('Movement/attack provenance conflict')
        return 'recorded_movement'
    fact = label['attack_context']
    if (label['group'] != 'attack' or fact['root'] != label['attack_root'] or
            fact['token'][1] != label['seat'] or fact['frame'] != label['native_activation_frame']):
        raise ValueError('Attack target provenance conflict')
    roles = fact['damage_combo_roles']
    if roles not in ([], ['STARTER'], ['FOLLOWUP'], ['FOLLOWUP', 'STARTER']):
        raise ValueError('Unverified native Combo roles')
    execution = fact['execution']
    if execution['kind'] not in ('HEAD', 'CONTINUATION'):
        raise ValueError('Missing verified execution relation')
    head = execution['kind'] == 'HEAD'
    if (execution['parent_root'] is None) != head or (execution['stage'] == 1) != head:
        raise ValueError('Execution head/parent/stage conflict')
    if 'FOLLOWUP' in roles:
        return 'deferred_native_followup'
    if objective == 'native_decisions':
        # A captured attack-to-attack link does not make this an untrainable
        # decision, nor does accepting it here label it a neutral opener.
        return 'attack_decision'
    if not head:
        return 'deferred_execution_continuation'
    return 'attack_initiation'


def choice_episode(episode, objective='execution_heads'):
    """Select losses, never remove or reorder any real observation time step."""
    valid = episode['valid']
    targets = episode['acceptable_actions']
    n = len(episode['obs'])
    if (valid.shape != (n,) or valid.dtype != np.bool_ or targets.shape != (n, 63) or
            targets.dtype != np.bool_ or len(episode['contexts']) != n or
            not np.array_equal(targets.any(1), valid)):
        raise ValueError('Aligned original observation and target planes required')
    groups, selected = [], np.zeros(n, bool)
    counts = Counter()
    for i, label in enumerate(episode['contexts']):
        if label is None:
            if valid[i]:
                raise ValueError('Supervision lacks original decision evidence')
            groups.append('no_recorded_decision')
            counts['no_recorded_decision'] += 1
            continue
        if (not valid[i] or label['frame'] != episode['phase'] + 4*i or
                label['seat'] != episode['seat'] or
                set(np.flatnonzero(targets[i])) != set(label['acceptable_actions'])):
            raise ValueError('Original onset/seat/target alignment conflict')
        group = objective_group(label, objective)
        groups.append(group)
        selected[i] = group in ACTIVE
        counts[group] += 1
    if sum(counts[g] for g in ACTIVE | DEFERRED) != int(valid.sum()):
        raise ValueError('Original labels lost in objective partition')
    result = dict(episode, original_valid=valid, original_acceptable_actions=targets,
        objective_groups=groups, objective_counts=dict(counts), selected_for_objective=selected)
    loss_targets = targets.copy()
    loss_targets[~selected] = False
    actions = episode['actions'].copy()
    actions[~selected] = -1
    result.update(valid=selected, acceptable_actions=loss_targets, actions=actions)
    return result


def situation_keys(obs):
    """Descriptive bins of existing policy features, never legal-action rules."""
    own, enemy = obs[8:8+FIGHTER_WIDTH], obs[8+FIGHTER_WIDTH:8+2*FIGHTER_WIDTH]
    dx = abs(float(enemy[NUMERIC.index('x')] - own[NUMERIC.index('x')]))
    distance = ('0_50', '50_100', '100_200', '200_400', '400_plus')[
        int(np.searchsorted([50, 100, 200, 400], dx, side='right'))]
    air = NUMERIC.index('air')
    return (f'distance:{distance}', f'air:{int(own[air] != 0)}_{int(enemy[air] != 0)}',
            f'danger_map_nonzero:{int(np.any(obs[-1152:] > 0))}',
            f'own_native_action:{int(own[len(NUMERIC)+1])}')


class ChoiceMetrics:
    def __init__(self):
        self.count = 0
        self.nll = 0.
        self.correct = 0
        self.groups = defaultdict(lambda: [0, 0., 0])
        self.contexts = defaultdict(lambda: [0, 0., 0])
        self.target_coverage = np.zeros(63, np.int64)
        self.predictions = np.zeros(63, np.int64)
        self.target_members = np.zeros(63, np.int64)
        self.recalled = np.zeros(63, np.int64)

    def add(self, episode, logp):
        # logp is normalized log probability over legal actions, including -inf
        # for character-masked actions, not raw unnormalized Actor logits.
        selected = episode['valid']
        values = np.asarray(logp)
        if values.shape != (len(selected), 63) or np.isnan(values).any() or np.isposinf(values).any():
            raise ValueError('Normalized legal log probabilities required')
        if not np.allclose(np.exp(values).sum(1), 1, atol=2e-5, rtol=0):
            raise ValueError('Unnormalized action probabilities')
        for i in np.flatnonzero(selected):
            targets = episode['acceptable_actions'][i]
            lp = np.logaddexp.reduce(values[i, targets].astype(np.float64))
            if not np.isfinite(lp):
                raise ValueError('Selected target has no legal probability')
            prediction = int(values[i].argmax())
            correct, loss = int(targets[prediction]), -float(lp)
            self.count += 1
            self.nll += loss
            self.correct += correct
            self.target_coverage += targets
            self.target_members += targets
            self.recalled += targets * correct
            self.predictions[prediction] += 1
            for mapping, keys in ((self.groups, [episode['objective_groups'][i]]),
                                  (self.contexts, situation_keys(episode['obs'][i]))):
                for key in keys:
                    row = mapping[key]
                    row[0] += 1; row[1] += loss; row[2] += correct

    def result(self):
        if not self.count:
            raise ValueError('No selected labels; cannot report a score')
        def rows(mapping):
            return {k: dict(labels=v[0], nll=v[1]/v[0], accuracy=v[2]/v[0]) for k,v in mapping.items()}
        majority = int(self.target_coverage.argmax())
        return dict(labels=self.count, nll=self.nll/self.count, accuracy=self.correct/self.count,
            groups=rows(self.groups), situations=rows(self.contexts),
            predictions={str(i):int(n) for i,n in enumerate(self.predictions) if n},
            per_action_membership_recall={str(i):dict(labels=int(n), recall=float(self.recalled[i]/n))
                for i,n in enumerate(self.target_members) if n},
            best_constant_action=majority, best_constant_accuracy=float(self.target_coverage[majority]/self.count))
