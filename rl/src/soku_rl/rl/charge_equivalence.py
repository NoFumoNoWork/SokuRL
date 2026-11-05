"""User-approved charge-duration equivalence over verified source operations."""
from collections import defaultdict
import hashlib
import json
import re

from sokurl_platform.command_input import BUTTONS, DIRECTIONS
from soku_rl.policy.action63 import ACTIONS, INDEX, character_mask
from soku_rl.rl.chain_label_completion import CompletionConflict, require
from soku_rl.rl.event_dataset import native_target_matches


SCHEMA = 'verified_charge_duration_equivalence_v1'


def charge_options(name, character):
    family = re.sub(r'_(24|48)$', '', name)
    if not re.fullmatch(r'(hold[1-9][ABC]|[0-9]+hold[BC])', family):
        return ()
    allowed = character_mask(character)
    return tuple(INDEX[family + '_' + str(duration)] for duration in (24, 48)
                 if family + '_' + str(duration) in INDEX and allowed[INDEX[family + '_' + str(duration)]])


def accepted_action_nll(logits, action_sets):
    """Either approved duration is correct: -log(sum of acceptable probability)."""
    import torch
    if logits.ndim != 2 or logits.shape[1] != len(ACTIONS) or len(action_sets) != len(logits):
        raise ValueError('Aligned Action63 logits and explicit target sets required')
    if not torch.isfinite(logits).all():
        raise ValueError('Nonfinite action logits')
    logp = logits.log_softmax(dim=-1)
    losses = []
    for n, choices in enumerate(action_sets):
        if not choices or len(set(choices)) != len(choices) or any(type(a) is not int or not 0 <= a < len(ACTIONS) for a in choices):
            raise ValueError('Nonempty unique legal action IDs required; no default target')
        losses.append(-torch.logsumexp(logp[n, list(choices)], dim=0))
    return torch.stack(losses)


def _prove_interval(operation, node, reader):
    receipt = operation['receipt']
    start, end = receipt['start_frame'], receipt['end_frame']
    require(start == operation['frame'] and end > start, 'CHARGE_SOURCE_DELAY_OR_RECEIPT_CONFLICT')
    seat = operation['seat']
    raw = [reader.row(f)['record'] for f in range(start, end)]
    keys = tuple(tuple(row['consumed'][seat]) for row in raw)
    require(hashlib.sha256(json.dumps(keys).encode()).hexdigest() == receipt['input_sha256'],
            'CHARGE_RECEIPT_INPUT_HASH_MISMATCH')
    matches = [e for e in raw[0]['source_intents'][seat] if e.get('entry_id') == operation['entry_id']]
    require(len(matches) == 1 and matches[0]['helper'] == operation['helper'] and
            matches[0]['arguments'] == operation['arguments'] and
            matches[0].get('command') == operation['source_command'], 'CHARGE_SOURCE_ENTRY_MISMATCH')
    name = operation['source_command']
    parsed = re.fullmatch(r'hold([1-9])([ABC])|([0-9]+)hold([BC])', name)
    require(parsed is not None, 'CHARGE_FAMILY_INVALID')
    button = parsed[2] if parsed[2] else parsed[4]
    column = BUTTONS[button]
    onsets = [f for f, row in zip(range(start, end), raw) if row['consumed'][seat][column]]
    require(onsets, 'CHARGE_RECEIPT_HAS_NO_ATTACK_BUTTON')
    first = onsets[0]
    if first > node['frame']:
        return None, 'ATTACK_NOT_STARTED_BEFORE_NATIVE_ACCEPTANCE'
    # Even when the accepted native state starts earlier, all of the helper
    # receipt and held-input prefix must be actual consumed source frames.
    records = [reader.row(f)['record'] for f in range(start, max(end, node['frame'] + 1))]
    segment = records[0]['states'][seat]['segment']
    if any(not row['proposal_consumed'][seat] or row['states'][seat]['segment'] != segment for row in records):
        return None, 'CHARGE_PREFIX_NOT_CONTINUOUSLY_CONSUMED_IN_ONE_SEGMENT'
    face = reader.row(first)['record']['states'][seat]['facing']
    # Motion helpers can release their direction while leaving attack held.
    # Their entire receipt is already hash-verified, including that release.
    terminal_direction = tuple(keys[-1][:2])
    raw_direction = None
    if parsed[1]:
        dx, dy = DIRECTIONS[int(parsed[1])]
        raw_direction = (dx * face, dy)
    for f in range(first, node['frame'] + 1):
        consumed = reader.row(f)['record']['consumed'][seat]
        expected_direction = raw_direction if raw_direction is not None else terminal_direction
        direction_must_hold = raw_direction is not None or f >= end - 1
        if consumed[column] != 1 or direction_must_hold and tuple(consumed[:2]) != expected_direction:
            return None, 'CHARGE_BUTTON_OR_TERMINAL_DIRECTION_NOT_HELD'
    return dict(source_frame=start, button_start_frame=first, last_verified_frame=node['frame'],
                verified_held_prefix_frames=node['frame'] - first + 1,
                terminal_direction=list(terminal_direction), terminal_direction_from_frame=end - 1,
                duration_semantics='24_OR_48_ACCEPTED_BY_USER_NOT_MEASURED_EXACT_DURATION',
                source_entry_id=operation['entry_id'], receipt=receipt), None


def complete_charges(shard, index, reader, *, character=1):
    nodes = [n for n in index['decisions'] if n['category'] == 'attack']
    existing = {r['attack_root'] for r in shard['labels'] if r.get('attack_root') is not None}
    positions = {(r['frame'], r['seat']) for r in shard['labels']}
    operations = defaultdict(list)
    for number, operation in enumerate(shard['operations']):
        if charge_options(operation['source_command'], character) and operation.get('receipt', {}).get('valid'):
            require(operation['source_sha256'] == shard['source_sha256'], 'CHARGE_SOURCE_HASH_MISMATCH')
            operations[operation['seat']].append((number, operation))
    additions, remaining = [], []
    previous = {0: None, 1: None}
    for node in sorted(nodes, key=lambda n: (n['frame'], n['native_event']['order'])):
        seat, root = node['seat'], node['decision_id']
        prior = previous[seat]
        previous[seat] = node
        if root in existing:
            continue
        proposals, reasons = [], []
        for number, op in operations[seat]:
            if op['frame'] > node['frame'] or prior is not None and op['frame'] <= prior['frame']:
                continue
            choices = charge_options(op['source_command'], character)
            if not all(native_target_matches(a, node) for a in choices):
                continue
            proof, failure = _prove_interval(op, node, reader)
            if failure is not None:
                reasons.append(failure)
                continue
            position = op['frame'], seat
            if position in positions:
                reasons.append('CHARGE_SOURCE_FRAME_HAS_EXISTING_DIFFERENT_LABEL')
                continue
            proposals.append(dict(frame=op['frame'], seat=seat,
                action=choices[0] if len(choices) == 1 else None,
                command=ACTIONS[choices[0]] if len(choices) == 1 else None,
                acceptable_actions=list(choices), acceptable_commands=[ACTIONS[a] for a in choices],
                target_kind='EQUIVALENCE_SET', charge_family=op['source_command'], group='attack',
                attack_root=root, native_root=root, native_activation_frame=node['native_frame'],
                source_operation=op, source_operation_index=number, charge_prefix_proof=proof,
                receipt=op['receipt'], policy_grid=4, policy_phase=op['frame'] % 4,
                future_metadata_policy_input=False,
                canonical_input_equality='NOT_REQUIRED_NOT_CLAIMED',
                canonical_counterfactual_acceptance='NOT_TESTED',
                evidence='ORIGINAL_HELD_INPUT_PREFIX_AND_NATIVE_TARGET_WITH_USER_DURATION_EQUIVALENCE'))
        require(len(proposals) <= 1, 'MULTIPLE_CHARGE_SOURCES_FOR_ONE_NATIVE_ROOT:' + root)
        if proposals:
            additions.append(proposals[0])
            positions.add((proposals[0]['frame'], seat))
        else:
            remaining.append(dict(root=root, native_action=node['action_id'],
                reasons=sorted(set(reasons)) if reasons else ['NO_UNINTERRUPTED_VERIFIED_CHARGE_SOURCE']))
    require(len(existing) + len(additions) + len(remaining) == len(nodes), 'CHARGE_ROOT_COVERAGE_MISMATCH')
    return dict(additions=additions, remaining=remaining, fallback=False, filtering=False)
