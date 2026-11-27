"""Causal event labels over recorded teacher execution, not inverse animation IDs.

Future receipts verify a source operation; they are never policy input. The
original frame stream is retained, including frames without supervised labels.
"""
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path

from soku_rl.env.encoding import decode_action
from soku_rl.env.intent_acceptance import COMMON, normalize_intent
from soku_rl.policy.action63 import ACTIONS, HAS_ATTACK, INDEX, character_mask
from soku_rl.rl.action63 import Action63Controller
from soku_rl.rl.source_stream import source_rows

SCHEMA = 'actual_event_bc63_phase_v2'
# Static default-Lv0 Marisa targets, not new gameplay measurements.
# third_party/th123_ai/source/skill.txt (SHA256 fee29dc69527b7c09fd95b68c2eeeeeaaa1d4345043378028bd93c387eeaa7c9),
# Input mapping: original/01_marisa_main.ai lines179/192 (22 ->540 family),
# 2000/2003 (236 ->Debris/card103 ->560 family), 2023/2025 (214 ->Leyline/card100 ->500).
# Plus the documented common dash/4A motion IDs in source/motion.txt.
DEFAULT_MARISA_TARGETS = {
    '236B':(560,562), '236C':(561,563), '623B':(520,), '623C':(521,),
    '214B':(500,), '214C':(500,), '22B':(540,542), '22C':(541,543),
    '4A':(330,), '66A':(305,), '66B':(408,), '66C':(418,),
}


def native_target_matches(action, root):
    name=normalize_intent(ACTIONS[action].removesuffix('_24').removesuffix('_48'))
    targets=COMMON.get(name, DEFAULT_MARISA_TARGETS.get(name))
    return targets is not None and root['action_id'] in targets


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    path = Path(path)
    return json.loads(gzip.decompress(path.read_bytes()) if path.suffix == '.gz' else path.read_bytes())


def load_game(root, game):
    """Resolve manifest-linked evidence, never obsolete pool globs."""
    root = Path(root).resolve()
    source = (root/game['source_manifest']).resolve()
    artifact = (root/game['artifact_root']).resolve()
    from .storage_paths import storage_root
    allowed = (root, *((storage_root() / name).resolve() for name in ('datasets', 'run-data', 'runs')))
    if not all(any(path.is_relative_to(base) for base in allowed) for path in (source, artifact)):
        raise ValueError('Dataset source outside project storage')
    index_path = artifact/game.get('index_file', 'decisions.json.gz')
    if sha256(source) != game['source_sha256'] or sha256(index_path) != game['index_sha256']:
        raise ValueError('Dataset source/index hash changed')
    binding, report = read_json(artifact/'binding.json'), read_json(artifact/'report.json')
    if binding['replay'] != report or any(report[k] != game[k] for k in ('game_id','frames','source_sha256','index_sha256')):
        raise ValueError('Dataset report binding mismatch')
    manifest, index = read_json(source), read_json(index_path)
    if (game['status']!='PASS' or manifest['status']!='PASS_NATIVE_KO'
            or index['schema']!='god_actual_execution_v1' or index['game_id']!=game['game_id']
            or any(int(p['char'])!=1 for p in manifest['initial']['projection']['players'])):
        raise ValueError('Complete validated Marisa-mirror actual-execution source required')
    records, references = [], [manifest['initial']]
    for row in source_rows(source.parent):
        records.append(row['record']); references.append(row['reference'])
    if len(records) != game['frames'] or index['frames'] != game['frames']:
        raise ValueError('Incomplete source game')
    origin = binding['source_game']
    return dict(game, records=records, references=references, index=index,
                god_seed=origin['god_seed'], world_seed=origin['world_seed'])


def whole_game_split(game_id, seed=20261026):
    """Stable 80/10/10 proposal; a game and both seats always stay together."""
    value = int(hashlib.sha256(f'{seed}:{game_id}'.encode()).hexdigest()[:8], 16) % 10
    return 'test' if value == 0 else 'validation' if value == 1 else 'train'


def candidates(entry, character):
    """Use recorded source mappings as candidates, never as proof of execution."""
    mapping = entry.get('ppo_mapping', {})
    choices = [mapping.get('exact_action'), mapping.get('candidate_action')]
    choices.extend(c.get('action') for c in mapping.get('candidates', ()))
    # Older records may have only the explicit source name. It still must pass
    # the same complete execution check below.
    if entry.get('command') in INDEX:
        choices.append(INDEX[entry['command']])
    return sorted({a for a in choices if type(a) is int and 0 <= a < 63 and character_mask(character)[a]})


def recipe_receipt(source_compiler, records, frame, seat, action):
    """Run the actual Action63 executor against the recorded inputs and states."""
    controller = Action63Controller(source_compiler)
    before = records[frame]['states'][seat]
    character = 1  # This version is explicitly the Marisa-mirror dataset.
    controller.select(action, dict(before, character=character))
    program = controller.compiler.program(ACTIONS[action])
    maximum = max(4, sum(stage.frames for stage in program))
    if frame + maximum >= len(records):
        return dict(valid=False, reason='INCOMPLETE_VERIFICATION_SUFFIX')
    generated = []
    for f in range(frame, frame+maximum):
        record = records[f]
        state = record['states'][seat]
        if state['segment'] != before['segment']:
            return dict(valid=False, reason='SEGMENT_CHANGED')
        if not record['proposal_consumed'][seat]:
            return dict(valid=False, reason='SUBMISSION_CONSUMPTION_MISMATCH')
        command = controller.tick(state)
        keys = tuple(decode_action(command).inputs)
        generated.append(command)
        if keys != tuple(record['consumed'][seat]):
            return dict(valid=False, reason='EXECUTOR_INPUT_MISMATCH', mismatch_frame=f)
        controller.observe(record['events'], seat, records[f+1]['states'][seat])
        if controller.attempts[-1]['closed_by'] in ('FACING_CHANGED', 'INTERRUPTED'):
            return dict(valid=False, reason='EXECUTOR_INTERRUPTED')
    return dict(valid=True, reason='SOURCE_ONSET_AND_EXACT_EXECUTOR_RECEIPT',
                end_frame=frame+maximum, input_sha256=hashlib.sha256(json.dumps(generated).encode()).hexdigest())


def label_game(game, compiler, *, audit=False):
    records, index = game['records'], game['index']
    nodes = [d for d in index['decisions'] if d['category'] == 'attack']
    counts, labels = Counter(), []
    occupied = [0, 0]
    used_roots = set()
    combo_roots = set()
    audit_rows = []
    source_counts, loss_counts = Counter(), Counter()
    root_labels = {}
    for combo in index['combos']:
        if combo['distinct_known_attacks'] >= 2:
            combo_roots.update(combo['attack_activation_ids'][1:])
    for frame, record in enumerate(records):
        for seat in (0, 1):
            entries = record['source_intents'][seat]
            if audit:
                for entry in entries:
                    name = entry.get('command') or '<UNMAPPED>'
                    source_counts[name] += 1
                    if not candidates(entry, 1):
                        loss_counts[name+'|NO_CHARACTER_VALID_CANDIDATE'] += 1
            offered = [(e, candidates(e, 1)) for e in entries if e.get('frame') == frame]
            offered = [(e, cs) for e, cs in offered if cs]
            if not offered:
                continue
            counts['source_candidate_frames'] += 1
            if frame < occupied[seat]:
                counts['PROTECTED_COMMAND_CONTINUATION'] += 1
                if audit:
                    for entry, choices in offered:
                        loss_counts[str(entry.get('command'))+'|PROTECTED_COMMAND_CONTINUATION'] += 1
                continue
            state = record['states'][seat]
            if 50 <= state['action'] < 200:
                counts['PASSIVE_REACTION'] += 1
                if audit:
                    for entry, choices in offered:
                        loss_counts[str(entry.get('command'))+'|PASSIVE_REACTION'] += 1
                continue
            verified = {}
            for entry, choices in offered:
                for action in choices:
                    receipt = recipe_receipt(compiler, records, frame, seat, action)
                    if audit:
                        audit_rows.append(dict(frame=frame,seat=seat,entry_id=entry.get('entry_id'),
                            source_command=entry.get('command'),candidate=ACTIONS[action],
                            source_helper=entry.get('helper'),source_arguments=entry.get('arguments'),
                            source_line=entry.get('line'),receipt=receipt))
                    if not receipt['valid']:
                        counts[receipt['reason']] += 1
                        if audit:loss_counts[str(entry.get('command'))+'|'+receipt['reason']] += 1
                        continue
                    roots = [d for d in nodes if d['seat'] == seat and
                             frame <= d['frame'] < receipt['end_frame']]
                    if HAS_ATTACK[action] and not roots:
                        counts['NO_CONFIRMED_NATIVE_ATTACK'] += 1
                        if audit:loss_counts[str(entry.get('command'))+'|NO_CONFIRMED_NATIVE_ATTACK'] += 1
                        continue
                    if HAS_ATTACK[action] and len(roots) != 1:
                        counts['MULTIPLE_NATIVE_ATTACKS_IN_RECIPE'] += 1
                        if audit:loss_counts[str(entry.get('command'))+'|MULTIPLE_NATIVE_ATTACKS_IN_RECIPE'] += 1
                        continue
                    if HAS_ATTACK[action] and not native_target_matches(action,roots[0]):
                        counts['SOURCE_INTENT_NATIVE_TARGET_MISMATCH_OR_UNKNOWN'] += 1
                        if audit:loss_counts[str(entry.get('command'))+'|SOURCE_INTENT_NATIVE_TARGET_MISMATCH_OR_UNKNOWN'] += 1
                        continue
                    if roots and roots[0]['decision_id'] in used_roots:
                        counts['ATTACK_ROOT_ALREADY_LABELED'] += 1
                        if audit:loss_counts[str(entry.get('command'))+'|ATTACK_ROOT_ALREADY_LABELED'] += 1
                        continue
                    if not HAS_ATTACK[action]:
                        # Do not fill every neutral/movement frame. Only actual
                        # movement starts or changed flight-axis operations qualify.
                        x, y, *buttons = record['consumed'][seat]
                        old = records[frame-1]['consumed'][seat] if frame else (0,)*8
                        movement = any(d['seat'] == seat and d['category'] == 'continuous_mobility'
                            and frame <= d['frame'] < receipt['end_frame'] for d in index['decisions'])
                        flight_change = state['action'] == 214 and (x,y) != tuple(old[:2]) and buttons[3]
                        if not movement and not flight_change:
                            counts['NO_ACTIVE_MOVEMENT_EVENT'] += 1; continue
                    verified[action] = (entry, receipt, roots)
            if len(verified) != 1:
                counts['AMBIGUOUS_VALID_RECIPES' if verified else 'NO_VERIFIED_RECIPE'] += 1; continue
            action, (entry, receipt, roots) = next(iter(verified.items()))
            root = roots[0] if HAS_ATTACK[action] else None
            if root:
                used_roots.add(root['decision_id'])
                occupied[seat] = receipt['end_frame']
                root_labels[root['decision_id']] = ACTIONS[action]
            group = ('attack_followup' if root and root['decision_id'] in combo_roots else
                     'attack' if root else 'movement')
            labels.append(dict(frame=frame, seat=seat, action=action, command=ACTIONS[action],
                group=group, source_call=entry, receipt=receipt,
                attack_root=None if root is None else root['decision_id'],
                native_activation_frame=None if root is None else root['native_frame'],
                evidence=receipt['reason'], policy_grid=4, policy_phase=frame%4,
                future_metadata_policy_input=False))
            counts['valid_labels'] += 1; counts[group] += 1
            counts['command:'+ACTIONS[action]] += 1
    result = dict(schema=SCHEMA, game_id=game['game_id'], frames=len(records), labels=labels,
                counts=dict(counts), caveats=['No UNKNOWN-to-neutral conversion.',
                    'Use phase frame%4; no shifting the observation or duplicating event targets.',
                    'Charge is labeled only if its exact24/48 input program matched.',
                    'A future native outcome verifies a label but is never an actor feature.',
                    'Source diagnostic projections are NOT deploy-equivalent1481 features.'])
    if audit:
        result['audit'] = dict(source_commands=dict(source_counts),candidate_losses=dict(loss_counts),
            candidate_receipts=audit_rows,native_attacks=[dict(decision_id=d['decision_id'],
                frame=d['frame'],seat=d['seat'],action_id=d['action_id'],
                admitted_command=root_labels.get(d['decision_id']),outcome=d.get('outcome',{})) for d in nodes],
            admitted_5a_sources=[x for x in labels if x['command']=='5A'])
    return result
