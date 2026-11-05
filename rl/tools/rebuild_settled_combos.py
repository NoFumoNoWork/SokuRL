"""Rebuild native hit chains from frozen event traces; never run the game.

Example: python -B rl/run.py rebuild_settled_combos --dataset <dataset.json>
    --output rl/runs/<new-run> --numbers 0 35 719 --workers 3
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import time

from soku_rl.rl.settled_combos import (CONTACT_KINDS, SCHEMA, SettlementChains,
                                     SettlementError, compare_partitions, event_key, require)

ROOT = Path(__file__).resolve().parents[2]
NATIVE_FACTS = ('kind', 'frame', 'segment', 'order', 'attacker_seat', 'defender_seat',
                'hp_before', 'hp_after', 'combo_count_before', 'combo_count_after',
                'combo_count_at_damage', 'rate_read_count', 'source_address', 'source_instance')
ASSETS = [
    ('third_party/SokuMods/SokuLib/src/CharacterManager.hpp', 'Combo.nbHits; +0x4B4', (31, 36)),
    ('third_party/th123_ai/source/document.txt', 'my_combo persists until another hit/block', (453, 456)),
    ('third_party/th123_ai/package/th123ai/SWRSAddr-110A.ini', '1.10a Combo layout', (59, 62)),
    ('platform/native/SokuRLBridge/CombatCapture.cpp', 'Existing damage-point and post-resolver capture', (96, 167)),
    ('platform/src/sokurl_platform/combat_capture.py', 'Existing named-field event decoder', (92, 100)),
    ('rl/src/soku_rl/env/input_lineage.py', 'Old generated native_combo_id, comparison only', (144, 177)),
    ('SokuSim/refs/TagSoku/src/main.cpp', 'Mod-specific counter use, NOT original engine implementation', (1180, 1197)),
]


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def load(path):
    if Path(path).suffix == '.gz':
        with gzip.open(path, 'rt', encoding='utf-8') as stream:
            return json.load(stream)
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def bound(path, expected):
    require(path.is_file(), 'MISSING_BOUND_FILE', dict(path=str(path)))
    actual = sha(path)
    require(actual == expected, 'FILE_HASH_MISMATCH', dict(path=str(path), expected=expected, actual=actual))
    return actual


def identity(game_id, event):
    data = [game_id, event['segment'], event['attacker_seat'], event['order'], event['frame']]
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(',', ':')).encode()).hexdigest()[:24]


def root_key(event):
    return event['segment'], event['attacker_seat'], event['attack_instance']


def files(game):
    meta = game['game']
    folder = ROOT / meta['artifact_root']
    report_path = folder / 'report.json'
    report = load(report_path)
    require(report['status'] == 'PASS', 'CAPTURE_REPORT_NOT_PASS', dict(path=str(report_path)))
    if 'retained_binding_sha256' in meta:
        bound(report_path, meta['retained_report_sha256'])
        bound(folder / 'binding.json', meta['retained_binding_sha256'])
        binding = load(folder / 'binding.json')
        require(binding['replay'] == report, 'BINDING_REPORT_CONFLICT', dict(path=str(folder)))
    if 'retained_binding_sha256' in meta and 'trace_file' not in meta:
        layout = 'REEXECUTION_CAPTURED_AND_RESOLVED_V1'
        trace, index = folder / 'events.jsonl.gz', folder / 'decisions.json.gz'
    elif meta.get('execution_source') == 'FRESH_GODAI_NATIVE_KO_NOT_ORIGINAL_REPLAY' and \
            'retained_binding_sha256' in meta and 'trace_file' in meta and 'index_file' in meta:
        layout = 'REPLACEMENT_CAPTURED_AND_RESOLVED_V1'
        trace, index = folder / meta['trace_file'], folder / meta['index_file']
    elif meta.get('execution_source') == 'FRESH_GODAI_NATIVE_KO' and 'trace_file' in meta and 'index_file' in meta:
        layout = 'FRESH_VERIFIED_EVENTS_V1'
        trace, index = folder / meta['trace_file'], folder / meta['index_file']
    else:
        raise SettlementError('UNSUPPORTED_ARTIFACT_LAYOUT', dict(game_id=game['game_id']))
    for name in ('game_id', 'frames', 'trace_sha256', 'index_sha256', 'source_sha256', 'hp_damage'):
        require(report[name] == meta[name], 'REPORT_IDENTITY_CONFLICT_' + name.upper(), dict(path=str(report_path)))
    bound(trace, meta['trace_sha256'])
    bound(index, meta['index_sha256'])
    bound(ROOT / meta['source_manifest'], meta['source_sha256'])
    return layout, trace, index


def events_at(row, layout):
    if layout == 'FRESH_VERIFIED_EVENTS_V1':
        return row['events']
    captured, resolved = row['captured_events'], row['resolved_events']
    require(len(captured) == len(resolved), 'PROVENANCE_EVENT_COUNT_CHANGED', dict(frame=row['frame']))
    for raw, annotated in zip(captured, resolved):
        require((raw['kind'], raw['segment'], raw['frame'], raw['order']) ==
                (annotated['kind'], annotated['segment'], annotated['frame'], annotated['order']),
                'PROVENANCE_EVENT_ORDER_CHANGED', raw)
        if raw['kind'] in CONTACT_KINDS:
            for name in NATIVE_FACTS:
                require(name in raw and name in annotated and raw[name] == annotated[name],
                        'PROVENANCE_CHANGED_NATIVE_FACT_' + name.upper(), raw)
    return resolved


def rebuild(game, dataset_folder, output):
    started = time.perf_counter()
    layout, trace, index_path = files(game)
    builder, roots, contact_events = SettlementChains(), {}, []
    row_count = 0
    with gzip.open(trace, 'rt', encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            row_count += 1
            require(row['frame'] == row_count, 'NONCONTIGUOUS_CAPTURE_FRAMES', dict(frame=row['frame'], expected=row_count))
            for event in events_at(row, layout):
                require(event['frame'] == row_count, 'EVENT_FRAME_CONFLICT', event)
                if event['kind'] == 'ACTION_TRANSITION' and event.get('accepted') and \
                        300 <= event['action_after'] < 600 and event.get('independent_action_instance') is not None:
                    key = root_key(event)
                    require(key not in roots, 'DUPLICATE_ACCEPTED_ATTACK', event)
                    roots[key] = dict(root=identity(game['game_id'], event), token=list(key),
                                      native_action=event['action_after'], frame=event['frame'],
                                      hit_memberships=[], hit_events=0, block_events=0,
                                      hp_damage=0, chip_damage=0)
                if event['kind'] not in CONTACT_KINDS:
                    continue
                require(event['lineage'] in ('DIRECT', 'CHILD', 'CREATOR_VERIFIED'),
                        'CONTACT_ROOT_NOT_PROVEN', event)
                if event['lineage'] == 'CREATOR_VERIFIED':
                    require(event.get('creator_static_verification') == 'PASS', 'CREATOR_STATIC_PROOF_MISSING', event)
                require(root_key(event) in roots, 'CONTACT_ACCEPTED_ROOT_MISSING', event)
                builder.consume(event)
                root = roots[root_key(event)]
                damage = event['hp_before'] - event['hp_after']
                if event['hit_or_block'] == 'HIT':
                    root['hit_events'] += 1
                    root['hp_damage'] += damage
                else:
                    root['block_events'] += 1
                    root['chip_damage'] += damage
                contact_events.append(event)
    require(row_count == game['game']['frames'], 'TRUNCATED_CAPTURE', dict(expected=game['game']['frames'], actual=row_count))
    result = builder.finish()
    for chain in result['chains']:
        for hit in chain['hits']:
            token = chain['segment'], chain['attacker_seat'], hit['attack_instance']
            roots[token]['hit_memberships'].append(dict(chain_id=chain['chain_id'],
                event=hit['event'], hit_ordinal=hit['hit_ordinal'], role=hit['hit_role'],
                distinct_attack_ordinal=hit['distinct_attack_ordinal']))
    for root in roots.values():
        root['damage_combo_roles'] = sorted({'STARTER' if m['distinct_attack_ordinal'] == 1 else 'FOLLOWUP'
                                            for m in root['hit_memberships']})
        if root['hit_events']:
            root['classification'] = 'NATIVE_HIT_CHAIN_PARTICIPANT'
        elif root['block_events']:
            root['classification'] = 'BLOCK_CONTACT_ONLY'
        else:
            root['classification'] = 'NO_RECORDED_CONTACT'
    result['counts']['accepted_attacks'] = len(roots)
    result['counts']['multi_hit_chains'] = sum(len(c['hits']) > 1 for c in result['chains'])
    result['counts']['multi_attack_chains'] = sum(len(c['attack_instances']) > 1 for c in result['chains'])
    result['counts'].update(Counter(r['classification'] for r in roots.values()))
    require(result['counts']['hit_events'] + result['counts']['block_events'] == len(contact_events),
            'CONTACT_ACCOUNTING_MISMATCH', dict(game_id=game['game_id']))
    require(result['counts']['hp_damage'] + result['counts']['chip_damage'] == game['game']['hp_damage'],
            'NATIVE_HP_DAMAGE_NOT_CONSERVED', dict(game_id=game['game_id'],
                observed=result['counts']['hp_damage'] + result['counts']['chip_damage'],
                expected=game['game']['hp_damage']))

    # Read legacy labels ONLY after the native reconstruction is complete.
    old = load(index_path)
    require(old['game_id'] == game['game_id'], 'LEGACY_INDEX_IDENTITY_CONFLICT', dict(path=str(index_path)))
    old_by_key = {event_key(c['event']): c['event'] for c in old['contacts']}
    require(len(old_by_key) == len(old['contacts']) == len(contact_events),
            'LEGACY_CONTACT_SET_CONFLICT', dict(game_id=game['game_id']))
    for event in contact_events:
        old_event = old_by_key[event_key(event)]
        for name in NATIVE_FACTS + ('attack_instance', 'hit_or_block'):
            require(old_event[name] == event[name], 'LEGACY_CHANGED_NATIVE_FACT_' + name.upper(), event)
    comparison = compare_partitions(result, old['contacts'])
    label_path = dataset_folder / game['labels']
    bound(label_path, game['labels_sha256'])
    labels = load(label_path)
    roots_by_id = {r['root']: r for r in roots.values()}
    role_counts, differences = Counter(), []
    execution_comparison = Counter()
    head_followups = []
    for root in roots.values():
        execution = labels['execution_annotations']['roots'][root['root']]
        execution_role = execution['role']
        require(execution_role in ('OPENING', 'FOLLOWUP'), 'UNSUPPORTED_LEGACY_EXECUTION_ROLE', execution)
        new_role = '+'.join(root['damage_combo_roles']) or root['classification']
        execution_comparison[execution_role + ':' + new_role] += 1
        if execution_role == 'OPENING' and 'FOLLOWUP' in root['damage_combo_roles']:
            head_followups.append(dict(root=root['root'], native_action=root['native_action'],
                                       frame=root['frame'], native_roles=root['damage_combo_roles']))
    for label in labels['labels']:
        if label['group'] != 'attack':
            continue
        require(label['attack_root'] in roots_by_id, 'LEGACY_LABEL_ATTACK_ROOT_MISSING', dict(root=label['attack_root']))
        root = roots_by_id[label['attack_root']]
        role_counts['compared_attack_labels'] += 1
        if label['target_kind'] == 'EXACT':
            command = label['command']
            require(type(command) is str, 'EXACT_COMMAND_NOT_STRING', dict(root=label['attack_root']))
        elif label['target_kind'] == 'EQUIVALENCE_SET':
            commands = label['acceptable_commands']
            require(bool(commands) and all(type(c) is str for c in commands),
                    'EQUIVALENT_COMMANDS_INVALID', dict(root=label['attack_root']))
            command = '{' + '|'.join(commands) + '}'
        else:
            raise SettlementError('UNSUPPORTED_LEGACY_TARGET_SCHEMA', dict(root=label['attack_root']))
        role_counts['command:' + command] += 1
        # A single instance may contain both an old Combo follow-up and a new first hit.
        roles = root['damage_combo_roles']
        previous = label['strict_attack_role']['native_combo']
        old_roles = sorted({m['role'] for m in previous['memberships']})
        role_counts['native:' + ('+'.join(roles) if roles else root['classification'])] += 1
        if roles != old_roles:
            differences.append(dict(root=root['root'], command=command,
                                    legacy_roles=old_roles, reconstructed_roles=roles))
    result.update(status='PASS', game_id=game['game_id'], frames=row_count, attacks=list(roots.values()),
                  source=dict(layout=layout, trace=str(trace), trace_sha256=game['game']['trace_sha256'],
                              index=str(index_path), index_sha256=game['game']['index_sha256'],
                              labels=str(label_path), labels_sha256=game['labels_sha256']),
                  comparison=dict(partitions=comparison, role_counts=dict(role_counts), role_differences=differences,
                                  execution_roles_vs_native=dict(execution_comparison),
                                  execution_heads_with_native_followup=head_followups),
                  acceptance='Native counter continuity, complete frames, proven roots, immutable facts and hash binding; NO difference threshold.',
                  limitations=['Uses the existing Platform capture, not an independent new capture implementation.',
                               'Does not infer exact recovery-end time or a neutral opening from absence of hits.',
                               'Creator-root promotion reuses existing static proof receipts; not independently re-proved here.'])
    target = output / (game['game_id'] + '.json.gz')
    with gzip.open(target, 'wt', encoding='utf-8', compresslevel=1) as stream:
        json.dump(result, stream, separators=(',', ':'), allow_nan=False)
    return dict(status='PASS', game_id=game['game_id'], number=game['number'], file=target.name,
                sha256=sha(target), counts=result['counts'], partitions=comparison,
                role_counts=dict(role_counts), role_differences=len(differences),
                execution_roles_vs_native=dict(execution_comparison),
                execution_heads_with_native_followup=len(head_followups), seconds=time.perf_counter()-started)


def run_game(task):
    game, folder, output = task
    try:
        return rebuild(game, folder, output)
    except SettlementError as error:
        return dict(status='FAIL', game_id=game['game_id'], number=game['number'], code=error.code, event=error.event)
    except MemoryError as error:
        return dict(status='FAIL', game_id=game['game_id'], number=game['number'],
                    code='RESOURCE_MEMORY_FAILURE', exception=repr(error))
    except (OSError, KeyError, ValueError, TypeError) as error:
        return dict(status='FAIL', game_id=game['game_id'], number=game['number'],
                    code='INPUT_OR_SCHEMA_FAILURE', exception=repr(error))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--numbers', type=int, nargs='+')
    parser.add_argument('--workers', type=int, default=1)
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to(ROOT / 'rl' / 'runs'):
        parser.error('Output must be inside the project rl/runs directory')
    if args.workers < 1:
        parser.error('workers must be positive')
    if output.exists():
        parser.error('Preserve prior evidence: output must not exist')
    output.mkdir(parents=True)
    dataset = load(args.dataset)
    games = dataset['games']
    if args.numbers is not None:
        requested = set(args.numbers)
        games = [g for g in games if g['number'] in requested]
        require({g['number'] for g in games} == requested, 'REQUESTED_GAME_MISSING', dict(numbers=args.numbers))
    require(bool(games), 'EMPTY_DATASET', {})
    assets = [dict(path=p, sha256=sha(ROOT / p), purpose=purpose, lines=lines) for p, purpose, lines in ASSETS]
    code = [Path(__file__), ROOT / 'rl/src/soku_rl/rl/settled_combos.py',
            ROOT / 'rl/tests/test_settled_combos.py', ROOT / 'rl/tests/test_rebuild_settled_combos.py']
    code_evidence = []
    for path in code:
        shutil.copyfile(path, output / path.name)
        code_evidence.append(dict(path=str(path.relative_to(ROOT)), sha256=sha(path)))
    refs = {}
    for key, repo in [('RL', ROOT), ('SokuLib', ROOT / 'third_party/SokuMods/SokuLib'),
                      ('TagSoku', ROOT / 'SokuSim/refs/TagSoku')]:
        refs[key] = subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True).strip()
    started = time.perf_counter()
    tasks = [(g, args.dataset.resolve().parent, output) for g in games]
    with (output / 'progress.jsonl').open('w', encoding='utf-8') as progress:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            results = []
            for result in executor.map(run_game, tasks, chunksize=1):
                results.append(result)
                progress.write(json.dumps(result, separators=(',', ':')) + '\n')
                progress.flush()
                if len(results) % 50 == 0 or result['status'] == 'FAIL':
                    print(len(results), result['game_id'], result['status'], result.get('code', ''), flush=True)
    counts, comparisons, roles, execution = Counter(), Counter(), Counter(), Counter()
    for result in results:
        if result['status'] == 'PASS':
            counts.update(result['counts'])
            comparisons.update({k:v for k,v in result['partitions'].items() if type(v) is int})
            roles.update(result['role_counts'])
            execution.update(result['execution_roles_vs_native'])
    failures = [r for r in results if r['status'] != 'PASS']
    report = dict(schema=SCHEMA, status='FAIL' if failures else 'PASS', games=len(results),
                  passed=len(results)-len(failures), failed=len(failures), counts=dict(counts),
                  comparison=dict(partitions=dict(comparisons), role_counts=dict(roles),
                                  role_differences=sum(r.get('role_differences', 0) for r in results),
                                  execution_roles_vs_native=dict(execution),
                                  execution_heads_with_native_followup=sum(r.get('execution_heads_with_native_followup', 0) for r in results),
                                  acceptance_uses_difference=False),
                  failures=failures, results=results, assets=assets, code=code_evidence, commits=refs,
                  dataset=str(args.dataset.resolve()), dataset_sha256=sha(args.dataset),
                  seconds=time.perf_counter()-started, workers=args.workers,
                  native_modified=False, new_game_runs=0, training=False,
                  contract='Settlement facts, not elapsed frames, cancellations, old IDs or old label agreement.')
    (output / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps({k:report[k] for k in ('status', 'games', 'passed', 'failed', 'counts', 'comparison', 'seconds')}, indent=2))
    return 1 if failures else 0


if __name__ == '__main__':
    raise SystemExit(main())
