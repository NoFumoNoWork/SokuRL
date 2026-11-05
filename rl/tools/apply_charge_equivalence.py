"""Apply approved charge target sets and recheck all720 existing game chains."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import copy
from pathlib import Path
import shutil
import time
import json

from complete_chain_labels import ROOT, chain_counts, local, read, sha, write
from soku_rl.policy.action63 import ACTIONS
from soku_rl.rl.attack_roles import classify_attacks
from soku_rl.rl.attack_sequences import execution_chains
from soku_rl.rl.charge_equivalence import SCHEMA, charge_options, complete_charges
from soku_rl.rl.chain_label_completion import require
from soku_rl.rl.source_stream import SourceChunkReader


PARENT_SCHEMA = 'source_operation_same_frame_chain_completion_v1'


def one(case, parent_dir, output):
    source = local(Path(parent_dir) / case['labels'])
    game = case['game']
    native = local(ROOT / game['artifact_root'] / game.get('index_file', 'decisions.json.gz'))
    require(sha(source) == case['labels_sha256'] and sha(native) == game['index_sha256'], 'INPUT_HASH_MISMATCH')
    shard, index = read(source), read(native)
    require(shard['schema'] == PARENT_SCHEMA and shard['game_id'] == index['game_id'] == case['game_id'], 'WRONG_INPUT_SCHEMA_OR_GAME')
    execution = execution_chains(index)
    require(execution == shard['execution_annotations'], 'PARENT_EXECUTION_CHAIN_MISMATCH')
    manifest = local(ROOT / game['source_manifest'])
    reader = SourceChunkReader(manifest.parent, expected_sha256=game['source_sha256'])
    completion = complete_charges(shard, index, reader)
    result = copy.deepcopy(shard)
    result['labels'].extend(completion['additions'])
    result['labels'].sort(key=lambda row: (row['frame'], row['seat']))
    report = Counter(added_charge_labels=len(completion['additions']), remaining_labels=len(completion['remaining']))
    for label in result['labels']:
        if 'acceptable_actions' not in label:
            choices = charge_options(label['command'], 1)
            label['acceptable_actions'] = list(choices) if choices else [label['action']]
            label['acceptable_commands'] = [ACTIONS[a] for a in label['acceptable_actions']]
            label['target_kind'] = 'EQUIVALENCE_SET' if choices else 'EXACT'
            if choices:
                report['existing_charge_labels_equivalenced'] += 1
        if 'charge_family' in label:
            report['added_family:' + label['charge_family']] += 1
    roles = classify_attacks(index, result['labels'])
    roles['root_action_target_options'] = {r['attack_root']: r['acceptable_actions']
        for r in result['labels'] if r.get('attack_root') is not None}
    result['role_annotations'] = roles
    for label in result['labels']:
        if label.get('attack_root') is not None:
            label['strict_attack_role'] = roles['roots'][label['attack_root']]
    for row in result['native_attacks']:
        row['labeled'] = roles['roots'][row['decision_id']]['action_label_known']
        row['strict_attack_role'] = roles['roots'][row['decision_id']]
    result['previous_completion'] = result.pop('completion')
    result['completion'] = completion
    result['schema'] = SCHEMA
    result['parent'] = dict(path=str(source.relative_to(ROOT)), sha256=case['labels_sha256'])
    result['status'] = 'PASS_CHARGE_EQUIVALENT_LABELS_NOT_NATIVE_FEATURE_EXPORT'
    result['target_contract'] = dict(semantics='Any listed Action63 target is correct; no scalar fallback',
        loss='-log(sum of probabilities over acceptable_actions)', physical_hold_durations_unchanged=True,
        onset='Original source-operation frame, never shifted to native animation start')
    counts = Counter(valid_labels=len(result['labels']), native_attacks=len(result['native_attacks']))
    for label in result['labels']:
        counts[label['group']] += 1
        counts['target_kind:' + label['target_kind']] += 1
        if label['command'] is not None:
            counts['command:' + label['command']] += 1
    counts['labeled_native_attacks'] = counts['attack']
    result['counts'] = dict(counts)
    destination = local(Path(output) / case['labels'])
    require(destination.parent == Path(output), 'UNEXPECTED_SHARD_LOCATION')
    write(destination, result)
    restored = read(destination)
    by_position = {(r['frame'], r['seat']): r for r in restored['labels']}
    require(len(by_position) == len(restored['labels']), 'DUPLICATE_POLICY_LABEL_POSITION')
    for old in shard['labels']:
        new = by_position[old['frame'], old['seat']]
        require(all(new[key] == value for key, value in old.items()), 'ORIGINAL_LABEL_FIELD_CHANGED')
    require(restored['operations'] == shard['operations'] and restored['execution_annotations'] == execution,
            'SOURCE_OPERATIONS_OR_EXECUTION_TOPOLOGY_CHANGED')
    require(restored['role_annotations']['combos'] == shard['role_annotations']['combos'], 'NATIVE_COMBO_MEMBERSHIP_CHANGED')
    reader.verify_unchanged()
    require(sha(source) == case['labels_sha256'] and sha(native) == game['index_sha256'], 'INPUT_CHANGED_DURING_AUDIT')
    report.update(chain_counts(execution, shard['labels'], 'before'))
    report.update(chain_counts(execution, restored['labels'], 'after'))
    report.update(attack_labels=counts['attack'], movement_labels=counts['movement'],
                  source_chunks_read=len(reader.touched), source_bytes_read=reader.bytes_read)
    for row in completion['remaining']:
        report['remaining_native:' + str(row['native_action'])] += 1
        for reason in row['reasons']:
            report['remaining_reason:' + reason] += 1
    return dict(game_id=case['game_id'], number=case['number'], split=case['split'], labels=case['labels'],
        labels_sha256=sha(destination), parent_labels_sha256=case['labels_sha256'],
        counts=dict(counts), audit_counts=dict(report), game=game,
        source_chunk_evidence=reader.touched)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--workers', default=3, type=int, choices=range(1, 5))
    args = parser.parse_args()
    parent, output = local(args.dataset), local(args.output)
    require(output.is_relative_to(ROOT / 'rl/runs') and not (output / 'identity.json').exists(), 'FRESH_OUTPUT_REQUIRED')
    if not output.exists():
        output.mkdir(parents=True)
    dataset = read(parent)
    require(dataset['schema'] == PARENT_SCHEMA and len(dataset['games']) == 720, 'EXPECTED_COMPLETED720_PARENT')
    parent_sha = sha(parent)
    paths = [Path(__file__), ROOT / 'rl/src/soku_rl/rl/charge_equivalence.py',
        ROOT / 'rl/src/soku_rl/rl/source_stream.py', ROOT / 'rl/tests/test_charge_equivalence.py',
        ROOT / 'rl/src/soku_rl/rl/attack_roles.py', ROOT / 'rl/src/soku_rl/rl/attack_sequences.py']
    bindings = {str(p.relative_to(ROOT)): sha(p) for p in paths}
    for path in paths:
        target = output / ('source-' + path.name)
        require(not target.exists(), 'PRESERVE_SOURCE_COPY')
        shutil.copyfile(path, target)
    write(output / 'identity.json', dict(parent=str(parent.relative_to(ROOT)), parent_sha256=parent_sha,
        sources=bindings, workers=args.workers, replay=False, training=False, user_approved_duration_equivalence=[24, 48]))
    started, cases = time.perf_counter(), []
    try:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(one, c, parent.parent, output) for c in dataset['games']]
            try:
                for future in as_completed(futures):
                    cases.append(future.result())
                    if len(cases) % 60 == 0:
                        print(json.dumps(dict(games=len(cases), seconds=time.perf_counter() - started)), flush=True)
            except Exception:
                for future in futures:
                    future.cancel()
                raise
        totals, counts = Counter(), Counter()
        for case in cases:
            totals.update(case['audit_counts'])
            counts.update(case['counts'])
        require(totals['added_charge_labels'] + totals['remaining_labels'] == 4576 and
                totals['attack_labels'] == 172275 + totals['added_charge_labels'], 'FINAL_ROOT_COUNT_MISMATCH')
        require(totals['before_chains_complete'] == 37209 and
                totals['before_chains_partial'] == 2997 and totals['before_chains_no_labels'] == 7,
                'PREVIOUS_CHAIN_COVERAGE_MISMATCH')
        require(sum(totals['after_chains_' + state] for state in ('complete', 'partial', 'no_labels')) == 40213,
                'CHAIN_PARTITION_MISMATCH')
        require(sha(parent) == parent_sha and all(sha(ROOT / p) == value for p, value in bindings.items()),
                'PARENT_OR_CODE_CHANGED')
        write(output / 'dataset.json', dict(schema=SCHEMA, status='PASS_TARGET_SETS_AND_CHAIN_AUDIT_NOT_FEATURE_EXPORT',
            parent=str(parent.relative_to(ROOT)), parent_sha256=parent_sha,
            games=sorted(cases, key=lambda c: c['number']), counts=dict(counts),
            user_approved_duration_equivalence=[24, 48], fallback=False, new_masks=False, training='NOT_RUN'))
        report = dict(status='PASS', games=len(cases), seconds=time.perf_counter() - started,
            counts=dict(totals), dataset_sha256=sha(output / 'dataset.json'), fallback=False, new_masks=False,
            original_label_fields_unchanged=True, original_native_combos_unchanged=True,
            original_execution_topology_unchanged=True, replay=False, training=False)
        write(output / 'acceptance.json', report)
        print(json.dumps(report, indent=2), flush=True)
    except Exception as error:
        write(output / 'failure.json', dict(status='FAIL', completed=len(cases), error=repr(error)))
        raise


if __name__ == '__main__':
    main()
