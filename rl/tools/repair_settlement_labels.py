"""Export training-ready annotations from verified frozen native settlements."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import shutil
import time

from soku_rl.rl.settlement_labels import (SCHEMA, PARENT_SCHEMA, LEDGER_SCHEMA,
    check_file, read_json, repair_shard, require, sha256)
from soku_rl.rl.source_stream import atomic_json

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--settlements', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--numbers', type=int, nargs='+')
    args = parser.parse_args()
    out = args.output.resolve()
    require(out.is_relative_to(ROOT / 'rl/runs') and not out.exists(), 'New project-local rl/runs output required')
    parent = read_json(args.dataset)
    native = read_json(args.settlements)
    parent_sha = sha256(args.dataset)
    require(parent['schema'] == PARENT_SCHEMA, 'Explicit charge-equivalence dataset required')
    require(native['schema'] == LEDGER_SCHEMA and native['status'] == 'PASS' and native['failed'] == 0,
            'Complete native settlement acceptance required')
    require(native['dataset_sha256'] == parent_sha, 'Native report was built against another dataset')
    records = {r['game_id']: r for r in native['results']}
    games = parent['games']
    require(len(records) == len(native['results']) == len(games) and
            set(records) == {g['game_id'] for g in games}, 'Native/parent game coverage differs')
    if args.numbers is not None:
        selected = set(args.numbers)
        games = [g for g in games if g['number'] in selected]
        require({g['number'] for g in games} == selected, 'Selected game missing')
    require(bool(games), 'No selected games')
    out.mkdir(parents=True)
    start = time.perf_counter()
    entries, counts, identity = [], Counter(), {}
    paths = [Path(__file__), ROOT / 'rl/src/soku_rl/rl/settlement_labels.py',
             ROOT / 'rl/src/soku_rl/rl/event_training_data.py', ROOT / 'rl/tools/event_bc.py',
             ROOT / 'rl/src/soku_rl/rl/danger_contract.py', ROOT / 'rl/src/soku_rl/rl/danger_tokens.py',
             ROOT / 'rl/src/soku_rl/rl/action63.py', ROOT / 'rl/tests/test_settlement_labels.py',
             ROOT / 'rl/tests/test_event_training_data.py']
    for path in paths:
        relative = path.relative_to(ROOT)
        target = out / 'code' / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        identity[str(relative)] = sha256(path)
    atomic_json(out / 'identity.json', identity)
    try:
        for game in games:
            record = records[game['game_id']]
            require(record['status'] == 'PASS', 'Native game did not pass')
            ledger_path = args.settlements.resolve().parent / record['file']
            parent_path = args.dataset.resolve().parent / game['labels']
            check_file(ledger_path, record['sha256'])
            check_file(parent_path, game['labels_sha256'])
            shard = read_json(parent_path)
            shard['_verified_file_sha256'] = game['labels_sha256']
            fixed = repair_shard(shard, read_json(ledger_path))
            path = out / game['labels']
            with gzip.open(path, 'wt', encoding='utf-8', compresslevel=1) as stream:
                json.dump(fixed, stream, separators=(',', ':'), allow_nan=False)
            require(read_json(path) == fixed, 'Export roundtrip mismatch')
            counts.update(fixed['counts'])
            entry = dict(game_id=game['game_id'], number=game['number'], split=game['split'],
                         game=game['game'], labels=path.name, labels_sha256=sha256(path),
                         counts=fixed['counts'], parent_labels=str(parent_path),
                         parent_labels_sha256=game['labels_sha256'],
                         native_settlement=str(ledger_path), native_settlement_sha256=record['sha256'])
            entries.append(entry)
            atomic_json(out / 'progress.json', dict(status='RUNNING', games=len(entries), counts=dict(counts)))
            if len(entries) % 50 == 0:
                print(len(entries), game['game_id'], flush=True)
    except Exception as error:
        atomic_json(out / 'failure.json', dict(status='FAIL', completed=len(entries), error=repr(error)))
        raise
    result = dict(schema=SCHEMA, status='PASS', parent=str(args.dataset.resolve()), parent_sha256=parent_sha,
                  native_report=str(args.settlements.resolve()), native_report_sha256=sha256(args.settlements),
                  games=entries, counts=dict(counts), seconds=time.perf_counter()-start,
                  training=False, observation_changed=False, action_targets_changed=False,
                  labels_removed=0, group_contract='Native damage Combo roles; execution links are a separate axis')
    atomic_json(out / 'dataset.json', result)
    print(json.dumps({k:result[k] for k in ('status', 'counts', 'seconds')}, indent=2))


if __name__ == '__main__':
    main()
