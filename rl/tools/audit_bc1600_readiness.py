"""Inventory BC inputs without reading sealed examples or changing their labels."""
from collections import Counter
import argparse
from pathlib import Path

from soku_rl.rl.settlement_labels import read_json, sha256, load_corrected_shard
from soku_rl.rl.source_stream import atomic_json

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    if not out.is_relative_to(ROOT / 'rl/runs') or out.exists():
        raise ValueError('Fresh project-local report required')
    catalog = Path('P:/SokuRL/datasets/god1600-20261105/export1600/dataset.json')
    data = read_json(catalog)
    games = data['games']
    if len(games) != 1600 or len({g['game_id'] for g in games}) != 1600:
        raise ValueError('Complete unique 1600 inventory required')
    splits = Counter(g['split'] for g in games)
    # Sealed entries are counted only from catalog metadata, never opened.
    development = [g for g in games if g['split'] in ('train', 'validation')]
    if len(development) != 1523:
        raise ValueError(f'Unexpected development split: {splits}')
    checked = 0
    missing = []
    admitted = []
    for entry in development:
        path = catalog.parent / entry['labels']
        if sha256(path) != entry['labels_sha256']:
            raise ValueError(f'Label hash mismatch: {path}')
        checked += 1
        fields = [k for k in ('parent_labels', 'parent_labels_sha256',
                              'native_settlement', 'native_settlement_sha256') if k not in entry]
        if fields:
            missing.append(dict(game_id=entry['game_id'], missing_fields=fields))
            name = entry['game_id'] + '.json.gz'
            candidates = [ROOT / 'rl/runs' / stage / entry['game_id'] / 'charge' / name
                for stage in ('god1600-export-20261106', 'god1600-export-resume-20261106',
                              'god1600-four-replay-20261106/label-stage')]
            expected_parent = read_json(entry['native'])['source']['labels_sha256']
            parents = [p for p in candidates if p.is_file() and sha256(p) == expected_parent]
            if not parents:
                raise ValueError(f'Absent or conflicting preserved charge parent: {entry["game_id"]}: {parents}')
            entry = dict(entry, parent_labels=str(parents[0]), parent_labels_sha256=sha256(parents[0]),
                native_settlement=entry['native'], native_settlement_sha256=entry['native_sha256'])
            load_corrected_shard(catalog.parent, entry)
        admitted.append(entry)
    out.mkdir(parents=True)
    atomic_json(out / 'labels-development.json', dict(schema=data['schema'], status='PASS',
        games=admitted, label_stage_only=True, training_ready=False,
        source_catalog_sha256=sha256(catalog), sealed_examples_included=False))
    atomic_json(out / 'report.json', dict(status='PREPARATION_REQUIRED',
        catalog=str(catalog), catalog_sha256=sha256(catalog), split_counts=dict(splits),
        verified_development_label_hashes=checked, sealed_examples_opened=0,
        incomplete_consumer_bindings=missing, long_training_started=False,
        remaining=['new880 complete observation features', 'new880 factual action history',
                   'new880 existing-rule defense supplements', 'combined strict consumer admission'],
        jitter_entry='train_first_stage_bc --observation-jitter',
        jitter_maximum_shift=2, validation_augmented=False))
    print(dict(checked=checked, splits=dict(splits), missing_bindings=len(missing)), flush=True)


if __name__ == '__main__':
    main()
