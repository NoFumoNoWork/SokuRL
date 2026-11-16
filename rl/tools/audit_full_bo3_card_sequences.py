"""Check the actual E/F BC class counts before launching an optimizer."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from soku_rl.rl.full_bo3_card_data import load_sequences
from soku_rl.rl.source_stream import atomic_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('export', type=Path)
    parser.add_argument('verified_use', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    report = json.loads((args.export/'report.json').read_bytes())
    if report['status'] != 'COMPLETE' or len(report['sources']) != report['target']:
        raise ValueError('Wait for the full export and all receipts')
    uses = {entry['seed']: entry for entry in json.loads(args.verified_use.read_bytes())['trials']}
    stats = defaultdict(Counter)
    for source in report['sources']:
        seed = source['seed']
        for seq in load_sequences(args.export, seed, uses.get(seed), include_observations=False):
            teacher = seq.teacher
            ordinary = teacher == 0
            stats[source['split']].update(dict(ordinary=int(ordinary.sum()),
                ordinary_empty=int((ordinary & seq.empty).sum()),
                ordinary_insufficient=int((ordinary & seq.unavailable & ~seq.empty).sum()),
                ordinary_other=int((ordinary & ~seq.unavailable).sum()),
                change=int((teacher == 1).sum()), use=int((teacher == 2).sum()),
                excluded=int((teacher < 0).sum())))
    atomic_json(args.output, dict(status='COMPLETE', accepted=report['target'], counts=stats,
                                  missing=report['missing']))


if __name__ == '__main__':
    main()
