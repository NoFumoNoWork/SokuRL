"""Export first-break supervision indices for archived single-round Lua teachers."""
import argparse
from collections import defaultdict
from dataclasses import asdict
import gzip
import json
from pathlib import Path

import numpy as np

from soku_rl.rl.event_dataset import read_json, sha256
from soku_rl.rl.guard_demonstrations import extract_guard_demonstration


def extract(folder):
    report = read_json(folder / 'report.json')
    manifest = read_json(folder / 'native-trace-manifest.json')
    if report['status'] != 'COMPLETE' or manifest['status'] != 'COMPLETE' or manifest['errors']:
        raise ValueError('Incomplete game or frame archive')
    games = defaultdict(dict)
    for game in report['games']:
        lane, ctx = game['lane_id'], game['context']
        segment = ctx['native_segment']
        if segment in games[lane] or len(game['rounds']) != 1:
            raise ValueError('Expected one distinct native segment per teacher round')
        games[lane][segment] = game
    if not games or set(games) != {int(k) for k in manifest['lanes']}:
        raise ValueError('Teacher and trace lane inventory differs')
    for lane, episodes in sorted(games.items()):
        trace = folder / f'native-frames-lane{lane}.jsonl.gz'
        digest = manifest['lanes'][str(lane)]['sha256']
        if sha256(trace) != digest:
            raise ValueError(f'Changed frame archive {trace}')
        frames = defaultdict(list)
        with gzip.open(trace, 'rb') as stream:
            for row in map(json.loads, stream):
                if row['lane'] != lane:
                    raise ValueError('Native frame in wrong lane')
                frames[row['segment']].append(row)
        if set(frames) != set(episodes):
            raise ValueError('Native segments differ from game receipts')
        for segment, game in episodes.items():
            ordinal = game['context']['match_ordinal']
            suffix = f'{lane}-{ordinal}'
            labels = folder / f'labels-{suffix}.json'
            teacher = folder / f'teacher-{suffix}.npz'
            with np.load(teacher, allow_pickle=False) as data:
                grid = data['frames']
                if len(grid) != len(data['obs']):
                    raise ValueError(f'Teacher frame and observation counts differ in {teacher}')
            demo = extract_guard_demonstration(frames[segment], read_json(labels), grid,
                                               game['learner_seat'])
            crush = game['guard_audit']['rounds'][0]['crush_frames']
            found = next((s.end for s in demo.segments if s.kind == 'break'), None)
            if found != min(crush, default=None):
                raise ValueError(f'Native break mismatch in {teacher}')
            yield dict(lane=lane, ordinal=ordinal, seat=game['learner_seat'], segment=segment,
                       teacher=teacher.name, teacher_sha256=sha256(teacher),
                       labels_sha256=sha256(labels), trace_sha256=digest, **asdict(demo))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    rows = list(extract(args.archive))
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(dict(schema='guard_demonstrations_v1', archive=str(args.archive.resolve()),
                       episodes=rows), stream, indent=2)
    print(f'{len(rows)} episodes, {sum(len(r["steps"]) for r in rows)} labeled decisions')


if __name__ == '__main__':
    main()
