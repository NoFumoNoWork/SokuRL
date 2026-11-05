"""Build six-time factual histories from existing validated eight-plane exports."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from train_hit_guard import Data, FEATURES, DATASET
from soku_rl.rl.event_feature_store import observations
from soku_rl.rl.action_state_history_bc import reconstruct_records, SCHEMA, OFFSETS, FIELDS
from soku_rl.rl.settlement_labels import sha256, check_file
from soku_rl.rl.source_stream import atomic_json

ROOT = Path(__file__).resolve().parents[2]


def run(args):
    out = args.output.resolve()
    if not out.is_relative_to(ROOT/'rl/runs') or out.exists():
        raise ValueError('Fresh project-local output required')
    out.mkdir(parents=True)
    data = Data()
    selected = (data.train[:1]+data.validation[:1]) if args.smoke else data.train+data.validation
    report = dict(status='PREPARING', schema=SCHEMA, offsets=list(OFFSETS), fields=list(FIELDS),
                  dataset_sha256=sha256(DATASET), feature_report_sha256=sha256(FEATURES/'report.json'),
                  games=[], sealed_used=False, native_reads=False, started=time.time(), smoke=args.smoke)
    for game in selected:
        case = data.cases[game]
        source = FEATURES/case['shard']
        check_file(source, case['sha256'])
        records = reconstruct_records(observations(source, case['frames']), case['frames'])
        target = out/(game+'.npz')
        np.savez_compressed(target, records=records)
        report['games'].append(dict(game_id=game, split=data.entries[game]['split'],
            frames=case['frames'], sidecar=target.name, sha256=sha256(target),
            source=str(source), source_sha256=case['sha256']))
        report['seconds'] = time.time()-report['started']
        atomic_json(out/'report.json', report)
        print('PREPARED', len(report['games']), game, flush=True)
    report.update(status='PASS_FACTUAL_HISTORY_PREPARATION', finished=time.time())
    atomic_json(out/'report.json', report)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--smoke', action='store_true')
    run(p.parse_args())
