"""Compare the existing and expanded trace hooks without changing game inputs.

Both private games must be prepared by the caller. Each side runs the existing
cold/fresh-reset validation, or explicitly cold-only independent starts;
normalized full readouts and raw frame hashes must
also match between DLL versions. Event coverage is reported separately.
"""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import validate_roster_readout as probe


def check_side(game, output, characters, workers, frames, cold_only=False):
    counts = Counter()
    digest = hashlib.sha256()
    base_reader, base_capture = probe.CurrentReader, probe.CombatCaptureClient
    event_path = output.parent / (output.name + '-events.jsonl.gz')
    with gzip.open(event_path, 'wt', encoding='utf8') as stream:
        class Reader(base_reader):
            def observe(self, raw, *args, **kwargs):
                result = super().observe(raw, *args, **kwargs)
                native = result[0]
                value = probe.observable(dict(world=native.world, players=native.players))
                sample = [int(raw.randomSeed), int(raw.frameId), int(raw.stateHash), value]
                digest.update(json.dumps(sample, sort_keys=True, separators=(',', ':')).encode())
                counts['observation_samples'] += 1
                return result

        class Capture(base_capture):
            def drain(self):
                events = super().drain()
                for event in events:
                    seat, kind = event['attacker_seat'], event['kind']
                    counts[f'{seat}:{kind}'] += 1
                    if kind == 'ACTION_TRANSITION' and event['accepted']:
                        counts[f'{seat}:accepted_transition'] += 1
                        if event['action_after'] >= 300:
                            counts[f'{seat}:accepted_attack'] += 1
                            if not event['attack_instance']:
                                counts[f'{seat}:attack_missing_instance'] += 1
                    if kind == 'OBJECT_CREATED' and not event['attack_instance']:
                        counts[f'{seat}:object_missing_root'] += 1
                    if kind.endswith('_RESOLUTION') and not event['attack_instance']:
                        counts[f'{seat}:contact_missing_root'] += 1
                    stream.write(json.dumps(dict(pid=self.pid, **event)) + '\n')
                return events

            def __init__(self, pid):
                super().__init__(pid)
                self.pid = pid

        probe.CurrentReader, probe.CombatCaptureClient = Reader, Capture
        try:
            probe.run(SimpleNamespace(game=game, output=output, characters=characters,
                                      workers=workers, frames=frames, cold_only=cold_only))
        finally:
            probe.CurrentReader, probe.CombatCaptureClient = base_reader, base_capture
    return dict(readout_sha256=digest.hexdigest(), counts=dict(counts), events=str(event_path))


def run(args):
    if args.output.exists():
        raise ValueError('Fresh output required')
    args.output.mkdir(parents=True)
    report = dict(status='RUNNING', characters=args.characters, frames=args.frames,
                  cold_only=bool(getattr(args,'cold_only',False)),
                  scope='Original common actions exercised by fixed_trace; not all skills/cards')
    path = args.output/'comparison.json'
    try:
        for side, game in [('baseline', args.baseline_game), ('candidate', args.candidate_game)]:
            report[side] = check_side(game, args.output/side, args.characters, args.workers, args.frames,
                                      bool(getattr(args,'cold_only',False)))
            path.write_text(json.dumps(report, indent=2), encoding='utf8')
        old, new = report['baseline'], report['candidate']
        assert old['readout_sha256'] == new['readout_sha256'], 'Hook changes game trajectory/readout'
        assert old['counts']['observation_samples'] == new['counts']['observation_samples']
        for seat in (0, 1):
            for kind in ('NATIVE_INPUT_SCOPE', 'accepted_attack'):
                assert new['counts'].get(f'{seat}:{kind}', 0) > 0, f'Missing {kind} for seat {seat}'
            assert new['counts'].get(f'{seat}:attack_missing_instance', 0) == 0
        report['status'] = 'PASS_PARITY_AND_EXERCISED_ACTION_CAPTURE'
    except BaseException:
        import traceback
        report.update(status='FAIL', error=traceback.format_exc())
        raise
    finally:
        path.write_text(json.dumps(report, indent=2), encoding='utf8')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline-game', type=Path, required=True)
    parser.add_argument('--candidate-game', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--characters', type=int, nargs=2, choices=range(20), required=True)
    parser.add_argument('--workers', type=int, choices=(1, 2), default=1)
    parser.add_argument('--frames', type=int, default=1800)
    parser.add_argument('--cold-only', action='store_true')
    args = parser.parse_args()
    if not 400 <= args.frames <= 3600:
        parser.error('Bounded 400..3600 frames required')
    run(args)
