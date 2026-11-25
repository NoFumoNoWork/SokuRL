"""Same-checkpoint frozen match probe for an opt-in 236B neutral input queue."""

import argparse
from collections import Counter
import hashlib
import json
import sys
from pathlib import Path
from unittest.mock import patch

from sokurl_platform.command_input import Keys
from soku_rl.policy import action65
from soku_rl.rl.factual65_policy import Action65Controller

from train_target_card_bo3 import main as evaluate


ROOT = Path(__file__).resolve().parents[2]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--named-model', type=Path, required=True)
    parser.add_argument('--bridge', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--neutral-prefix', type=int, choices=(0, 12), required=True)
    parser.add_argument('--held-forward-before-b', type=int, choices=(0, 12), default=0)
    parser.add_argument('--matches', type=int, default=6)
    parser.add_argument('--seed', type=int, default=2026122502)
    args = parser.parse_args()
    if args.neutral_prefix and args.held_forward_before_b:
        raise ValueError('Choose one opt-in 236B input recipe')
    output = args.output.resolve()
    if not 6 <= args.matches <= 24 or args.matches % 6 or output.exists():
        raise ValueError('Fresh output and six-lane match multiple within 24 required')
    if not output.is_relative_to(Path('P:/SokuRL/runs').resolve()):
        raise ValueError('Frozen evaluation output must be in P:/SokuRL/runs')
    bridge_sha = digest(args.bridge)
    source_program = action65.Action65Compiler.program
    source_select = Action65Controller.select
    source_observe = Action65Controller.observe
    requested = []
    accepted = []

    def queued_program(self, name):
        original = source_program(self, name)
        if name == '236B' and args.held_forward_before_b:
            return (Keys(2, '', 1, 1), Keys(3, '', 1, 1),
                    Keys(6, '', args.held_forward_before_b, 1),
                    Keys(6, 'B', 2, 1), Keys(5, '', 1, 1))
        if name == '236B' and args.neutral_prefix:
            return (Keys(5, '', args.neutral_prefix, 1), *original)
        return original

    def audited_select(self, index, state):
        if action65.ACTIONS[index] == '236B':
            requested.append(dict(controller=id(self), frame=state['frame'],
                                  character=state['character']))
        return source_select(self, index, state)

    def audited_observe(self, events, seat, state):
        events = tuple(events)
        for event in events:
            if (event.get('kind') == 'ACTION_TRANSITION' and event.get('attacker_seat') in (0, 1)
                    and event.get('accepted') and event.get('command_combination_before') is not None
                    and event.get('action_after') in (520, 560)):
                accepted.append(dict(controller=id(self), frame=event['frame'],
                                     action=event['action_after'],
                                     command=event['command_combination_before']))
        return source_observe(self, events, seat, state)

    argv = ['train_target_card_bo3', str(args.named_model), str(args.bridge), str(output),
            '--bridge-sha', bridge_sha, '--seed', str(args.seed),
            '--initial-checkpoint', str(args.checkpoint), '--single-role', 'MarisaPassive',
            '--opponent-start-hp', '500', '--opponent-start-edge',
            '--corner-opening-distance', '600', '--opponent-start-spirit-cap', '800',
            '--spirit-cap-recovery-loss', '--wins-required', '1',
            '--passive-profile', 'corner_reactive_guard', '--matches', str(args.matches),
            '--frozen', '--lane-count', '6', '--round-limit', '7200',
            '--fixed-weather', 'clear', '--guard-audit']
    try:
        with (patch.object(sys, 'argv', argv),
              patch.object(action65.Action65Compiler, 'program', queued_program),
              patch.object(Action65Controller, 'select', audited_select),
              patch.object(Action65Controller, 'observe', audited_observe)):
            evaluate()
    finally:
        if output.exists():
            report_path = output/'report.json'
            report = json.loads(report_path.read_text()) if report_path.is_file() else {}
            counts = Counter((event['action'], event['command']) for event in accepted)
            audit = dict(status=report.get('status'), neutral_prefix_frames=args.neutral_prefix,
                         held_forward_before_b_frames=args.held_forward_before_b,
                         source_checkpoint=str(args.checkpoint.resolve()),
                         source_checkpoint_sha256=digest(args.checkpoint),
                         bridge_sha256=bridge_sha, tool_sha256=digest(__file__),
                         games=len(report.get('games', [])), requests_236b=requested,
                         native_236_560=counts[(560, 2)],
                         native_623_520=counts[(520, 514)], native_transitions=accepted,
                         native_closed=report.get('native_closed'),
                         bridge_verified=report.get('bridge_verified'))
            (output/'input-queue-audit.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
