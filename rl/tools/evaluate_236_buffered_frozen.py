"""Same-checkpoint frozen match probe for opt-in 236B input recipes."""

import argparse
from collections import deque
import hashlib
import json
import sys
from pathlib import Path
from unittest.mock import patch

from sokurl_platform.command_input import Keys
from soku_rl.policy import action65
from soku_rl.env.encoding import decode_action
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
    parser.add_argument('--preamble236-when-forward15', action='store_true')
    parser.add_argument('--dynamic-forward-guard', action='store_true')
    parser.add_argument('--matches', type=int, default=6)
    parser.add_argument('--seed', type=int, default=2026122502)
    args = parser.parse_args()
    if sum((bool(args.neutral_prefix), bool(args.held_forward_before_b),
            args.preamble236_when_forward15, args.dynamic_forward_guard)) > 1:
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
    source_tick = Action65Controller.tick
    requested = []
    pending_changes = []
    accepted = []
    submitted = {}
    input_frames = {}

    def queued_program(self, name):
        original = source_program(self, name)
        if name == '236B' and getattr(self, '_risk_preamble236', False):
            return (Keys(4, '', 2, 1), Keys(1, '', 2, 1),
                    Keys(2, '', 2, 1), Keys(3, '', 2, 1),
                    Keys(6, '', 4, 1), Keys(6, 'B', 2, 1), Keys(5, '', 1, 1))
        if name == '236B' and args.held_forward_before_b:
            return (Keys(2, '', 1, 1), Keys(3, '', 1, 1),
                    Keys(6, '', args.held_forward_before_b, 1),
                    Keys(6, 'B', 2, 1), Keys(5, '', 1, 1))
        if name == '236B' and args.neutral_prefix:
            return (Keys(5, '', args.neutral_prefix, 1), *original)
        return original

    def audited_select(self, index, state):
        previous = self.pending_236
        history = submitted.setdefault(id(self), deque(maxlen=15))
        recent_forward = min((state['frame']-frame for frame, segment, direction in history
                              if segment == state['segment'] and direction == 6
                              and 0 < state['frame']-frame <= 15), default=None)
        preamble = (args.preamble236_when_forward15 and action65.ACTIONS[index] == '236B'
                    and recent_forward is not None)
        if action65.ACTIONS[index] == '236B':
            requested.append(dict(controller=id(self), frame=state['frame'],
                                  character=state['character'], recent_forward_age=recent_forward,
                                  preamble_applied=preamble, airborne=state['airborne']))
        self.compiler._risk_preamble236 = preamble
        try:
            result=source_select(self, index, state)
            if action65.ACTIONS[index] == '236B' and args.dynamic_forward_guard:
                pending = self.pending_236
                requested[-1].update(start_frame=pending.start_frame if pending else state['frame'],
                                     repeated=pending is not None and pending is previous)
            if previous and self.pending_236 is not previous:
                pending_changes.append(dict(controller=id(self), frame=state['frame'],
                    request_frame=previous.request_frame, replacement=action65.ACTIONS[index]))
            return result
        finally:
            self.compiler._risk_preamble236 = False

    def audited_tick(self, state):
        pending = self.pending_236
        action = source_tick(self, state)
        if pending and self.pending_236 is None:
            pending_changes.append(dict(controller=id(self), frame=state['frame'],
                request_frame=pending.request_frame, started=self.active == pending.index))
        keys = decode_action(action).inputs
        input_frames.setdefault(id(self), deque(maxlen=24)).append(
            (state['frame'], state['segment'], state['facing'], keys))
        direction = 6 if keys[0] * state['facing'] == 1 else 0
        submitted.setdefault(id(self), deque(maxlen=15)).append(
            (state['frame'], state['segment'], direction))
        return action

    def audited_observe(self, events, seat, state):
        events = tuple(events)
        for event in events:
            if (event.get('kind') == 'ACTION_TRANSITION' and event.get('attacker_seat') == seat
                    and event.get('accepted') and event.get('command_combination_before') is not None
                    and event.get('action_after') in (520, 560)):
                row = dict(controller=id(self), frame=event['frame'],
                           action=event['action_after'], command=event['command_combination_before'])
                if row['action'] == 520 and row['command'] & 512:
                    history = [item for item in input_frames.get(id(self), ())
                               if item[1] == state['segment'] and item[0] <= row['frame']]
                    press = next((item[0] for prev, item in reversed(list(zip(history, history[1:])))
                                  if item[0] == prev[0] + 1 and row['frame'] - item[0] <= 6
                                  and not prev[3][3] and item[3][3]), None)
                    end = row['frame'] if press is None else press
                    row.update(b_press_frame=press,
                               submitted_before=[dict(frame=f, facing=d, keys=k)
                                                 for f, _, d, k in history if end - 15 <= f < end])
                accepted.append(row)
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
    if args.dynamic_forward_guard:
        argv.append('--forward-buffer-guard')
    try:
        with (patch.object(sys, 'argv', argv),
              patch.object(action65.Action65Compiler, 'program', queued_program),
              patch.object(Action65Controller, 'select', audited_select),
              patch.object(Action65Controller, 'tick', audited_tick),
              patch.object(Action65Controller, 'observe', audited_observe)):
            evaluate()
    finally:
        if output.exists():
            report_path = output/'report.json'
            report = json.loads(report_path.read_text()) if report_path.is_file() else {}
            audit = dict(status=report.get('status'), neutral_prefix_frames=args.neutral_prefix,
                         held_forward_before_b_frames=args.held_forward_before_b,
                         preamble236_when_forward15=args.preamble236_when_forward15,
                         dynamic_forward_guard=args.dynamic_forward_guard,
                         source_checkpoint=str(args.checkpoint.resolve()),
                         source_checkpoint_sha256=digest(args.checkpoint),
                         bridge_sha256=bridge_sha, tool_sha256=digest(__file__),
                         games=len(report.get('games', [])), requests_236b=requested,
                         pending_changes=pending_changes,
                         native_236_560=sum(event['action'] == 560 and event['command'] & 2 != 0
                                            for event in accepted),
                         native_623_520=sum(event['action'] == 520 and event['command'] & 512 != 0
                                            for event in accepted), native_transitions=accepted,
                         native_closed=report.get('native_closed'),
                         bridge_verified=report.get('bridge_verified'))
            (output/'input-queue-audit.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
