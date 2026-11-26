"""Bounded 4F Action63 input-spacing probe through existing Platform readers.

This measures observed native acceptance. It does not assert the game's
command-parser priority or change the training input executor.
"""

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import time

from sokurl_platform.command_input import Keys, NEUTRAL
from soku_rl.env.encoding import decode_action
from soku_rl.policy.action63 import INDEX
from soku_rl.policy.god.command_intents import SourceCommandCompiler
from soku_rl.policy.god.package import ScriptPackage
from soku_rl.rl.action63 import Action63Controller
from soku_rl.rl.factual65_policy import Action65Controller, FORWARD_BUFFER_VERSION
from event_bc import private_game

ROOT = Path(__file__).resolve().parents[2]


def save(path, value):
    path.write_text(json.dumps(value, indent=2), encoding='utf-8')


def schedules(phase):
    base = [('cold236', ('236B',)), ('cold623', ('623B',))]
    ages = (0, 3) if phase == 'pilot' else range(7)
    return base + [(f'forward_gap{n*4}', ('6move', *('5move',)*n, '236B'))
                   for n in ages]


def run_case(probe, compiler, name, decisions, horizon=120, repeat_period=None,
             single_delay=None, repeat_filter='all', neutral_prefix=0,
             composite_back_down=False, long6_button_offset=None,
             hold_button6=False, preamble_motion=None, preamble_hold=None,
             forward_guard=False, forward_buffer_gap=13):
    probe.reset()
    probe.place('whiff', '5B')
    states = probe.snapshot()
    controllers = [(Action65Controller(compiler,forward_buffer_guard=True,
                                       forward_buffer_gap=forward_buffer_gap)
                    if forward_guard else Action63Controller(compiler)) for _ in states]
    if (neutral_prefix or composite_back_down or long6_button_offset is not None
            or hold_button6 or preamble_motion):
        for controller in controllers:
            original = controller.compiler.program
            controller.compiler.program = lambda command, original=original: (
                (*((Keys(d, '', 2, 1) for d in (4, 1, 2, 3)) if preamble_motion == '236B'
                    else (Keys(d, '', 2, 1) for d in (6, 3, 2, 1))),
                 *((Keys(6 if preamble_motion == '236B' else 4, '', preamble_hold, 1),)
                   if preamble_hold else ()),
                 Keys(6 if preamble_motion == '236B' else 4, 'B', 2, 1),
                 Keys(5, '', 1, 1))
                if command == preamble_motion else
                (Keys(5, '', neutral_prefix, 1), *original(command))
                if command == '236B' and neutral_prefix else
                (Keys(2, '', 1, 1), Keys(3, '', 1, 1),
                 Keys(6, 'B', 6, 1), Keys(5, '', 1, 1))
                if command == '236B' and hold_button6 else
                (Keys(2, '', 1, 1), Keys(3, '', 1, 1),
                 *((Keys(6, '', long6_button_offset, 1),) if long6_button_offset else ()),
                 Keys(6, 'B', 2, 1),
                 *((Keys(6, '', 4-long6_button_offset, 1),)
                   if long6_button_offset < 4 else ()),
                 Keys(5, '', 1, 1))
                if command == '236B' and long6_button_offset is not None else
                (Keys(4, '', 2, 1), Keys(1, '', 2, 1))
                if command == '4move' and composite_back_down else original(command))
    rows = [dict(name=name, character=s['character'], decisions=[], frames=[], events=[],
                 start_frame=s['frame'], start_hash=hashlib.sha256(
                     json.dumps(s, sort_keys=True).encode()).hexdigest()) for s in states]
    for tick in range(horizon):
        keys = []
        for lane, (state, controller, row) in enumerate(zip(states, controllers, rows, strict=True)):
            if single_delay is not None:
                request_due = tick == 0 or tick == single_delay
            elif repeat_period is None:
                request_due = tick % 4 == 0
            else:
                index = tick//repeat_period
                allowed = (repeat_filter == 'all' or
                           repeat_filter == 'skip2' and index != 2 or
                           repeat_filter == 'skip2and3' and index not in (2, 3) or
                           repeat_filter == 'keepodd' and index % 2 == 1 or
                           repeat_filter == 'keeponeinthree' and index % 3 == 1)
                request_due = tick == 0 or (0 < tick <= 80 and tick % repeat_period == 0 and allowed)
            if request_due:
                pending = getattr(controller, 'pending_236', None)
                fallback = controller.catalog[pending.index]['name'] if pending else '5move'
                requested = ('5A' if tick == 0 else '236B') if repeat_period is not None or single_delay is not None else (
                    decisions[tick//4] if tick//4 < len(decisions) else fallback)
                request_index = INDEX[requested]
                forced = controller.attack_busy
                applied = requested if not forced and controller.allows(request_index, state['character']) else None
                controller.select(INDEX[applied or '5move'], state)
                row['decisions'].append(dict(frame=state['frame'], requested=requested,
                    applied=applied, forced_continuation=forced,
                    airborne=bool(state['airborne'])))
            values = tuple(decode_action(controller.tick(state)).inputs)
            keys.append(values)
            row['frames'].append(dict(frame=state['frame'], action=state['action'], keys=values,
                active=controller.attempts[-1]['command'] if controller.attempts else None))
        states, events = probe.step(keys, [NEUTRAL] * len(states))
        for lane, (state, controller, row) in enumerate(zip(states, controllers, rows, strict=True)):
            controller.observe(events[lane], 0, state)
            row['events'].extend(event for event in events[lane]
                if event['attacker_seat'] == 0 and event['kind'] == 'ACTION_TRANSITION')
    for lane, row in enumerate(rows):
        row['accepted'] = [dict(frame=e['frame'], before=e['action_before'],
            after=e['action_after'], command=e.get('command_combination_before'),
            lineage=e.get('lineage'), scope=e.get('native_input_scope'))
            for e in row['events'] if e.get('accepted') and e['action_before'] != e['action_after']]
        row['last_frame'] = states[lane]['frame']
        row['attempts'] = controllers[lane].attempts
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--phase', choices=('pilot', 'sweep', 'repeat', 'single', 'fine',
                                             'early', 'skip', 'prefix4', 'buffered',
                                             'forwardbuffer', 'between236back',
                                             'between236neutral', 'composite41',
                                             'long6', 'long6_after',
                                             'long6_edge', 'long6_holdb',
                                             'preamble', 'forward_guard',
                                             'forward_guard_air', 'forward_guard_edge',
                                             'forward_guard_pending'), default='pilot')
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists() or not output.is_relative_to(ROOT/'rl/runs'):
        raise ValueError('new output inside rl/runs required')
    output.mkdir(parents=True)
    private_game(ROOT/'th123_jp', output/'game')
    os.environ['SOKURL_GAME_DIR'] = str(output/'game')
    os.environ.update(SOKURL_COMBAT_EVENTS='1', SOKURL_NATIVE_INPUT_COUNTERS='1',
        SOKURL_FRESH_RESET='1', SOKURL_HEADLESS_RENDER='1', SOKURL_UNLIMITED_PACING='1',
        SOKURL_MUTE_AUDIO='1', SOKURL_REPLAY_INPUT_CAPTURE='0')
    package = ScriptPackage(ROOT/'third_party/th123_ai/package/th123ai/script',
                            ROOT/'third_party/th123_ai/source/th123_ai/api.ai')
    compiler = SourceCommandCompiler(package)
    report = dict(status='RUNNING', phase=args.phase, decision_frames=4,
        scene='Clear, cards disabled, fixed seed, distant neutral defender',
        cases=[], source_sha256=hashlib.sha256(
            package.files['function_command.txt']).hexdigest())
    if args.phase.startswith('forward_guard'):
        report['forward_buffer_version'] = FORWARD_BUFFER_VERSION
    save(output/'report.json', report)
    from probe_action_opportunities import Probe
    from sokurl_platform import sokurl
    if Path(sokurl.GAME_DIR).resolve() != (output/'game').resolve():
        raise RuntimeError('Native launcher imported before private game routing')
    probe = Probe()
    began = time.monotonic()
    try:
        probe.launch()
        cases = ([(f'after5A_repeat236_every{n}F', ('5A', '236B'), n, None, 'all')
                  for n in range(1, 5)] if args.phase == 'repeat' else
                 [(name, decisions, None, None, 'all') for name, decisions in (
                     ('cold236_baseline', ('236B',)),
                     ('cold236_long6_early', ('236B',)),
                     ('cold236_long6_middle', ('236B',)),
                     ('cold236_long6_late', ('236B',)),
                     ('forward236_baseline', ('6move', '236B')),
                     ('forward236_long6_early', ('6move', '236B')),
                     ('forward236_long6_middle', ('6move', '236B')),
                     ('forward236_long6_late', ('6move', '236B')))]
                  if args.phase == 'long6' else
                 [(f'{start}_delay{delay}', decisions, None, None, 'all')
                  for start, decisions in (('cold236', ('236B',)),
                                           ('forward236', ('6move', '236B')))
                  for delay in (6, 8, 10, 12)]
                  if args.phase == 'long6_after' else
                 [(f'{start}_delay{delay}', decisions, None, None, 'all')
                  for start, decisions in (('cold236', ('236B',)),
                                           ('forward236', ('6move', '236B')))
                  for delay in (11, 12)]
                  if args.phase == 'long6_edge' else
                 [(f'{start}_holdB6', decisions, None, None, 'all')
                  for start, decisions in (('cold236', ('236B',)),
                                           ('forward236', ('6move', '236B')))]
                  if args.phase == 'long6_holdb' else
                 [(f'{start}_{suffix}', decisions, None, None, 'all')
                  for start, decisions in (('cold236', ('236B',)),
                                           ('forward236', ('6move', '236B')),
                                           ('cold214', ('214B',)),
                                           ('back214', ('4move', '214B')))
                  for suffix in ('baseline', 'prep0', 'prep2', 'prep4')]
                  if args.phase == 'preamble' else
                 [(name, decisions, None, None, 'all') for name,decisions in (
                     ('guard_cold236', ('236B',)),
                     ('guard_forward6', ('6move', '236B')),
                     ('guard_forward3', ('3move', '236B')),
                     ('guard_airborne9', ('9move', '5move', '236B')),
                     ('guard_forward6_back4', ('6move', '4move', '236B')),
                     ('guard_forward6_gap12', ('6move', '5move', '5move', '5move', '236B')))]
                  if args.phase == 'forward_guard' else
                 [('guard_airborne9', ('9move', '5move', '236B'), None, None, 'all')]
                  if args.phase == 'forward_guard_air' else
                 [(f'guard_forward6_gap{gap}', ('6move','236B'), None, None, 'all')
                  for gap in (14,15)]
                  if args.phase == 'forward_guard_edge' else
                 [(name, decisions, None, None, 'all') for name, decisions in (
                     ('repeat236', ('6move', '236B', '236B', '236B', '236B')),
                     ('replace5A', ('6move', '236B', '5A')),
                     ('replace6A', ('6move', '236B', '6A')),
                     ('replace9', ('6move', '236B', '9move')),
                     ('replace28', ('6move', '236B', '2move', '8move')),
                     ('air236', ('9move', '5move', '236B')))]
                  if args.phase == 'forward_guard_pending' else
                 [(name, decisions, None, None, 'all') for name, decisions in (
                     ('forward_back4_236', ('6move', '4move', '236B')),
                     ('forward_back2_down2_236', ('6move', '4move', '236B')),
                     ('two236_neutral48_back4', ('236B', *('5move',)*12, '4move', '236B')),
                     ('two236_neutral48_back2_down2', ('236B', *('5move',)*12, '4move', '236B')),
                     ('two236_neutral52', ('236B', *('5move',)*13, '236B')),
                     ('two236_neutral56_back4', ('236B', *('5move',)*14, '4move', '236B')),
                     ('two236_neutral56_back2_down2', ('236B', *('5move',)*14, '4move', '236B')),
                     ('two236_neutral60', ('236B', *('5move',)*15, '236B')))]
                  if args.phase == 'composite41' else
                 [(f'two236_{"back" if args.phase == "between236back" else "neutral"}{n}',
                   ('236B', '5move', *(('4move' if args.phase == 'between236back' else '5move',)*n),
                    '236B'), None, None, 'all') for n in range(13)]
                  if args.phase in ('between236back', 'between236neutral') else
                 [(f'after5A_repeat4_{mode}', ('5A', '236B'), 4, None, mode)
                  for mode in ('skip2', 'skip2and3', 'keepodd', 'keeponeinthree')]
                  if args.phase == 'skip' else
                 [(f'after5A_repeat4_neutral{n}', ('5A', '236B'), 4, None, 'all')
                  for n in (8, 12, 16)] if args.phase == 'buffered' else
                 [(f'forward_then236_neutral{n}', ('6move', '236B'), None, None, 'all')
                  for n in (12, 16)] if args.phase == 'forwardbuffer' else
                 [(f'after5A_single236_at{n}F', ('5A', '236B'), None, n, 'all')
                  for n in ((10, 12, 14, 15) if args.phase == 'fine' else
                            (4, 5, 6, 7, 9, 11) if args.phase == 'early' else
                            (8, 16, 24, 32, 40, 48))]
                  if args.phase in ('single', 'fine', 'early') else
                 [(name, decisions, None, None, 'all') for name, decisions in (
                     ('back_then236', ('4move', '236B')),
                     ('forward_back_then236', ('6move', '4move', '236B')),
                     ('forward_back_neutral_then236', ('6move', '4move', '5move', '236B')),
                     ('after5A_back_then236', ('5A', '5move', '4move', '236B')))]
                  if args.phase == 'prefix4' else
                 [(name, decisions, None, None, 'all') for name, decisions in schedules(args.phase)])
        for index, (name, decisions, repeat_period, single_delay, repeat_filter) in enumerate(cases):
            neutral_prefix = int(name.rsplit('neutral', 1)[1]) if args.phase in ('buffered', 'forwardbuffer') else 0
            composite_back_down = 'back2_down2' in name
            hold_button6 = name.endswith('holdB6')
            preamble_motion = ('236B' if '236' in name else '214B') if '_prep' in name else None
            preamble_hold = int(name.rsplit('prep', 1)[1]) if preamble_motion else None
            long6_button_offset = ({'early': 0, 'middle': 2, 'late': 4,
                                    'delay6': 6, 'delay8': 8, 'delay10': 10,
                                    'delay11': 11,
                                    'delay12': 12}.get(name.rsplit('_', 1)[-1])
                                   if args.phase in ('long6', 'long6_after',
                                                     'long6_edge') else None)
            rows = run_case(probe, compiler, name, decisions,
                            horizon=160 if repeat_period else 120, repeat_period=repeat_period,
                            single_delay=single_delay, repeat_filter=repeat_filter,
                            neutral_prefix=neutral_prefix,
                            composite_back_down=composite_back_down,
                            long6_button_offset=long6_button_offset,
                            hold_button6=hold_button6,
                            preamble_motion=preamble_motion,
                            preamble_hold=preamble_hold,
                            forward_guard=args.phase.startswith('forward_guard'),
                            forward_buffer_gap=(int(name.rsplit('gap',1)[1])
                                                if args.phase == 'forward_guard_edge' else
                                                15 if args.phase == 'forward_guard_pending' else 13))
            file = output/f'{index:02d}-{name}.json.gz'
            with gzip.open(file, 'wt', encoding='utf-8') as stream:
                json.dump(rows, stream)
            summary = dict(name=name, decisions=list(decisions), request_period_frames=repeat_period,
                single_delay_frames=single_delay, repeat_filter=repeat_filter,
                neutral_prefix_frames=neutral_prefix,
                composite_back_down=composite_back_down,
                long6_button_offset=long6_button_offset,
                hold_button6=hold_button6,
                preamble_motion=preamble_motion,
                preamble_hold_frames=preamble_hold,
                forward_guard=args.phase.startswith('forward_guard'),
                forward_buffer_gap=(int(name.rsplit('gap',1)[1])
                                    if args.phase == 'forward_guard_edge' else
                                    15 if args.phase == 'forward_guard_pending' else 13),
                file=file.name,
                sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
                characters=[dict(character=row['character'], accepted=row['accepted'],
                    start_hash=row['start_hash'], requests=sum(
                        item['requested']=='236B' for item in row['decisions']),
                    applied=sum(item['applied']=='236B' for item in row['decisions'])) for row in rows])
            report['cases'].append(summary)
            save(output/'report.json', report)
            print(json.dumps(summary, ensure_ascii=False), flush=True)
        report['status'] = 'COMPLETE_OBSERVATIONAL'
    except BaseException as error:
        report.update(status='FAILED', error=repr(error))
        raise
    finally:
        probe.close()
        report.update(seconds=time.monotonic()-began, native_frames=probe.total_frames,
                      reset_seconds=probe.resets)
        save(output/'report.json', report)
        import subprocess
        from runtime_storage import STORAGE_ROOT
        owner = (output/'game').resolve()/'private-runtime-owner.json'
        if owner.is_relative_to(STORAGE_ROOT.resolve()) and owner.is_file():
            subprocess.run([os.sys.executable, '-B', str(ROOT/'rl/tools/runtime_storage.py'),
                            'finish', str(owner)], check=True, timeout=45)


if __name__ == '__main__':
    main()
