"""Resume the bBBC mixed run with a read-only audit of real PPO optimizer steps."""

import argparse
from collections import Counter
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

from run_bbbc_curriculum import accept, read, wait_for_switch
from soku_rl.rl.event_dataset import sha256
from soku_rl.rl.ppo_gradient_audit import OpponentGradientAudit
from soku_rl.rl.source_stream import atomic_json
from soku_rl.rl.target_card_ppo import SharedTargetCardPPO


def train_with_audit():
    from train_target_card_bo3 import main as train

    output = Path(sys.argv[3]).resolve()
    original_train = SharedTargetCardPPO.train
    rollouts = 0

    def audited_train(model):
        nonlocal rollouts
        rollouts += 1
        if rollouts <= 2 or rollouts % 5 == 0:
            raw = model.get_env().venv.venv
            roles = [raw.world.lanes[slot][0] for slot in raw.slots]
            audit = OpponentGradientAudit(model, output/'opponent-gradient-audit.jsonl', roles)
            with audit.observe():
                return original_train(model)
        return original_train(model)

    with patch.object(SharedTargetCardPPO, 'train', audited_train):
        train()


def run_audited_training(call, output):
    result = subprocess.run(call)
    if result.returncode:
        path = output/'report.json'
        failed = read(path) if path.is_file() else {}
        transient = ('directx-error', 'dinput-error', 'timed out', 'timeout')
        if (failed.get('status') == 'FAILED' and failed.get('native_closed')
                and any(reason in failed.get('error', '').lower() for reason in transient)):
            retry = call if '--resume' in call else call + ['--resume']
            subprocess.run(retry, check=True)
        else:
            result.check_returncode()


def replay_passive4(args):
    from train_target_card_bo3 import full_mix_plan

    previous = read(args.prior_ledger)
    origin = Path(previous['before_switch'])
    origin_report = read(origin/'report.json')
    peer = Path(previous['after_switch'])
    reference = read(peer/'report.json')
    output = args.fresh_output.resolve()
    cut = previous['switch_at']
    matches = previous['combined_matches'] - cut
    if (previous['status'] != 'STOPPED' or previous['phase'] != 'paused_at_390'
            or cut != 210 or matches != 180 or output.exists() or args.ledger.exists()
            or reference['inputs'].get('full_mix_arm') != 'god4'):
        raise ValueError('Replay requires the verified 210-to-390 checkpoint pair and fresh output and ledger')
    roles = lambda report: Counter(row['role'] for row in report['games'])
    parent, before = accept(origin, cut, roles(origin_report), status='STOPPED', external_stop=True,
                            lane_roles=('MarisaPassive',)*4+('MarisaGod',)*2,
                            initial=Path(origin_report['initial_checkpoint']['path']))
    _, comparator = accept(peer, matches, roles(reference), status='STOPPED', initial=parent,
                           lane_roles=('MarisaGod',)*4+('MarisaPassive',)*2, external_stop=True)
    inputs = reference['inputs']
    if inputs['bridge'] != sha256(args.bridge):
        raise RuntimeError('Replay requires the same native Bridge as the comparison')
    lane_roles = tuple(role for role, _ in full_mix_plan('passive4', matches)[1][0])
    passive_goal = args.passive_match_goal
    ledger = dict(status='RUNNING', phase='mixed_passive4_replay', switch_at=cut,
                  total_matches=cut+matches if passive_goal is None else None, passive_match_goal=passive_goal,
                  before_switch=str(origin), after_switch=str(output), comparator=str(peer),
                  completed=dict(before_switch=before, comparison_god4=comparator),
                  source=subprocess.check_output(['git','rev-parse','HEAD'], text=True).strip(),
                  gradient_audit=dict(path=str(output/'opponent-gradient-audit.jsonl'),
                                      epoch=0, first_rollouts=2, rollout_interval=5))
    atomic_json(args.ledger, ledger)
    runner = Path(__file__).resolve().parents[1]/'run.py'
    call = [sys.executable,'-B',str(runner),'resume_bbbc_gradient_audit','--worker',
            str(args.model.resolve()),str(args.bridge.resolve()),str(output),
            '--bridge-sha',inputs['bridge'],'--seed',str(inputs['seed']),
            '--lane-count','6','--round-limit','7200','--forward-buffer-guard',
            '--full-mix-arm','passive4','--passive-profile','responsive_keepaway',
            '--initial-checkpoint',str(parent),'--capture-first-rollout']
    call += (['--matches',str(matches)] if passive_goal is None
             else ['--passive-match-goal',str(passive_goal)])
    try:
        run_audited_training(call, output)
        if passive_goal is None:
            expected = Counter({role: lane_roles.count(role)*matches//6 for role in OpponentGradientAudit.roles})
        else:
            expected = roles(read(output/'report.json'))
            matches = expected.total()
        _, ledger['completed']['after_switch'] = accept(
            output, matches, expected, initial=parent, lane_roles=lane_roles, passive_goal=passive_goal)
        ledger.update(status='COMPLETE', phase='done')
        ledger['total_matches'] = cut + matches
    except BaseException as error:
        ledger.update(status='FAILED', error=f'{type(error).__name__}: {error}')
        raise
    finally:
        atomic_json(args.ledger, ledger)


def resume():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path)
    parser.add_argument('bridge', type=Path)
    parser.add_argument('prior_ledger', type=Path)
    parser.add_argument('ledger', type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--stop-at', type=int)
    mode.add_argument('--fresh-output', type=Path, help='Replay the 210-to-390 segment with four passive lanes')
    parser.add_argument('--passive-match-goal', type=int, help='The fresh run ends at this many passive BO3s')
    args = parser.parse_args()
    if args.passive_match_goal is not None and (args.fresh_output is None or args.passive_match_goal < 1):
        parser.error('A positive --passive-match-goal requires --fresh-output')
    if args.fresh_output is not None:
        replay_passive4(args)
        return

    ledger = read(args.prior_ledger)
    run = Path(ledger['after_switch'])
    parent = Path(ledger['completed']['before_switch']['checkpoint'])
    ledger.update(status='RUNNING', phase='draining_for_gradient_audit',
                  source=subprocess.check_output(['git','rev-parse','HEAD'], text=True).strip(),
                  gradient_audit=dict(path=str(run/'opponent-gradient-audit.jsonl'),
                                      epoch=0, first_rollouts=2, rollout_interval=5))
    ledger.pop('error', None)
    atomic_json(args.ledger, ledger)
    lane_roles = ('MarisaGod',)*4 + ('MarisaPassive',)*2
    try:
        roles = wait_for_switch(run, args.stop_at, timeout=1800)
        report = read(run/'report.json')
        if (report['inputs'].get('full_mix_arm') != 'god4'
                or report['quota'] != ledger['total_matches']-ledger['switch_at']
                or report['inputs'].get('bridge') != sha256(args.bridge)):
            raise RuntimeError('The stopped bBBC run differs from the continuing course')
        checkpoint, ledger['completed']['before_gradient_audit'] = accept(
            run, args.stop_at, roles, initial=parent, status='STOPPED',
            lane_roles=lane_roles, external_stop=True)
        atomic_json(run/'pre-gradient-audit-training.json', report)
        atomic_json(run/'stop-at.json', {'stop_at': None})
        ledger.update(phase='mixed_god4', audited_resume_checkpoint=str(checkpoint))
        atomic_json(args.ledger, ledger)

        runner = Path(__file__).resolve().parents[1]/'run.py'
        inputs = report['inputs']
        call = [sys.executable,'-B',str(runner),'resume_bbbc_gradient_audit','--worker',
                str(args.model.resolve()),str(args.bridge.resolve()),str(run),
                '--bridge-sha',inputs['bridge'],'--seed',str(inputs['seed']),
                '--lane-count','6','--round-limit','7200','--forward-buffer-guard',
                '--full-mix-arm','god4','--matches',str(report['quota']),'--passive-profile','responsive_keepaway',
                '--initial-checkpoint',str(parent),'--resume']
        run_audited_training(call, run)
        quota = report['quota']
        expected = Counter({role: lane_roles.count(role)*quota//6 for role in OpponentGradientAudit.roles})
        _, ledger['completed']['after_switch'] = accept(run, quota, expected, initial=parent, lane_roles=lane_roles)
        ledger.update(status='COMPLETE', phase='done')
    except BaseException as error:
        ledger.update(status='FAILED', error=f'{type(error).__name__}: {error}')
        raise
    finally:
        atomic_json(args.ledger, ledger)


if __name__ == '__main__':
    if sys.argv[1:2] == ['--worker']:
        del sys.argv[1]
        train_with_audit()
    else:
        resume()
