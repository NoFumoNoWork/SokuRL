"""Train or freeze a policy on a full-spirit corner break followed by a damage window."""
import argparse
from pathlib import Path

import train_target_card_bo3 as trainer


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('named_model', type=Path)
    parser.add_argument('bridge', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--bridge-sha', required=True)
    parser.add_argument('--initial-checkpoint', type=Path)
    parser.add_argument('--matches', type=int, required=True,
                        help='Number of short episodes, evenly divided among the lanes')
    parser.add_argument('--lane-count', type=int, choices=(4, 6), default=6)
    parser.add_argument('--seed', type=int, default=2026120101)
    parser.add_argument('--frozen', action='store_true', help='Evaluate without updating the policy')
    parser.add_argument('--resume', action='store_true', help='Continue the same run from its verified checkpoint')
    parser.add_argument('--before-break-reference', dest='corner_break_before_reference', type=Path,
                        help='Frozen checkpoint JSON for decisions leading up to the first break')
    parser.add_argument('--after-break-reference', dest='corner_break_after_reference', type=Path,
                        help='Frozen checkpoint JSON for decisions following the first break')
    selected = parser.parse_args(argv)
    refs = (selected.corner_break_before_reference, selected.corner_break_after_reference)
    if any(refs) and not all(refs):
        parser.error('Specify both phase reference checkpoints together')
    if any(refs) and selected.frozen:
        parser.error('Use phase references only during training')
    # Use the normal learner's defaults for PPO, execution and checkpoint handling.
    args = trainer.build_parser().parse_args([str(selected.named_model), str(selected.bridge),
        str(selected.output), '--bridge-sha', selected.bridge_sha, '--forward-buffer-guard',
        '--single-role', 'MarisaPassive', '--passive-profile', 'corner_reactive_guard',
        '--opponent-start-edge', '--corner-opening-distance', '600', '--wins-required', '1',
        '--fixed-weather', 'clear'])
    vars(args).update(vars(selected))
    args.corner_break_reference_coef = 0.1
    args.corner_break_task = True
    return args


if __name__ == '__main__':
    trainer.run(parse_args())
