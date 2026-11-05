"""Strict two-node command proof; no game control, default action or BC update.

Only source programs exactly represented by the existing catalog are admitted.
The teacher target remains the original recommendation on student disagreement.
"""
import copy

from soku_rl.policy.god.command_intents import intent_catalog


def command_for_branch(offer, branch, compiler,*,policy_boundary=False):
    """Return a proven delay-zero command or a reason, never a substitute."""
    if offer['frame'] % 4 and not policy_boundary:
        return None, 'OFFGRID_SOURCE_NODE'
    if branch is None:
        return None, 'NO_ORIGINAL_RECOMMENDATION'
    if branch not in offer['candidates']:
        return None, 'OUTSIDE_SOURCE_NODE'
    if branch == 'WAIT4_THEN_3A_OR_5A':
        return None, 'UNREPRESENTABLE_WAIT_AND_FEEDBACK'
    context = offer['input_context']
    if (context['hold_b'] != 0 or context['hold_c'] != 0
            or tuple(context['requested']) != (0,) * 10):
        return None, 'UNREVIEWED_HELD_INPUT_CONTEXT'
    facing = context['facing']
    if facing not in (-1, 1) or context['is_dir_front'] is not True:
        return None, 'UNREVIEWED_DIRECTION_CONTEXT'
    if offer['node'] == 'far_a' and branch in ('6A', '3A'):
        direction = context['front' if branch == '6A' else 'down_front']
        expected = compiler.frames('key_event2', (direction, 4), facing, True)
        name = 'tap' + branch
    elif offer['node'] == 'aaa' and branch == '5C':
        expected = compiler.frames('key_event', 6, facing, True)
        name = '5C'
    else:
        return None, 'UNREVIEWED_SOURCE_BRANCH'
    catalog = intent_catalog()
    matches = [i for i, entry in enumerate(catalog) if entry['name'] == name]
    if len(matches) != 1:
        return None, 'CATALOG_IDENTITY_MISMATCH'
    index = matches[0]
    if compiler.canonical_frames(catalog[index], facing) != expected:
        return None, 'SOURCE_PROGRAM_TIMING_MISMATCH'
    return index * 4, 'EXACT_SOURCE_PROGRAM_DELAY_ZERO'


def resolve_student_command(actor, offer, student_action, compiler,*,policy_boundary=False):
    """Keep advice immutable while routing only an exact student branch.

    The caller still executes student_action, even when it lies outside this
    source node. No teacher execution candidate is returned as a training label.
    """
    if type(student_action) is not int or not 0 <= student_action < 620:
        raise ValueError('existing 620-action student contract required')
    if actor.waiting_node is None or offer != actor.waiting_node:
        raise ValueError('unaltered current source offer required')
    offer = copy.deepcopy(offer)
    target, reason = command_for_branch(offer, offer['recommendation'], compiler,policy_boundary=policy_boundary)
    choices = []
    for branch in offer['candidates']:
        command, _ = command_for_branch(offer, branch, compiler,policy_boundary=policy_boundary)
        if command is not None and command == student_action:
            choices.append(branch)
    choice = choices[0] if len(choices) == 1 else 'UNMAPPED_STUDENT_COMMAND'
    result = actor.resolve_node(offer['token'], choice)
    followed=bool(choices and actor.pending is not None and result['execution_label'] is not None
                  and result['reason']=='TRUSTED_INPUT_CANDIDATE')
    if choices and not followed:
        target=None
        reason='SOURCE_BRANCH_RESOLUTION_FAILED'
    return dict(student_action=student_action, teacher_action=target,
                label_valid=target is not None, label_reason=reason,
                teacher_recommendation=offer['recommendation'],
                followed_choice=choice if followed else None,selected_branch=choice if choices else None,
                plan_result=result, actor_source='student',
                label_source='STUDENT_STATE_SOURCE_NODE', native_verified=False)
