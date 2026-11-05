"""Evidence-scoped action planning, never a replacement for native acceptance.

Frame flags provide structural hints. Native trial records apply only to their
matched observable/input-prefix context and adapter; absence is UNKNOWN.
"""
import hashlib
import json
from math import isfinite

SCHEMA='sokurl.action-opportunities.v1'
CANCELLABLE=0x20
HIGH_JUMP_CANCELLABLE=0x200000
CONTEXT_FIELDS=('character','action','sequence','subsequence','elapsed','frame_flags',
    'hitstop','time_stop','untech','airborne','spirit','hp','facing','x','y','speed_x',
    'speed_y','weather','skill_levels','opponent_action','opponent_x','opponent_y',
    'opponent_hp','native_action','input_prefix_sha256','adapter')


def context_key(state):
    """No defaulted missing native fields or hidden implication of equivalence."""
    missing=[name for name in CONTEXT_FIELDS if name not in state]
    if missing:return None
    value={name:state[name] for name in CONTEXT_FIELDS}
    encoded=json.dumps(value,sort_keys=True,allow_nan=False,separators=(',',':'))
    return hashlib.sha256(encoded.encode()).hexdigest()


def _window(state, previous):
    required=('frame','action','frame_flags','hitstop','time_stop','airborne')
    if any(name not in state for name in required):
        return dict(type='UNKNOWN',evidence='UNKNOWN',reason='MISSING_WINDOW_FIELDS')
    if any(type(state[n]) is not int or state[n]<0 for n in required[:-1]):
        raise ValueError('nonnegative integer native window fields required')
    action,flags=state['action'],state['frame_flags']
    if state.get('input_ready') is not True:
        return dict(type='LOCKED' if state.get('input_ready') is False else 'UNKNOWN',
            evidence='UNKNOWN',reason='GLOBAL_INPUT_READINESS_NOT_ESTABLISHED')
    if state['hitstop'] or state['time_stop']:
        return dict(type='LOCKED',evidence='STATIC_INFERRED',reason='STOPPED_EXECUTION_INPUT_BUFFERING_MAY_EXIST')
    if 50<=action<200:
        return dict(type='LOCKED',evidence='STATIC_INFERRED',reason='REACTION_OR_RECOVERY_NORMAL_ACTION_SCOPE_ONLY')
    free=action in (0,1,2,3,4,5,6,7,8,9) and bool(flags&CANCELLABLE)
    if free:
        ended=previous is not None and previous.get('action')!=action and previous.get('action') not in (0,1,2,3,4,5,6,7,8,9)
        return dict(type='RECOVERY_END' if ended else 'FREE',evidence='STATIC_INFERRED',
            reason='OBSERVED_RETURN_TO_COMMON_ACTION' if ended else 'COMMON_ACTION_WITH_CANCEL_FLAG_NOT_ALL_MOVES_LEGAL')
    if flags&(CANCELLABLE|HIGH_JUMP_CANCELLABLE):
        return dict(type='CANCEL',evidence='STATIC_INFERRED',reason='CATEGORY_SPECIFIC_FLAG_REQUIRES_SUCCESSOR_CHECK')
    return dict(type='LOCKED',evidence='STATIC_INFERRED',reason='NO_GENERIC_WINDOW_FLAG_SPECIAL_EXCEPTIONS_UNKNOWN')


def get_action_opportunities(native_state, *, registry=None, candidates=None, previous_state=None):
    """Query current structural window and measured command opportunities.

    This function does not read TH123, issue inputs, change PPO masks or claim
    a complete executable legality predicate. Predictions default to unknown.
    """
    state=dict(native_state)
    for name in ('x','y','speed_x','speed_y','opponent_x','opponent_y'):
        if name in state and not isfinite(state[name]):raise ValueError('non-finite native state')
    registry=registry or dict(schema=SCHEMA,records=[],commands=[])
    if registry.get('schema')!=SCHEMA:raise ValueError('unsupported evidence registry')
    commands=list(registry.get('commands',()) if candidates is None else candidates)
    if len(set(commands))!=len(commands) or any(not isinstance(c,str) for c in commands):
        raise ValueError('unique command names required')
    key=context_key(state)
    rows=[r for r in registry['records'] if key is not None and r.get('context_key')==key]
    result=[]
    for command in commands:
        matches=[r for r in rows if r['successor']==command]
        positive=[r for r in matches if r['outcome']=='ACCEPTED_EXPECTED_ACTION']
        negative=[r for r in matches if r['outcome']=='NO_ACCEPTANCE_OBSERVED']
        conflict=bool(positive and negative)
        verified=bool(positive) and not conflict
        classifications=sorted({r['classification'] for r in positive})
        result.append(dict(command=command,submission_verified=verified,
            legal_now=('VERIFIED_IN_TEST_CONTEXT' if verified and any(x=='CANCEL' for x in classifications) else 'UNKNOWN'),
            preinput_verified=verified and any(x in ('BUFFERED_CANCEL','BUFFERED_RECOVERY') for x in classifications),
            classifications=classifications,negative_trials=len(negative),
            evidence='CONFLICT' if conflict else 'NATIVE_VERIFIED_IN_FIXTURE' if verified else 'UNKNOWN',
            tested=[dict(evidence_id=r['id'],outcome=r['outcome'],classification=r['classification'],
                         command_frames=r['command_frames'],first_button_offset=r['first_button_offset'],
                         accepted_delay=r.get('accepted_delay'),accepted_action=r.get('accepted_action')) for r in matches]))
    window=_window(state,previous_state)
    return dict(schema=SCHEMA,window=window,candidates=result,
        decision_opportunity=window['type'] in ('FREE','CANCEL','RECOVERY_END') or any(c['preinput_verified'] for c in result),
        next_opportunity=dict(start_frame=None,evidence='UNKNOWN',
            trigger='RECHECK_ON_NATIVE_ACTION_SEQUENCE_POSE_FLAGS_OR_STOP_CHANGE',
            end_condition='RECHECK_ON_ACTION_CANCEL_ACCEPTANCE_CONTACT_RESOURCE_GROUND_OR_STOP_CHANGE'),
        known_submittable=[c['command'] for c in result if c['submission_verified']],
        unknown=[c['command'] for c in result if not c['submission_verified']],
        scope='OBSERVABLE_PLUS_INPUT_PREFIX_FIXTURE_NOT_COMPLETE_HIDDEN_STATE_OR_FULL_LEGAL_MASK')
