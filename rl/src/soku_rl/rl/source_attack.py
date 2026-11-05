"""Source-proven open attack-hold requests, never guessed release or damage."""
from types import SimpleNamespace

from sokurl_platform.command_input import DIRECTIONS
from soku_rl.policy.god.command_intents import IntentSourceTeacher,intent_catalog

CHARGED='SOURCE_CHARGED_HOLD_REQUEST'
RAW='SOURCE_FIXED_WAIT_ATTACK_HOLD_REQUEST'
REASONS=(CHARGED,RAW)
SCOPE='open_attack_hold_initiation_only;release_not_supervised;acceptance_not_implied'


def attack_request_choice(calls,frame,compiler,*,policy_boundary=False):
    catalog=intent_catalog()
    if (not calls or (frame%4 and not policy_boundary) or any(c['frame']!=frame or c['plan_id']!=calls[0]['plan_id'] for c in calls)):
        return None,'STALE_ATTACK_REQUEST'
    operations=[c for c in calls if c['helper'] not in ('key_reset','key_resetEX')]
    if len(operations)==1 and operations[0]['helper'].endswith('h'):
        call=dict(operations[0],requested=tuple(operations[0]['requested']))
        mapper=SimpleNamespace(compiler=compiler,catalog=catalog,
                               by_name={e['name']:i for i,e in enumerate(catalog)})
        choice,reason=IntentSourceTeacher.map_entry(mapper,call,strict_program=True)
        if (choice is not None and catalog[choice]['kind']=='source_hold'
                and reason=='SOURCE_ENTRY_AND_EXECUTOR_PROGRAM_MATCH'):
            # The original helper returns with B/C held. The existing executor
            # already represents that open tail; it does not select a release.
            terminal=compiler.canonical_frames(catalog[choice],call['facing'])[-1]
            button=catalog[choice]['parameter']
            if terminal[button-2] and sum(terminal[2:])==1:
                return choice*4,CHARGED
        return None,'UNPROVEN_CHARGED_HOLD_RECIPE'
    if not operations or operations[-1]['helper']!='wait':return None,'NO_FIXED_ATTACK_HOLD_PREFIX'
    wait=operations[-1]
    if (len(wait['arguments'])!=1 or type(wait['arguments'][0]) is not int
            or wait['arguments'][0]<4):return None,'ATTACK_HOLD_WAIT_TOO_SHORT'
    presses=[]
    for call in operations[:-1]:
        if (call['helper'] not in ('key_on','key_off') or len(call['arguments'])!=1
                or type(call['arguments'][0]) is not int):return None,'COMPOUND_ATTACK_HOLD_REQUEST'
        key=call['arguments'][0]
        if call['helper']=='key_on' and key in (4,5,6):presses.append(call)
        elif key not in (0,1,2,3,10,11,12,13):return None,'UNSUPPORTED_ATTACK_HOLD_SIDE_EFFECT'
    k=wait['requested']
    if (len(presses)!=1 or len(k)!=10 or any(type(v) is not int or v not in (0,1) for v in k)
            or any(k[7:]) or sum(k[4:7])!=1):return None,'NOT_SINGLE_OPEN_ATTACK_HOLD'
    button=presses[0]['arguments'][0]
    if presses[0]['requested'][button] or not k[button]:return None,'NOT_NEW_SOURCE_HOLD_REQUEST'
    facing=wait['facing']
    if facing not in (-1,1):return None,'UNKNOWN_ATTACK_HOLD_FACING'
    axes=((k[3]-k[2])*facing,k[1]-k[0])
    direction=next((d for d,p in DIRECTIONS.items() if p==axes),None)
    matches=[i for i,e in enumerate(catalog) if e['kind']=='hold' and e['direction']==direction
             and e['buttons']=='ABC'[button-4]]
    if len(matches)!=1:return None,'ATTACK_HOLD_CATALOG_MISMATCH'
    return matches[0]*4,RAW
