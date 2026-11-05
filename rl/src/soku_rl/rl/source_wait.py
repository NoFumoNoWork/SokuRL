"""Exact 4F movement prefix of an explicit fixed Lua wait; never infer a hold."""
from sokurl_platform.command_input import DIRECTIONS


REASON='EXACT_SOURCE_WAIT_PREFIX'


def fixed_wait_choice(calls, frame, catalog,*,policy_boundary=False):
    if len(calls)<2 or calls[-1]['helper']!='wait':return None,'NO_EXPLICIT_WAIT_PREFIX'
    wait=calls[-1]
    if (len(wait['arguments'])!=1 or type(wait['arguments'][0]) is not int
            or wait['arguments'][0]<4):return None,'WAIT_SHORTER_THAN_DECISION'
    if (any(c['frame']!=frame or c['plan_id']!=wait['plan_id'] for c in calls)
            or (frame%4 and not policy_boundary)):return None,'STALE_OR_OFFGRID_WAIT_PREFIX'
    # Raw writes are admitted only before the first yield, and only for movement.
    # A/B/C holds, releases, motion helpers and conditional waits remain excluded.
    ons=[]
    for call in calls[:-1]:
        if call['helper'] in ('key_reset','key_resetEX'):continue
        if (call['helper'] not in ('key_on','key_off') or len(call['arguments'])!=1
                or type(call['arguments'][0]) is not int
                or call['arguments'][0] not in (0,1,2,3,7,10,11,12,13)):
            return None,'NON_MOVEMENT_WAIT_PREFIX'
        if call['helper']=='key_on':ons.append(call)
    k=wait['requested']
    if (len(k)!=10 or any(type(v) is not int or v not in (0,1) for v in k)
            or any(k[i] for i in (4,5,6,8,9)) or not ons):
        return None,'HELD_ATTACK_OR_NO_MOVEMENT_INTENT'
    facing=wait['facing']
    if facing not in (-1,1):return None,'UNKNOWN_WAIT_FACING'
    axes=((k[3]-k[2])*facing,k[1]-k[0])
    direction=next((d for d,p in DIRECTIONS.items() if p==axes),None)
    if direction is None or direction==5:return None,'NO_DIRECTIONAL_WAIT_INTENT'
    matches=[i for i,e in enumerate(catalog) if e['kind']=='movement'
             and e['direction']==direction and e['buttons']==('D' if k[7] else '')]
    if len(matches)!=1:return None,'WAIT_CATALOG_MISMATCH'
    return matches[0]*4,REASON
