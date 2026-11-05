"""Conservative outcome checks, separate from native setAction acceptance.

Sources: SokuLib/src/Action.hpp and KeyCombination.hpp (local SokuMods).
Common action names are structural evidence, not a complete legal move table.
Skill variants require caller-supplied, reviewed action targets; a recognized
motion bit alone does not prove which skill the original engine selected.
"""
import re

from sokurl_platform.command_input import Keys


MOTION_SHIFTS={'236':0,'214':4,'623':8,'421':12,'412':16,'4136':20,'6314':24,'22':28}
# Common input outcomes from SokuLib Action.hpp; no character update handlers.
COMMON={
    '5A':(300,301,306,320,321,322,323,325),
    '2A':(303,308,311),'6A':(302,307),'3A':(304,),'8A':(309,),
    '5B':(400,404),'6B':(401,405),'2B':(402,406),'3B':(403,),'4B':(407,409),
    '5C':(410,414),'6C':(411,415),'2C':(412,416),'4C':(413,419),
    '66':(200,202),'44':(201,203),
}


def normalize_intent(intent):
    if not isinstance(intent,str):return None
    value=re.sub(r'\{[0-9]+\}$','',intent)
    value=value.removeprefix('tap').removeprefix('hold').replace('hold','')
    return value


def program_intent(program):
    """Identify only a single input recipe, never infer a native game result."""
    program=tuple(program)
    previous='';presses=0
    for stage in program:
        if not isinstance(stage,Keys):return None
        buttons=''.join(b for b in stage.buttons if b in 'ABC')
        if buttons and buttons!=previous:presses+=1
        previous=buttons
    if presses!=1:return None
    path=[]
    for stage in program:
        if not isinstance(stage,Keys):return None
        if not path or path[-1]!=stage.direction:path.append(stage.direction)
        buttons=[b for b in stage.buttons if b in 'ABC']
        if buttons:
            if len(buttons)!=1 or 'D' in stage.buttons:return None
            # Neutral releases separate repeated digits (e.g.2,5,2 ->22).
            directions=''.join(str(d) for d in path if d!=5) or '5'
            return directions+buttons[0]
    return None


def inspect_acceptance(event,intent,*,expected_actions=None):
    """Return MATCHED / MISMATCH / UNKNOWN, not a boolean legality mask.

    Caller must separately establish ownership and actual input-plan lineage.
    expected_actions is an explicit reviewed data contract, not an observed
    after-action used as its own expected value.
    """
    name=normalize_intent(intent)
    result=dict(status='UNKNOWN',reason='UNSUPPORTED_INTENT',intent=name,
        action=event.get('action_after'),command_bits=event.get('command_combination_before'),
        generic_accepted=bool(event.get('kind')=='ACTION_TRANSITION' and event.get('accepted')
            and event.get('native_input_scope') and event.get('lineage')=='DIRECT'))
    if not result['generic_accepted']:
        return dict(result,reason='NO_DIRECT_NATIVE_ACCEPTANCE')
    action=result['action']
    if type(action) is not int:return dict(result,reason='MISSING_NATIVE_ACTION')
    motion=re.fullmatch(r'(236|214|623|421|412|4136|6314|22)([ABCD])',name or '')
    if motion:
        bit=1<<(MOTION_SHIFTS[motion[1]]+'ABCD'.index(motion[2]))
        bits=result['command_bits']
        if 300<=action<500:
            return dict(result,status='MISMATCH',reason='NORMAL_ATTACK_NOT_REQUESTED_SKILL',required_bit=bit)
        if type(bits) is not int:return dict(result,reason='MISSING_NATIVE_COMMAND_BITS',required_bit=bit)
        if not bits&bit:
            return dict(result,reason='REQUESTED_MOTION_NOT_PROVEN_AT_ACCEPTANCE',required_bit=bit)
        if bits!=bit:
            return dict(result,reason='AMBIGUOUS_RECOGNIZED_COMMANDS',required_bit=bit)
        if expected_actions is None:
            return dict(result,reason='RECOGNIZED_MOTION_WITHOUT_REVIEWED_SKILL_TARGET',required_bit=bit)
    targets=expected_actions if expected_actions is not None else COMMON.get(name)
    if targets is None:return result
    if (not targets or any(type(a) is not int or a<0 for a in targets)):
        raise ValueError('nonempty reviewed action targets required')
    return dict(result,status='MATCHED' if action in targets else 'MISMATCH',
        reason='REVIEWED_ACTION_TARGET' if expected_actions is not None else 'COMMON_ACTION_NAME',
        expected_actions=list(targets))
