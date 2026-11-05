"""User-approved default-Lv0 vocabulary. Character mask, not engine legality."""
from functools import lru_cache
import re
import numpy as np
from sokurl_platform.command_input import Keys,compile_input_frames,NEUTRAL
from soku_rl.policy.god.command_intents import intent_catalog

ATTACKS=('2A','2B','2C','3A','4A','5A','5B','5C','6A','6B','6C','8A','66A','66B','66C')
SKILLS=('236B','236C','623B','623C','214B','214C','421B','421C','22B','22C')
HOLDS=('hold2A_24','hold2B_24','hold2B_48','hold2C_24','hold3A_24','hold5B_24',
       'hold5C_24','hold6A_24','hold6B_24','hold6C_24','hold6C_48',
       '236holdB_24','236holdC_24','236holdB_48','236holdC_48',
       '22holdB_24','22holdB_48','22holdC_24','22holdC_48')
MOVEMENT=('1move','2move','3move','4move','5move','6move','7move','8move','9move',
          '1D','2D','3D','4D','6D','7D','8D','9D','66','44')
ACTIONS=ATTACKS+SKILLS+HOLDS+MOVEMENT
assert len(ACTIONS)==len(set(ACTIONS))==63
SCHEMA='p0_character_only_action63_v1'
INDEX={name:i for i,name in enumerate(ACTIONS)}
CATALOG=tuple(dict(name=n,kind=('movement' if n in MOVEMENT else 'hold' if n in HOLDS
                             else 'skill' if n in SKILLS else 'attack')) for n in ACTIONS)
HAS_ATTACK=np.asarray([n not in MOVEMENT for n in ACTIONS],dtype=bool)
_UNSUPPORTED={
    0: {'6C','22B','22C','hold2A_24','hold2B_48','hold6C_24','hold6C_48',
        '236holdB_24','236holdC_24','22holdB_24','22holdB_48','22holdC_24','22holdC_48'},
    1: {'421B','421C','hold2C_24','236holdB_48','236holdC_48'},
}


def character_mask(character):
    if type(character) is not int or character not in (0,1):
        raise ValueError('Action63 supports Reimu0 or Marisa1 only')
    return np.asarray([n not in _UNSUPPORTED[character] for n in ACTIONS],dtype=bool)


def contract():
    return dict(schema=SCHEMA,actions=list(ACTIONS),masks={str(c):character_mask(c).tolist() for c in (0,1)},
        ground_air_mask=False,merge_equivalent_moves=False,delays=[0],
        hold='exact24/48 consecutive attack-key frames, final direction held, then neutral release',
        overwrite='movement interruptible; attack programs protected until input end/interruption',
        evidence='USER_APPROVED_SELECTION_TABLE_NOT_COMPLETE_NATIVE_LEGALITY')


class Action63Compiler:
    def __init__(self,source):
        self.source=source;self.legacy={e['name']:e for e in intent_catalog()}

    @lru_cache(maxsize=63)
    def program(self,name):
        if name not in INDEX:raise ValueError('Unknown Action63 command')
        if name in MOVEMENT:
            if name in ('66','44'):return tuple(self.source.program(self.legacy[name]))
            return (Keys(int(name[0]),'D' if name.endswith('D') else '',4,1),)
        dash=re.fullmatch(r'66([ABC])',name)
        if dash:
            return (*self.source.program(self.legacy['66']),
                    *self.source.program(self.legacy['6'+dash[1]]),Keys(5,'',1,2))
        hold=re.fullmatch(r'(hold([1-9])([ABC])|([0-9]+)hold([BC]))_(24|48)',name)
        if hold:
            duration=int(hold[6])
            if hold[2]:return (Keys(int(hold[2]),hold[3],duration,1),Keys(5,'',1,1))
            motion,button=hold[4],hold[5]
            # Keep only the original helper's pre-button motion. The chosen
            # hold starts at the first attack frame and keeps the final motion direction.
            entry=self.legacy[motion+'hold'+button]
            frames=self.source.canonical_frames(entry)
            column=2+'ABCDEF'.index(button)
            start=next(i for i,keys in enumerate(frames) if keys[column])
            terminal=frames[start]
            return compile_input_frames((*frames[:start],*((terminal,)*duration),NEUTRAL))
        program=tuple(self.source.program(self.legacy[name]))
        return (*program,Keys(5,'',1,1)) if program[-1].direction!=5 or program[-1].buttons else program
