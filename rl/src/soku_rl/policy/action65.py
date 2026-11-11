"""Opt-in card command vocabulary. Original63 indices are unchanged.

E/F are existing logical changeCard/spellcard inputs. These are attempts, not
card-availability/legality predictions. No native reading or game control here.
"""
from functools import lru_cache
import numpy as np
from sokurl_platform.command_input import Keys
from soku_rl.policy import action63

ACTIONS = action63.ACTIONS + ('change_card', 'use_card')
INDEX = {name:i for i,name in enumerate(ACTIONS)}
CATALOG = action63.CATALOG + tuple(dict(name=n,kind='card') for n in ACTIONS[63:])
PROTECTED = np.concatenate((action63.HAS_ATTACK, np.ones(2,dtype=bool)))
CONTROL_DENOMINATOR = 65


def character_mask(character):
    return np.concatenate((action63.character_mask(character), np.ones(2,dtype=bool)))


def contract():
    return dict(schema='factual1547_card65_v1', actions=list(ACTIONS), original63_preserved=True,
                control_denominator=65, card_buttons={'change_card':'E','use_card':'F'},
                card_program='one frame press, one frame neutral release',
                card_mask='candidate only; no hand/cost/engine legality oracle',
                migration='new policy/schema; old63 checkpoint is not semantically adapted')


class Action65Compiler(action63.Action63Compiler):
    @lru_cache(maxsize=65)
    def program(self, name):
        if name in ACTIONS[63:]:
            return (Keys(5,'E' if name=='change_card' else 'F',1,1), Keys(5,'',1,1))
        return super().program(name)
