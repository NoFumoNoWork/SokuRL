"""Explicit RL features from existing observations, not a move-legality oracle.

Action groups follow SokuLib/src/Action.hpp (TH123); combo counters can outlive
hitstun, so combo conjunctions below are deliberately labelled hints. No native
read, inferred stun timer, recovery forecast or input acceptance is introduced.
"""
import numpy as np


SCHEMA = 'danger_combat_context_v1'
PLAYER_NAMES = (
    'damage_reaction_hint', 'guard_action', 'tech_action', 'attack_action_hint',
    'airborne', 'hitstop_active', 'timestop_active', 'combo_counter_present',
    'dealing_combo_hint', 'receiving_combo_hint',
)
STATE_NAMES = tuple(f'{seat}_{name}' for seat in ('own', 'enemy') for name in PLAYER_NAMES) + (
    'input_program_active', 'input_program_has_remaining_keys',
)


def combat_state_features(players, control):
    """Causal, seat-relative indicators; never a mask or controller decision."""
    if len(players) != 2 or len(control) != 4:
        raise ValueError('two observed players and executor context required')
    reactions = [50 <= p['act'] < 150 for p in players]
    values = []
    for seat, p in enumerate(players):
        action = p['act']
        values.extend((
            reactions[seat], 150 <= action <= 166,
            action in (180, 181, 197, 198, 199), 300 <= action < 700,
            p['y'] > 0, p['hitstop'] > 0, p['timestop'] > 0, p['combo'] > 0,
            p['combo'] > 0 and reactions[1-seat],
            players[1-seat]['combo'] > 0 and reactions[seat],
        ))
    values.extend((control[0] > 0, control[0] > 0 and control[1] > 0))
    return np.asarray(values, dtype=np.float32)
