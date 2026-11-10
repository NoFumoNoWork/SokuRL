"""Describe actual guard pressure in saved frozen histories, without new labels.

Guard-crush action transitions may be absent for an uninstrumented defender.
The 4F actor observation therefore supplies an explicitly sampled lower bound;
native HIT resolver pre-state supplies direct crush-to-hit evidence separately.
Neither temporal proximity nor a projectile animation creates an action label.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from analyze_pressure_retention import contexts
from soku_rl.rl.danger_contract import FIGHTER_WIDTH, NUMERIC


def pressure_contacts(events, seat):
    counts = Counter()
    crush_followups = []
    for e in events:
        if not e['kind'].endswith('_RESOLUTION'):
            continue
        prefix = 'own' if e['attacker_seat'] == seat else 'incoming'
        result = e['hit_or_block']
        counts[f'{prefix}:{result}'] += 1
        counts[f'{prefix}:{result}:hp_loss'] += e['hp_before'] - e['hp_after']
        if result == 'BLOCK':
            # Signed observed contact change, NOT net whole-episode pressure:
            # it excludes between-contact recovery and may include break refill.
            counts[f'{prefix}:BLOCK:signed_contact_spirit_loss'] += e['spirit_before'] - e['spirit_after']
        if result == 'HIT' and e['defender_action_before'] in (143, 145):
            counts[f'{prefix}:HIT_FROM_GUARD_CRUSH'] += 1
            crush_followups.append({k:e[k] for k in ('frame','segment','attacker_seat',
                'source_action','attack_instance','hp_before','hp_after','defender_action_before')})
    return dict(counts=counts, native_crush_followups=crush_followups)


def sampled_spirit(obs):
    result = {}
    for name, offset in [('self',8),('opponent',8+FIGHTER_WIDTH)]:
        spirit = obs[:,offset+NUMERIC.index('rei')]
        maximum = obs[:,offset+NUMERIC.index('rmax')]
        action = obs[:,offset+len(NUMERIC)+1].astype(int)
        crushed = np.isin(action,[143,145])
        entries = crushed & np.r_[True,~crushed[:-1]]
        result[name] = dict(samples=len(obs),minimum_spirit=float(spirit.min()),
            minimum_maximum=float(maximum.min()), sampled_crush_entries=int(entries.sum()),
            fraction_below_half_current_capacity=float(np.mean(spirit < .5*maximum)),
            note='Actual pre-decision observations at 4F; entry count is a sampled lower bound, not native per-frame duration')
    return result


def analyze(folder):
    rows = []
    for name, terminal, data, events in contexts(folder):
        rows.append(dict(game=name,seed=terminal['seed'],seat=terminal['seat'],
            outcome=terminal['outcome'],hp=terminal['hp'],
            contacts=pressure_contacts(events,terminal['seat']),
            sampled=sampled_spirit(data['obs'])))
    return dict(status='DESCRIPTIVE_FROZEN_PRESSURE',games=rows,
        limitations=['No alternative policy was executed on these states.',
            'HIT from native guard-crush pre-state is stronger evidence than close-in-time damage, but does not identify every contributing input.',
            'Signed contact spirit loss is not a whole-match net depletion metric; ordinary recovery is not in contact events.',
            'Keep natural weather, chip HP and ARMOR separate when comparing matches.'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--context',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():raise ValueError('Do not overwrite evidence')
    a.output.write_text(json.dumps(analyze(a.context),indent=2),encoding='utf8')
