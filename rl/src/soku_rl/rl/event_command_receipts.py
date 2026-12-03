"""Source-operation labels with actual native outcomes, not canonical key equality.

This is a distinct semantic dataset contract. It does not claim that substituting
the student's canonical program would reproduce every teacher input frame.
"""
from bisect import bisect_left
from collections import Counter
from functools import lru_cache
import hashlib
import json
import re
from types import SimpleNamespace

from sokurl_platform.command_input import DIRECTIONS
from soku_rl.policy.action63 import ACTIONS, HAS_ATTACK, INDEX, character_mask
from soku_rl.policy.god.command_intents import IntentSourceTeacher, intent_catalog, MOTIONS
from soku_rl.rl.event_dataset import candidates, native_target_matches

SCHEMA = 'source_operation_native_receipts_action63_v3'
HIGH_JUMP_COMMANDS = {208: '8D', 209: '9D', 210: '7D'}


@lru_cache(maxsize=1)
def source_mapper():
    catalog=intent_catalog()
    return catalog,SimpleNamespace(by_name={e['name']:i for i,e in enumerate(catalog)})


def source_name(entry):
    """Rederive a name from actual helper/arguments; no default attack action."""
    catalog,mapper=source_mapper()
    helper=entry.get('helper')
    if helper in ('key_on','key_off','key_reset','key_resetEX'):
        before=entry.get('requested');after=entry.get('requested_after')
        if after is None or entry.get('completed_frame')!=entry['frame']:
            return None,'RAW_EFFECT_NOT_COMPLETE'
        if before==after:return None,'RAW_EFFECT_NO_CHANGE'
        if 'SUPERSEDED' in entry.get('reason',''):return None,'RAW_EFFECT_SUPERSEDED'
        if not any(after):return 'RELEASE','EXPLICIT_RELEASE'
        keys=(after[3]-after[2],after[1]-after[0],*after[4:])
        if not any(keys[2:5]) and not any(keys[6:]):
            xy=(keys[0]*entry['facing'],keys[1])
            direction=next((d for d,p in DIRECTIONS.items() if p==xy),None)
            if direction is None:return None,'INVALID_RAW_DIRECTION'
            return str(direction)+('D' if keys[5] else 'move'),'RAW_EFFECT'
        choice,reason=IntentSourceTeacher.map_entry(mapper,entry,keys,strict_program=False)
    else:
        choice,reason=IntentSourceTeacher.map_entry(mapper,entry,strict_program=False)
    return (None if choice is None else catalog[choice]['name']),reason


def helper_parameter(entry):
    helper=entry['helper'];args=entry['arguments']
    if helper in ('lvr66','lvr44'):return None
    if helper=='key_event2':
        for direction,button in (args,args[::-1]):
            if direction in (0,1,2,3,7,10,11,12,13) and button in (4,5,6,7) and direction!=button:
                return direction,button
        raise ValueError('Unsupported key_event2 arguments')
    if len(args)==1 and args[0] in (4,5,6):return args[0]
    raise ValueError('Unsupported finite helper arguments')


def actual_source_receipt(entry, records, seat, compiler):
    """Check original Lua helper bytes against the actual consumed input stream."""
    frame=entry['frame'];delay=entry.get('input_delay')
    if type(delay) is not int or delay<0:return dict(valid=False,reason='UNKNOWN_INPUT_DELAY')
    start=frame+delay
    if entry['helper'] in ('key_on','key_off','key_reset','key_resetEX'):
        after=entry.get('requested_after')
        if after is None or entry.get('completed_frame')!=frame:
            return dict(valid=False,reason='RAW_EFFECT_NOT_COMPLETE')
        frames=((after[3]-after[2],after[1]-after[0],*after[4:]),)
    else:
        try:
            frames=compiler.frames(entry['helper'],helper_parameter(entry),entry['facing'],
                                   entry['is_dir_front'],tuple(entry['requested']))
        except (ValueError,KeyError) as error:
            return dict(valid=False,reason='UNSUPPORTED_ORIGINAL_HELPER',detail=str(error))
    end=start+len(frames)
    if end>len(records):return dict(valid=False,reason='INCOMPLETE_SOURCE_SUFFIX')
    segment=records[frame]['states'][seat]['segment']
    for offset,keys in enumerate(frames):
        f=start+offset;record=records[f]
        if record['states'][seat]['segment']!=segment:
            return dict(valid=False,reason='SEGMENT_CHANGED')
        if not record['proposal_consumed'][seat]:
            return dict(valid=False,reason='SUBMITTED_INPUT_NOT_CONSUMED',mismatch_frame=f)
        if tuple(record['consumed'][seat])!=tuple(keys):
            return dict(valid=False,reason='ORIGINAL_HELPER_INPUT_MISMATCH',mismatch_frame=f,
                        expected=list(keys),actual=list(record['consumed'][seat]))
    return dict(valid=True,reason='ORIGINAL_SOURCE_HELPER_CONSUMED',start_frame=start,
        end_frame=end,frames=len(frames),input_sha256=hashlib.sha256(json.dumps(frames).encode()).hexdigest())


def semantic_candidates(entry, name):
    """Explicit source names only; dash+attack requires a native dash outcome."""
    if name is None:return []
    from soku_rl.policy.god.strategy_probe import ppo_mapping
    # Rebuild the public vocabulary mapping from the verified source name.
    # A stale recorded candidate ID is never allowed to turn an unknown into5A.
    clean=dict(command=name)
    clean['ppo_mapping']=ppo_mapping(clean,character=1)
    result=candidates(clean,1)
    dash=re.fullmatch(r'tap6D([ABC])',name)
    if dash:result.append(INDEX['66'+dash[1]])
    return sorted(set(result))


def command_compatible(action, node, entry, records, seat):
    if not native_target_matches(action,node):return False
    name=ACTIONS[action]
    if name.startswith('66') and name.endswith(('A','B','C')):
        keys=records[entry['frame']]['consumed'][seat]
        # No promotion of arbitrary D presses or other directions to dash attacks.
        return bool(keys[5] and keys[0]*entry['facing']>0)
    return True


def high_jump_matches(action, node, entry, receipt, records, seat):
    """An approach direction alone cannot own a high jump in the same input buffer."""
    expected = HIGH_JUMP_COMMANDS[node['action_id']]
    if ACTIONS[action] != expected:
        return False
    event = node.get('native_event') or {}
    if (event.get('kind') != 'ACTION_TRANSITION' or event.get('accepted') is not True
            or event.get('lineage') != 'DIRECT' or not event.get('native_input_scope')
            or event.get('attacker_seat') != seat or event.get('action_after') != node['action_id']
            or event.get('frame') != node['native_frame']):
        return False
    facing = entry['facing']
    origin = records[entry['frame']]['states'][seat]
    target = records[node['frame']]['states'][seat]
    if (facing not in (-1, 1) or origin['segment'] != target['segment']
            or origin['facing'] != facing or target['facing'] != facing):
        return False
    dx, dy = DIRECTIONS[int(expected[0])]
    # The verified helper may span several frames. Only its consumed prefix
    # through the decision that caused the native transition is evidence.
    stop = min(receipt['end_frame'], node['frame'] + 1)
    for frame in range(receipt['start_frame'], stop):
        keys = records[frame]['consumed'][seat]
        if (keys[0] * facing, keys[1]) == (dx, dy) and keys[5] > 0:
            return True
    return False


def convert_game(game, compiler, *, tolerance=2):
    if type(tolerance) is not int or not 0<=tolerance<=2:
        raise ValueError('Explicit bounded0..2F receipt tolerance required')
    records=game['records'];nodes=game['index']['decisions']
    attack_nodes=[d for d in nodes if d['category']=='attack']
    by_seat=[[d for d in nodes if d['seat']==s] for s in (0,1)]
    by_seat=[sorted(ds,key=lambda d:d['frame']) for ds in by_seat]
    node_frames=[[d['frame'] for d in ds] for ds in by_seat]
    labels=[];operations=[];counters=Counter();source_counts=Counter();outcomes=Counter()
    root_proposals={}
    for frame,record in enumerate(records):
        for seat,entries in enumerate(record['source_intents']):
            for entry in entries:
                counters['source_entries']+=1
                name,reason=source_name(entry)
                source_counts[name or '<UNMAPPED>']+=1
                if name!=entry.get('command'):
                    # Source metadata disagreement is not a license to guess.
                    if name is not None or entry.get('command') is not None:
                        raise ValueError(f'SOURCE_NAME_MISMATCH:{frame}:{seat}:{name}:{entry.get("command")}')
                if name is None:
                    outcomes['UNMAPPED:'+reason]+=1;continue
                operation=dict(frame=frame,seat=seat,entry_id=entry.get('entry_id'),source_command=name,
                    helper=entry['helper'],arguments=entry['arguments'],source=entry.get('source'),line=entry.get('line'),
                    status='UNRESOLVED',source_sha256=game['source_sha256'],
                    pre_operation_state=record['states'][seat])
                operations.append(operation)
                choices=semantic_candidates(entry,name)
                if not choices:
                    operation['status']='NO_CHARACTER_VALID_ACTION63';outcomes[name+'|'+operation['status']]+=1;continue
                receipt=actual_source_receipt(entry,records,seat,compiler);operation['receipt']=receipt
                if not receipt['valid']:
                    operation['status']=receipt['reason'];outcomes[name+'|'+operation['status']]+=1;continue
                # Source helper plus at most2F acceptance ambiguity. No search
                # backwards to borrow another command's accepted native attack.
                stop=min(len(records),receipt['end_frame']+tolerance)
                ds=by_seat[seat]
                first=bisect_left(node_frames[seat],receipt['start_frame'])
                last=bisect_left(node_frames[seat],stop)
                options=[]
                for action in choices:
                    if not character_mask(1)[action]:continue
                    if HAS_ATTACK[action]:
                        matches=[d for d in ds[first:last] if d['category']=='attack' and
                                 command_compatible(action,d,entry,records,seat)]
                    else:
                        matches=[d for d in ds[first:last] if d['category']=='continuous_mobility']
                        if matches and name in ('66','44'):
                            targets=(200,202) if name=='66' else (201,203)
                            matches=[d for d in matches if d['action_id'] in targets]
                        if len(matches) == 1 and matches[0]['action_id'] in HIGH_JUMP_COMMANDS:
                            if not high_jump_matches(action, matches[0], entry, receipt, records, seat):
                                continue
                    if '_' in ACTIONS[action]:
                        # Do not infer24/48 charge from a one-frame key_on event.
                        # The original held duration must itself be established.
                        continue
                    if len(matches)==1:options.append((action,matches[0]))
                unique={(a,d['decision_id']):(a,d) for a,d in options}
                if len(unique)!=1:
                    operation['status']='NO_UNIQUE_NATIVE_OUTCOME' if not unique else 'AMBIGUOUS_NATIVE_OUTCOME'
                    outcomes[name+'|'+operation['status']]+=1;continue
                action,node=next(iter(unique.values()))
                operation.update(status='PROVISIONAL_SOURCE_AND_NATIVE',action=action,command=ACTIONS[action],
                                 attack_root=node['decision_id'],native_frame=node['native_frame'])
                proposal=dict(frame=frame,seat=seat,action=action,command=ACTIONS[action],
                    group='attack' if HAS_ATTACK[action] else 'movement',source_call=entry,receipt=receipt,
                    attack_root=node['decision_id'] if HAS_ATTACK[action] else None,
                    native_root=node['decision_id'],native_activation_frame=node['native_frame'],
                    evidence='ORIGINAL_HELPER_CONSUMED_AND_MATCHED_NATIVE_OUTCOME',
                    policy_grid=4,policy_phase=frame%4,future_metadata_policy_input=False,
                    canonical_input_equality='NOT_REQUIRED_NOT_CLAIMED',
                    canonical_counterfactual_acceptance='NOT_TESTED')
                root_proposals.setdefault(node['decision_id'],[]).append((proposal,operation))
    for root,proposals in root_proposals.items():
        # Multiple launches can feed an input buffer. Never resolve their
        # attribution by silently taking the latest or a convenient action ID.
        identities={(p['frame'],p['seat'],p['action']) for p,o in proposals}
        if len(identities)!=1:
            for p,o in proposals:
                o['status']='MULTIPLE_SOURCE_ONSETS_FOR_ONE_ROOT';outcomes[o['source_command']+'|'+o['status']]+=1
            continue
        p=proposals[0][0];labels.append(p)
        for _,operation in proposals:operation['status']='ADMITTED_SEMANTIC_EVENT'
        counters['valid_labels']+=1;counters[p['group']]+=1;counters['command:'+p['command']]+=1
    labels.sort(key=lambda p:(p['frame'],p['seat']))
    # One policy head cannot receive two distinct choices at the same instant.
    by_position={}
    for label in labels:by_position.setdefault((label['frame'],label['seat']),[]).append(label)
    bad={key for key,rows in by_position.items() if len(rows)!=1}
    if bad:raise ValueError('Multiple event choices at one position require an explicit compound action contract')
    accepted={p['attack_root'] for p in labels if p['attack_root'] is not None}
    ledger=[dict(decision_id=d['decision_id'],frame=d['frame'],seat=d['seat'],action_id=d['action_id'],
                 labeled=d['decision_id'] in accepted,outcome=d.get('outcome',{})) for d in attack_nodes]
    counters['native_attacks']=len(attack_nodes);counters['labeled_native_attacks']=len(accepted)
    return dict(schema=SCHEMA,game_id=game['game_id'],frames=len(records),labels=labels,
        operations=operations,native_attacks=ledger,counts=dict(counters),source_commands=dict(source_counts),
        rejection_counts=dict(outcomes),tolerance_frames=tolerance,fallback=False,
        status='PASS_SOURCE_SEMANTIC_CONVERSION_NOT_COUNTERFACTUAL_REPLAY',
        contract='Actual original helper receipt plus native outcome; not exact student canonical-program equivalence.')
