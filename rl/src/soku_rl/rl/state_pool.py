"""Source-game-separated candidate nodes, never observable-vector snapshots."""
from collections import defaultdict
import hashlib
import json
import numpy as np

SCHEMA='god_prefix_state_pool_v1'


def projection(native):
    """Diagnostic equality over existing fields; addresses are process identities.

    This is not a complete save-state or a claim to cover opaque customData/RNG.
    Recovery always reexecutes original inputs from the original initial seed.
    """
    def clean(value):
        if isinstance(value,dict):return {k:clean(v) for k,v in value.items() if k!='address'}
        if isinstance(value,(list,tuple)):return [clean(v) for v in value]
        if isinstance(value,np.generic):return value.item()
        return value
    return clean(dict(world=native.world,players=native.players))


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def candidates(records,game_id,split,*,offsets=(-12,-4,0,4,12),end_frame=None):
    """Future event metadata selects starts offline, never enters policy input."""
    if split not in ('train','validation'):raise ValueError('Whole-game split required')
    result=[];seen=set();limit=len(records)-9 if end_frame is None else end_frame-9
    for row in records:
        events=[]
        for event in row['events']:
            kind=event['kind'];frame=event['frame'];seat=event.get('attacker_seat')
            if kind=='ACTION_TRANSITION' and event.get('accepted') and 300<=event['action_after']<700:
                events.append(('attack',frame,seat,'NATIVE_ACCEPTED_ATTACK_GROUP',event))
            elif kind in ('BLOCK_HIGH_RESOLUTION','BLOCK_LOW_RESOLUTION'):
                events.append(('defense',frame,event.get('defender_seat'),'NATIVE_BLOCK_RESOLUTION',event))
            elif kind=='HIT_RESOLUTION':
                events.append(('attack',frame,seat,'NATIVE_HIT_RESOLUTION',event))
        for seat,entries in enumerate(row.get('source_intents',())):
            for entry in entries:
                command=entry.get('command') or ''
                if entry.get('choice') is not None and ('D' in command or command in ('44','66')):
                    events.append(('d_movement',row['frame'],seat,'SOURCE_D_OPERATION_NOT_PROVEN_GRAZE',entry))
        if row['frame']%60==0 and all(0<=s['action']<=5 and not s['hitstop'] for s in row['states']):
            events.append(('neutral',row['frame'],None,'IDLE_NO_HITSTOP_HINT_NOT_FULL_LEGALITY',{}))
        for category,event_frame,seat,evidence,event in events:
            for offset in offsets:
                frame=event_frame+offset
                if not 180<=frame<=limit:continue
                key=(category,frame,seat)
                if key in seen:continue
                seen.add(key)
                related={k:event[k] for k in ('kind','attack_instance','independent_action_instance',
                    'native_combo_id','source_action','action_before','action_after','combo_count_after') if k in event}
                record=dict(game_id=game_id,split=split,frame=frame,category=category,seat=seat,
                    event_frame=event_frame,event_offset=offset,evidence=evidence,related=related,
                    full_restore='INITIAL_SEED_AND_EXECUTED_PREFIX_REQUIRED',
                    controller_at_takeover='new student executors; native input buffers preserved',
                    lstm_initialization='zero',legality='UNKNOWN_UNLESS_SEPARATELY_PROVEN')
                record['node_id']=digest(record)[:20];result.append(record)
    return result


def select_nodes(nodes,count,seed=20261025):
    """Balanced available strata; no invented node when a category is absent."""
    if count<1:raise ValueError('Positive candidate quota required')
    groups=defaultdict(list)
    for node in nodes:groups[(node['split'],node['category'])].append(node)
    rng=np.random.default_rng(seed)
    for group in groups.values():rng.shuffle(group)
    selected=[];used=set()
    keys=sorted(groups)
    while len(selected)<count:
        changed=False
        for key in keys:
            while groups[key]:
                node=groups[key].pop();identity=(node['game_id'],node['frame'])
                if identity in used:continue
                used.add(identity);selected.append(node);changed=True;break
            if len(selected)>=count:break
        if not changed:break
    if len(selected)!=count:raise ValueError('Insufficient distinct source starts; do not manufacture nodes')
    return selected


def verification_nodes(nodes,count):
    """A paused, checked prefix visits every earlier candidate in that game.

    Report endpoint restores separately from this intermediate-node coverage.
    This does not assert independent branching tests at every visited node.
    """
    if count<1 or count>len(nodes):raise ValueError('Bounded verification count required')
    by_game=defaultdict(list)
    for node in nodes:by_game[node['game_id']].append(node)
    chosen=[max(group,key=lambda n:n['frame']) for _,group in sorted(by_game.items())]
    if count<len(chosen):return chosen[:count]
    ids={n['node_id'] for n in chosen}
    for node in sorted(nodes,key=lambda n:n['frame']):
        if len(chosen)==count:break
        if node['node_id'] not in ids:chosen.append(node);ids.add(node['node_id'])
    return chosen
