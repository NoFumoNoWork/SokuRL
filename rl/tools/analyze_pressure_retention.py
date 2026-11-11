"""Frozen-match distributions and conditional drift on identical causal histories."""
import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import numpy as np

from soku_rl.policy.action63 import ACTIONS, HAS_ATTACK, INDEX
from soku_rl.rl.danger_contract import ACTION63_CONTROL_INDEX, FIGHTER_WIDTH, NUMERIC
from soku_rl.rl.attack_entry_reward import AttackEntryReward, AttackEntryRewardConfig
from soku_rl.rl.settled_combos import SettlementChains, SettlementError


def summary(rows):
    wins = [r['outcome'] == ('p1_win' if r['seat'] == 0 else 'p2_win') for r in rows]
    timeouts = [r['outcome'] == 'time_limit' for r in rows]
    net = [r['hp'][r['seat']] - r['hp'][1-r['seat']] for r in rows]
    return dict(games=len(rows), wins=sum(wins), losses=len(rows)-sum(wins)-sum(timeouts),
                timeouts=sum(timeouts), timeout_leads=sum(t and h > 0 for t, h in zip(timeouts, net)),
                mean_dealt=float(np.mean([r['reward_parts']['damage_dealt'] for r in rows])),
                mean_taken=float(np.mean([r['reward_parts']['damage_taken'] for r in rows])),
                mean_net_hp=float(np.mean(net)), mean_return=float(np.mean([r['episode']['r'] for r in rows])),
                mean_frames=float(np.mean([r['frame'] for r in rows])),
                seats={str(s): dict(games=sum(r['seat']==s for r in rows),
                    wins=sum(w and r['seat']==s for r,w in zip(rows,wins))) for s in (0,1)})


def paired(old, new):
    def key(r): return r['world_seed'], r['opponent_seed'], r['seat']
    old = {key(r): r for r in old}
    rows = []
    for r in new:
        if key(r) not in old: continue
        b = old[key(r)]; seat = r['seat']
        rows.append(dict(world_seed=r['world_seed'], seat=seat,
            dealt=r['reward_parts']['damage_dealt']-b['reward_parts']['damage_dealt'],
            net_hp=(r['hp'][seat]-r['hp'][1-seat])-(b['hp'][seat]-b['hp'][1-seat])))
    groups = defaultdict(list)
    for r in rows: groups[r['world_seed']].append(r['net_hp'])
    seed_means = np.array([np.mean(v) for v in groups.values()])
    if not len(seed_means): raise ValueError('No paired world/opponent/seat seeds')
    draws = np.random.default_rng(20261111).choice(seed_means, (10000, len(seed_means))).mean(axis=1)
    return dict(pairs=rows, mean_net_hp_change=float(seed_means.mean()),
                seed_cluster_bootstrap95=np.quantile(draws, [.025,.975]).tolist(),
                note='Historical checkpoint comparison; not a randomized training ablation')


def contexts(folder):
    for path in sorted(folder.glob('game-*.npz')):
        receipt = json.loads(path.with_suffix('.json').read_text())
        if not receipt['complete'] or receipt['policy_updates'] != 0:
            raise ValueError('Incomplete or unfrozen history')
        z = np.load(path)
        with gzip.open(path.with_suffix('.jsonl.gz'), 'rt', encoding='utf8') as f:
            events = [e for line in f for e in json.loads(line)['events']]
        yield path.stem, receipt['terminal'], z, events


def groups(obs):
    active = np.rint(obs[:, ACTION63_CONTROL_INDEX]*63).astype(int)-1
    forced = (active >= 0) & np.asarray(HAS_ATTACK)[active.clip(0,62)]
    distance = np.abs(obs[:,8]-obs[:,8+FIGHTER_WIDTH])
    action = obs[:,8+len(NUMERIC)+1].astype(int)
    own_air, other_air = obs[:,9]>0, obs[:,9+FIGHTER_WIDTH]>0
    # Distance bins are descriptive, not attack-range or legality labels.
    return dict(autonomous=~forced, forced=forced,
        near=(distance<100)&~forced, middle=(distance>=100)&(distance<300)&~forced,
        far=(distance>=300)&~forced, own_air=own_air&~forced,
        both_ground=~own_air&~other_air&~forced,
        damage_guard=((action>=50)&(action<=166))&~forced)


def native_analysis(folder):
    results = []
    for name, terminal, data, events in contexts(folder):
        seat = terminal['seat']; by_frame = defaultdict(list)
        for e in events: by_frame[e['frame']].append(e)
        entries = AttackEntryReward(AttackEntryRewardConfig())
        roots, hit_roots, block_roots = set(), set(), set()
        counts = Counter(); chains = SettlementChains(); chain_error = None
        segment = events[0]['segment'] if events else 0
        for frame in range(1,terminal['frame']+1):
            row = entries.step(by_frame[frame],seat,frame,segment)
            roots.update(e['attack_instance'] for e in row['entries'])
            for e in by_frame[frame]:
                if not e['kind'].endswith('_RESOLUTION'): continue
                ours = e['attacker_seat']==seat
                outcome = e['hit_or_block']; prefix = 'own' if ours else 'incoming'
                counts[f'{prefix}:{outcome}'] += 1
                counts[f'{prefix}:native_first_CH'] += e.get('counter_hit_first') is True
                counts[f'{prefix}:{outcome}:hp_loss'] += e['hp_before']-e['hp_after']
                if ours:
                    if e['attack_instance']:
                        if outcome=='HIT': hit_roots.add(e['attack_instance'])
                        if outcome=='BLOCK': block_roots.add(e['attack_instance'])
                    else: counts['own:missing_contact_root'] += 1
                    if outcome=='ARMOR': counts['armor_excluded_from_native_hit_chains'] += 1
                    elif chain_error is None:
                        try: chains.consume(e)
                        except SettlementError as error: chain_error = dict(code=error.code,event=error.event)
        obs, acts = data['obs'], data['actions']
        distributions = {k:dict(samples=int(mask.sum()),
            selected=dict(Counter(ACTIONS[int(a)] for a in acts[mask]))) for k,mask in groups(obs).items()}
        results.append(dict(game=name,seat=seat,seed=terminal['seed'],entries=len(roots),
            hit_entry_roots=len(roots & hit_roots),block_entry_roots=len(roots & block_roots),
            distinct_hit_roots=len(hit_roots),contacts=dict(counts),distributions=distributions,
            combos=chains.finish() if chain_error is None else dict(status='UNAVAILABLE_NATIVE_EVIDENCE',error=chain_error)))
    return results


def conditional_comparison(folder, old_path, new_path, output, *, new_loader='factual'):
    import torch
    from soku_rl.rl.factual_history_ppo import FactualHistoryPPO
    from soku_rl.rl.recurrent_action63 import causal_actor_distribution
    torch.set_num_threads(1)
    probabilities = {}
    for label, path in [('old',old_path),('new',new_path)]:
        loader = FactualHistoryPPO
        if label == 'new':
            if new_loader == 'grounded':
                from soku_rl.rl.grounded_ppo import GroundedPPO
                loader = GroundedPPO
            elif new_loader != 'factual':
                raise ValueError('Explicit factual or grounded loader required')
        model = loader.load(path,device='cpu'); model.policy.set_training_mode(False)
        rows = []
        with torch.no_grad():
            for name,terminal,data,_ in contexts(folder):
                obs = torch.from_numpy(data['obs'])
                state = tuple(torch.zeros(1,1,256) for _ in range(2))
                parts=[]
                for start in range(0,len(obs),128):
                    starts = torch.from_numpy(data['episode_starts'][start:start+128].astype(np.float32))
                    d,state = causal_actor_distribution(model.policy,obs[start:start+128],state,starts)
                    parts.append(d.distribution.probs.numpy())
                p = np.concatenate(parts)
                if label=='new' and not np.array_equal(p.argmax(1),data['actions']):
                    raise AssertionError('Frozen policy does not reproduce recorded choices on causal history')
                rows.append((name,terminal,data['obs'],p))
        probabilities[label] = rows
        del model
    results=[]
    for (name,t,obs,old), (other,_,_,new) in zip(probabilities['old'], probabilities['new']):
        assert name==other
        row=dict(game=name,seat=t['seat'],seed=t['seed'],groups={})
        for group,mask in groups(obs).items():
            if not mask.any(): continue
            a,b = old[mask],new[mask]
            row['groups'][group]=dict(samples=int(mask.sum()),top1_changed=float(np.mean(a.argmax(1)!=b.argmax(1))),
                old_mean_prob=dict(zip(ACTIONS,a.mean(0).tolist())),new_mean_prob=dict(zip(ACTIONS,b.mean(0).tolist())),
                old_top1=dict(Counter(ACTIONS[int(i)] for i in a.argmax(1))),
                new_top1=dict(Counter(ACTIONS[int(i)] for i in b.argmax(1))))
        results.append(row)
    report=dict(status='PASS_SAME_CAUSAL_HISTORY',old=str(old_path),new=str(new_path),games=results,
        limitations='Old outputs on new-policy histories are not executed outcomes or teacher correctness labels')
    output.write_text(json.dumps(report,indent=2),encoding='utf8')
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--context',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--old',type=Path)
    p.add_argument('--new',type=Path)
    a=p.parse_args()
    if a.output.exists(): raise ValueError('Fresh output required')
    a.output.mkdir(parents=True)
    (a.output/'native.json').write_text(json.dumps(native_analysis(a.context),indent=2),encoding='utf8')
    if bool(a.old)!=bool(a.new): raise ValueError('Both checkpoints required for conditional comparison')
    if a.old: conditional_comparison(a.context,a.old,a.new,a.output/'conditional.json')
