"""Summarize frozen diagnostic artifacts, never execute or infer game rules."""
import argparse
from collections import Counter, defaultdict
import gzip
import json
import re
from pathlib import Path

import numpy as np
import torch
from diagnose_bc_ppo import distributions, PATHS, COMBAT_AT, STATE_NAMES, input_kind, animation_group
from soku_rl.rl.recurrent_action63 import Action63RecurrentPPO
from soku_rl.policy.action63 import ACTIONS, HAS_ATTACK
from soku_rl.rl.danger_contract import FIGHTER_WIDTH, NUMERIC, ACTION63_CONTROL_INDEX
from soku_rl.rl.source_stream import atomic_json
from soku_rl.rl.settlement_labels import sha256, read_json

ROOT=Path(__file__).resolve().parents[2]


def native_contact_analysis(folder, seat):
    names={int(n):name for n,name in re.findall(r'/\*\s*(\d+)\s*\*/\s*(ACTION_\w+)',
        (ROOT/'third_party/SokuMods/SokuLib/src/Action.hpp').read_text(encoding='utf8'))}
    roots={};hits=[]
    with gzip.open(folder/'events.jsonl.gz','rt',encoding='utf8') as stream:
        for line in stream:
            e=json.loads(line)
            if (e['kind']=='ACTION_TRANSITION' and e.get('accepted') is True and e.get('native_input_scope')
                    and e.get('lineage')=='DIRECT' and 300<=e['action_after']<700 and e.get('attack_instance',0)>0):
                roots.setdefault((e['segment'],e['attacker_seat'],e['attack_instance']),e['action_after'])
            if e.get('hit_or_block')=='HIT' and e['attacker_seat']==seat and e['hp_before']>e['hp_after']:hits.append(e)
    byaction=defaultdict(lambda:dict(hits=0,damage=0,counter_openers=0,rate_sum=0.,rate_count=0))
    missing=[]
    for e in hits:
        key=e['segment'],e['attacker_seat'],e['attack_instance']
        if key not in roots:missing.append(dict(frame=e['frame'],root=list(key),damage=e['hp_before']-e['hp_after']));continue
        action=roots[key];name=str(action)+':'+names.get(action,'ENUM_NAME_NOT_PRESENT')
        row=byaction[name];row['hits']+=1;row['damage']+=e['hp_before']-e['hp_after']
        row['counter_openers']+=int(e.get('counter_hit_first') is True)
        rate=e.get('damage_rate')
        if rate is not None:row['rate_sum']+=rate;row['rate_count']+=1
    return dict(by_native_root_action=dict(byaction),unmatched_root_hits=missing)


def interval_analysis(folder):
    data=np.load(folder/'frames.npz',allow_pickle=False);values=data['values']
    states=np.load(folder/'decisions.npz',allow_pickle=False)['obs']
    initial=[]
    for s in (0,1):
        p=states[0,8+s*FIGHTER_WIDTH:8+(s+1)*FIGHTER_WIDTH]
        initial.append({k:float(p[NUMERIC.index(k)]) for k in ('x','y','hp')})
    def state(frame):
        if frame==0:
            return np.array([0,states[0,8+len(NUMERIC)+1],states[0,8+FIGHTER_WIDTH+len(NUMERIC)+1],
                initial[0]['x'],initial[0]['y'],initial[1]['x'],initial[1]['y'],initial[0]['hp'],initial[1]['hp'],0,0])
        if not 1<=frame<=len(values):raise ValueError('Attempt outside actual game')
        return values[frame-1]
    attempts=read_json(folder/'attempts.json');moves=[];attacks=Counter()
    for i,a in enumerate(attempts):
        before=state(a['frame']);end=attempts[i+1]['frame'] if i+1<len(attempts) else len(values)
        after=state(end)
        if HAS_ATTACK[a['choice']]:
            action=int(before[1]);attacks['total']+=1
            if 50<=action<150:attacks['during_damage_reaction']+=1
            elif 150<=action<=166:attacks['during_guard_animation']+=1
            elif 300<=action<700:attacks['during_attack_animation_not_necessarily_illegal']+=1
            else:attacks['other_states_not_proven_free']+=1
        else:
            d0,d1=abs(before[3]-before[5]),abs(after[3]-after[5])
            moves.append(dict(command=a['command'],start=a['frame'],end=end,distance_before=float(d0),
                distance_after=float(d1),distance_delta=float(d1-d0),damage_taken=float(before[7]-after[7]),
                damage_dealt=float(before[8]-after[8])))
    return dict(attack_attempt_contexts=dict(attacks),movement_intervals=moves)


def paired_summary(rows,key):
    paired=defaultdict(dict)
    for r in rows:paired[r['seed'],r['seat']][r['phase']]=r
    diffs=[]
    for k,p in paired.items():
        if set(p)!= {'bc','ppo'}:raise ValueError('Missing paired evaluation game')
        a,b=p['bc'].get(key),p['ppo'].get(key)
        if isinstance(a,(int,float)) and isinstance(b,(int,float)):diffs.append((k[0],float(b-a)))
    if not diffs:return dict(pairs=0,mean_delta=None,cluster_bootstrap_95=None)
    byseed=defaultdict(list)
    for seed,d in diffs:byseed[seed].append(d)
    means=np.array([np.mean(x) for x in byseed.values()])
    rng=np.random.default_rng(20261028);boot=means[rng.integers(0,len(means),(10000,len(means)))].mean(1)
    return dict(pairs=len(diffs),mean_delta=float(np.mean([x[1] for x in diffs])),
                cluster_bootstrap_95=np.quantile(boot,[.025,.975]).tolist(),world_seed_clusters=len(means))


def native_same_histories(folder, rows):
    """Both policies see each actual trajectory; alternate outputs do not change it."""
    models=[Action63RecurrentPPO.load(path,device='cpu') for path in PATHS]
    for m in models:m.policy.set_training_mode(False)
    result=defaultdict(lambda:dict(n=0,changed=0,kind_transitions=Counter(),attack_mass=np.zeros(2)))
    reproduction=[]
    for row in rows:
        key=f"{row['phase']}-{row['seed']}-{row['seat']}"
        data=np.load(folder/key/'decisions.npz',allow_pickle=False);obs=data['obs'];actual=data['actions']
        values=[distributions(model,obs) for model in models];pred=[v.argmax(1) for v in values]
        owner=0 if row['phase']=='bc' else 1
        mismatch=int(np.count_nonzero(pred[owner]!=actual))
        reproduction.append(dict(game=key,decisions=len(obs),actual_action_mismatches=mismatch))
        if mismatch:raise ValueError('Causal history inference does not reproduce recorded Actor choices')
        for i,x in enumerate(obs):
            active=int(round(float(x[ACTION63_CONTROL_INDEX])*63))-1
            if active>=0 and HAS_ATTACK[active]:continue # zero-choice executor continuation, not autonomous policy
            flags=dict(zip(STATE_NAMES,x[COMBAT_AT:COMBAT_AT+len(STATE_NAMES)]))
            groups=['all_autonomous_choices']
            if flags['own_damage_reaction_hint'] or flags['own_guard_action'] or flags['own_tech_action']:
                groups.append('pressure_observed_reaction_guard_or_tech')
            if flags['own_attack_action_hint']:groups.append('during_own_attack_animation_not_proven_cancel')
            if flags['enemy_damage_reaction_hint']:groups.append('enemy_damage_reaction_not_proven_combo_window')
            a=int(x[8+len(NUMERIC)+1])
            if animation_group(a)=='mobility_animation':groups.append('spatial_mobility_animation')
            if animation_group(a)=='idle_crouch_stand_not_proven_free':groups.append('idle_crouch_stand_not_proven_free')
            for group in groups:
                d=result[row['phase']+':'+group];d['n']+=1;d['changed']+=int(pred[0][i]!=pred[1][i])
                d['kind_transitions'][input_kind(int(pred[0][i]))+' -> '+input_kind(int(pred[1][i]))]+=1
                d['attack_mass']+=[float(np.exp(v[i,np.asarray(HAS_ATTACK)]).sum()) for v in values]
    return dict(groups={key:dict(n=d['n'],changed_fraction=d['changed']/d['n'],
        mean_attack_probability=(d['attack_mass']/d['n']).tolist(),kind_transitions=dict(d['kind_transitions']))
        for key,d in result.items()},actual_actor_reproduction=reproduction,
        teacher_targets_available=False,forced_continuations_excluded=True,
        caveat='Only controlling policy produced the observed result; shadow policy was never executed.')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--fixed',type=Path,required=True)
    p.add_argument('--native',type=Path,required=True);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    out=args.output.resolve()
    if out.exists() or not out.is_relative_to(ROOT/'rl/runs'):raise ValueError('Fresh project-local output required')
    fixed=read_json(args.fixed/'report.json');native=read_json(args.native/'report.json')
    if fixed['status']!='PASS_FIXED_CAUSAL_DIAGNOSIS' or native['status']!='PASS_PAIRED_NATIVE_DIAGNOSIS':
        raise ValueError('Both full diagnostic stages must pass')
    if fixed['games']!=74 or len(native['games'])!=32:raise ValueError('Full74validation and32pairedgames required')
    if fixed['checkpoint_hashes']!=[r['sha256'] for r in native['checkpoints']]:raise ValueError('Different diagnostic models')
    out.mkdir(parents=True)
    torch.set_num_threads(1)
    changed=defaultdict(lambda:dict(n=0,teacher_probability=np.zeros(2),source_hits=0,source_damage=0.,
                                   lost_teacher_target=0,gained_teacher_target=0,both_outside_teacher_target=0))
    with gzip.open(args.fixed/'changed-decisions.jsonl.gz','rt',encoding='utf8') as f:
        for line in f:
            r=json.loads(line)
            for g in r['groups']:
                d=changed[g];d['n']+=1;d['teacher_probability']+=r['teacher_probability']
                old_correct=r['bc'] in r['teacher'];new_correct=r['ppo'] in r['teacher']
                d['lost_teacher_target']+=int(old_correct and not new_correct)
                d['gained_teacher_target']+=int(new_correct and not old_correct)
                d['both_outside_teacher_target']+=int(not old_correct and not new_correct)
                source=r['source_teacher_native_outcome']
                if source:d['source_hits']+=int(source['hit_events']>0);d['source_damage']+=source['hp_damage']
    fixed['changed_only']={g:dict(n=r['n'],teacher_probability=(r['teacher_probability']/r['n']).tolist(),
        lost_teacher_target=r['lost_teacher_target'],gained_teacher_target=r['gained_teacher_target'],
        both_outside_teacher_target=r['both_outside_teacher_target'],
        source_teacher_hit_labels=r['source_hits'],source_teacher_root_damage=r['source_damage']) for g,r in changed.items()}
    metrics=['successful_native_attack_entries','attack_commands','executor_matched_attack_commands',
        'executor_unmatched_attack_commands','hit_attack_roots','damaging_hit_events','native_chains_including_single_hit',
        'multi_hit_combos','multi_attack_root_combos','mean_multi_hit_combo_damage','mean_multi_root_combo_damage',
        'mean_chain_damage','received_counter_hit_openers','received_hits_during_attack_animation','mean_distance','frame']
    rows=native['games'];intervals={};contacts={};summary={}
    for row in rows:
        row['damage_dealt']=row['reward_parts']['damage_dealt'];row['damage_taken']=row['reward_parts']['damage_taken']
        row['attacks_per1000F']=row['successful_native_attack_entries']*1000/row['frame']
        row['hits_per1000F']=row['damaging_hit_events']*1000/row['frame']
        row['damage_per1000F']=row['damage_dealt']*1000/row['frame']
        key=f"{row['phase']}-{row['seed']}-{row['seat']}";intervals[key]=interval_analysis(args.native/key)
        contacts[key]=native_contact_analysis(args.native/key,row['seat'])
    metrics+=['damage_dealt','damage_taken','attacks_per1000F','hits_per1000F','damage_per1000F']
    for phase in ('bc','ppo'):
        selected=[r for r in rows if r['phase']==phase];m={}
        for key in metrics:
            values=[r[key] for r in selected if r[key] is not None]
            m[key]=dict(n=len(values),mean=float(np.mean(values)) if values else None)
        counts=Counter();attackcontexts=Counter();moves=[]
        for row in selected:
            counts.update(row['state_frames']);ctx=intervals[f"{phase}-{row['seed']}-{row['seat']}"]
            attackcontexts.update(ctx['attack_attempt_contexts']);moves.extend(ctx['movement_intervals'])
        m['state_fraction_pooled']={k:v/sum(counts.values()) for k,v in counts.items()}
        for countkey,meankey in [('multi_hit_combos','mean_multi_hit_combo_damage'),
                                 ('multi_attack_root_combos','mean_multi_root_combo_damage')]:
            total=sum(r[countkey] for r in selected)
            m[meankey+'_pooled']=dict(combos=total,mean=sum(r[meankey]*r[countkey]
                for r in selected if r[countkey]>0)/total if total else None)
        m['attack_attempt_contexts']=dict(attackcontexts)
        m['movement_intervals']=dict(n=len(moves),receiving_damage_fraction=sum(r['damage_taken']>0 for r in moves)/len(moves),
            mean_distance_delta=float(np.mean([r['distance_delta'] for r in moves])),
            approach_fraction=sum(r['distance_delta']<0 for r in moves)/len(moves),
            mean_damage_taken=float(np.mean([r['damage_taken'] for r in moves])))
        damage=defaultdict(Counter);unmatched=[]
        for row in selected:
            detail=contacts[f"{phase}-{row['seed']}-{row['seat']}"]
            for action,c in detail['by_native_root_action'].items():damage[action].update(c)
            unmatched.extend(detail['unmatched_root_hits'])
        m['hit_damage_by_native_root_action']={k:dict(v,damage_per_hit=v['damage']/v['hits'],
            mean_damage_rate=v['rate_sum']/v['rate_count'] if v['rate_count'] else None) for k,v in damage.items()}
        m['unmatched_damage_root_hits']=unmatched
        summary[phase]=m
    atomic_json(out/'status.json',dict(status='COMPARING_NATIVE_IDENTICAL_HISTORIES',games=32))
    shared=native_same_histories(args.native,rows)
    report=dict(status='PASS_FROZEN_BC_PPO_DETAILED_REVIEW',fixed=fixed,native_summary=summary,native_same_histories=shared,
        paired={key:paired_summary(rows,key) for key in metrics},games=rows,
        sources=dict(fixed=str(args.fixed),native=str(args.native),fixed_report_sha256=sha256(args.fixed/'report.json'),
                     native_report_sha256=sha256(args.native/'report.json'),tool_sha256=sha256(__file__),
                     community_action_enum_sha256=sha256(ROOT/'third_party/SokuMods/SokuLib/src/Action.hpp')),
        limitations=['Source teacher outcomes are factual annotations, not results of counterfactual student choices.',
            'A changed movement is not proved spatially bad; receiving damage during its observed interval is descriptive.',
            'Exact command refusal, failed cancellation, all punish counts and FREE legality are not published by these records.',
            'Unmatched command feedback is never counted as native refusal.',
            'Received CH and received damage during attack are separate proxies, not exact punish.',
            'Single-hit native chains, multi-hit combos and distinct-root combos are all reported separately.',
            'Original BC excluded native followup targets; retrospective followup evaluation is not evidence of BC training them.',
            'Only8pairedworldseedclusters; intervals are descriptive and cannot establish causes.'],
        policy_updates=0,sealed_test_used=False)
    atomic_json(out/'report.json',report);atomic_json(out/'intervals.json',intervals)
    atomic_json(out/'contact-details.json',contacts)
    print(json.dumps(dict(status=report['status'],summary=summary),ensure_ascii=False),flush=True)


if __name__=='__main__':main()
