"""Offline BC2100/PPO choice, command feedback, and HP/reward accounting."""
import argparse
from collections import Counter,defaultdict
import gzip,json,os,time
from pathlib import Path
import numpy as np
import torch
from train_hit_guard import Data
from soku_rl.rl.recurrent_action63 import Action63RecurrentPPO,causal_actor_distribution
from soku_rl.rl.danger_contract import ACTION63_CONTROL_INDEX,FIGHTER_WIDTH
from soku_rl.rl.settlement_labels import read_json,sha256,check_file
from soku_rl.rl.source_stream import atomic_json
from soku_rl.policy.action63 import ACTIONS,HAS_ATTACK

ROOT=Path(__file__).resolve().parents[2]
BC=ROOT/'rl/runs/protected-checkpoints/cp_bc_hitguard_20261029_a5396922/model.zip'
RUNS=[ROOT/'rl/runs/hit-guard-training3-20261028/ppo',ROOT/'rl/runs/guard-ppo-to100-20261029',ROOT/'rl/runs/guard-ppo-to200-20261029']
FRAME=8+2*FIGHTER_WIDTH


def feedback(run):
    attempts={}
    with (run/'command-feedback.jsonl').open() as stream:
        for line in stream:
            v=json.loads(line);f=v['feedback'];key=(v['lane'],f['segment'],f['start_frame'],f['attempt_id'])
            attempts[key]=dict(command=f['command'],status=f['status'],reason=f['reason'],
                submitted_frames=f['submitted_frames'],closed_by=f['closed_by'],
                checks=f['acceptance_checks'],rejection_proven=f['rejection_proven'])
    counters=Counter();bycommand=defaultdict(Counter)
    roots=defaultdict(set)
    bystart={}
    for key,f in attempts.items():
        if key[:3] in bystart:raise ValueError('Multiple submitted commands at one lane/frame')
        bystart[key[:3]]=f
        a=ACTIONS.index(f['command']);attack=bool(HAS_ATTACK[a]);c=counters if attack else None
        if c is not None:
            c['attack_attempts']+=1;c['status:'+f['status']]+=1;c['reason:'+f['reason']]+=1
            c['proven_rejections']+=bool(f['rejection_proven'])
            checks=f['checks'];c['any_matched_check']+=any(x['status']=='MATCHED' for x in checks)
            c['any_mismatch_check']+=any(x['status']=='MISMATCH' for x in checks)
            c['any_unresolved_check']+=any(x['status']=='UNKNOWN' for x in checks)
            for x in checks:
                if x['status']=='MISMATCH':c['mismatch:'+x['reason']]+=1
        bycommand[f['command']]['attempts']+=1
        bycommand[f['command']]['matched']+=f['status']=='MATCHED_EXISTING_ACCEPTANCE_CHECK'
        for check in f['checks']:
            if attack and check['status']=='MATCHED' and check.get('root') is not None:
                roots[(key[0],key[1],check['root'])].add(key)
    ledger=read_json(run/'report.json')['training_games']
    reward=[]
    for game in ledger:
        p=game['reward_parts'];expected=(p['damage_dealt']-p['damage_taken']+p['terminal'])/10000
        actual=game['episode']['r']
        if not np.isclose(expected,actual,rtol=0,atol=2e-5):
            raise ValueError('Episode return differs from HP plus terminal contract')
        reward.append(dict(dealt=p['damage_dealt'],taken=p['damage_taken'],terminal=p['terminal'],
            expected_return=expected,actual_return=actual))
    result=dict(additional_games=len(ledger),attack_commands=dict(counters),
        commands={k:dict(v) for k,v in bycommand.items()},
        matched_unique_roots=len(roots),multiply_attributed_roots=sum(len(v)>1 for v in roots.values()),
        reward=dict(games=len(reward),all_episode_returns_match_hp_terminal=True,
            damage_dealt=sum(x['dealt'] for x in reward),damage_taken=sum(x['taken'] for x in reward),
            terminal_hp=sum(x['terminal'] for x in reward),mean_return=float(np.mean([x['actual_return'] for x in reward]))))
    return result,bystart,roots


def fixed_choice(models,out):
    data=Data();stats=defaultdict(Counter);prob=defaultdict(lambda:np.zeros(2))
    for number,game in enumerate(data.validation):
        for ep in data.episodes(game):
            ix=np.flatnonzero(ep['valid']);dist=[]
            for model in models:
                state=tuple(torch.zeros(1,1,256,device='cuda') for _ in range(2));lp=[]
                for at in range(0,len(ep['obs']),512):
                    x=torch.as_tensor(ep['obs'][at:at+512],device='cuda');starts=torch.zeros(len(x),device='cuda');starts[0]=int(at==0)
                    with torch.inference_mode():d,state=causal_actor_distribution(model.policy,x,state,starts)
                    lp.append(d.distribution.logits.cpu().numpy())
                dist.append(np.concatenate(lp))
            for i in ix:
                target=ep['acceptable_actions'][i];choices=[int(d[i].argmax()) for d in dist]
                bcok,ppook=[bool(target[a]) for a in choices]
                groups=['all',str(ep['branch_groups'][i])]
                if any(HAS_ATTACK[a] for a in np.flatnonzero(target)):groups+=['attack_targets']
                for group in groups:
                    c=stats[group];c['n']+=1;c['bc_correct']+=bcok;c['ppo_correct']+=ppook
                    c['both_correct']+=bcok and ppook;c['gained']+=not bcok and ppook
                    if bcok and not ppook:
                        c['lost']+=1;c['lost_to_other_attack' if HAS_ATTACK[choices[1]] else 'lost_to_nonattack']+=1
                    for mi,d in enumerate(dist):prob[group][mi]+=np.exp(d[i,target]).sum()
        atomic_json(out/'status.json',dict(status='FIXED_HISTORY',completed_games=number+1,total=74))
    return {g:dict(c,mean_target_probability=(prob[g]/c['n']).tolist()) for g,c in stats.items()}


def actual_trace(models,out,bystart,roots):
    run=RUNS[-1];counts=Counter();high=Counter();totals=Counter();delays=[];root_hits=defaultdict(Counter)
    memory=[[tuple(torch.zeros(1,1,256,device='cuda') for _ in range(2)) for _ in range(2)] for _ in models]
    before_nonattack=Counter();all_contacts=Counter();rows=[]
    receipts=sorted((run/'policy-context').glob('*.json'))
    terminal_iter=iter(read_json(run/'report.json')['training_games']);complete=0
    for number,path in enumerate(receipts):
        data=np.load(path.with_suffix('.npz'),allow_pickle=False);obs,actions,starts,dones=[data[k] for k in ['obs','actions','episode_starts','dones']]
        with gzip.open(path.with_suffix('.jsonl.gz'),'rt') as stream:events=[json.loads(s) for s in stream]
        outputs=[]
        for mi,model in enumerate(models):
            lanes=[]
            for lane in (0,1):
                x=torch.as_tensor(obs[:,lane],device='cuda');s=torch.as_tensor(starts[:,lane],device='cuda',dtype=torch.float32)
                with torch.inference_mode():d,memory[mi][lane]=causal_actor_distribution(model.policy,x,memory[mi][lane],s)
                lanes.append(d.distribution.probs.cpu().numpy())
            outputs.append(np.stack(lanes,1))
        for step in range(len(obs)):
            for lane in (0,1):
                row=events[2*step+lane];seat=row['learner_seat'];frame=int(obs[step,lane,FRAME]);a=int(actions[step,lane]);active=int(round(float(obs[step,lane,ACTION63_CONTROL_INDEX])*63))-1
                autonomous=not(active>=0 and HAS_ATTACK[active]);counts['all_decisions']+=1
                if autonomous:
                    key=(lane,row['segment'],frame);f=bystart.get(key)
                    if f is None or f['command']!=ACTIONS[a]:raise ValueError('Recorded PPO action and command attempt disagree')
                    bc,ppo=[p[step,lane] for p in outputs];bm=int(bc.argmax());pm=int(ppo.argmax())
                    counts['autonomous']+=1;counts['actual_attack']+=bool(HAS_ATTACK[a])
                    if HAS_ATTACK[bm]:
                        counts['bc_mode_attack']+=1
                        counts['bc_attack_actual_attack' if HAS_ATTACK[a] else 'bc_attack_actual_nonattack']+=1
                        counts['bc_attack_ppo_mode_nonattack']+=not HAS_ATTACK[pm]
                    if HAS_ATTACK[bm] and bc[bm]>=.8:
                        high['n']+=1;high['same_action']+=a==bm
                        high['other_attack' if HAS_ATTACK[a] else 'nonattack']+=a!=bm
                    if HAS_ATTACK[a]:
                        counts['actual_attack_matched']+=f['status']=='MATCHED_EXISTING_ACCEPTANCE_CHECK'
                        reaction=bool(obs[step,lane,307]);counts['actual_attack_in_reaction']+=reaction
                        if f['status']=='MATCHED_EXISTING_ACCEPTANCE_CHECK':counts['matched_attack_in_reaction']+=reaction
                dealt=taken=0
                for e in row['events']:
                    if e.get('hit_or_block') not in ('HIT','BLOCK'):continue
                    hp=e['hp_before']-e['hp_after']
                    if e['attacker_seat']==seat:
                        dealt+=hp
                        if hp>0:
                            all_contacts[e.get('lineage','MISSING')+':events']+=1
                            all_contacts[e.get('lineage','MISSING')+':damage']+=hp
                            rootkey=(lane,row['segment'],e['attack_instance'])
                            if e.get('lineage') in ('DIRECT','CHILD','CREATOR_VERIFIED'):
                                root_hits[rootkey]['hp']+=hp;root_hits[rootkey]['hits']+=1
                                claims=roots.get(rootkey,())
                                if len(claims)==1:
                                    attempt=next(iter(claims));delays.append(e['frame']-attempt[2])
                    else:taken+=hp
                if dealt:
                    totals['positive_damage_intervals']+=1;totals['damage_in_positive_intervals']+=dealt
                    if dealt-taken<=0:
                        totals['nonpositive_net_damage_intervals']+=1;totals['positive_hp_in_nonpositive_net_intervals']+=dealt
                totals['dealt_hp']+=dealt;totals['taken_hp']+=taken
                if dones[step,lane]:
                    terminal=next(terminal_iter);complete+=1
                    if (terminal['learner_seat'],terminal['frame'])!=(seat,row['frame_after']):raise ValueError('Terminal ledger order differs')
        atomic_json(out/'status.json',dict(status='ACTUAL_TRAJECTORY',completed_shards=number+1,total=len(receipts)))
    matched_hit_roots={k:v for k,v in root_hits.items() if len(roots.get(k,()))==1}
    return dict(counts=dict(counts),bc_high_confidence_attack=dict(high),reward_intervals=dict(totals),
        matched_source_roots_with_confirmed_hp=len(matched_hit_roots),
        confirmed_hp_linked_to_matched_commands=sum(v['hp'] for v in matched_hit_roots.values()),
        hit_source_lineage=dict(all_contacts),complete_games=complete,includes_quota_partial=True,
        choice_to_verified_damage_frames=dict(zip(['p50','p95','max'],np.percentile(delays,[50,95,100]).tolist())) if delays else None,
        limits=['BC output on student states is a counterfactual policy preference, not proof of a legal profitable window.',
            'Unmatched command feedback is not a rejection. Candidate lineage cannot authorize per-command HP attribution.',
            'No actual rollout advantages, per-step values or intermediate cycle weights were saved; exact policy-gradient credit cannot be reconstructed.'])


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();out=a.output.resolve()
    if out.exists() or not out.is_relative_to(ROOT/'rl/runs'):raise ValueError('Fresh local output required')
    out.mkdir(parents=True)
    for k in ('TEMP','TMP','TORCH_HOME','CUDA_CACHE_PATH','MPLCONFIGDIR'):
        path=out/k;path.mkdir();os.environ[k]=str(path)
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;started=time.perf_counter()
    check_file(BC,'a5396922bac9b19e9ecd6111ae8d016b0573e035875c03029df74c22d4b0abd0')
    reports=[]
    for run in RUNS:
        report,bystart,roots=feedback(run);reports.append(dict(run=str(run),**report));print('feedback',run.name,flush=True)
    atomic_json(out/'feedback.json',reports)
    models=[Action63RecurrentPPO.load(path,device='cuda') for path in (BC,RUNS[-1]/'final.zip')]
    for m in models:m.policy.set_training_mode(False)
    frozen=[{k:v.detach().clone() for k,v in m.policy.state_dict().items()} for m in models]
    fixed=fixed_choice(models,out);atomic_json(out/'fixed.json',fixed)
    actual=actual_trace(models,out,bystart,roots);atomic_json(out/'actual.json',actual)
    assert all(torch.equal(v,m.policy.state_dict()[k]) for m,weights in zip(models,frozen) for k,v in weights.items())
    result=dict(status='PASS_OFFLINE_BC2100_PPO_ATTRIBUTION',alias='BC2100',feedback=reports,fixed=fixed,actual=actual,
        seconds=time.perf_counter()-started,policy_updates=0,sealed_test_used=False,
        sources={str(path.relative_to(ROOT)):sha256(path) for path in [BC,RUNS[-1]/'final.zip',RUNS[-1]/'report.json',Path(__file__)]})
    atomic_json(out/'report.json',result);print(json.dumps(dict(status=result['status'],fixed=fixed,actual=actual,seconds=result['seconds']),indent=2),flush=True)


if __name__=='__main__':main()
