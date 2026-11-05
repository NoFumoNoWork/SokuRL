"""Offline audit of exact recorded PPO inputs and existing native events."""
import argparse,gzip,json,os
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
import torch
from diagnose_bc_ppo import COMBAT_AT,STATE_NAMES,input_kind
from soku_rl.policy.action63 import HAS_ATTACK
from soku_rl.rl.danger_contract import FIGHTER_WIDTH,NUMERIC,ACTION63_CONTROL_INDEX
from soku_rl.rl.attack_entry_reward import AttackEntryReward,AttackEntryRewardConfig
from soku_rl.rl.settled_combos import SettlementChains
from soku_rl.rl.recurrent_action63 import Action63RecurrentPPO,causal_actor_distribution
from soku_rl.rl.ppo import parameter_hash
from soku_rl.rl.settlement_labels import read_json,sha256,check_file
from soku_rl.rl.source_stream import atomic_json

ROOT=Path(__file__).resolve().parents[2]
FRAME=8+2*FIGHTER_WIDTH


class Match:
    def __init__(self,seat):
        self.seat=seat;self.frame=0;self.entries=AttackEntryReward(AttackEntryRewardConfig(attempt_hp=0,entry_hp=0))
        self.settled=SettlementChains();self.root_actions={};self.contacts=[]
        self.counts=Counter();self.conditions=defaultdict(lambda:dict(n=0,changed=0,attack_mass=np.zeros(2),transitions=Counter()))

    def observe(self,row,obs,action,starts,done):
        if row['learner_seat']!=self.seat or int(obs[FRAME])!=self.frame:
            raise ValueError('Recorded seat or observation/native-frame alignment changed')
        if self.frame==0 and not starts:raise ValueError('Missing actual episode-start history')
        after=row['frame_after']
        if not 1<=after-self.frame<=4:raise ValueError('Unrecorded frame gap or invalid4Fduration')
        byframe=defaultdict(list)
        for event in row['events']:
            if event['segment']!=row['segment'] or not self.frame<event['frame']<=after:
                raise ValueError('Native event belongs to another frame/segment')
            byframe[event['frame']].append(event)
        for frame in range(self.frame+1,after+1):
            events=byframe[frame]
            for entry in self.entries.step(events,self.seat,frame,row['segment'])['entries']:
                self.root_actions[entry['attack_instance']]=entry['action']
            for event in events:
                self.settled.consume(event)
                if event.get('hit_or_block') in ('HIT','BLOCK'):self.contacts.append(event)
        self.frame=after
        active=int(round(float(obs[ACTION63_CONTROL_INDEX])*63))-1
        autonomous=not(active>=0 and HAS_ATTACK[active])
        flags=dict(zip(STATE_NAMES,obs[COMBAT_AT:COMBAT_AT+len(STATE_NAMES)]))
        self.counts['decisions']+=1;self.counts['forced_executor_continuations']+=int(not autonomous)
        self.counts['damage_reaction_decisions']+=int(flags['own_damage_reaction_hint']>0)
        self.counts['guard_decisions']+=int(flags['own_guard_action']>0)
        self.counts['air_decisions']+=int(obs[8+1]>0)
        if autonomous:
            self.counts['autonomous_choices']+=1;self.counts['attack_choices']+=int(HAS_ATTACK[action])
            self.counts['attack_choices_in_damage_reaction']+=int(HAS_ATTACK[action] and flags['own_damage_reaction_hint']>0)
        return autonomous,flags

    def finish(self,terminal=None):
        settled=self.settled.finish();own=[c for c in settled['chains'] if c['attacker_seat']==self.seat]
        def damage(seat):
            return sum(c['hp_damage'] for c in settled['chains'] if c['attacker_seat']==seat)+sum(
                b['chip_damage'] for b in settled['blocks'] if b['event'][3]==seat)
        dealt,taken=damage(self.seat),damage(1-self.seat)
        if terminal is not None:
            if terminal['frame']!=self.frame or terminal['learner_seat']!=self.seat:
                raise ValueError('Recorded terminal and training episode ledger disagree')
            if (dealt,taken)!=(terminal['reward_parts']['damage_dealt'],terminal['reward_parts']['damage_taken']):
                raise ValueError('Recorded settlements do not account for actual episode HP damage')
        hits=[e for e in self.contacts if e['attacker_seat']==self.seat and e['hit_or_block']=='HIT' and e['hp_before']>e['hp_after']]
        roots={e['attack_instance'] for e in hits};byaction=defaultdict(lambda:dict(entries=0,hit_roots=0,hits=0,damage=0))
        for action in self.root_actions.values():byaction[str(action)]['entries']+=1
        missing=[]
        for root in roots:
            if root in self.root_actions:byaction[str(self.root_actions[root])]['hit_roots']+=1
        for e in hits:
            if e['attack_instance'] not in self.root_actions:missing.append(dict(frame=e['frame'],root=e['attack_instance'],damage=e['hp_before']-e['hp_after']));continue
            v=byaction[str(self.root_actions[e['attack_instance']])];v['hits']+=1;v['damage']+=e['hp_before']-e['hp_after']
        return dict(native_frames=self.frame,counts=dict(self.counts),damage_dealt=dealt,damage_taken=taken,
            actual_native_attack_entries=len(self.root_actions),hit_roots=len(roots),damaging_hits=len(hits),
            native_chains_including_single_hit=len(own),multi_hit_combos=sum(len(c['hits'])>=2 for c in own),
            multi_root_combos=sum(len(c['attack_instances'])>=2 for c in own),
            native_root_actions=dict(byaction),unmatched_damage_roots=missing,complete=terminal is not None)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args();run=args.run.resolve();out=args.output.resolve()
    if out.exists() or not out.is_relative_to(ROOT/'rl/runs') or not run.is_relative_to(ROOT/'rl/runs'):
        raise ValueError('Explicit project-local run and fresh output required')
    report=read_json(run/'report.json')
    if report['status']!='PASS_BOUNDED_GUARD_ANCHORED_PPO':raise ValueError('Only completed training logs can be audited')
    out.mkdir(parents=True)
    for key in ('TEMP','TMP','MPLCONFIGDIR','TORCH_HOME','CUDA_CACHE_PATH'):
        p=out/key;p.mkdir();os.environ[key]=str(p)
    reference=ROOT/'rl/runs/protected-checkpoints/cp_bc_hitguard_20261029_a5396922';proof=read_json(reference/'PROTECTION.json')
    check_file(reference/'model.zip',proof['sha256']);torch.set_num_threads(1)
    if not torch.cuda.is_available():raise RuntimeError('Explicit CUDA required')
    models=[Action63RecurrentPPO.load(path,device='cuda') for path in (reference/'model.zip',run/'final.zip')]
    for m in models:m.policy.set_training_mode(False)
    hashes=[parameter_hash(m.policy) for m in models]
    memories=[[tuple(torch.zeros(1,1,256,device='cuda') for _ in range(2)) for _ in range(2)] for _ in models]
    active={};completed=[];global_sample=0;history=[Counter(),Counter()]
    receipts=sorted((run/'policy-context').glob('*.json'))
    for number,path in enumerate(receipts):
        receipt=read_json(path);data=np.load(path.with_suffix('.npz'),allow_pickle=False)
        obs,actions,starts,dones=(data[k] for k in ('obs','actions','episode_starts','dones'))
        if obs.shape!=(receipt['decisions'],2,1481):raise ValueError('Context shard shape differs')
        with gzip.open(path.with_suffix('.jsonl.gz'),'rt',encoding='utf8') as f:records=[json.loads(line) for line in f]
        if len(records)!=len(obs)*2:raise ValueError('Missing lane or decision records')
        outputs=[]
        with torch.no_grad():
            for mi,m in enumerate(models):
                lanes=[]
                for lane in (0,1):
                    x=torch.as_tensor(obs[:,lane],device='cuda');s=torch.as_tensor(starts[:,lane],dtype=torch.float32,device='cuda')
                    distribution,memories[mi][lane]=causal_actor_distribution(m.policy,x,memories[mi][lane],s)
                    lp=distribution.distribution.logits.cpu().numpy();lanes.append(lp)
                    indices=np.flatnonzero((global_sample+np.arange(len(obs))*2+lane)%64==0)
                    indices=np.array([i for i in indices if not((a:=int(round(float(obs[i,lane,ACTION63_CONTROL_INDEX])*63))-1)>=0 and HAS_ATTACK[a])],dtype=int)
                    if len(indices):
                        zero=tuple(torch.zeros(1,len(indices),256,device='cuda') for _ in range(2))
                        d,_=m.policy.get_distribution(x[indices],zero,torch.ones(len(indices),device='cuda'))
                        q=d.distribution.logits.cpu().numpy();p=lp[indices]
                        legal=np.isfinite(p)&np.isfinite(q);delta=np.zeros_like(p);delta[legal]=p[legal]-q[legal]
                        history[mi]['n']+=len(indices);history[mi]['changed']+=int((p.argmax(1)!=q.argmax(1)).sum())
                        history[mi]['kl_sum']+=float((np.exp(p)*delta).sum())
                outputs.append(np.stack(lanes,axis=1))
        for step in range(len(obs)):
            for lane in (0,1):
                row=records[2*step+lane]
                if (row['step'],row['lane'])!=(step,lane):raise ValueError('Context order changed')
                key=(lane,row['segment'])
                if key not in active:active[key]=Match(row['learner_seat'])
                match=active[key];autonomous,flags=match.observe(row,obs[step,lane],int(actions[step,lane]),bool(starts[step,lane]),bool(dones[step,lane]))
                if autonomous:
                    groups=['all_autonomous']
                    if flags['own_damage_reaction_hint'] or flags['own_guard_action'] or flags['own_tech_action']:groups.append('pressure_hint')
                    if flags['own_attack_action_hint']:groups.append('own_attack_animation_not_legality')
                    dx=abs(float(obs[step,lane,8+FIGHTER_WIDTH]-obs[step,lane,8]))
                    groups.append('distance:'+str(int(np.searchsorted([50,100,200,400],dx,side='right'))))
                    choices=[int(x[step,lane].argmax()) for x in outputs]
                    for group in groups:
                        v=match.conditions[group];v['n']+=1;v['changed']+=int(choices[0]!=choices[1])
                        v['attack_mass']+=[float(np.exp(x[step,lane,np.asarray(HAS_ATTACK)]).sum()) for x in outputs]
                        v['transitions'][input_kind(choices[0])+' -> '+input_kind(choices[1])]+=1
                if dones[step,lane]:
                    terminal=report['training_games'][len(completed)]
                    result=match.finish(terminal);completed.append(dict(result,lane=lane,segment=row['segment'],conditions=match.conditions))
                    del active[key]
        global_sample+=len(obs)*2
        atomic_json(out/'status.json',dict(status='AUDITING_RECORDED_CONTEXT',pid=os.getpid(),shards=number+1,total=len(receipts),complete_games=len(completed)))
    if len(completed)!=len(report['training_games']):raise ValueError('Complete episode coverage differs from ledger')
    partial=[m.finish() for m in active.values()]
    if sum(m['native_frames'] for m in completed+partial)!=sum(report['native_frames']):raise ValueError('Actual native frame accounting differs')
    totals=Counter();native_actions=defaultdict(Counter);conditions=defaultdict(lambda:dict(n=0,changed=0,attack_mass=np.zeros(2),transitions=Counter()))
    for match in completed:
        totals.update(match['counts'])
        for action,v in match['native_root_actions'].items():native_actions[action].update(v)
        for group,v in match.pop('conditions').items():
            target=conditions[group];target['n']+=v['n'];target['changed']+=v['changed'];target['attack_mass']+=v['attack_mass'];target['transitions'].update(v['transitions'])
    result=dict(status='PASS_RECORDED_CONTEXT_AUDIT',complete_games=len(completed),partial_games=len(partial),
        total_decision_lane_samples=global_sample,counts=dict(totals),native_root_actions=dict(native_actions),
        conditional={g:dict(n=v['n'],changed_fraction=v['changed']/v['n'],attack_probability=(v['attack_mass']/v['n']).tolist(),
            kind_transitions=dict(v['transitions'])) for g,v in conditions.items()},
        history_ablation=[dict(n=h['n'],changed_fraction=h['changed']/h['n'],mean_kl=h['kl_sum']/h['n']) for h in history],
        games=completed,partial=partial,model_parameter_hashes=hashes,
        sources=dict(run=str(run),run_report_sha256=sha256(run/'report.json'),tool_sha256=sha256(__file__)),
        policy_updates=0,sealed_test_used=False,
        caveats=['Training trajectories used changing policies; frozen outputs are conditional comparisons, not executed alternative outcomes.',
            'Decision-state occupancy is not exact native frame occupancy or a FREE legality oracle.',
            'History ablation measures use of existing history, not whether some unobserved field is necessary.',
            'Native attack roots and combos use existing public ledgers; no time-gap rules.'])
    assert hashes==[parameter_hash(m.policy) for m in models]
    atomic_json(out/'report.json',result);print(dict(status=result['status'],complete_games=len(completed),partial_games=len(partial)),flush=True)


if __name__=='__main__':main()
