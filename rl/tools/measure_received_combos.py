"""No-learning incoming-combo sample using existing combat event contracts."""
import argparse
import hashlib
import json
import time
from collections import Counter
from pathlib import Path
import numpy as np
import torch
from omegaconf import OmegaConf
from train_takeover import game_view
from game_runtime.identity import fingerprints
from soku_rl.policy.god.package import ScriptPackage
from soku_rl.rl.action63 import Action63View
from soku_rl.rl.command_supervision import StudentTeacherPPO
from soku_rl.rl.cross_teaching import OriginalGodPolicy,TeacherInputAdapter
from soku_rl.rl.ppo import parameter_hash

ROOT=Path(__file__).resolve().parents[2]


def summarize(events,episodes):
    combos={};chip=0;other=0;hit_damage=0
    ordinal_damage=Counter()
    for r in events:
        e=r['event'];damage=e['hp_before']-e['hp_after']
        if damage<=0:continue
        if e['hit_or_block']=='BLOCK':chip+=damage;continue
        if e['kind']!='HIT_RESOLUTION' or e['hit_or_block']!='HIT':other+=damage;continue
        hit_damage+=damage
        index=e.get('independent_attack_index')
        ordinal='UNKNOWN' if index is None else str(index) if index<=2 else '3+'
        ordinal_damage[ordinal]+=damage
        identifier=e.get('native_combo_id')
        if not identifier:raise RuntimeError('Existing native combo identity missing; cannot guess grouping')
        key=(r['lane'],r['episode'],identifier)
        c=combos.setdefault(key,dict(lane=r['lane'],episode=r['episode'],combo=identifier,
            first_frame=e['frame'],last_frame=e['frame'],damage=0,hits=0,max_native_count=0,
            roots=set(),unknown_roots=0,actions=set()))
        c['damage']+=damage;c['hits']+=1;c['last_frame']=e['frame']
        c['max_native_count']=max(c['max_native_count'],e['combo_count_after'])
        root=e.get('independent_action_instance')
        if root is None:c['unknown_roots']+=1
        else:c['roots'].add(root)
        c['actions'].add(e['source_action'])
    hit_bins=Counter();hit_bin_damage=Counter();root_bins=Counter();root_bin_damage=Counter()
    rows=[]
    for c in combos.values():
        # Hit count is the native counter, not number of action/button decisions.
        h=c['max_native_count'];hb='1' if h==1 else '2' if h==2 else '3-4' if h<=4 else '5+'
        hit_bins[hb]+=1;hit_bin_damage[hb]+=c['damage']
        n=len(c['roots']);rb='UNKNOWN' if c['unknown_roots'] else str(n) if n<=2 else '3+'
        root_bins[rb]+=1;root_bin_damage[rb]+=c['damage']
        c['confirmed_action_count_lower_bound']=n;c['roots']=sorted(c['roots']);c['actions']=sorted(c['actions']);rows.append(c)
    taken=sum(e['damage_taken'] for e in episodes)
    return dict(episodes=len(episodes),total_damage_taken=taken,hit_damage=hit_damage,chip_damage=chip,
        other_damage=other,damage_reconciled=taken==hit_damage+chip+other,
        hit_count_bins=dict(hit_bins),hit_count_damage=dict(hit_bin_damage),
        independent_action_bins=dict(root_bins),independent_action_damage=dict(root_bin_damage),
        damage_by_attack_ordinal=dict(ordinal_damage),
        combos=rows,limits=['Fresh bounded evaluation, not a reconstruction of historical149 games.',
            '40percent short-goal termination can truncate final combos.',
            'Unknown action lineage is not replaced by hit count or timing heuristics.'])


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();out=args.output.resolve()
    if out.exists() or not out.is_relative_to(ROOT/'rl/runs'):raise ValueError('Fresh local output required')
    out.mkdir(parents=True);cfg=OmegaConf.to_container(OmegaConf.load(args.config),resolve=True)
    cfg['runtime']['command']=[str(ROOT/'.venv/python.exe'),'-B',str(ROOT/'rl/tools/rollout_worker.py')]
    cfg['runtime']['fresh_reset']=True
    spec=cfg['rl']['kickstarting']['teacher'];package=ScriptPackage(ROOT/spec['package'],ROOT/spec['api_source'])
    cfg['algorithm']['opponents']=[dict(name='original-god',probability=1.,setup=dict(character=0,palette=0,deck=0),
        policy=dict(kind='rule',name='pressure',rules=cfg['rules']))]
    report=dict(status='RUNNING',source=fingerprints(),checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        training_updates=0,target_games=8,episodes=[])
    torch.set_num_threads(1);events=[];started=time.perf_counter()
    try:
        with game_view(cfg,out,'evaluation',20261024,num_envs=2) as (raw,interface,backend):
            raw.player='balanced';raw.opponents=[OriginalGodPolicy(package,'00_reimu_main.ai')]
            raw.env=TeacherInputAdapter(raw.env);view=Action63View(raw,interface,package)
            model=StudentTeacherPPO.load(args.checkpoint,env=view,device='cpu',force_reset=True)
            model.set_random_seed(20261024);before=parameter_hash(model.policy);obs=view.reset()
            episode=[1,1];counts=[0,0]
            with (out/'contacts.jsonl').open('w',encoding='utf-8') as stream:
                for _ in range(16000):
                    action,_=model.predict(obs,deterministic=False);obs,_,dones,infos=view.step(action)
                    for lane,info in enumerate(infos):
                        if counts[lane]>=4:continue
                        seat=info['learner_seat']
                        for frame in info['decision_frame_infos']:
                            for e in frame['native_combat_events']:
                                if e['kind'] not in ('HIT_RESOLUTION','BLOCK_HIGH_RESOLUTION','BLOCK_LOW_RESOLUTION'):continue
                                if e['defender_seat']!=seat:continue
                                row=dict(lane=lane,episode=episode[lane],learner_seat=seat,event=e)
                                events.append(row);stream.write(json.dumps(row)+'\n')
                        if dones[lane]:
                            report['episodes'].append(dict(lane=lane,episode=episode[lane],learner_seat=seat,
                                frames=info['episode']['l'],damage_taken=info['combat_reward_summary']['damage_taken'],
                                damage_dealt=info['combat_reward_summary']['damage_dealt'],outcome=info['outcome']))
                            counts[lane]+=1;episode[lane]+=1
                    if counts==[4,4]:break
                else:raise RuntimeError('Finite sample budget exhausted')
            if parameter_hash(model.policy)!=before:raise RuntimeError('Evaluation changed model parameters')
            report['episode_records']=report['episodes']
            report.update(summarize(events,report['episodes']),parameters_unchanged=True,status='PASS')
            if not report['damage_reconciled']:raise RuntimeError('Incoming damage coverage mismatch')
    except BaseException as error:report.update(status='FAIL',error=repr(error));raise
    finally:
        report['seconds']=time.perf_counter()-started
        (out/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')


if __name__=='__main__':main()
