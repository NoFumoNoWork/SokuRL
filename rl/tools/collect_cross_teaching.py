"""Bounded two-original-godAI demonstration collector; no teacher PPO rows."""
import argparse
import hashlib
import gzip
import json
from pathlib import Path
import pickle
import time
import copy
import os
from contextlib import nullcontext

import numpy as np
from omegaconf import OmegaConf
from train_takeover import game_view
from sokurl_platform.probe_replay_commands import logical
from soku_rl.env.encoding import AGENTS,decode_action
from soku_rl.env.observation.shared_native import SCHEMA,PUBLIC_FEATURES,decode_shared
from soku_rl.policy.god.package import ScriptPackage
from soku_rl.policy.god.command_intents import SourceCommandCompiler
from soku_rl.rl.intent_commands import IntentController
from soku_rl.rl.danger_tokens import DangerBuilder,DangerLayout
from soku_rl.rl.cross_teaching import OriginalGodPolicy,step_native_commands,executed_command_label,consumption_mismatch

ROOT=Path(__file__).resolve().parents[2]


def state(native,segment):
    p=native.players[0]
    return dict(frame=int(native.world['frame']),segment=segment,facing=int(p['dir']),
        action=int(p['act']),hitstop=int(p['hitstop']),frame_flags=int(p['fflags']))


def collect_episode(config,out,*,frames,seed,package,on_label=None,layout=None,on_decision=None,session=None,source_intents=False,on_native_frame=None):
    """Original source selfplay; labels arrive after an8F verification delay.

    on_label runs while the native game is paused after step acknowledgement.
    It may update an external student's Actor, but cannot supply game actions.
    """
    out=Path(out).resolve();layout=layout or DangerLayout(64)
    if out.exists() or not out.is_relative_to(ROOT/'rl/runs') or not 16<=frames<=7200:raise ValueError('new bounded project-local teacher run required')
    out.mkdir(parents=True)
    cfg=copy.deepcopy(config)
    cfg['runtime']['command']=[str(ROOT/'.venv/python.exe'),'-B',str(ROOT/'rl/tools/rollout_worker.py')]
    cfg['runtime']['fresh_reset']=True
    cfg['algorithm']['opponents'][0].update(name='pressure',policy=dict(kind='rule',name='pressure',rules=cfg['rules']))
    compiler=SourceCommandCompiler(package);records=[];states=[[],[]]
    labels=[];valid_obs=[];valid_actions=[]
    report=dict(status='RUNNING',purpose='BOUNDED_SELFPLAY_PIPELINE_NOT_STRENGTH_EVALUATION',
        package_fingerprint=package.fingerprint,frames=0,teacher_owns_both_sides=True,ppo_samples=0,labels=[],
        observation_schema='danger_patch_tokens_v1',special_slots=layout.special_slots,proposal_consumption_mismatches=0)
    report.update(seed=seed,danger=layout.config.__dict__,motion_sample_frames=4,
        conditions=dict(episode=cfg['episode'],cards_disabled=cfg['runtime']['cards_disabled'],
                        fixed_weather=cfg['runtime']['fixed_weather']),
        effective_config_sha256=hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest(),
        label_callbacks=0,label_callback_seconds=0.,complete_episode=False,
        own_input_history_validation='8F submitted/consumed equality required; mismatch masks label',
        teacher_control='two independent GodActor full original Lua main/calculation coroutines; not game-native AI DLL')
    report['seconds']={name:0. for name in ('observation','teacher_query','native_worker_step','label_matching','incremental_bc_callback')}
    report['object_capacity']=[dict(maximum=0,over32=0,over48=0,over64=0) for _ in (0,1)]
    report['compact']=dict(frames=0,hash_computed=0,payload_bytes=0,overflow_frames=0)
    began=time.perf_counter()
    try:
        with (game_view(cfg,out,'selfplay',seed) if session is None else nullcontext(session)) as (raw,interface,backend):
            if raw.num_envs!=1:raise ValueError('teacher selfplay requires exactly one game instance')
            raw.seed(seed)
            raw.reset();learning=raw.env
            builders=[DangerBuilder(layout) for _ in (0,1)]
            shadow=[IntentController(compiler) for _ in (0,1)] if source_intents else None
            observations=raw.observations[0]
            current=[decode_shared(observations[a],schema=SCHEMA) for a in AGENTS]
            characters=[int(n.players[0]['char']) for n in current]
            if any(c not in (0,1) for c in characters):raise ValueError('Reimu/Marisa or their mirror match required')
            actors=[OriginalGodPolicy(package,('00_reimu_main.ai','01_marisa_main.ai')[c]).spawn(seed+seat) for seat,c in enumerate(characters)]
            if source_intents:
                from soku_rl.policy.god.executed_intents import RecordedGodActor
                from soku_rl.policy.god.shared_native import SharedNativeAPI
                for seat,actor in enumerate(actors):
                    actor.actor=RecordedGodActor(actor.actor.policy,seed+seat,api_type=SharedNativeAPI)
            report['characters']=characters
            report['actor_identities']=[dict(seat=s,character=c,seed=seed+s,
                script=actors[s].actor.policy.script,fingerprint=actors[s].actor.policy.fingerprint) for s,c in enumerate(characters)]
            if on_native_frame is not None:on_native_frame(None,observations,current)
            for f in range(frames):
                if any(n.world['stage_number']!=0 or n.world['bgm_number']!=0 for n in current):raise RuntimeError('neutral stage/music contract changed')
                segment=raw.reset_infos[0]['segment']
                before=[];features=[]
                observed_at=time.perf_counter()
                for seat,n in enumerate(current):
                    count=int(n.players[0]['obj_n']);capacity=report['object_capacity'][seat]
                    capacity['maximum']=max(capacity['maximum'],count)
                    for limit in (32,48,64):capacity[f'over{limit}']+=int(count>limit)
                    before.append(state(n,segment));states[seat].append(before[-1])
                    # Match the deployed student's 4F motion-estimator cadence.
                    features.append(builders[seat].build(observations[AGENTS[seat]][:PUBLIC_FEATURES],n,
                        segment=segment,control=shadow[seat].context() if shadow else (0,0,0,0)) if f%4==0 else None)
                report['seconds']['observation']+=time.perf_counter()-observed_at
                if f%4==0 and on_decision is not None:
                    for seat in (0,1):
                        on_decision(dict(frame=f,seat=seat,character=characters[seat]),features[seat])
                queried_at=time.perf_counter()
                proposed=[actor.act(observations[a]).command for actor,a in zip(actors,AGENTS)]
                source_entries=([actor.actor.intents(tuple(decode_action(p).inputs))
                    for actor,p in zip(actors,proposed)] if source_intents else None)
                if shadow:
                    for seat,entries in enumerate(source_entries):
                        for entry in entries:
                            if entry['choice'] is not None:shadow[seat].select(entry['choice'],before[seat])
                            elif entry['helper'].startswith('lvr') or entry['helper'] in ('command','key_event','key_event2','key_on','key_off','key_reset','key_resetEX'):
                                shadow[seat].reset()
                        shadow[seat].tick(before[seat]) # reference executor only; returned keys are DISCARDED
                report['seconds']['teacher_query']+=time.perf_counter()-queried_at
                stepped_at=time.perf_counter()
                result=step_native_commands(learning,{0:dict(zip(AGENTS,proposed))})
                report['seconds']['native_worker_step']+=time.perf_counter()-stepped_at
                observations=result[0][0];info=result[4][0][AGENTS[0]]
                events=info['native_combat_events']
                if 'compact' in info:
                    compact=info['compact'];summary=report['compact']
                    summary['frames']+=1;summary['hash_computed']+=int(compact['hash_valid'])
                    summary['payload_bytes']+=compact['payload_bytes']
                    summary['overflow_frames']+=int(any(compact['overflow']))
                samples={e['attacker_seat']:tuple(logical(e['native_inputs_before'])) for e in events if e['kind']=='NATIVE_INPUT_SAMPLE'}
                if set(samples)!={0,1}:raise RuntimeError('missing native consumed teacher input')
                agrees=[tuple(decode_action(p).inputs)==samples[s] for s,p in enumerate(proposed)]
                report['proposal_consumption_mismatches']+=sum(not x for x in agrees)
                records.append(dict(frame=f,states=before,observations=features,proposed=proposed,consumed=[samples[s] for s in (0,1)],
                    proposal_consumed=agrees,events=events,actor_source='teacher',student_executor_context='fresh virtual executor; unproven CONTINUE excluded'))
                if source_intents:
                    records[-1].update(source_intents=source_entries,
                        source_evidence_version='helper_call_effect_v2',
                        passive_events=[list(actor.actor.passive_events) for actor in actors],
                        active_plan_ids=[actor.actor.active_plan_ids(tuple(decode_action(p).inputs)) for actor,p in zip(actors,proposed)],
                        helper_active=[actor.actor.active_choice(tuple(decode_action(p).inputs)) is not None
                                       for actor,p in zip(actors,proposed)],
                        helper_unknown=[bool(actor.actor.stack) and actor.actor.active_choice(tuple(decode_action(p).inputs)) is None
                                        for actor,p in zip(actors,proposed)])
                if f%4==0 and os.environ.get('SOKURL_COMPACT_VERIFY')=='1':
                    records[-1]['coverage_geometry']=[dict(origin=(n.players[0]['x'],n.players[0]['y']),
                        facing=n.players[0]['dir'],objects=[dict(address=o['address'],action=o['act'],
                            age=o['frame'],boxes=o['attackarea']) for o in n.players[1]['objects']]) for n in current]
                current=[decode_shared(observations[a],schema=SCHEMA) for a in AGENTS]
                if on_native_frame is not None:on_native_frame(records[-1],observations,current)
                if shadow:
                    for seat in (0,1):shadow[seat].observe(events,seat,state(current[seat],segment))
                report['frames']=f+1
                start=f-(3 if source_intents else 7)
                if start>=0 and start%4==0:
                    window=records[start:f+1]
                    for seat in (0,1):
                        final=state(current[seat],segment)
                        matched_at=time.perf_counter()
                        if source_intents:
                            from soku_rl.rl.delayed_commands import source_window_label
                            label=source_window_label(window,seat,final)
                            label['source_contract']='strict_source_no_fallback_v2'
                            label['input_consumption_verified']=all(r['proposal_consumed'][seat] for r in window)
                        else:
                            label=executed_command_label(compiler,states[seat][start:f+1]+[final],
                                [r['consumed'][seat] for r in window],[r['events'] for r in window],seat=seat)
                        report['seconds']['label_matching']+=time.perf_counter()-matched_at
                        mismatch=None if source_intents else consumption_mismatch(records,start,seat)
                        if mismatch:label.update(valid=False,action=None,reason=mismatch)
                        label.update(frame=start,available_frame=final['frame'],seat=seat,character=characters[seat])
                        label['attack_input_frames']=sum(any(r['consumed'][seat][2:5]) for r in window)
                        label['native_accepted_actions']=[dict(frame=e['frame'],action=e['action_after'])
                            for r in window for e in r['events'] if e['kind']=='ACTION_TRANSITION'
                            and e['attacker_seat']==seat and e['accepted']]
                        labels.append(label)
                        if label['valid']:
                            valid_obs.append(window[0]['observations'][seat]);valid_actions.append(label['action'])
                        if on_label is not None:
                            callback_start=time.perf_counter()
                            on_label(label,window[0]['observations'][seat])
                            report['label_callback_seconds']+=time.perf_counter()-callback_start
                            report['label_callbacks']+=1
                if any(result[2][0].values()) or any(result[3][0].values()):
                    report.update(complete_episode=True,terminal_info=dict(
                        terminated=any(result[2][0].values()),truncated=any(result[3][0].values()),
                        hp=[int(n.players[0]['hp']) for n in current],frame=f+1))
                    break
            for seat in (0,1):states[seat].append(state(current[seat],raw.reset_infos[0]['segment']))
        report.update(status='PASS_SELFPLAY_COLLECTION_NOT_FULL_LABEL_COVERAGE',labels=labels,valid_labels=len(valid_actions),
            candidate_labels=len(labels),wall_seconds=time.perf_counter()-began,
            limits=['Fresh-virtual-executor labels only; not a complete CONTINUE/hold mapper.',
                    'Single bounded game prefix is not a train/validation split or independent game evaluation.'])
        report['seconds']['incremental_bc_callback']=report['label_callback_seconds']
        if source_intents:
            report.update(label_contract='source_intent_delay_4f_v1',teacher_lead_frames=4,
                executor_context='read-only public executor tracking past observed helper calls; NEVER game input',
                limits=['Source intention, submission and native acceptance are separate facts.',
                        'Multiple starts in one4Fwindow and unknown helpers are masked.'])
        np.savez_compressed(out/'demonstrations.npz',observations=np.asarray(valid_obs,np.float32).reshape(-1,layout.width),actions=np.asarray(valid_actions,np.int64))
        report['data_sha256']=hashlib.sha256((out/'demonstrations.npz').read_bytes()).hexdigest()
        return report
    except BaseException as e:report.update(status='FAIL',error=repr(e));raise
    finally:
        with gzip.open(out/'frames.pkl.gz','wb') as f:pickle.dump(records,f,protocol=5)
        (out/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--config',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path);parser.add_argument('--frames',type=int,default=1024)
    parser.add_argument('--seed',type=int,default=73921);args=parser.parse_args()
    cfg=OmegaConf.to_container(OmegaConf.load(args.config),resolve=True)
    teacher=cfg['rl']['kickstarting']['teacher']
    package=ScriptPackage(ROOT/teacher['package'],ROOT/teacher['api_source'])
    collect_episode(cfg,args.output,frames=args.frames,seed=args.seed,package=package)


if __name__=='__main__':main()
