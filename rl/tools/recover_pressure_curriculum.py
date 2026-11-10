"""Explicit saved-cycle recovery; completed games are never rolled back.

Only a failed, source-verified pressure run is accepted. The saved policy, Adam
and counters must identify one complete reported rollout. Later completed games
remain charged to the budget, while lost updates and unfinished games are stated.
"""
import argparse
import json
import os
from pathlib import Path
import time
import traceback
import numpy as np
import psutil
import torch
from stable_baselines3.common.callbacks import CallbackList
from stable_baselines3.common.logger import configure
import train_pressure_curriculum as original
from train_pressure_curriculum import (read, sha256, ROOT, MODEL_SHA, CHECKPOINT,
    BRIDGE_SHA, FactualHistoryPPO, parameter_hash, save_verified, atomic_json,
    pin_sources, package, ENVIRONMENT, native_view, FactualHistoryView, zero_state,
    HoldBackPolicy, ResponseCallback, DecisionCount, AuditCallback,
    ActualRecurrentHistory, NumericAudit)
from soku_rl.rl.pressure_signed import attach_signed_pressure


def verify_failed(parent):
    report = read(parent/'report.json')
    if report['status'] != 'BLOCKED' or report['target'] != 250:
        raise ValueError('Expected failed bounded pressure stage')
    if psutil.pid_exists(report['pid']):
        process = psutil.Process(report['pid'])
        if abs(process.create_time()-report['process_created']) < .1:
            raise RuntimeError('Failed stage is still alive')
    for name, digest in read(parent/'identity.json')['files'].items():
        if sha256(ROOT/name) != digest or sha256(parent/'code'/name) != digest:
            raise RuntimeError('Parent fixed-source identity differs: '+name)
    if sha256(CHECKPOINT) != MODEL_SHA:
        raise RuntimeError('Protected model differs')
    episodes = [json.loads(line) for line in (parent/'phase-0/student-episodes.jsonl').read_text().splitlines()]
    pilot = read(Path(report['parent'])/'report.json')
    actual = pilot['total_training_games'] + len(episodes)
    counts = [pilot['lane_games'][seat]+sum(row['learner_seat']==seat for row in episodes) for seat in (0,1)]
    if actual != report['total_training_games'] or counts != report['lane_games']:
        raise RuntimeError('Terminal receipts and report budget differ')
    source = parent/'phase-0/latest.zip'
    model = FactualHistoryPPO.load(source, device='cpu')
    candidates = [(index,row) for index,row in enumerate(report['cycles'])
        if row['full_rollout'] and row['parameter_hash']==parameter_hash(model.policy)
        and row['transitions']==model.num_timesteps and row['updates']==model._n_updates]
    if len(candidates) != 1:
        raise RuntimeError('Saved policy/counters do not identify a unique full rollout')
    index,row = candidates[0]
    adam = model.policy.optimizer.state_dict()
    if not adam['state'] or any(not torch.isfinite(value).all() for state in adam['state'].values()
            for value in state.values() if torch.is_tensor(value)):
        raise RuntimeError('Missing or nonfinite saved Adam')
    if model.gamma != 1 or model.action_space.n != 63 or model.observation_space.shape != (1547,):
        raise RuntimeError('Policy contract differs')
    receipt = dict(parent=str(parent), parent_report_sha256=sha256(parent/'report.json'),
        checkpoint=str(source), checkpoint_sha256=sha256(source), saved_cycle=index+1,
        saved_cycle_games=row['games'], actual_completed_games=actual, lane_games=counts,
        saved_transitions=model.num_timesteps, saved_updates=model._n_updates,
        lost_update_epochs=report['cycles'][-1]['updates']-model._n_updates,
        lost_rollout_cycles=len(report['cycles'])-index-1,
        unfinished_matches_discarded=2, saved_parameter_hash=parameter_hash(model.policy),
        recovery='Saved Adam and policy restored; fresh matches/zero LSTM/new on-policy buffers; no claim of exact last-update recovery')
    return report, model, receipt


def run(args):
    torch.set_num_threads(1)
    parent, model, receipt = verify_failed(args.failed.resolve())
    out = args.output.resolve()
    if args.verify_only:
        print(json.dumps(receipt,indent=2)); return
    cfg = original.prepare(out)
    # Independent roundtrip proves saved Adam survives deserialization/reserialization.
    model = save_verified(model,out/'recovery-source.zip')
    atomic_json(out/'recovery.json',receipt)
    report = dict(status='PREPARING',pid=os.getpid(),process_created=psutil.Process().create_time(),
        started=time.time(),target=250,coefficient=parent['coefficient'],seed=parent['seed'],
        total_training_games=receipt['actual_completed_games'],lane_games=receipt['lane_games'],
        prior_games_count=receipt['actual_completed_games'],recovery=receipt,
        settings=parent['settings'],games=[],cycles=[],milestones={},completed_phases=[])
    report_path=out/'report.json'; atomic_json(report_path,report)
    # Explicit adapter for both course rewards and frozen diagnostics, in this process only.
    original.attach_pressure=attach_signed_pressure
    pins=pin_sources(out)
    scripts=package(ENVIRONMENT)
    current=out/'recovery-source.zip'
    try:
        for phase in range(2):
            remaining=250-report['total_training_games']
            if remaining<=0: break
            lanes=2 if phase==0 and remaining>=2 else 1
            quota=remaining-1 if lanes==2 else remaining
            folder=out/f'phase-{phase}'; folder.mkdir()
            prior=report['total_training_games']; counts=list(report['lane_games'])
            with native_view(cfg,folder,'student',report['seed']+phase,lanes,scripts) as (raw,base,backend):
                raw.opponents=[HoldBackPolicy()]
                reset_original=raw._reset_slots
                # Skip the two abandoned in-flight match seeds rather than replay them.
                next_games=[n+1 for n in counts] if phase==0 else list(counts)
                tail_seat=int(np.argmin(next_games))
                if lanes==1: raw.player=tail_seat
                def reset(seeds):
                    scheduled={}
                    for lane in seeds:
                        index=lane if lanes==2 else tail_seat
                        scheduled[lane]=int(np.random.SeedSequence([report['seed'],index,next_games[index]]).generate_state(1)[0])
                        next_games[index]+=1
                    return reset_original(scheduled)
                raw._reset_slots=reset
                view=FactualHistoryView(base); attach_signed_pressure(base,report['coefficient'])
                model=FactualHistoryPPO.load(current,env=view,device='cpu',force_reset=True)
                zero_state(model,lanes)
                torch.manual_seed(report['seed']+prior); np.random.seed(report['seed']+prior)
                model.set_logger(configure(str(folder/'scalars'),['csv']))
                response=ResponseCallback(base,narrow_stun=True,apply_response_filter=False)
                actions,audit=DecisionCount(response),AuditCallback(folder,limit=quota)
                history,numeric=ActualRecurrentHistory(),NumericAudit(folder)
                callbacks=CallbackList([history,response,actions,audit,numeric])
                report.update(status='TRAINING',runtime_identity=backend.identity,phase=phase)
                atomic_json(report_path,report)
                while len(audit.episodes)<quota:
                    if len(report['cycles'])>=3000 or (out/'STOP').exists():
                        raise RuntimeError('Bounded stop requested')
                    before=parameter_hash(model.policy); updates=model._n_updates
                    head=model.policy.action_net.weight.detach().clone(); started=time.perf_counter()
                    model.learn(model.n_steps*lanes,callback=callbacks,reset_num_timesteps=False)
                    full=model.rollout_buffer.full; after=parameter_hash(model.policy)
                    delta=float((model.policy.action_net.weight.detach()-head).norm())
                    if full:
                        if before==after or delta==0 or model._n_updates<=updates: raise RuntimeError('No Actor update')
                        history.refresh(model)
                    elif before!=after or model._n_updates!=updates: raise RuntimeError('Partial buffer updated')
                    report['total_training_games']=prior+len(audit.episodes)
                    report['lane_games']=[counts[i]+sum(r['learner_seat']==i for r in audit.episodes) for i in (0,1)]
                    if report['total_training_games']>250: raise RuntimeError('Budget exceeded')
                    report['cycles'].append(dict(full_rollout=full,seconds=time.perf_counter()-started,
                        games=report['total_training_games'],transitions=model.num_timesteps,updates=model._n_updates,
                        parameter_hash=after,actor_head_delta_l2=delta,numerics=numeric.records[-1] if full else None,
                        scalars={k:float(v) for k,v in model.logger.name_to_value.items() if isinstance(v,(int,float,np.number))}))
                    report['games']=[*report['completed_phases'],*audit.episodes]
                    report['actions']=dict(actions.actions); model.logger.dump(model.num_timesteps)
                    # Save every completed update with a joint receipt; no future rollback ambiguity.
                    model.save(folder/'latest.zip')
                    atomic_json(folder/'latest-receipt.json',dict(sha256=sha256(folder/'latest.zip'),cycle=report['cycles'][-1]))
                    atomic_json(report_path,report)
                    print('RECOVERED_PPO',report['total_training_games'],len(report['cycles']),flush=True)
                report['completed_phases']=report['games']
                current=folder/'final.zip'; model=save_verified(model,current)
            if sha256(out/'game/modules/SokuRLBridge/SokuRLBridge.dll')!=BRIDGE_SHA:
                raise RuntimeError('DLL restoration differs')
        if report['total_training_games']!=250: raise RuntimeError('Incomplete quota')
        model=save_verified(model,out/'final.zip')
        report.update(status='EVALUATING',final_sha256=sha256(out/'final.zip'),added_training_games=250-receipt['actual_completed_games'])
        atomic_json(report_path,report)
        reference=FactualHistoryPPO.load(CHECKPOINT,device='cpu')
        report['reference_transfer']=original.evaluate(reference,cfg,out/'reference-transfer',scripts,['crouch','god'])
        report['evaluation']=original.evaluate(model,cfg,out/'after',scripts,['standing','crouch','god'])
        report['evaluation_summary']={kind:original.summary([r for r in report['evaluation'] if r['defender']==kind]) for kind in ('standing','crouch','god')}
        if sha256(CHECKPOINT)!=MODEL_SHA or any(sha256(ROOT/path)!=digest for path,digest in pins.items()):
            raise RuntimeError('Protected model or fixed source changed')
        report.update(status='PASS',finished=time.time())
    except BaseException:
        report.update(status='BLOCKED',error=traceback.format_exc(),finished=time.time()); raise
    finally: atomic_json(report_path,report)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--failed',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--verify-only',action='store_true')
    run(parser.parse_args())
