"""Bounded recorded Combo BC -> student PPO with recorded guard anchoring.

No new native observations, rewards, teacher takeover, macro chain or network.
An explicit parent gate serializes this job behind the existing corrected BC.
"""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
import torch
from omegaconf import OmegaConf
from stable_baselines3.common.callbacks import CallbackList
from stable_baselines3.common.logger import configure

from train_event_choice import admit,check_sources
from event_bc import identity,private_game,package
from finetune_event_choice import initialize_ppo,native_view,evaluate
from train_action63 import AuditCallback
from soku_rl.rl.combat_branch_bc import (SCHEMA,GROUPS,BranchBC,ActualRecurrentHistory,
    branch_episode,label_branch,guard_block_frames)
from soku_rl.rl.event_feature_store import game_episodes
from soku_rl.rl.event_choice import ChoiceMetrics
from soku_rl.rl.event_choice_checkpoint import save_recovery,read_recovery
from soku_rl.rl.recurrent_action63 import Action63RecurrentPPO,causal_actor_distribution,CONTRACT
from soku_rl.rl.frame_decisions import NativeDurationCallback
from soku_rl.rl.ppo import parameter_hash
from soku_rl.rl.settlement_labels import read_json,sha256,check_file
from soku_rl.rl.source_stream import atomic_json
from soku_rl.rl.guard_resume import resume_completed_ppo,remaining_quota
from soku_rl.rl.policy_context_log import PolicyContextLog
from soku_rl.rl.reference_retention import KeyReference,retain_nodes,schedule
from soku_rl.rl.recurrent_action63 import SequenceActorBC

ROOT=Path(__file__).resolve().parents[2]
FEATURES=ROOT/'rl/runs/native-features720-isolated-20261027'
DATASET=ROOT/'rl/runs/settlement-labels720-20261027/dataset.json'
ENVIRONMENT=ROOT/'rl/runs/event-bc-features-final-20261026/effective.yaml'
TEMPLATE=ROOT/'rl/runs/event-bc-features-final-20261026/game'


class Data:
    def __init__(self):
        _,self.entries,self.cases=admit(FEATURES,DATASET)
        self.train=sorted(g for g,e in self.entries.items() if e['split']=='train')
        self.validation=sorted(g for g,e in self.entries.items() if e['split']=='validation')

    def shard(self,game):
        entry=self.entries[game];path=DATASET.parent/entry['labels']
        check_file(path,entry['labels_sha256']);return read_json(path)

    def episodes(self,game):
        shard=self.shard(game)
        for original in game_episodes(FEATURES,self.cases[game],DATASET.parent,self.entries[game]):
            yield branch_episode(original,shard)

    def inventory(self):
        counts=Counter()
        for game in self.train+self.validation:
            shard=self.shard(game);blocks=guard_block_frames(shard)
            for label in shard['labels']:
                counts[self.entries[game]['split']+':'+label_branch(label,shard,blocks)]+=1
        if sum(counts['train:'+g] for g in GROUPS)!=180957:
            raise RuntimeError('Original train command labels lost or duplicated')
        if sum(counts['validation:'+g] for g in GROUPS)!=23849:
            raise RuntimeError('Original validation command labels lost or duplicated')
        if not all(counts['train:'+g]>0 for g in GROUPS):
            raise RuntimeError('Required actual training branch is empty')
        return dict(counts)


def freeze(out):
    result=identity()
    result['files']={k.replace('\\','/'):v for k,v in result['files'].items()}
    for name in ('rl/tools/train_hit_guard.py','rl/src/soku_rl/rl/combat_branch_bc.py',
                 'rl/src/soku_rl/rl/guard_resume.py',
                 'rl/src/soku_rl/rl/policy_context_log.py',
                 'rl/src/soku_rl/rl/reference_retention.py','rl/src/soku_rl/rl/decision_retrieval.py',
                 'rl/tools/finetune_event_choice.py','rl/src/soku_rl/rl/recurrent_action63.py',
                 'rl/tests/test_combat_branch_bc.py'):
        result['files'][name]=sha256(ROOT/name)
    for name,digest in result['files'].items():
        target=out/'code'/name;target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(ROOT/name,target);check_file(target,digest)
    atomic_json(out/'identity.json',result)
    return result


def score(model,data,games):
    metric=ChoiceMetrics();model.policy.set_training_mode(False)
    with torch.no_grad():
        for game in games:
            for ep in data.episodes(game):
                state=tuple(torch.zeros(1,1,256,device=model.device) for _ in range(2));outputs=[]
                for at in range(0,len(ep['obs']),512):
                    x=torch.as_tensor(ep['obs'][at:at+512],device=model.device)
                    starts=torch.zeros(len(x),device=model.device);starts[0]=int(at==0)
                    distribution,state=causal_actor_distribution(model.policy,x,state,starts)
                    outputs.append(distribution.distribution.logits.cpu().numpy())
                metric.add(dict(ep,objective_groups=ep['branch_groups']),np.concatenate(outputs))
    return metric.result()


def macro_nll(metric):
    return float(np.mean([metric['groups'][g]['nll'] for g in GROUPS if g in metric['groups']]))


def bc_stage(args,out):
    data=Data();inventory=data.inventory();identity_record=freeze(out)
    atomic_json(out/'inventory.json',inventory)
    if not args.smoke and not torch.cuda.is_available():raise RuntimeError('CUDA required, no fallback')
    model=Action63RecurrentPPO.load(args.checkpoint,device='cpu' if args.smoke else 'cuda')
    initial=parameter_hash(model.policy);original={k:v.detach().cpu().clone() for k,v in model.policy.state_dict().items()}
    updater=BranchBC(model);model.save(out/'initial.zip')
    train=data.train[:1] if args.smoke else data.train
    validation=data.validation[:1] if args.smoke else data.validation
    config=dict(schema=SCHEMA,contract=CONTRACT,feature_report_sha256=sha256(FEATURES/'report.json'),
        labels_dataset_sha256=sha256(DATASET),initial_parameter_hash=initial,
        training_games=train,validation_games=validation,epochs=1,sequence_length=256,
        learning_rate=.001,bc_coefficient=1,device=str(model.device),seed=args.seed,smoke=args.smoke,
        coefficients=updater.coefficients,steps='separate normalized stratum SGD steps, not one simultaneous gradient',
        guard='Parent native BLOCK frame<=decision onset; no future contact as input',
        combo='Native hit membership, original decision chronology, never hit arrival order')
    atomic_json(out/'config.json',config)
    recovered=None
    if args.resume_checkpoint:
        import psutil
        path,state,receipt=read_recovery(args.resume_checkpoint,config)
        if psutil.pid_exists(receipt['source_pid']) and psutil.Process(receipt['source_pid']).create_time()==receipt['source_process_started']:
            raise RuntimeError('Source BC process still alive')
        if state['source_hashes']!=identity_record['files']:
            raise RuntimeError('Recovery source semantics changed')
        model=Action63RecurrentPPO.load(path,device=model.device);updater=BranchBC(model)
        updater.bc.optimizer.load_state_dict(state['optimizer']);updater.bc.updates=state['updates']
        if parameter_hash(model.policy)!=state['policy_hash']:raise RuntimeError('Wrong restored policy')
        torch.set_rng_state(state['torch_rng'])
        if state['cuda_rng'] is not None:torch.cuda.set_rng_state_all(state['cuda_rng'])
        recovered=state
        atomic_json(out/'resumed-from.json',dict(receipt=str(args.resume_checkpoint),
            receipt_sha256=sha256(args.resume_checkpoint),next_game=state['next_game']))
    baseline=score(model,data,validation) if recovered is None else recovered['metrics'][0]['validation']
    best=macro_nll(baseline);best_path='initial.zip';rng=np.random.default_rng(args.seed)
    order=list(map(str,rng.permutation(train)));seen=Counter();loss=Counter();generation=0;started=time.perf_counter()
    metrics=[dict(epoch=0,validation=baseline)]
    start_game=0
    if recovered is not None:
        order=recovered['order'];start_game=recovered['next_game'];generation=receipt['generation']
        seen.update(recovered['branch_counts']);loss.update(recovered['branch_loss'])
        rng.bit_generator.state=recovered['numpy_rng'];metrics=recovered['metrics'];best=recovered['best']
        best_path='best-resumed.zip';source_best=recovered['best_checkpoint']
        shutil.copyfile(source_best['path'],out/best_path);check_file(out/best_path,source_best['sha256'])
    atomic_json(out/'metrics.json',metrics)
    for game_number,game in enumerate(order[start_game:],start_game+1):
        for ep in data.episodes(game):
            for at in range(0,len(ep['obs']),256):
                for group,row in updater.step(ep,at,min(at+256,len(ep['obs']))).items():
                    seen[group]+=row['valid'];loss[group]+=row['nll']*row['valid']
                if args.smoke and updater.bc.updates>=2:break
            if args.smoke and updater.bc.updates>=2:break
        atomic_json(out/'status.json',dict(status='TRAINING_BRANCH_BC',pid=os.getpid(),
            games=game_number,total_games=len(train),updates=updater.bc.updates,labels=dict(seen)))
        if not args.smoke and (game_number%5==0 or game_number==len(order)):
            generation+=1;best_file=(out/best_path).resolve()
            save_recovery(model,updater.bc,out,config,generation,dict(epoch=1,next_game=game_number,order=order,
                online_loss=sum(loss.values()),valid_total=sum(seen.values()),gradient_norms=[],
                epoch_seconds=time.perf_counter()-started,numpy_rng=rng.bit_generator.state,
                metrics=metrics,best=best,best_checkpoint=dict(path=str(best_file),sha256=sha256(best_file)),
                branch_counts=dict(seen),branch_loss=dict(loss),source_hashes=identity_record['files']))
        if args.smoke:break
    if not args.smoke and any(seen[g]!=inventory['train:'+g] for g in GROUPS):
        raise RuntimeError('Full pass did not consume each original target exactly once')
    check_sources(identity_record)
    model.save(out/'epoch-001.zip');final=score(model,data,validation)
    metrics.append(dict(epoch=1,validation=final))
    if macro_nll(final)<best:best=macro_nll(final);best_path='epoch-001.zip'
    for key,value in original.items():
        if key.startswith(('value_net.','lstm_critic.','mlp_extractor.value_net.')) and not torch.equal(value,model.policy.state_dict()[key].cpu()):
            raise RuntimeError('Recorded branch BC changed Critic-exclusive parameters')
    restored=Action63RecurrentPPO.load(out/'epoch-001.zip',device=model.device)
    if parameter_hash(restored.policy)!=parameter_hash(model.policy):raise RuntimeError('BC checkpoint restore mismatch')
    if parameter_hash(model.policy)==initial:raise RuntimeError('BC did not update Actor')
    check_sources(identity_record)
    atomic_json(out/'metrics.json',metrics)
    result=dict(status='PASS_BRANCH_BC_SMOKE' if args.smoke else 'PASS_RECORDED_BRANCH_BC',
        schema=SCHEMA,best_checkpoint=best_path,best_macro_nll=best,metrics=metrics,
        updates=updater.bc.updates,labels=dict(seen),critic_exclusive_unchanged=True,
        checkpoint_restore=True,source_checkpoint_sha256=sha256(args.checkpoint),
        sealed_test_used=False,one_pass_only=True,inventory=inventory)
    atomic_json(out/'report.json',result)
    return out/best_path


def guard_game_update(model,data,game,updater):
    count=0;updates=0
    for ep in data.episodes(game):
        for at in range(0,len(ep['obs']),256):
            rows=updater.step(ep,at,min(at+256,len(ep['obs'])),('guard_anchor',))
            if rows:count+=rows['guard_anchor']['valid'];updates+=1
    return dict(game=game,labels=count,updates=updates)


def ppo_stage(args,out):
    import psutil
    if any((p.info['name'] or '').lower()=='th123.exe' for p in psutil.process_iter(['name'])):
        raise RuntimeError('Existing game ownership unresolved')
    reference=ROOT/'rl/runs/protected-checkpoints/cp_bc_hitguard_20261029_a5396922'
    protected=None;previous=None
    if args.resume_ppo_run:
        protected=read_json(reference/'PROTECTION.json')
        check_file(reference/'model.zip',protected['sha256'])
        previous=read_json(args.resume_ppo_run/'report.json')
        if previous.get('key_retention') is not None:
            raise ValueError('Key retention joint resume is not validated; cannot resume as guard-only')
    data=Data();identity_record=freeze(out)
    cfg=OmegaConf.to_container(OmegaConf.load(ENVIRONMENT),resolve=True)
    cfg['num_envs']=2;cfg['output']=str(out);cfg['episode']['max_frames']=7200
    cfg['runtime']['game_directory']=str(out/'game');cfg['runtime']['fresh_reset']=True
    cfg['runtime']['command']=[str(ROOT/'.venv/python.exe'),'-B',str(ROOT/'rl/tools/rollout_worker.py')]
    if any(cfg['episode']['combat_reward'].get(k) is not None for k in ('damage_goal_win','damage_goal_milestone','damage_goal_second_milestone')):
        raise ValueError('Full native episodes, no damage-goal early termination')
    private_game(TEMPLATE,out/'game');dll=out/'game/modules/SokuRLBridge/SokuRLBridge.dll';dll_hash=sha256(dll)
    os.environ.update(SOKURL_GAME_DIR=str(out/'game'),SOKURL_ANIMATION_PLAYERS_ONLY='1',
        SOKURL_COMPACT_OBSERVATION='0',SOKURL_COMBAT_PROVENANCE_V10='1')
    for k in ('SOKURL_FAST_RESET_PROVIDER','SOKURL_ISOLATED_GAME_ROOT'):os.environ.pop(k,None)
    scripts=package(ENVIRONMENT);source=Action63RecurrentPPO.load(args.checkpoint,device='cpu')
    settings=OmegaConf.to_container(OmegaConf.load(ROOT/'rl/config/action63_lstm256.yaml'),resolve=True)['ppo']
    if args.smoke and not args.resume_ppo_run:settings.update(n_steps=16,batch_size=16,n_epochs=1)
    seeds=[2026102801+i*1009 for i in range(8)]
    report=dict(status='BEFORE_EVALUATION',pid=os.getpid(),teacher_controls_student=False,
        settings=settings,guard_bc_coefficient=.1,guard_bc_learning_rate=.001,
        checkpoint=str(args.checkpoint),checkpoint_sha256=sha256(args.checkpoint),
        extra_guard_pressure_reward=False,extra_attack_length_reward=False,
        caveat='Guard BC is a soft recorded-state anchor, not a hard legal-action mask or guarantee of exact reproduction',
        episodes_target=args.student_games,cycles=[],sealed_test_used=False,
        cumulative_training_game_cap=2000,completed_cycles_before=0)
    atomic_json(out/'report.json',report)
    if not args.smoke:
        if args.resume_ppo_run:
            previous=read_json(args.resume_ppo_run/'report.json')
            if previous['status']!='PASS_BOUNDED_GUARD_ANCHORED_PPO':raise ValueError('Incomplete source stage')
            baseline=read_json(args.resume_ppo_run/'after.json')
            if baseline['parameter_hash']!=parameter_hash(source.policy):raise ValueError('Reused frozen evaluation is not the selected policy')
            shutil.copyfile(args.resume_ppo_run/'after.json',out/'before.json')
            report['before']=baseline['games']
            report['before_reused_from']=dict(path=str(args.resume_ppo_run/'after.json'),sha256=sha256(args.resume_ppo_run/'after.json'))
        else:report['before']=evaluate(source,cfg,out,'before',seeds,scripts)
    if sha256(dll)!=dll_hash:raise RuntimeError('Private deployment not restored')
    with native_view(cfg,out,'ppo',args.seed,2,scripts) as (_,view,backend):
        continuation=None;guard_state=None;completed_before=0;cycles_before=0
        if args.resume_ppo_run:
            model,guard_state,continuation=resume_completed_ppo(args.resume_ppo_run,args.checkpoint,view,protected['sha256'])
            completed_before=continuation['previous_completed_games'];cycles_before=continuation['previous_completed_cycles']
            remaining_quota(completed_before,args.student_games)
            if previous['settings']!=settings:raise ValueError('PPO hyperparameters changed during continuation')
            report.update(continuation=continuation,reference_bc_sha256=protected['sha256'],
                completed_cycles_before=cycles_before,completed_games_before=completed_before)
            atomic_json(out/'continuation.json',continuation)
            torch.manual_seed(args.seed);np.random.seed(args.seed)
        else:model=initialize_ppo(source,view,settings,args.seed)
        model.set_logger(configure(str(out/'scalars'),['csv']))
        audit=AuditCallback(out,limit=None if args.smoke else args.student_games);history=ActualRecurrentHistory()
        callbacks=CallbackList([NativeDurationCallback(),history,
            *([PolicyContextLog(out/'policy-context')] if args.audit_policy_context else []),audit])
        guard=BranchBC(model,coefficients=dict(decision=0,hit_combo=0,guard_anchor=.1))
        reference=KeyReference(args.key_retention_bank) if args.key_retention_bank else None
        soft=SequenceActorBC(model,coefficient=.05,learning_rate=.001) if reference is not None else None
        if reference is not None:
            if reference.report['checkpoint_sha256']!='a5396922bac9b19e9ecd6111ae8d016b0573e035875c03029df74c22d4b0abd0':
                raise ValueError('Wrong frozen key reference')
            report['key_retention']=dict(schema='recorded_key_reference_retention_v1',bank=str(reference.folder),
                bank_sha256=reference.sha256,source_coefficients={g:.1 for g in GROUPS},neighbor_coefficient=.05,
                transition_native_frames=args.retention_transition_frames,scope='Recorded train key nodes only; no ordinary-frame labels',
                resume='Not yet validated; this option rejects completed-stage resume')
        report['input_interruption_mode']='reaction_transition_v2'
        if guard_state is not None:
            guard.bc.optimizer.load_state_dict(guard_state['optimizer']);guard.bc.updates=guard_state['updates']
        # Original guard sampling order is retained across completed stages.
        guard_seed=previous.get('guard_sampling_seed',20261028) if args.resume_ppo_run else args.seed
        report['guard_sampling_seed']=guard_seed
        rng=np.random.default_rng(guard_seed);order=list(map(str,rng.permutation(data.train)))
        report['runtime_identity']=backend.identity;model.save(out/'initial.zip')
        for cycle in range(1 if args.smoke else args.max_cycles):
            report.update(status='TRAINING_STUDENT_PPO',cycle=cycle)
            atomic_json(out/'report.json',report)
            before=parameter_hash(model.policy);updates=model._n_updates
            model.learn(model.n_steps*2,callback=callbacks,reset_num_timesteps=False)
            full=model.rollout_buffer.full
            if not full:
                if parameter_hash(model.policy)!=before or model._n_updates!=updates or len(audit.episodes)<args.student_games:
                    raise RuntimeError('Partial quota rollout changed weights or ended unexpectedly')
                break
            if parameter_hash(model.policy)==before:raise RuntimeError('PPO did not update')
            # Old rollout has already completed all PPO epochs. Only now may
            # BC alter the Actor; no old rollout is trained again afterward.
            critic={k:v.detach().clone() for k,v in model.policy.state_dict().items()
                if k.startswith(('value_net.','lstm_critic.','mlp_extractor.value_net.'))}
            game=order[(cycles_before+cycle)%len(order)]
            if reference is None:
                anchor=guard_game_update(model,data,game,guard)
            else:
                factor=schedule(int(view.native_frames.sum()),args.retention_transition_frames)
                rows=retain_nodes(model,data,reference,guard,soft,game,factor)
                anchor=dict(game=game,factor=factor,groups=rows,
                    labels=sum(x['hard'][x['group']]['valid'] for x in rows if x['hard']),
                    updates=sum(bool(x['hard'])+bool(x['soft']['updated']) for x in rows))
            if args.smoke and not anchor['updates']:raise RuntimeError('Smoke needs actual guard supervision')
            if any(not torch.equal(v,model.policy.state_dict()[k]) for k,v in critic.items()):
                raise RuntimeError('Guard BC modified Critic-exclusive weights')
            history.refresh(model)
            model.save(out/'latest.zip')
            torch.save(dict(optimizer=guard.bc.optimizer.state_dict(),updates=guard.bc.updates,
                history=history.histories),out/'guard-state.pt')
            if soft is not None:
                torch.save(dict(optimizer=soft.optimizer.state_dict(),updates=soft.updates,
                    key_retention=report['key_retention']),out/'reference-state.pt')
            report['cycles'].append(dict(cycle=cycle,ppo_updates=model._n_updates,
                collected_transitions=model.num_timesteps,guard=anchor,
                parameter_hash=parameter_hash(model.policy),history_recomputed=True))
            report['training_games']=audit.episodes
            report['cumulative_training_games']=completed_before+len(audit.episodes)
            if report['cumulative_training_games']>2000:raise RuntimeError('Cumulative training budget exceeded')
            atomic_json(out/'report.json',report)
            if args.smoke or len(audit.episodes)>=args.student_games:break
        else:raise RuntimeError('Safety cap reached before full-game quota')
        model.save(out/'final.zip');restored=Action63RecurrentPPO.load(out/'final.zip',device='cpu')
        if parameter_hash(restored.policy)!=parameter_hash(model.policy):raise RuntimeError('PPO restore mismatch')
        report.update(training_games=audit.episodes,ppo_updates=model._n_updates,
            guard_bc_updates=guard.bc.updates,native_frames=view.native_frames.tolist(),
            cumulative_training_games=completed_before+len(audit.episodes))
        if reference is not None:
            if sha256(reference.folder/'train.npz')!=reference.sha256:raise RuntimeError('Reference bank changed')
            report.update(source_bc_updates=guard.bc.updates,neighbor_reference_updates=soft.updates,
                guard_bc_counter_scope='All recorded source groups when key retention enabled')
        if report['cumulative_training_games']>2000:raise RuntimeError('Cumulative training budget exceeded')
    if sha256(dll)!=dll_hash:raise RuntimeError('Private deployment not restored')
    if not args.smoke:report['after']=evaluate(restored,cfg,out,'after',seeds,scripts)
    if sha256(dll)!=dll_hash:raise RuntimeError('Private final deployment not restored')
    check_sources(identity_record)
    report.update(status='PASS_GUARD_PPO_SMOKE' if args.smoke else 'PASS_BOUNDED_GUARD_ANCHORED_PPO',
        private_dll_restored=True,checkpoint_restore=True)
    atomic_json(out/'report.json',report)


def queue(args,out):
    import psutil
    deadline=time.monotonic()+12*3600
    while True:
        status=read_json(args.parent/'status.json')
        report_file=args.parent/'report.json'
        if report_file.exists() and status['status'] in ('AWAITING_EPOCH_REVIEW','PASS_OFFLINE_SITUATION_CHOICE_BC'):
            receipt=read_json(args.parent/'recovery/latest.json')
            alive=psutil.pid_exists(receipt['source_pid']) and psutil.Process(receipt['source_pid']).create_time()==receipt['source_process_started']
            if not alive:break
        elif status['status']=='FAIL' or not psutil.pid_exists(status['pid']):
            raise RuntimeError('Parent failed or interrupted; no implicit model fallback')
        if time.monotonic()>deadline:raise RuntimeError('Explicit12hour parent wait cap exceeded')
        atomic_json(out/'status.json',dict(status='WAITING_PARENT_FIRST_EPOCH_REVIEW',
            pid=os.getpid(),parent=str(args.parent),parent_status=status))
        time.sleep(30)
    parent=read_json(report_file)
    if parent['config']['objective']!='native_decisions' or parent['epoch']!=1 or not parent['critic_exclusive_unchanged']:
        raise RuntimeError('Wrong completed parent training gate')
    checkpoint=(args.parent/parent['best_checkpoint']).resolve()
    if not checkpoint.is_relative_to(args.parent):raise ValueError('Parent best model path escapes run')
    atomic_json(out/'parent-selection.json',dict(report=str(report_file),report_sha256=sha256(report_file),
        checkpoint=str(checkpoint),checkpoint_sha256=sha256(checkpoint),selection='Parent fixed validation best, never partial latest'))
    for phase in ('bc','ppo'):
        target=out/phase
        command=[sys.executable,'-B',str(ROOT/'rl/run.py'),'train_hit_guard','--stage',phase,
            '--output',str(target),'--checkpoint',str(checkpoint),'--seed',str(args.seed)]
        atomic_json(out/'status.json',dict(status='RUNNING_'+phase.upper(),pid=os.getpid(),command=command))
        with (out/(phase+'.stdout.log')).open('x') as stdout,(out/(phase+'.stderr.log')).open('x') as stderr:
            subprocess.run(command,cwd=ROOT,check=True,stdout=stdout,stderr=stderr)
        report=read_json(target/'report.json')
        expected='PASS_RECORDED_BRANCH_BC' if phase=='bc' else 'PASS_BOUNDED_GUARD_ANCHORED_PPO'
        if report['status']!=expected:raise RuntimeError('Child did not complete the required training phase')
        if phase=='bc':
            checkpoint=(target/report['best_checkpoint']).resolve()
            if not checkpoint.is_relative_to(target) or not checkpoint.is_file():
                raise ValueError('Invalid selected branch BC checkpoint')
    atomic_json(out/'status.json',dict(status='PASS_BOUNDED_HIT_GUARD_PIPELINE',training=False,
        bc_report=str(out/'bc/report.json'),ppo_report=str(out/'ppo/report.json')))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=['bc','ppo','queue'],required=True)
    parser.add_argument('--checkpoint',type=Path)
    parser.add_argument('--parent',type=Path)
    parser.add_argument('--resume-checkpoint',type=Path,help='Explicit BC game-boundary recovery only, fresh output required')
    parser.add_argument('--resume-ppo-run',type=Path,help='Passed completed PPO stage; retain Adam, use fresh matches')
    parser.add_argument('--student-games',type=int,default=32,help='Additional completed student games in this stage')
    parser.add_argument('--max-cycles',type=int,default=256)
    parser.add_argument('--audit-policy-context',action='store_true',help='Log exact existing PPO inputs/events, no extra native reads')
    parser.add_argument('--key-retention-bank',type=Path,help='Opt-in train-node source and cross-game soft retention')
    parser.add_argument('--retention-transition-frames',type=int,default=131072)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--seed',type=int,default=20261028)
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args();out=args.output.resolve()
    if args.parent is not None:args.parent=args.parent.resolve()
    if args.resume_ppo_run is not None:args.resume_ppo_run=args.resume_ppo_run.resolve()
    if out.exists() or not out.is_relative_to(ROOT/'rl/runs'):raise ValueError('Fresh project-local output required')
    for p in (args.checkpoint,args.parent,args.resume_checkpoint,args.resume_ppo_run):
        if p is not None and not p.resolve().is_relative_to(ROOT/'rl/runs'):raise ValueError('Project-local model/parent required')
    if args.stage=='queue' and (args.parent is None or args.smoke):raise ValueError('Explicit real parent required')
    if args.stage!='queue' and args.checkpoint is None:raise ValueError('Explicit model required')
    if args.resume_checkpoint and (args.stage!='bc' or args.smoke):raise ValueError('Real BC recovery only')
    if args.resume_ppo_run and args.stage!='ppo':raise ValueError('Completed-stage PPO continuation only')
    if args.key_retention_bank:
        if args.stage!='ppo' or args.resume_ppo_run or args.retention_transition_frames<=0:
            raise ValueError('Key retention requires a fresh PPO stage and positive transition frame budget; resume not validated')
        if not args.key_retention_bank.resolve().is_relative_to(ROOT/'rl/runs'):
            raise ValueError('Project-local key bank required')
    if not 1<=args.student_games<=1999 or not 1<=args.max_cycles<=10000:raise ValueError('Finite episode/cycle budget required')
    if args.stage=='ppo' and args.student_games>32 and args.resume_ppo_run is None:raise ValueError('Larger quota requires a completed-stage continuation')
    out.mkdir(parents=True)
    for key in ('TEMP','TMP','MPLCONFIGDIR','TORCH_HOME','CUDA_CACHE_PATH'):
        folder=out/key;folder.mkdir();os.environ[key]=str(folder)
    torch.set_num_threads(1);started=time.perf_counter()
    try:
        if args.stage=='bc':bc_stage(args,out)
        elif args.stage=='ppo':ppo_stage(args,out)
        else:queue(args,out)
    except BaseException as error:
        failure=dict(status='BLOCKED' if args.stage=='queue' else 'FAIL',training=False,
            error=repr(error),seconds=time.perf_counter()-started)
        atomic_json(out/'failure.json',failure)
        atomic_json(out/'status.json',failure)
        if (out/'report.json').exists():
            report=read_json(out/'report.json');report.update(failure)
            atomic_json(out/'report.json',report)
        raise
    print(json.dumps(dict(status='FINISHED_'+args.stage.upper(),seconds=time.perf_counter()-started)),flush=True)


if __name__=='__main__':main()
