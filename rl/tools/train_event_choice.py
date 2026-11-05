"""Stream verified720-game features into situation-choice Actor BC.

No game process, native reads, PPO rollout, new network or implicit data repair.
Native damage-Combo followups are retained and separately deferred. The
explicit native_decisions objective keeps other recorded attack decisions.
"""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import shutil
import time

import numpy as np

from soku_rl.rl.event_choice import SCHEMA, ACTIVE, OBJECTIVES, ChoiceMetrics, choice_episode, objective_group, objective_schema
from soku_rl.rl.event_feature_store import SCHEMA as FEATURE_SCHEMA, CONTROL, game_episodes
from soku_rl.rl.settlement_labels import SCHEMA as LABEL_SCHEMA, check_file, read_json, sha256
from soku_rl.rl.source_stream import atomic_json
from soku_rl.rl.event_choice_checkpoint import save_recovery, read_recovery

ROOT = Path(__file__).resolve().parents[2]


def admit(features, dataset_path):
    report, dataset = read_json(features/'report.json'), read_json(dataset_path)
    if (report['schema'] != FEATURE_SCHEMA or report['status'] != 'PASS_NATIVE_FEATURE_EXPORT' or
            dataset['schema'] != LABEL_SCHEMA or dataset['status'] != 'PASS' or
            report.get('missing_games') or report.get('worker_failures') or
            report.get('error') or report['completed_games'] != 720):
        raise ValueError('Complete720 original replay acceptance required before training')
    check_file(dataset_path, report['dataset_sha256'])
    entries = {g['game_id']:g for g in dataset['games']}
    cases = {c['game_id']:c for c in report['cases']}
    if len(entries) != 720 or len(cases) != 720 or len(report['cases']) != 720 or cases.keys() != entries.keys():
        raise ValueError('Exactly720 unique source and accepted feature games required')
    workers = {}
    for game_id,case in cases.items():
        entry = entries[game_id]
        if (case['split'] != entry['split'] or
                case['native_parity'] != 'PASS_EVERY_FRAME_INCLUDING_KO' or
                case['input_consumption'] != 'PASS_EVERY_FRAME_BOTH_SEATS' or
                case['control_contract'] != CONTROL or
                case['labels_sha256'] != entry['labels_sha256'] or
                case['frames'] != entry['game']['frames']):
            raise ValueError('Incomplete per-game native/input/target acceptance')
        path=(features/case['shard']).resolve()
        if not path.is_relative_to(features):
            raise ValueError('Feature path escapes accepted campaign')
        if path.parent not in workers:
            worker = read_json(path.parent/'report.json')
            if (worker['schema'] != FEATURE_SCHEMA or not worker['private_dll_restored'] or
                    worker['status'] != 'PASS_NATIVE_FEATURE_EXPORT' or
                    worker['dataset_sha256'] != report['dataset_sha256']):
                raise ValueError('Private game deployment or source was not verified')
            workers[path.parent] = {c['game_id']:c for c in worker['cases']}
            if len(workers[path.parent]) != len(worker['cases']):
                raise ValueError('Duplicate game in worker acceptance')
        original = workers[path.parent][game_id]
        if (dict(case,shard=path.name) != original or
                read_json(path.parent/(game_id+'.case.json')) != original):
            raise ValueError('Campaign and worker acceptance receipts differ')
    if Counter(e['split'] for e in entries.values()) != Counter(train=569,validation=74,test=77):
        raise ValueError('Original whole-game split changed')
    return report, entries, cases


def inventory(dataset_path, entries, objective='execution_heads'):
    counts, actions, by_game = Counter(), Counter(), []
    for entry in entries.values():
        if entry['split'] == 'test':
            continue
        path = dataset_path.parent/entry['labels']
        check_file(path,entry['labels_sha256'])
        shard = read_json(path)
        local = Counter()
        for label in shard['labels']:
            group = objective_group(label, objective)
            key = entry['split']+':'+group
            local[group] += 1; counts[key] += 1
            if group in ACTIVE:
                # This is fractional target-set accounting, not label expansion.
                for action in label['acceptable_actions']:
                    actions[entry['split']+':'+str(action)] += 1/len(label['acceptable_actions'])
        by_game.append(dict(game_id=entry['game_id'],split=entry['split'],counts=dict(local)))
    return dict(schema=objective_schema(objective),objective=objective,
        counts=dict(counts),fractional_action_counts=dict(actions),games=by_game,
        sealed_test_games_not_read=77,selection=('Recorded movement or executionHEAD without nativeFOLLOWUP'
            if objective=='execution_heads' else 'Recorded movement or attack decision without nativeFOLLOWUP; execution links are descriptive'),
        no_decision_is_not_wait=True,continuations_retained_in_original_dataset=True,
        weighting='Unit event weights; no class equalization, outcome weighting or hidden fallback')


def freeze_identity(out):
    # Reuse the established source identity and parameter contract, not its
    # legacy in-memory feature loader or all-event training loop.
    from event_bc import identity
    value = identity()
    value['files'] = {k.replace('\\','/'):v for k,v in value['files'].items()}
    for relative in ('rl/tools/train_event_choice.py','rl/src/soku_rl/rl/event_choice.py',
                     'rl/src/soku_rl/rl/event_feature_store.py','rl/src/soku_rl/rl/danger_tokens.py',
                     'rl/src/soku_rl/rl/state_residual.py','rl/src/soku_rl/rl/combat_context.py',
                     'rl/src/soku_rl/rl/frame_decisions.py','rl/src/soku_rl/rl/ppo.py',
                     'rl/src/soku_rl/rl/event_choice_checkpoint.py',
                     'rl/tests/test_event_choice.py','rl/tests/test_train_event_choice.py',
                     'rl/tests/test_event_choice_recurrent.py','rl/tests/test_native_decision_choice.py'):
        value['files'][relative]=sha256(ROOT/relative)
    for relative,digest in value['files'].items():
        if not relative.startswith('rl/'):
            continue
        target=out/'code'/relative
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(ROOT/relative,target)
        check_file(target,digest)
    atomic_json(out/'identity.json',value)
    return value


def check_sources(identity):
    for relative,digest in identity['files'].items():
        check_file(ROOT/relative,digest)


def selected_label_count(admission, split):
    # A supported objective intentionally has no rows in the other version's
    # category. Missing category counts are zero, never missing target labels.
    return sum(admission['counts'].get(split+':'+group,0) for group in ACTIVE)


def initialize_weights(model, path):
    """Explicit same-architecture warm start; no old optimizer or BC cursor."""
    from soku_rl.rl.recurrent_action63 import Action63RecurrentPPO
    from soku_rl.rl.ppo import parameter_hash
    source=Action63RecurrentPPO.load(path,device=model.device)
    if (type(source) is not type(model) or type(source.policy) is not type(model.policy)
            or source.observation_space.shape != model.observation_space.shape
            or source.action_space.n != model.action_space.n):
        raise ValueError('Strict same-contract policy initialization required')
    model.policy.load_state_dict(source.policy.state_dict(),strict=True)
    if parameter_hash(source.policy)!=parameter_hash(model.policy) or model.policy.optimizer.state:
        raise RuntimeError('Warm start changed policy or inherited optimizer state')
    return dict(kind='EXPLICIT_SAME_CONTRACT_POLICY_WEIGHTS',checkpoint=str(Path(path).resolve()),
        checkpoint_sha256=sha256(path),parameter_hash=parameter_hash(source.policy),
        optimizer='NEW_BC_SGD; source optimizer/counters not imported')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--features',type=Path,required=True)
    parser.add_argument('--labels-dataset',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--epochs',type=int,default=3)
    parser.add_argument('--sequence-length',type=int,default=256)
    parser.add_argument('--learning-rate',type=float,default=.001)
    parser.add_argument('--seed',type=int,default=20261026)
    parser.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    parser.add_argument('--smoke',action='store_true',help='Two train games/one validation game/two BC updates only')
    parser.add_argument('--checkpoint-games',type=int,default=5)
    parser.add_argument('--objective',choices=OBJECTIVES,default='execution_heads')
    parser.add_argument('--initial-policy',type=Path,help='Strict same-contract policy weights only; new BC optimizer')
    parser.add_argument('--stop-after-epoch',type=int,help='Save validation and stop for review after this epoch; total budget remains unchanged')
    parser.add_argument('--resume-checkpoint',type=Path,help='Explicit verified recovery receipt; fresh output still required')
    args=parser.parse_args()
    features,dataset_path,out=map(lambda p:p.resolve(),(args.features,args.labels_dataset,args.output))
    if any(not p.is_relative_to(ROOT) for p in (features,dataset_path,out)):
        raise ValueError('Project-local paths required')
    if args.initial_policy and not args.initial_policy.resolve().is_relative_to(ROOT):
        raise ValueError('Project-local initialization checkpoint required')
    if not out.is_relative_to(ROOT/'rl/runs') or out.exists():
        raise ValueError('Fresh rl/runs directory required; no implicit resume or overwrite')
    if (not 1<=args.epochs<=5 or not 16<=args.sequence_length<=512 or args.checkpoint_games<1 or
            (args.stop_after_epoch is not None and not 1<=args.stop_after_epoch<=args.epochs) or
            not np.isfinite(args.learning_rate) or args.learning_rate<=0):
        raise ValueError('Explicit bounded epoch/sequence/learning-rate budget required')
    # No system/user caches or temporary files outside the approved project.
    out.mkdir(parents=True)
    for key,sub in [('TEMP','tmp'),('TMP','tmp'),('MPLCONFIGDIR','mpl-cache'),
                    ('TORCH_HOME','torch-cache'),('CUDA_CACHE_PATH','cuda-cache')]:
        path=out/sub;path.mkdir(exist_ok=True);os.environ[key]=str(path)
    started=time.perf_counter()
    schema=objective_schema(args.objective)
    progress=dict(status='ADMISSION',schema=schema,pid=os.getpid(),training=False)
    atomic_json(out/'status.json',progress)
    try:
        report,entries,cases=admit(features,dataset_path)
        feature_report_hash=sha256(features/'report.json')
        identity=freeze_identity(out)
        import torch
        import gymnasium as gym
        from gymnasium import spaces
        from stable_baselines3.common.vec_env import DummyVecEnv
        from soku_rl.rl.recurrent_action63 import (Action63RecurrentPPO,RecurrentAction63Policy,
            SequenceActorBC,recurrent_policy_kwargs,causal_actor_distribution,CONTRACT)
        from soku_rl.rl.ppo import parameter_hash
        torch.set_num_threads(1)
        torch.manual_seed(args.seed)
        if args.device=='cuda' and not torch.cuda.is_available():
            raise RuntimeError('Requested CUDA unavailable; no CPU fallback')
        admission=inventory(dataset_path,entries,args.objective)
        atomic_json(out/'objective-admission.json',admission)
        train=sorted(k for k,e in entries.items() if e['split']=='train')
        validation=sorted(k for k,e in entries.items() if e['split']=='validation')
        if args.smoke:
            train,validation=train[:2],validation[:1]
        probe=train[:min(4,len(train))]
        def episodes(game_id):
            for episode in game_episodes(features,cases[game_id],dataset_path.parent,entries[game_id]):
                yield choice_episode(episode,args.objective)
        first=next(episodes(train[0]))['obs'][0].copy()
        class OfflineSpec(gym.Env):
            observation_space=spaces.Box(-np.inf,np.inf,(1481,),np.float32)
            action_space=spaces.Discrete(63)
            def reset(self,seed=None,options=None):return first.copy(),{}
            def step(self,action):raise RuntimeError('Teacher data cannot enter PPO rollout')
        model=Action63RecurrentPPO(RecurrentAction63Policy,DummyVecEnv([OfflineSpec,OfflineSpec]),
            device=args.device,seed=args.seed,learning_rate=3e-5,n_steps=256,batch_size=256,n_epochs=4,
            gamma=1,gae_lambda=.99,clip_range=.2,ent_coef=.01,policy_kwargs=recurrent_policy_kwargs())
        initialization=(initialize_weights(model,args.initial_policy) if args.initial_policy else
                        dict(kind='FRESH_RANDOM_SAME_ARCHITECTURE'))
        bc=SequenceActorBC(model,coefficient=1,learning_rate=args.learning_rate)
        original={k:v.detach().cpu().clone() for k,v in model.policy.state_dict().items()}
        initial_hash=parameter_hash(model.policy)
        model.save(out/'initial.zip')
        config=dict(schema=schema,objective=args.objective,initialization=initialization,
            contract=CONTRACT,features=str(features),
            feature_report_sha256=feature_report_hash,labels_dataset=str(dataset_path),
            labels_dataset_sha256=sha256(dataset_path),initial_parameter_hash=initial_hash,
            training_games=train,validation_games=validation,train_probe_games=probe,
            sealed_test_used=False,epochs=1 if args.smoke else args.epochs,
            sequence_length=args.sequence_length,optimizer='existing SequenceActorBC SGD momentum0',
            learning_rate=args.learning_rate,bc_coefficient=1,device=args.device,seed=args.seed,
            smoke=args.smoke,ppo_rollouts=0,observation_width=1481,actions=63,
            stop_after_epoch=args.stop_after_epoch,
            continuation_training=(False if args.objective=='execution_heads' else
                dict(execution_links=True,native_damage_combo_followups=False)),
            loss='Unit mean -log sum acceptable probabilities',
            recurrent_history='Every real step retained; complete prefix recomputed under current weights before each updated chunk',
            limitations=['Sparse accepted events do not establish a complete wait/defense teacher.',
                'Recorded teacher has no student executor; control fields remain source-faithfully inactive.',
                'Four real4F phase streams are preserved; deployment fixed-phase equivalence is not proved.',
                'Offline event-choice score is not evidence of full-game strength.'])
        atomic_json(out/'config.json',config)
        recovered=None
        if args.resume_checkpoint:
            import psutil
            source=args.resume_checkpoint.resolve()
            if not source.is_relative_to(ROOT/'rl/runs') or args.smoke:
                raise ValueError('Explicit project-local non-smoke recovery receipt required')
            model_path,recovered,receipt=read_recovery(source,config)
            if psutil.pid_exists(receipt['source_pid']):
                source_process=psutil.Process(receipt['source_pid'])
                if source_process.create_time()==receipt['source_process_started']:
                    raise RuntimeError('Source training process is still alive; do not duplicate its rollout')
            model=Action63RecurrentPPO.load(model_path,device=args.device)
            if parameter_hash(model.policy)!=recovered['policy_hash']:
                raise RuntimeError('Restored recovery model has wrong parameters')
            bc=SequenceActorBC(model,coefficient=1,learning_rate=args.learning_rate)
            bc.optimizer.load_state_dict(recovered['optimizer']);bc.updates=recovered['updates']
            torch.set_rng_state(recovered['torch_rng'])
            if recovered['cuda_rng'] is not None:torch.cuda.set_rng_state_all(recovered['cuda_rng'])
            atomic_json(out/'resumed-from.json',dict(receipt=str(source),receipt_sha256=sha256(source),
                policy_hash=recovered['policy_hash'],epoch=recovered['epoch'],next_game=recovered['next_game']))
        def score(game_ids,shuffle=False):
            model.policy.set_training_mode(False)
            metric=ChoiceMetrics()
            with torch.no_grad():
                for game_index,game_id in enumerate(game_ids):
                    for episode in episodes(game_id):
                        if not episode['valid'].any():continue
                        values=episode['obs']
                        if shuffle:
                            values=values[np.random.default_rng(args.seed).permutation(len(values))].copy()
                        memory=tuple(torch.zeros(1,1,256,device=model.device) for _ in range(2))
                        logps=[]
                        for at in range(0,len(values),512):
                            obs=torch.as_tensor(values[at:at+512],device=model.device)
                            starts=torch.zeros(len(obs),device=model.device);starts[0]=int(at==0)
                            distribution,memory=causal_actor_distribution(model.policy,obs,memory,starts)
                            logps.append(distribution.distribution.logits.cpu().numpy())
                        metric.add(episode,np.concatenate(logps))
                    atomic_json(out/'evaluation.json',dict(games_completed=game_index+1,
                        games_total=len(game_ids),game_id=str(game_id),
                        shuffled=shuffle,seconds=time.perf_counter()-started))
            return metric.result()
        metrics=[] if recovered is None else recovered['metrics']
        if recovered is None:
            atomic_json(out/'status.json',dict(progress,status='INITIAL_VALIDATION',training=False))
            metrics.append(dict(epoch=0,train_probe=score(probe),validation=score(validation)))
        atomic_json(out/'metrics.json',metrics)
        best=metrics[0]['validation']['nll'] if recovered is None else recovered['best']
        best_path='initial.zip' if recovered is None else 'best-resumed.zip'
        if recovered is not None:
            shutil.copyfile(recovered['best_checkpoint']['path'],out/best_path)
            check_file(out/best_path,recovered['best_checkpoint']['sha256'])
        rng=np.random.default_rng(args.seed)
        if recovered is not None:rng.bit_generator.state=recovered['numpy_rng']
        generation=0 if recovered is None else receipt['generation']
        initial_cuda=(torch.cuda.max_memory_allocated() if args.device=='cuda' else None)
        review_pending=False
        for epoch in range(1 if recovered is None else recovered['epoch'],config['epochs']+1):
            online_loss=0.;valid_total=0;game_count=0;gradient_norms=[]
            order=list(map(str,rng.permutation(train))) if recovered is None else recovered['order']
            elapsed=0.
            if recovered is not None:
                game_count=recovered['next_game'];online_loss=recovered['online_loss']
                valid_total=recovered['valid_total'];gradient_norms=recovered['gradient_norms']
                elapsed=recovered['epoch_seconds']
                per_game={g['game_id']:g['counts'] for g in admission['games']}
                consumed=sum(per_game[g].get(k,0) for g in order[:game_count] for k in ACTIVE)
                if consumed!=valid_total:raise RuntimeError('Recovery event cursor does not match source labels')
                recovered=None
            limited=False;epoch_started=time.perf_counter()
            for game_id in order[game_count:]:
                for episode in episodes(str(game_id)):
                    for at in range(0,len(episode['obs']),args.sequence_length):
                        end=min(len(episode['obs']),at+args.sequence_length)
                        valid=episode['valid'][at:end]
                        if not valid.any():continue
                        starts=np.zeros(end-at,np.float32);starts[0]=int(at==0)
                        kwargs=dict(acceptable_actions=episode['acceptable_actions'][at:end])
                        if at:
                            ps=np.zeros(at,np.float32);ps[0]=1
                            kwargs.update(prefix=episode['obs'][:at],prefix_starts=ps)
                        result=bc.step(episode['obs'][at:end],episode['actions'][at:end],valid,starts,**kwargs)
                        if not result['updated']:raise RuntimeError('Selected batch did not update Actor')
                        online_loss+=result['nll']*result['valid'];valid_total+=result['valid']
                        gradient_norms.append(result['gradient_norm'])
                        if args.smoke and bc.updates>=2:
                            limited=True;break
                    if limited:break
                game_count+=1
                progress.update(status='TRAINING',training=True,epoch=epoch,games_in_epoch=game_count,
                    game_id=str(game_id),bc_updates=bc.updates,selected_labels_processed=valid_total,
                    seconds=time.perf_counter()-started)
                atomic_json(out/'status.json',progress)
                print(json.dumps(progress),flush=True)
                if not args.smoke and (game_count%args.checkpoint_games==0 or game_count==len(train)):
                    generation+=1
                    best_file=(out/best_path).resolve()
                    recovery=dict(epoch=epoch,next_game=game_count,order=order,
                        online_loss=online_loss,valid_total=valid_total,gradient_norms=gradient_norms,
                        epoch_seconds=elapsed+time.perf_counter()-epoch_started,
                        numpy_rng=rng.bit_generator.state,metrics=metrics,best=best,
                        best_checkpoint=dict(path=str(best_file),sha256=sha256(best_file)))
                    checkpoint=save_recovery(model,bc,out,config,generation,recovery)
                    progress['recovery_checkpoint']=str(checkpoint)
                    atomic_json(out/'status.json',progress)
                if limited:break
            expected=selected_label_count(admission,'train')
            if not args.smoke and (game_count!=len(train) or valid_total!=expected):
                raise RuntimeError('Full epoch did not consume every selected original event exactly once')
            check_sources(identity)
            model.save(out/f'epoch-{epoch:03d}.zip')
            torch.save(dict(optimizer=bc.optimizer.state_dict(),updates=bc.updates,
                numpy_rng=rng.bit_generator.state,torch_rng=torch.get_rng_state(),epoch=epoch,
                policy_hash=parameter_hash(model.policy)),out/f'bc-state-{epoch:03d}.pt')
            atomic_json(out/'status.json',dict(progress,status='EPOCH_VALIDATION',training=False))
            row=dict(epoch=epoch,bc_updates=bc.updates,training_games_completed=game_count,
                selected_labels_processed=valid_total,online_preupdate_nll=online_loss/max(valid_total,1),
                gradient_norm_mean=float(np.mean(gradient_norms)) if gradient_norms else None,
                training_seconds=elapsed+time.perf_counter()-epoch_started,
                train_probe=score(probe),validation=score(validation))
            if row['validation']['nll']<best:
                best=row['validation']['nll'];best_path=f'epoch-{epoch:03d}.zip'
            metrics.append(row)
            atomic_json(out/'metrics.json',metrics)
            atomic_json(out/'best.json',dict(checkpoint=best_path,validation_nll=best))
            if args.stop_after_epoch is not None and epoch>=args.stop_after_epoch and epoch<config['epochs']:
                review_pending=True
                break
        model.save(out/'final.zip')
        loaded=Action63RecurrentPPO.load(out/'final.zip',device=args.device)
        if parameter_hash(loaded.policy)!=parameter_hash(model.policy):
            raise RuntimeError('Checkpoint parameter restore mismatch')
        p=model.policy
        protected=('lstm_critic.','value_net.','mlp_extractor.value_net.')
        for k,v in original.items():
            if k.startswith(protected) and not torch.equal(v,p.state_dict()[k].detach().cpu()):
                raise RuntimeError('BC modified Critic-exclusive weights')
        before=np.stack([first]*4)
        a,h=model.predict(before,episode_start=np.ones(4,bool),deterministic=True)
        aa,hh=loaded.predict(before,episode_start=np.ones(4,bool),deterministic=True)
        if not np.array_equal(a,aa) or any(not np.array_equal(x,y) for x,y in zip(h,hh)):
            raise RuntimeError('Checkpoint restored action or LSTM state differs')
        changes={}
        for prefix in ('features_extractor.','lstm_actor.','action_net.','state_branch.','lstm_critic.','value_net.'):
            old=[v for k,v in original.items() if k.startswith(prefix)]
            delta=[p.state_dict()[k].detach().cpu()-v for k,v in original.items() if k.startswith(prefix)]
            norm=sum(float(v.double().square().sum()) for v in old)**.5
            change=sum(float(v.double().square().sum()) for v in delta)**.5
            changes[prefix]=dict(change_l2=change,relative_l2=change/max(norm,1e-12))
        if parameter_hash(model.policy)==initial_hash:
            raise RuntimeError('BC made no parameter update')
        check_sources(identity)
        check_file(features/'report.json',feature_report_hash)
        shuffled=score(validation,shuffle=True)
        check_sources(identity)
        result=dict(progress,status='PASS_SITUATION_CHOICE_BC_SMOKE' if args.smoke else 'PASS_OFFLINE_SITUATION_CHOICE_BC',
            training=False,
            schema=schema,seconds=time.perf_counter()-started,config=config,identity=identity,
            metrics=metrics,best_checkpoint=best_path,bc_updates=bc.updates,parameter_changes=changes,
            final_validation_shuffled_observations=shuffled,
            critic_exclusive_unchanged=True,shared_encoder_can_change_critic_values=True,
            checkpoint_restore='PASS_PARAMETERS_ACTIONS_LSTM_STATE',
            cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated() if args.device=='cuda' else None,
            initial_cuda_allocated_bytes=initial_cuda,ppo_rollouts=0,combat_strength='NOT_TESTED')
        if review_pending:
            result.update(status='AWAITING_EPOCH_REVIEW',completed_epochs=epoch,
                planned_epochs=config['epochs'],training_budget_complete=False,
                resume_checkpoint=str(out/'recovery/latest.json'),
                resume_note='Game-boundary checkpoint precedes epoch validation; explicit resume repeats validation without repeating completed training games. Remove stop-after-epoch only after review.')
        atomic_json(out/'report.json',result)
        atomic_json(out/'status.json',{k:v for k,v in result.items() if k not in ('metrics','config','identity')})
        print(json.dumps(dict(status=result['status'],updates=bc.updates,seconds=result['seconds'])),flush=True)
    except BaseException as error:
        progress.update(status='FAIL',training=False,error=repr(error),seconds=time.perf_counter()-started)
        atomic_json(out/'status.json',progress)
        raise


if __name__=='__main__':
    main()
