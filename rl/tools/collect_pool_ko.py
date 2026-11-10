"""Six isolated source collectors, native KO only, bounded chunk storage."""
import argparse
from contextlib import nullcontext
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
from soku_rl.rl.source_stream import atomic_json
from runtime_storage import STORAGE_ROOT

ROOT=Path(__file__).resolve().parents[2]
NATIVE_HORIZON=2147483647


def write_json(path,value):
    atomic_json(path,value)


def assignments(games,workers,slot):return list(range(slot,games,workers))


def remaining_assignments(games,workers,slot,completed):
    return [i for i in assignments(games,workers,slot) if i not in completed]


def owned_game_pid(backend):return backend.request('status',[0])[0]['pid']


def collector_config(path, out):
    from pilot_state_pool import prepare_config

    cfg = prepare_config(path, out)
    if cfg['runtime']['fixed_weather'] != 'clear':
        # Platform's fresh reset contract is restricted to Clear.
        cfg['runtime']['fresh_reset'] = False
    if os.environ.get('SOKURL_WEATHER_HP_AUDIT') == '1':
        # The weather sweep is capture only. Its offline ledger reconciles
        # measured HP separately from the contact-based training reward.
        cfg['episode']['combat_reward'] = None
    return cfg


def verify_weather(backend, weather):
    from sokurl_platform.bridge_shared import FIXED_WEATHER_IDS

    status = backend.request('status', [0])[0]
    expected = FIXED_WEATHER_IDS[weather.lower()] if isinstance(weather, str) else weather
    if status['weather'] != expected:
        raise RuntimeError(f"Expected fixed weather {weather}, got {status['weather']}")
    return status['weather']


def ko_terminal(terms,truncs,hp):
    if any(truncs.values()):raise RuntimeError('Truncation is not a completed KO game')
    if not any(terms.values()):return False
    if min(hp)>0:raise RuntimeError('Terminal without native KO is not accepted')
    return True


def reset_source(raw,backend,seed,previous_pid=None):
    start=time.perf_counter()
    raw.seed(seed)
    raw.reset()
    pid=owned_game_pid(backend)
    method=('INITIAL_LAUNCH' if previous_pid is None else
        'FAST_RESET_SAME_PID' if previous_pid==pid else 'PLATFORM_RESET_RECOVERY_RESTART')
    return dict(game_pid=pid,previous_game_pid=previous_pid,reset_method=method,
        reset_seconds=time.perf_counter()-start)


def one_game(args,session=None,previous_pid=None,observation_sink=None):
    import gc
    import psutil
    import torch
    from omegaconf import OmegaConf
    from train_takeover import game_view
    from collect_cross_teaching import state
    from soku_rl.env.encoding import AGENTS,decode_action
    from soku_rl.env.observation.shared_native import SCHEMA,decode_shared
    from soku_rl.policy.god.package import ScriptPackage
    from soku_rl.policy.god.executed_intents import RecordedGodActor
    from soku_rl.policy.god.shared_native import SharedNativeAPI
    from soku_rl.rl.cross_teaching import OriginalGodPolicy,step_native_commands
    from sokurl_platform.probe_replay_commands import logical
    from soku_rl.rl.state_pool import projection,digest
    if args.index_mode == 'actual':
        from soku_rl.rl.actual_execution import ActualExecution as DecisionIndex,SCHEMA as DECISION_SCHEMA
        from soku_rl.policy.god.strategy_probe import ppo_mapping
    else:
        from soku_rl.rl.behavior_decisions import BehaviorDecisions as DecisionIndex,SCHEMA as DECISION_SCHEMA
    from soku_rl.rl.source_stream import SourceWriter
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
    cfg=collector_config(args.config,out)
    cfg['episode']['max_frames']=NATIVE_HORIZON
    cfg['runtime']['game_directory']=str(args.game_directory.resolve())
    # No artificial7200F termination. Any unexpected truncation fails the job.
    OmegaConf.save(OmegaConf.create(cfg),out/'effective.yaml')
    torch.set_num_threads(1)
    for key in ('SOKURL_FAST_RESET_PROVIDER','SOKURL_ISOLATED_GAME_ROOT'):os.environ.pop(key,None)
    os.environ['SOKURL_COMPACT_OBSERVATION']='0';os.environ['SOKURL_ANIMATION_PLAYERS_ONLY']='1'
    os.environ['SOKURL_GAME_DIR']=str(args.game_directory.resolve())
    spec=cfg['rl']['kickstarting']['teacher'];package=ScriptPackage(ROOT/spec['package'],ROOT/spec['api_source'])
    seed=args.seed+args.game_index*1009;split='validation' if args.game_index%10==9 else 'train'
    game_id=f"{getattr(args, 'game_prefix', 'marisa-mirror')}-{args.game_index:06d}"
    report=dict(status='RUNNING',game_id=game_id,split=split,god_seed=seed,frames=0,
        termination='NATIVE_KO_ONLY',student_updates=0,teacher_identity=package.fingerprint,
        script='01_marisa_main.ai',teacher_seeds=[seed,seed+1],proposal_consumption_mismatches=0)
    start=time.perf_counter();writer=None;decision_index=None;features=None
    def reference(native):
        value=projection(native)
        return dict(frame=int(native.world['frame']),projection=value,digest=digest(value))
    write_json(out/'progress.json',report)
    try:
        context=game_view(cfg,out,'source',seed,num_envs=1) if session is None else nullcontext(session)
        with context as (raw,interface,backend):
            report.update(reset_source(raw,backend,seed,previous_pid))
            weather = cfg['runtime']['fixed_weather']
            if weather is not None and weather != 'clear':
                report['fixed_weather'] = weather
                report['native_weather_at_start'] = verify_weather(backend, weather)
            learning=raw.env;observations=raw.observations[0]
            current=[decode_shared(observations[a],schema=SCHEMA) for a in AGENTS]
            if any([int(n.players[0]['char']),int(n.players[1]['char'])]!=[1,1] for n in current):
                raise RuntimeError('Mirror character contract changed')
            report['world_seed']=raw.episode_context[0]['world_seed']
            actors=[OriginalGodPolicy(package,'01_marisa_main.ai').spawn(seed+s) for s in (0,1)]
            for s,actor in enumerate(actors):actor.actor=RecordedGodActor(actor.actor.policy,seed+s,api_type=SharedNativeAPI)
            writer=SourceWriter(out/'source',reference(current[0]))
            decision_index=DecisionIndex(game_id,split,reference(current[0]))
            if getattr(args, 'export_bc_features', False):
                from soku_rl.rl.event_feature_store import LiveFeatureWriter
                from soku_rl.rl.danger_tokens import DangerBuilder, DangerLayout
                from soku_rl.env.observation.shared_native import PUBLIC_FEATURES
                features = LiveFeatureWriter(out/'bc-features.f32')
                builders = [[DangerBuilder(DangerLayout(0, combat_state=True, current_only=True))
                             for _ in AGENTS] for _ in range(4)]
            frame=0
            while True:
                if frame%256==0:
                    if weather is not None and weather != 'clear':
                        verify_weather(backend, weather)
                    if shutil.disk_usage(out).free<4*1024**3:raise RuntimeError('Disk reserve below4GiB')
                    if psutil.virtual_memory().available<512*1024**2:raise RuntimeError('Available RAM below512MiB; no truncated game counted')
                segment=raw.reset_infos[0]['segment']
                if features is not None:
                    features.append(frame, [
                        builders[frame % 4][seat].build(observations[agent][:PUBLIC_FEATURES],
                            current[seat], segment=segment, control=(0., 0., 0., 0.))
                        for seat, agent in enumerate(AGENTS)
                    ])
                if observation_sink is not None:
                    observation_sink(frame,observations,segment)
                if any(n.world['stage_number']!=0 or n.world['bgm_number']!=0 for n in current):
                    raise RuntimeError('Neutral stage/music contract changed')
                proposed=[actor.act(observations[a]).command for actor,a in zip(actors,AGENTS)]
                entries=[actor.actor.intents(tuple(decode_action(p).inputs)) for actor,p in zip(actors,proposed)]
                if args.index_mode == 'actual':
                    for seat_entries in entries:
                        for entry in seat_entries:
                            entry['ppo_mapping']=ppo_mapping(entry,character=1)
                before=[state(n,segment) for n in current]
                result=step_native_commands(learning,{0:dict(zip(AGENTS,proposed))})
                observations=result[0][0];info=result[4][0][AGENTS[0]];events=info['native_combat_events']
                samples={e['attacker_seat']:tuple(logical(e['native_inputs_before'])) for e in events if e['kind']=='NATIVE_INPUT_SAMPLE'}
                if set(samples)!={0,1}:raise RuntimeError('Missing native input consumption samples')
                agrees=[tuple(decode_action(p).inputs)==samples[s] for s,p in enumerate(proposed)]
                report['proposal_consumption_mismatches']+=sum(not a for a in agrees)
                record=dict(frame=frame,states=before,proposed=proposed,consumed=[samples[s] for s in (0,1)],
                    proposal_consumed=agrees,events=events,source_intents=entries,actor_source='teacher')
                current=[decode_shared(observations[a],schema=SCHEMA) for a in AGENTS]
                following=reference(current[0])
                writer.append(record,following);decision_index.append(record,following);frame+=1
                if frame%256==0:
                    report.update(frames=frame,seconds=time.perf_counter()-start)
                    write_json(out/'progress.json',report)
                if ko_terminal(result[2][0],result[3][0],info['hp']):
                    if weather is not None and weather != 'clear':
                        report['native_weather_at_ko'] = verify_weather(backend, weather)
                    report['terminal']=dict(terminated=True,truncated=False,hp=list(info['hp']),frame=frame,reason='NATIVE_KO')
                    break
            indexed=decision_index.finish()
            write_json(out/'decisions.json',indexed)
            writer.finish('PASS_NATIVE_KO',terminal=report['terminal'])
            game=dict(game_id=game_id,path=game_id,split=split,god_seed=seed,world_seed=report['world_seed'],
                frames=frame,terminal=report['terminal'],source_schema='god_source_chunks_v2',
                stream_sha256=hashlib.sha256((out/'source/stream.json').read_bytes()).hexdigest(),
                decision_schema=DECISION_SCHEMA,decision_index_file='decisions.json',
                decision_index_sha256=hashlib.sha256((out/'decisions.json').read_bytes()).hexdigest())
            if weather is not None and weather != 'clear':
                game['fixed_weather'] = weather
            if features is not None:
                from soku_rl.rl.event_feature_store import CONTROL, SCHEMA as FEATURE_SCHEMA, sha256
                shard = out/'bc-features.npz'
                features.finish(shard, frame)
                write_json(out/'bc-features.json', dict(
                    schema=FEATURE_SCHEMA, game_id=game_id, frames=frame, shard=shard.name,
                    sha256=sha256(shard), source_sha256=game['stream_sha256'],
                    control_contract=CONTROL, origin='LIVE_PRE_INPUT_NATIVE_KO'))
            write_json(out/'pool-game.json',dict(game=game,nodes=indexed['starts']))
            report.update(status='PASS_NATIVE_KO',frames=frame,nodes=len(indexed['starts']),
                decisions=len(indexed['decisions']),
                attack_decisions=indexed['counts']['decisions_by_category'].get('attack',0),
                decision_counts=indexed['counts'])
        del actors;gc.collect()
    except Exception as error:
        report.update(status='BLOCKED',error=repr(error))
        if writer is not None:writer.finish('BLOCKED',error=repr(error))
        if decision_index is not None:
            partial=decision_index.finish(complete=False);partial['status']='INCOMPLETE_NOT_COUNTED'
            write_json(out/'decisions-incomplete.json',partial)
        raise
    finally:
        if features is not None:
            features.close()
        report['seconds']=time.perf_counter()-start;write_json(out/'progress.json',report)
    return report


def persistent_worker(args):
    import copy
    from omegaconf import OmegaConf
    from train_takeover import game_view
    plan=json.loads(args.slot_plan.read_text())
    indices=plan['indices'];out=args.output.resolve()
    cfg=collector_config(args.config,out)
    cfg['episode']['max_frames']=NATIVE_HORIZON
    cfg['runtime']['game_directory']=str(args.game_directory.resolve())
    for key in ('SOKURL_FAST_RESET_PROVIDER','SOKURL_ISOLATED_GAME_ROOT'):os.environ.pop(key,None)
    os.environ['SOKURL_COMPACT_OBSERVATION']='0';os.environ['SOKURL_ANIMATION_PLAYERS_ONLY']='1'
    os.environ['SOKURL_GAME_DIR']=str(args.game_directory.resolve())
    OmegaConf.save(OmegaConf.create(cfg),out/'worker-effective.yaml')
    status=dict(status='RUNNING',slot=plan['slot'],completed=[],current_game=None)
    write_json(out/'worker-progress.json',status)
    try:
        if indices:
            with game_view(cfg,out,'source',args.seed,num_envs=1) as session:
                previous_pid=None
                for index in indices:
                    if (out/'stop-after-game').exists():
                        status['status']='STOPPED_AFTER_GAME';break
                    game_args=copy.copy(args);game_args.game_index=index
                    game_args.output=out/f'marisa-mirror-{index:06d}'
                    status['current_game']=index;write_json(out/'worker-progress.json',status)
                    result=one_game(game_args,session=session,previous_pid=previous_pid)
                    previous_pid=result['game_pid']
                    status['completed'].append(index)
                    write_json(out/'worker-progress.json',status)
        if status['status']=='RUNNING':status['status']='PASS_SLOT_QUOTA'
    except Exception as error:
        status.update(status='BLOCKED',error=repr(error));raise
    finally:write_json(out/'worker-progress.json',status)


def verified_game(path,index,seed):
    """Only complete, hash-bound native KO sources may count toward resume."""
    value=json.loads((path/'pool-game.json').read_text())
    report=json.loads((path/'progress.json').read_text())
    game=value['game'];terminal=game['terminal']
    if (game['game_id']!=f'marisa-mirror-{index:06d}' or game['god_seed']!=seed+index*1009
            or report['status']!='PASS_NATIVE_KO' or not terminal['terminated']
            or terminal['truncated'] or min(terminal['hp'])>0):
        raise RuntimeError(f'Invalid completed source: {path}')
    source=path/'source';manifest_path=source/'stream.json'
    if hashlib.sha256(manifest_path.read_bytes()).hexdigest()!=game['stream_sha256']:
        raise RuntimeError(f'Source manifest changed: {path}')
    manifest=json.loads(manifest_path.read_text());covered=0
    if manifest['status']!='PASS_NATIVE_KO' or manifest['frames']!=game['frames']:
        raise RuntimeError(f'Incomplete completed source: {path}')
    for chunk in manifest['chunks']:
        target=(source/chunk['path']).resolve()
        if not target.is_relative_to(source.resolve()) or chunk['start']!=covered:
            raise RuntimeError(f'Invalid source chunk path/coverage: {path}')
        if hashlib.sha256(target.read_bytes()).hexdigest()!=chunk['sha256']:
            raise RuntimeError(f'Source chunk changed: {target}')
        covered+=chunk['frames']
    if covered!=game['frames']:raise RuntimeError(f'Source coverage incomplete: {path}')
    if 'decision_index_sha256' in game:
        filename=game.get('decision_index_file','attack-decisions.json')
        if filename not in ('decisions.json','attack-decisions.json'):raise ValueError('Invalid decision index filename')
        if hashlib.sha256((path/filename).read_bytes()).hexdigest()!=game['decision_index_sha256']:
            raise RuntimeError(f'Decision index changed: {path}')
    return value,report


def coordinator(args):
    import psutil
    out=args.output.resolve()
    if out.exists():raise ValueError('Preserve existing output')
    if psutil.virtual_memory().available<6*1024**3:raise RuntimeError('Six collectors require >=6GiB available RAM at startup')
    if shutil.disk_usage(out.parent if out.parent.exists() else Path(out.anchor)).free<24*1024**3:
        raise RuntimeError('Require24GiB disk headroom on the output drive')
    gate=json.loads(args.acceptance.read_text())
    if gate.get('status')!='PASS_TRAINING_BRANCH_CONTINUATION':raise RuntimeError('Existing acceptance gate required')
    out.mkdir(parents=True);mutex=threading.Lock()
    status=dict(status='PREPARING',target_games=args.games,completed_games=0,workers=args.workers,
        termination='NATIVE_KO_ONLY',student_updates=0,native_frames=0,nodes=0,attack_decisions=0,
        index_contract=('ACTUAL_NATIVE_ATTACK_AND_CONTINUOUS_MOBILITY_PRE_0_3_6_9' if args.index_mode=='actual'
                        else 'ALL_LUA_BEHAVIOR_DECISIONS_INLINE_WITH_PRE_FRAMES_0_3_6_9'),
        previous_source_policy='Old123 games discarded by explicit user request; never counted',slots={},
        process_lifetime='ONE_GAME_PROCESS_PER_SLOT_WITH_FRESH_RESET')
    write_json(out/'progress.json',status)
    completed={}
    imported=[]
    if args.resume_from is not None:
        previous=args.resume_from.resolve()
        if not any(previous.is_relative_to(root.resolve()) for root in (ROOT/'rl/runs', STORAGE_ROOT/'runs')):
            raise ValueError('Resume must use existing project run storage')
        old_identity=json.loads((previous/'identity.json').read_text())
        if old_identity['seed']!=args.seed:raise ValueError('Resume seed identity mismatch')
        for path in sorted(previous.glob('worker-*/marisa-*/pool-game.json')):
            index=int(path.parent.name.rsplit('-',1)[1])
            if not 0<=index<args.games or index in completed:raise ValueError('Resume game identity/duplicate mismatch')
            value,report=verified_game(path.parent,index,args.seed)
            expected_schema='god_actual_execution_v1' if args.index_mode=='actual' else 'god_behavior_decisions_v1'
            if value['game'].get('decision_schema')!=expected_schema:
                raise ValueError('Resume index schema mismatch')
            target=out/f'worker-{index%args.workers}'/path.parent.name
            # Completed source evidence is immutable. Hardlinks retain the
            # original files without duplicating large source chunks.
            shutil.copytree(path.parent,target,copy_function=os.link)
            completed[index]=(target,value,report)
            imported.append(dict(game_index=index,original=str(path.parent),path=str(target.relative_to(out)),
                stream_sha256=value['game']['stream_sha256']))
        write_json(out/'resume-manifest.json',dict(source=str(previous),immutable_file_hardlinks=True,games=imported))
    status.update(completed_games=len(completed),imported_games=len(completed),
        native_frames=sum(item[2]['frames'] for item in completed.values()),
        nodes=sum(item[2]['nodes'] for item in completed.values()),
        attack_decisions=sum(item[2].get('attack_decisions',0) for item in completed.values()))
    write_json(out/'progress.json',status)
    source=args.game_directory.resolve()
    if not any(source.is_relative_to(root.resolve()) for root in (ROOT, STORAGE_ROOT)):
        raise ValueError('Private game template must be in project storage')
    games=[]
    def copy_asset(src,dst):
        if Path(src).name in ('th123a.dat','th123b.dat','th123c.dat','th105a.dat','th105b.dat','th105c.dat'):
            os.link(src,dst);return dst
        return shutil.copy2(src,dst)
    for slot in range(args.workers):
        target=out/f'runtime-{slot}'/'game'
        shutil.copytree(source,target,copy_function=copy_asset,ignore=shutil.ignore_patterns('replay'))
        # DLLs/configs are private copies, never hardlinks to mutable assets.
        shutil.copy2(ROOT/'platform/build/bridge/Release/SokuRLBridge.dll',target/'modules/SokuRLBridge/SokuRLBridge.dll')
        games.append(target)
    source_paths=[Path(__file__),ROOT/'rl/src/soku_rl/rl/source_stream.py',ROOT/'rl/src/soku_rl/rl/state_pool.py',
        ROOT/'rl/src/soku_rl/env/reward.py',ROOT/'rl/src/soku_rl/rl/attack_decisions.py',
        ROOT/'rl/src/soku_rl/rl/behavior_decisions.py',ROOT/'rl/src/soku_rl/rl/actual_execution.py',
        ROOT/'rl/src/soku_rl/policy/god/strategy_probe.py']
    if args.export_bc_features:
        source_paths.extend(ROOT/'rl/src/soku_rl/rl'/name for name in (
            'event_feature_store.py', 'danger_tokens.py', 'danger_contract.py'))
    write_json(out/'identity.json',dict(rl_sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        platform_sha=subprocess.check_output(['git','rev-parse','platform'],cwd=ROOT,text=True).strip(),dirty=True,
        source_hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths},
        seed=args.seed,index_mode=args.index_mode,export_bc_features=args.export_bc_features,
        immutable_dat_hardlinks=True,private_mutable_configs=True,game_directories=list(map(str,games)),
        resume_from=str(args.resume_from) if args.resume_from else None,imported_games=len(imported),
        process_lifetime='ONE_GAME_PROCESS_PER_SLOT_WITH_FRESH_RESET'))
    for p in source_paths:
        target=out/'source-identity'/p.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,target)
    status['status']='RUNNING';write_json(out/'progress.json',status)
    def reconcile(slot,progress):
        for index in progress['completed']:
            if index in completed:continue
            path=out/f'worker-{slot}'/f'marisa-mirror-{index:06d}'
            value,report=verified_game(path,index,args.seed)
            completed[index]=(path,value,report)
        status.update(completed_games=len(completed),
            native_frames=sum(item[2]['frames'] for item in completed.values()),
            nodes=sum(item[2]['nodes'] for item in completed.values()),
            attack_decisions=sum(item[2].get('attack_decisions',0) for item in completed.values()))
        from collections import Counter
        categories=Counter();start_categories=Counter()
        for item in completed.values():
            categories.update(item[2]['decision_counts']['decisions_by_category'])
            start_categories.update(item[2]['decision_counts']['starts_by_category'])
        status['decisions_by_category']=dict(categories)
        status['starts_by_category']=dict(start_categories)
        status['decisions']=sum(categories.values())
    def slot_loop(slot):
        folder=out/f'worker-{slot}';folder.mkdir(exist_ok=True)
        indices=remaining_assignments(args.games,args.workers,slot,completed)
        plan=folder/'slot-plan.json';write_json(plan,dict(slot=slot,indices=indices))
        command=[str(ROOT/'.venv/python.exe'),'-B',str(ROOT/'rl/run.py'),'collect_pool_ko',
            '--config',str(args.config.resolve()),'--output',str(folder),'--game-directory',str(games[slot]),
            '--games',str(args.games),'--workers',str(args.workers),'--slot-plan',str(plan),'--seed',str(args.seed)]
        command.extend(['--index-mode',args.index_mode])
        if args.export_bc_features:
            command.append('--export-bc-features')
        with (folder/'worker.stdout.log').open('wb') as stdout,(folder/'worker.stderr.log').open('wb') as stderr:
            process=subprocess.Popen(command,cwd=ROOT,stdout=stdout,stderr=stderr,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
            with mutex:
                status['slots'][str(slot)]=dict(pid=process.pid,output=str(folder),planned_games=len(indices))
                write_json(out/'progress.json',status)
            while True:
                try:code=process.wait(timeout=1)
                except subprocess.TimeoutExpired:code=None
                progress_path=folder/'worker-progress.json'
                if progress_path.exists():
                    progress=json.loads(progress_path.read_text())
                    with mutex:
                        reconcile(slot,progress)
                        status['slots'][str(slot)].update(current_game=progress['current_game'],
                            completed_here=len(progress['completed']),worker_status=progress['status'])
                        write_json(out/'progress.json',status)
                if code is not None:break
        if code!=0:
            with mutex:
                status.update(status='BLOCKED',error=f'Worker{slot} exit{code}')
                write_json(out/'progress.json',status)
            raise RuntimeError(status['error'])
    try:
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures=[executor.submit(slot_loop,s) for s in range(args.workers)]
            def stop_after_failure(future):
                if future.exception() is None:return
                with mutex:
                    status.update(status='BLOCKED',error=repr(future.exception()))
                    write_json(out/'progress.json',status)
                    for slot in range(args.workers):
                        folder=out/f'worker-{slot}';folder.mkdir(exist_ok=True)
                        write_json(folder/'stop-after-game',dict(reason='Another slot failed; retain current game'))
            for future in futures:future.add_done_callback(stop_after_failure)
            for future in futures:future.result()
        pool_games=[];nodes=[]
        for slot in range(args.workers):
            for path in sorted((out/f'worker-{slot}').glob('marisa-*/pool-game.json')):
                value=json.loads(path.read_text());game=value['game'];game['path']=str(path.parent.relative_to(out))
                pool_games.append(game);nodes.extend(value['nodes'])
        if len(pool_games)!=args.games:raise RuntimeError('Full-game quota mismatch')
        write_json(out/'pool.json',dict(schema='god_source_pool_v2',games=pool_games,nodes=nodes))
        status['status']='PASS_FULL_KO_GAME_QUOTA'
    except Exception as error:
        status.update(status='BLOCKED',error=repr(error));raise
    finally:write_json(out/'progress.json',status)


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--game-directory',type=Path,required=True)
    p.add_argument('--acceptance',type=Path);p.add_argument('--games',type=int,default=1000)
    p.add_argument('--workers',type=int,default=6);p.add_argument('--game-index',type=int)
    p.add_argument('--slot-plan',type=Path);p.add_argument('--resume-from',type=Path)
    p.add_argument('--index-mode',choices=('behavior','actual'),default='behavior')
    p.add_argument('--export-bc-features', action='store_true',
                   help='Save unshifted BC observations during the original match')
    p.add_argument('--seed',type=int,default=20261027);args=p.parse_args()
    if args.export_bc_features:
        if not args.output.resolve().is_relative_to((STORAGE_ROOT/'runs').resolve()):
            p.error('--export-bc-features requires an output directory under P:/SokuRL/runs')
        if args.index_mode != 'actual':
            p.error('--export-bc-features requires --index-mode actual for BC labels')
    elif not args.output.resolve().is_relative_to(ROOT/'rl/runs'):
        raise ValueError('Project-local output required')
    if not 1<=args.games<=1000 or not 1<=args.workers<=6:raise ValueError('Bounded collection quota required')
    if args.slot_plan is not None:
        persistent_worker(args)
    elif args.game_index is None:
        if args.acceptance is None:raise ValueError('Acceptance report required')
        coordinator(args)
    else:
        if not 0<=args.game_index<args.games:raise ValueError('Invalid global game index')
        one_game(args)


if __name__=='__main__':main()
