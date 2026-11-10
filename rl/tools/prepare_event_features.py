"""Replay frozen original inputs to prepare true1481 observations, never train.

Existing Platform observation, input and reset APIs only. Source projections
validate replay but never stand in for missing animation/object information.
"""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

from soku_rl.rl.event_feature_store import (SCHEMA, CONTROL, FeatureWriter,
    game_episodes, source_metadata, reuse_verified_cases)
from soku_rl.rl.settlement_labels import SCHEMA as LABEL_SCHEMA, check_file, load_corrected_shard, read_json, sha256
from soku_rl.rl.source_stream import SourceChunkReader, atomic_json
from soku_rl.rl.feature_progress import write_progress
from runtime_storage import STORAGE_ROOT, native_output_allowed

ROOT = Path(__file__).resolve().parents[2]


def import_live_case(out, dataset_folder, entry):
    source = (ROOT / entry['game']['source_manifest']).resolve()
    receipt = source.parent.parent / 'bc-features.json'
    if not receipt.is_file():
        return None
    metadata = source_metadata(ROOT, entry)
    live = read_json(receipt)
    origin = 'LIVE_PRE_INPUT_NATIVE_KO'
    expected = dict(schema=SCHEMA, game_id=entry['game_id'], frames=entry['game']['frames'],
                    source_sha256=entry['game']['source_sha256'], control_contract=CONTROL,
                    origin=origin, shard='bc-features.npz')
    if any(live.get(key) != value for key, value in expected.items()):
        raise ValueError(f'Live feature binding mismatch: {receipt}')
    shard = metadata['source'].parent.parent / live['shard']
    check_file(shard, live['sha256'])
    labels = load_corrected_shard(dataset_folder, entry)
    case = dict(live, split=entry['split'], labels_sha256=entry['labels_sha256'],
                valid_labels=len(labels['labels']), native_parity=origin,
                input_consumption='PASS_EVERY_FRAME_BOTH_SEATS', terminal_frame=live['frames'])
    for _ in game_episodes(shard.parent, case, dataset_folder, entry):
        pass
    target = out / (entry['game_id'] + '.npz')
    if target.exists():
        check_file(target, live['sha256'])
    else:
        os.link(shard, target)
    case['shard'] = target.name
    atomic_json(out / (entry['game_id'] + '.case.json'), case)
    return case


def local(path):
    path = Path(path).resolve()
    if not any(path.is_relative_to(root.resolve()) for root in (ROOT,STORAGE_ROOT)):
        raise ValueError('Project or P-storage paths only')
    return path


def identity(out):
    paths = [Path(__file__), ROOT/'rl/run.py', ROOT/'rl/tools/runtime_storage.py']
    for pattern in ('rl/src/soku_rl/rl/event_feature_store.py', 'rl/src/soku_rl/rl/danger_tokens.py',
                    'rl/src/soku_rl/rl/danger_contract.py', 'rl/src/soku_rl/rl/combat_context.py',
                    'rl/src/soku_rl/rl/source_stream.py', 'rl/src/soku_rl/rl/settlement_labels.py',
                    'rl/src/soku_rl/rl/feature_progress.py',
                    'rl/src/soku_rl/rl/state_pool.py', 'rl/tools/event_bc.py', 'rl/tools/train_takeover.py',
                    'rl/tools/game_runtime/observation.py', 'rl/tools/game_runtime/privileged.py',
                    'rl/src/soku_rl/env/observation/animation.py',
                    'rl/src/soku_rl/env/observation/shared_native.py',
                    'platform/src/sokurl_platform/memory.py',
                    'platform/src/sokurl_platform/native_reader.py',
                    'platform/src/sokurl_platform/native_layout.py',
                    'platform/src/sokurl_platform/special_fields.py',
                    'rl/src/soku_rl/env/observation/danger_field.py', 'rl/src/soku_rl/rl/cross_teaching.py'):
        paths.append(ROOT/pattern)
    files = {str(p.relative_to(ROOT)):sha256(p) for p in paths}
    for relative, digest in files.items():
        target = out/'code'/relative
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(ROOT/relative,target)
        check_file(target,digest)
    value = dict(rl_sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        platform_sha=subprocess.check_output(['git','rev-parse','platform'],cwd=ROOT,text=True).strip(),
        dirty=subprocess.check_output(['git','status','--porcelain','--untracked-files=no'],cwd=ROOT,text=True),
        files=files,bridge_sha256=sha256(ROOT/'platform/build/bridge/Release/SokuRLBridge.dll'))
    atomic_json(out/'identity.json',value)
    return value


def logical(keys):
    return tuple(1 if v > 0 else -1 if v < 0 else 0 for v in keys[:2]) + tuple(int(v != 0) for v in keys[2:])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',type=Path,required=True)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--game-template',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--numbers',type=int,nargs='+')
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--reset-mode',choices=('full-scene','reuse'),default='full-scene',
        help='Fixed full-scene initialization for export; reuse is explicit regression reproduction only')
    parser.add_argument('--reuse-from',type=Path,nargs='*',default=[],
        help='Prior worker output directories with accepted complete per-game receipts')
    parser.add_argument('--campaign-root',type=Path,
        help='Explicit coordinator-owned runtime paths; unrelated games still block deployment')
    args = parser.parse_args()
    out, dataset_path, config_path, template = map(local, (
        args.output,args.dataset,args.config,args.game_template))
    if not native_output_allowed(out):
        raise ValueError('Native export workspace must be under P:/SokuRL/runs; D: payloads are disabled')
    dataset = read_json(dataset_path)
    if dataset['schema'] != LABEL_SCHEMA or dataset['status'] != 'PASS':
        raise ValueError('Verified native-settlement dataset required')
    games = dataset['games']
    if args.numbers is not None:
        numbers = set(args.numbers)
        games = [g for g in games if g['number'] in numbers]
        if {g['number'] for g in games} != numbers:
            raise ValueError('Missing requested games')
    if len({g['game_id'] for g in games}) != len(games) or not games:
        raise ValueError('Unique nonempty game selection required')
    if out.exists() != args.resume:
        raise ValueError('New output required, or explicit --resume on a previous run')
    out.mkdir(parents=True,exist_ok=args.resume)
    requested = dict(schema=SCHEMA,dataset=str(dataset_path),dataset_sha256=sha256(dataset_path),
        numbers=[g['number'] for g in games],config=str(config_path),config_sha256=sha256(config_path),
        template=str(template),control_contract=CONTROL,observation_width=1481,training=False,
        reset_mode=args.reset_mode,reuse_from=[str(local(p)) for p in args.reuse_from])
    if args.resume:
        if read_json(out/'request.json') != requested:
            raise ValueError('Resume request differs from original immutable request')
        pinned = read_json(out/'identity.json')
        for relative, digest in pinned['files'].items():
            check_file(ROOT/relative,digest)
    else:
        atomic_json(out/'request.json',requested)
        identity(out)
        reuse_verified_cases(out,args.reuse_from,dataset_path.parent,games)
    started = time.perf_counter()
    report = dict(requested,status='RUNNING',cases=[],new_hooks=False,teacher_queries=0,
        sealed_test_policy='Prepared under fixed hash split; never used for model selection',
        phase_contract='All actual frame onsets0..F-1, four ragged4F streams per seat; no discarded terminal suffix',
        control_semantics='No student executor exists in original teacher replay; inactive context is factual, not a fabricated input receipt. Canonical counterfactual execution not claimed.')
    pending = []
    for entry in games:
        receipt = out/(entry['game_id']+'.case.json')
        if receipt.exists():
            case = read_json(receipt)
            for _ in game_episodes(out,case,dataset_path.parent,entry):
                pass
            report['cases'].append(case)
        else:
            case = import_live_case(out, dataset_path.parent, entry)
            if case is None:
                pending.append(entry)
            else:
                report['cases'].append(case)
    write_progress(out/'progress.json',report)
    if not pending:
        report.update(status='PASS_NATIVE_FEATURE_EXPORT', private_dll_restored=True,
                      seconds=time.perf_counter()-started)
        atomic_json(out/'report.json',report)
        return
    import psutil
    allowed_games = set()
    campaign = local(args.campaign_root) if args.campaign_root else None
    if campaign is not None:
        if not out.is_relative_to(campaign) or out.parent != campaign:
            raise ValueError('Worker output must be a direct campaign child')
        ownership = read_json(campaign/'campaign.json')
        if ownership['dataset_sha256'] != requested['dataset_sha256']:
            raise ValueError('Campaign dataset mismatch')
        allowed_games = {(local(job['output'])/'game/th123.exe').resolve() for job in ownership['jobs']}
        if (out/'game/th123.exe').resolve() not in allowed_games:
            raise ValueError('Worker not owned by campaign')
    for process in psutil.process_iter(['name','exe']):
        if (process.info['name'] or '').lower() == 'th123.exe' and (
                not process.info['exe'] or Path(process.info['exe']).resolve() not in allowed_games):
            raise RuntimeError('Unowned existing game process; no deployment')
    from event_bc import private_game
    from train_takeover import game_view
    from soku_rl.env.encoding import AGENTS
    from soku_rl.env.observation.shared_native import SCHEMA as SHARED, PUBLIC_FEATURES, decode_shared
    from soku_rl.rl.state_pool import projection,digest
    from soku_rl.rl.danger_tokens import DangerBuilder,DangerLayout
    from soku_rl.rl.cross_teaching import step_native_commands
    from omegaconf import OmegaConf
    import torch
    torch.set_num_threads(1)
    runtime = out/'game'
    if not runtime.exists():
        private_game(template,runtime)
    for name in ('SOKURL_FAST_RESET_PROVIDER','SOKURL_ISOLATED_GAME_ROOT'):
        os.environ.pop(name,None)
    os.environ.update(SOKURL_GAME_DIR=str(runtime),SOKURL_ANIMATION_PLAYERS_ONLY='1',
        SOKURL_COMPACT_OBSERVATION='0',SOKURL_COMBAT_PROVENANCE_V10='1',TEMP=str(out),TMP=str(out))
    cfg = OmegaConf.to_container(OmegaConf.load(config_path),resolve=True)
    cfg['num_envs'],cfg['output'] = 1,str(out)
    cfg['runtime']['game_directory'] = str(runtime)
    cfg['runtime']['command'] = [str(ROOT/'.venv/python.exe'),'-B',str(ROOT/'rl/tools/rollout_worker.py')]
    cfg['runtime']['cwd'] = str(ROOT)
    cfg['runtime']['fresh_reset'] = args.reset_mode == 'reuse'
    if (cfg['episode']['decision_frames'] != 1 or not cfg['episode']['shared_teacher_context'] or
            any(cfg['episode']['match'][a]['character'] != 1 for a in AGENTS) or
            cfg['runtime']['fixed_weather'] != 'clear' or not cfg['runtime']['cards_disabled']):
        raise ValueError('Existing mirror Clear/no-card/1F replay profile required')
    cfg['episode']['max_frames'] = 2147483647
    for key in ('damage_goal_win','damage_goal_milestone','damage_goal_second_milestone'):
        if cfg['episode']['combat_reward'].get(key) is not None:
            raise ValueError('Training damage threshold cannot truncate source replay')
    OmegaConf.save(OmegaConf.create(cfg),out/'effective.yaml')
    dll = runtime/'modules/SokuRLBridge/SokuRLBridge.dll'
    baseline = sha256(dll)
    writer = None
    try:
        with game_view(cfg,out,'features',20261027,num_envs=1) as (raw,interface,backend):
            for entry in pending:
                if shutil.disk_usage(out).free < 8*1024**3:
                    raise RuntimeError('Disk reserve below8GiB')
                metadata = source_metadata(ROOT,entry)
                labels = load_corrected_shard(dataset_path.parent,entry)
                source = SourceChunkReader(metadata['source'].parent,
                    expected_sha256=entry['game']['source_sha256'],cache_chunks=2)
                raw.seed(metadata['world_seed']);raw.reset()
                learning,current = raw.env,raw.observations[0]
                segment = raw.reset_infos[0]['segment']
                frame_count = entry['game']['frames']
                game_start = time.perf_counter()
                if digest(projection(decode_shared(current[AGENTS[0]],schema=SHARED))) != metadata['manifest']['initial']['digest']:
                    raise RuntimeError('Initial replay state mismatch:'+entry['game_id'])
                spool = out/(entry['game_id']+'.spool')
                shard = out/(entry['game_id']+'.npz')
                if args.resume and (spool.exists() or shard.exists()):
                    # Keep interrupted/unaccepted bytes as evidence, and never
                    # reinterpret a failed prefix as a complete accepted game.
                    attempt = str(time.time_ns())
                    spool = out/(entry['game_id']+'.spool-resume-'+attempt)
                    shard = out/(entry['game_id']+'.resume-'+attempt+'.npz')
                writer = FeatureWriter(spool,frame_count)
                builders = [[DangerBuilder(DangerLayout(0,combat_state=True,current_only=True)) for _ in (0,1)] for _ in range(4)]
                for frame in range(frame_count):
                    row = source.row(frame)
                    # Actual features precede action submission. No label or
                    # future receipt feeds the encoder, even on charge events.
                    values = []
                    for seat in (0,1):
                        native = decode_shared(current[AGENTS[seat]],schema=SHARED)
                        values.append(builders[frame%4][seat].build(current[AGENTS[seat]][:PUBLIC_FEATURES],
                            native,segment=segment,control=(0.,0.,0.,0.)))
                    writer.append(frame,values)
                    commands = dict(zip(AGENTS,row['record']['proposed']))
                    result = step_native_commands(learning,{0:commands})
                    current = result[0][0]
                    info = result[4][0][AGENTS[0]]
                    samples = {e['attacker_seat']:logical(e['native_inputs_before']) for e in info['native_combat_events']
                               if e['kind'] == 'NATIVE_INPUT_SAMPLE'}
                    if set(samples) != {0,1} or any(samples[s] != tuple(row['record']['consumed'][s]) for s in (0,1)):
                        raise RuntimeError(f'Consumed inputs mismatch:{entry["game_id"]}:{frame}')
                    actual = projection(decode_shared(current[AGENTS[0]],schema=SHARED))
                    if digest(actual) != row['reference']['digest']:
                        atomic_json(out/'parity-failure.json',dict(game_id=entry['game_id'],frame=frame+1,
                            expected=row['reference']['projection'],actual=actual))
                        raise RuntimeError(f'Replay state mismatch:{entry["game_id"]}:{frame+1}')
                    done = any(result[2][0].values()) or any(result[3][0].values())
                    if done != (frame == frame_count-1):
                        raise RuntimeError('Unexpected replay terminal boundary')
                    if (frame+1)%512 == 0:
                        write_progress(out/'live.json',dict(game_id=entry['game_id'],frame=frame+1,total=frame_count,
                            completed_games=len(report['cases']),seconds=time.perf_counter()-game_start,pid=os.getpid()))
                        if (out/'STOP').exists():
                            raise RuntimeError('Explicit stop requested for this worker only')
                        if campaign is not None and (campaign/'STOP').exists():
                            raise RuntimeError('Explicit operator campaign stop requested')
                if any(result[3][0].values()) or not any(result[2][0].values()):
                    raise RuntimeError('Original KO terminal required')
                source.verify_unchanged()
                writer.finish(shard);writer = None
                case = dict(game_id=entry['game_id'],split=entry['split'],frames=frame_count,
                    shard=shard.name,sha256=sha256(shard),source_sha256=entry['game']['source_sha256'],
                    labels_sha256=entry['labels_sha256'],valid_labels=len(labels['labels']),control_contract=CONTROL,
                    native_parity='PASS_EVERY_FRAME_INCLUDING_KO',input_consumption='PASS_EVERY_FRAME_BOTH_SEATS',
                    seconds=time.perf_counter()-game_start,compressed_bytes=shard.stat().st_size,
                    source_chunk_bytes=source.bytes_read,terminal_frame=frame_count,reset_mode=args.reset_mode)
                for _ in game_episodes(out,case,dataset_path.parent,entry):
                    pass
                atomic_json(out/(entry['game_id']+'.case.json'),case)
                report['cases'].append(case)
                write_progress(out/'progress.json',report)
                print(json.dumps(case),flush=True)
        report['status'] = 'PASS_NATIVE_FEATURE_EXPORT'
    except BaseException as error:
        if writer is not None:
            writer.close()
        report.update(status='BLOCKED',error=repr(error))
        raise
    finally:
        report.update(seconds=time.perf_counter()-started,private_dll_restored=sha256(dll)==baseline,
            counts=dict(Counter(c['split'] for c in report['cases'])),
            actual_native_frames=sum(c['frames'] for c in report['cases']),
            valid_labels=sum(c['valid_labels'] for c in report['cases']))
        atomic_json(out/'report.json',report)
        if not report['private_dll_restored']:
            raise RuntimeError('Private DLL not restored')


if __name__ == '__main__':
    main()
