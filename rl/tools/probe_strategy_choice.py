"""One native GodAI mirror, read-only branch tracing and shadow-output parity."""
import argparse
from collections import Counter,deque
from copy import copy
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

import torch
from omegaconf import OmegaConf
from train_takeover import game_view
from pilot_state_pool import prepare_config
from collect_pool_ko import NATIVE_HORIZON,ko_terminal,owned_game_pid
from soku_rl.env.encoding import AGENTS,decode_action
from soku_rl.env.observation.shared_native import SCHEMA,decode_shared,sanitize_native
from soku_rl.policy.god.package import ScriptPackage
from soku_rl.policy.god.shared_native import SharedNativeAPI
from soku_rl.policy.god.runtime import compiled_source
from soku_rl.policy.god.strategy_probe import StrategyTrace,StrategyProbeActor
from soku_rl.policy.god.command_intents import SourceCommandCompiler
from soku_rl.policy.action63 import contract
from soku_rl.rl.cross_teaching import OriginalGodPolicy,step_native_commands
from soku_rl.rl.state_pool import projection,digest
from sokurl_platform.probe_replay_commands import logical

ROOT=Path(__file__).resolve().parents[2]


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True)
    p.add_argument('--ast',type=Path,required=True);p.add_argument('--game-directory',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--seed',type=int,default=20261026)
    args=p.parse_args();out=args.output.resolve()
    if not out.is_relative_to(ROOT/'rl/runs'):raise ValueError('Project-local run required')
    out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(1)
    cfg=prepare_config(args.config,out);cfg['episode']['max_frames']=NATIVE_HORIZON
    game=out/'runtime/game'
    if shutil.disk_usage(ROOT).free<8*1024**3:raise RuntimeError('Insufficient disk reserve')
    def copy_asset(src,dst):
        if Path(src).suffix=='.dat':os.link(src,dst);return dst
        return shutil.copy2(src,dst)
    shutil.copytree(args.game_directory,game,copy_function=copy_asset,ignore=shutil.ignore_patterns('replay'))
    shutil.copy2(ROOT/'platform/build/bridge/Release/SokuRLBridge.dll',game/'modules/SokuRLBridge/SokuRLBridge.dll')
    cfg['runtime']['game_directory']=str(game)
    for key in ('SOKURL_FAST_RESET_PROVIDER','SOKURL_ISOLATED_GAME_ROOT'):os.environ.pop(key,None)
    os.environ['SOKURL_GAME_DIR']=str(game);os.environ['SOKURL_COMPACT_OBSERVATION']='0'
    os.environ['SOKURL_ANIMATION_PLAYERS_ONLY']='1'
    OmegaConf.save(OmegaConf.create(cfg),out/'effective.yaml')
    spec=cfg['rl']['kickstarting']['teacher'];package=ScriptPackage(ROOT/spec['package'],ROOT/spec['api_source'])
    metadata=json.loads((args.ast/'branches.json').read_text());script='01_marisa_main.ai'
    if hashlib.sha256(package.source(script)).hexdigest()!=metadata['original_sha256']:
        raise RuntimeError('AST source fingerprint mismatch')
    policy=OriginalGodPolicy(package,script).policy;traced_policy=copy(policy)
    traced_policy.programs=policy.programs.copy()
    for alias in package.aliases:
        if package.aliases[alias]==script:
            traced_policy.programs[alias]=compiled_source((args.ast/'instrumented.lua').read_bytes(),b'@original/'+alias)
    if isinstance(traced_policy.programs[package.resolve_name(script)],str):raise RuntimeError('Patched Lua compilation failed')
    mapping=Counter();strategy_counts=Counter();durations=[];examples=[]
    plans=gzip.open(out/'strategies.jsonl.gz','wt',encoding='utf-8')
    execution=gzip.open(out/'execution.jsonl.gz','wt',encoding='utf-8')
    def emit(plan):
        for e in plan['helper_calls']:mapping[e['ppo']['status']]+=1
        strategy_counts['root_branch_selections']+=1
        strategy_counts['same_branch_reselected']+=plan['same_branch_as_previous']
        strategy_counts['multi_helper_strategies']+=len(plan['helper_calls'])>1
        strategy_counts['has_nested_branches']+=bool(plan['nested_choices'])
        duration=plan['end_frame']-plan['decision_frame'];durations.append(duration)
        if len(examples)<12 and (duration>4 or len(plan['helper_calls'])>1):
            examples.append(dict(strategy_id=plan['strategy_id'],frame=plan['decision_frame'],end=plan['end_frame'],
                branch_line=plan['branch']['line'],helpers=len(plan['helper_calls']),
                commands=[e.get('command') for e in plan['helper_calls']],nested=len(plan['nested_choices'])))
        plans.write(json.dumps(plan,separators=(',',':'))+'\n')
    traces=[StrategyTrace(s,metadata,emit) for s in (0,1)]
    actors=[StrategyProbeActor(traced_policy,args.seed+s,trace=traces[s],api_type=SharedNativeAPI) for s in (0,1)]
    shadows=[OriginalGodPolicy(package,script).spawn(args.seed+s) for s in (0,1)]
    frame=0;histories=[deque(maxlen=10),deque(maxlen=10)];start=time.perf_counter()
    report=dict(status='RUNNING',seed=args.seed,teacher_seeds=[args.seed,args.seed+1],frames=0,
        task='ONE_NATIVE_GAME_LUA_STRATEGY_BOUNDARY_AUDIT',ppo_updates=0,
        source_metadata=metadata,action_contract=contract(),post_choice_full_state_saved=False)
    def progress():
        (out/'progress.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    progress()
    try:
        with game_view(cfg,out,'probe',args.seed,num_envs=1) as (raw,interface,backend):
            raw.reset();report['game_pid']=owned_game_pid(backend);observations=raw.observations[0]
            while True:
                native=[decode_shared(observations[a],schema=SCHEMA) for a in AGENTS]
                for s in (0,1):
                    value=projection(native[s]);histories[s].append(dict(frame=frame,projection=value,digest=digest(value)))
                    traces[s].begin_frame(frame,{r['frame']:r for r in histories[s]})
                proposed=[];entries=[];owner_before=[]
                for s,a in enumerate(AGENTS):
                    command=actors[s].act_observation(sanitize_native(native[s]))
                    shadow=shadows[s].act(observations[a]).command
                    if command!=shadow:raise RuntimeError(f'PROBE_CHANGED_ORIGINAL_INPUT:frame{frame}:seat{s}')
                    if dict(actors[s].random_logs.items())!=dict(shadows[s].actor.random_logs.items()):
                        raise RuntimeError(f'PROBE_CHANGED_ORIGINAL_RANDOM_TRACE:frame{frame}:seat{s}')
                    if actors[s].api.random_state!=shadows[s].actor.api.random_state:
                        raise RuntimeError(f'PROBE_CHANGED_RNG_STATE:frame{frame}:seat{s}')
                    proposed.append(command);entries.append(actors[s].intents(tuple(decode_action(command).inputs)))
                    owner_before.append(traces[s].strategy_id)
                result=step_native_commands(raw.env,{0:dict(zip(AGENTS,proposed))})
                info=result[4][0][AGENTS[0]];events=info['native_combat_events']
                samples={e['attacker_seat']:tuple(logical(e['native_inputs_before'])) for e in events if e['kind']=='NATIVE_INPUT_SAMPLE'}
                if set(samples)!={0,1}:raise RuntimeError('Native input consumption missing')
                execution.write(json.dumps(dict(frame=frame,proposed=proposed,
                    submitted_inputs=[tuple(decode_action(c).inputs) for c in proposed],
                    consumed_inputs=[samples[s] for s in (0,1)],strategy_ids=owner_before,
                    helper_entries=entries,passive_calls=[a.passive_events for a in actors],
                    native_events=[e for e in events if e['kind'] in ('ACTION_TRANSITION','HIT_RESOLUTION',
                        'BLOCK_HIGH_RESOLUTION','BLOCK_LOW_RESOLUTION')]),separators=(',',':'))+'\n')
                observations=result[0][0];frame+=1
                if frame%256==0:
                    report.update(frames=frame,seconds=time.perf_counter()-start);progress()
                if ko_terminal(result[2][0],result[3][0],info['hp']):
                    report['terminal']=dict(frame=frame,hp=list(info['hp']),reason='NATIVE_KO');break
            for trace in traces:trace.frame=frame;trace.close('NATIVE_KO')
        report.update(status='PASS_ONE_GAME_ORIGINAL_OUTPUT_AND_RANDOM_PARITY',frames=frame,
            strategy_counts=dict(strategy_counts),helper_ppo_mapping=dict(mapping),
            trace_counts=[dict(t.counts) for t in traces],examples=examples,
            strategy_duration_frames=dict(min=min(durations),max=max(durations),mean=sum(durations)/len(durations)),
            conclusion='Root branch selection before body execution is observed; helpers/nestedbranches share root ownership.',
            limitations=['Repeated selection of the same root branch is logged as re-evaluation, not statistical independence.',
                'A compound strategy may require multiple PPO63 actions, feedback and waits; no single-action label is fabricated.',
                'Some top-level guards call side-effecting helpers; root body callback alone may be later than those effects.',
                'Exact vocabulary mapping is not proof of input-program or native-acceptance equivalence.'])
    except Exception as error:
        for trace in traces:trace.close('CAPTURE_FAILED',complete=False)
        report.update(status='BLOCKED',frames=frame,error=repr(error));raise
    finally:
        plans.close();execution.close();report['seconds']=time.perf_counter()-start
        report['files']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
            (out/'strategies.jsonl.gz',out/'execution.jsonl.gz')}
        progress();(out/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k not in ('source_metadata','action_contract')},indent=2))


if __name__=='__main__':main()
