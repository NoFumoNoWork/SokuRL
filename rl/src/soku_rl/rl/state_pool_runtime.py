"""Prefix replay through existing public RL/Platform stepping only."""
import time
from soku_rl.env.encoding import AGENTS
from soku_rl.env.observation.shared_native import decode_shared,SCHEMA
from soku_rl.rl.cross_teaching import OriginalGodPolicy,step_native_commands
from soku_rl.rl.state_pool import projection,digest


def load_stream_game(root,game,through_frame):
    """Verified v2 chunk sources can feed the same cold-restore implementation."""
    import hashlib
    from pathlib import Path
    from soku_rl.rl.source_stream import load_prefix
    path=(Path(root)/game['path']/'source').resolve()
    if not path.is_relative_to(Path(root).resolve()):raise ValueError('Source outside pool')
    if hashlib.sha256((path/'stream.json').read_bytes()).hexdigest()!=game['stream_sha256']:
        raise RuntimeError('Source manifest changed')
    return dict(game,**load_prefix(path,through_frame))


def shared_projection(observations):
    return projection(decode_shared(observations[AGENTS[0]],schema=SCHEMA))


def restore_prefix(learning,game,node,package,report,on_observation=None,*,teacher_seats=(0,1)):
    teacher_seats=tuple(teacher_seats)
    if len(set(teacher_seats))!=len(teacher_seats) or any(s not in (0,1) for s in teacher_seats):
        raise ValueError('Explicit unique teacher seats required')
    start=time.perf_counter()
    observations,infos=learning.reset({0:game['world_seed']})
    observations=observations[0]
    references=game['references'];records=game['records']
    if digest(shared_projection(observations))!=references[0]['digest']:
        raise RuntimeError('PREFIX_FRAME_ZERO_PARITY_FAILED')
    reset_seconds=time.perf_counter()-start
    actors=[None,None]
    for s in teacher_seats:
        actors[s]=OriginalGodPolicy(package,'01_marisa_main.ai').spawn(game['god_seed']+s)
    prefix=time.perf_counter()
    if on_observation is not None:on_observation(observations,infos[0][AGENTS[0]]['segment'])
    for f in range(node['frame']):
        for s in teacher_seats:
            if actors[s].act(observations[AGENTS[s]]).command!=records[f]['proposed'][s]:
                raise RuntimeError(f'GOD_PREFIX_COMMAND_PARITY_FAILED:{f}:seat{s}')
        result=step_native_commands(learning,{0:dict(zip(AGENTS,records[f]['proposed']))})
        observations=result[0][0]
        if any(result[2][0].values()) or any(result[3][0].values()):raise RuntimeError(f'PREFIX_TERMINATED_EARLY:{f}')
        actual=shared_projection(observations)
        if digest(actual)!=references[f+1]['digest']:
            report['mismatch']=dict(frame=f+1,expected=references[f+1]['projection'],actual=actual)
            raise RuntimeError(f'PREFIX_STATE_PARITY_FAILED:{f+1}')
        if on_observation is not None:on_observation(observations,infos[0][AGENTS[0]]['segment'])
    report.update(reset_seconds=reset_seconds,prefix_seconds=time.perf_counter()-prefix,
        prefix_frames=node['frame'],node_digest=references[node['frame']]['digest'],
        prefix_input_source='RECORDED_SUBMITTED_INPUTS',teacher_seats=list(teacher_seats),
        teacher_queries=node['frame']*len(teacher_seats))
    return observations,actors,infos[0][AGENTS[0]]['segment']


def verify_suffix(learning,observations,actors,game,node,frames=8):
    for f in range(node['frame'],node['frame']+frames):
        commands=game['records'][f]['proposed']
        for s in (0,1):
            if actors[s] is not None and actors[s].act(observations[AGENTS[s]]).command!=commands[s]:
                raise RuntimeError(f'SUFFIX_LUA_PARITY_FAILED:{f}:seat{s}')
        result=step_native_commands(learning,{0:dict(zip(AGENTS,commands))});observations=result[0][0]
        if digest(shared_projection(observations))!=game['references'][f+1]['digest']:
            raise RuntimeError(f'SUFFIX_STATE_PARITY_FAILED:{f+1}')
    return frames
