"""External inference adapter for Platform human play; no optimizer updates."""
import argparse
from contextlib import redirect_stdout
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys
import traceback

ROOT=Path(__file__).resolve().parents[2]


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--environment',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--sample',action='store_true')
    args=parser.parse_args()
    session=None
    audit=[]
    try:
        with redirect_stdout(sys.stderr):
            runpy.run_path(str(ROOT/'rl/run.py'))['configure']()
            import torch
            from omegaconf import OmegaConf
            from soku_rl.env import EpisodeConfig
            from soku_rl.env.wrappers.learning import LearningInterface,LearningConfig
            from soku_rl.rl.factual_history_ppo import FactualHistoryPPO
            from soku_rl.play.factual_live import PausedFactualSession
            from soku_rl.policy.god.package import ScriptPackage
            torch.set_num_threads(1);torch.manual_seed(20261109)
            cfg=OmegaConf.to_container(OmegaConf.load(args.environment),resolve=True)
            episode=EpisodeConfig.from_dict(cfg['episode'])
            if episode.observation_mode!='animation' or not episode.shared_teacher_context:
                raise ValueError('Matching animation/shared factual environment required')
            learning=LearningInterface(episode,LearningConfig(**cfg['wrappers']))
            teacher=cfg['rl']['kickstarting']['teacher']
            package=ScriptPackage(ROOT/teacher['package'],ROOT/teacher['api_source'])
            model=FactualHistoryPPO.load(args.checkpoint,device='cpu')
            model.policy.set_training_mode(False)
            source_sha=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
            session=PausedFactualSession(model,package,episode,learning,deterministic=not args.sample)
        for line in sys.stdin:
            request=json.loads(line)
            try:
                with redirect_stdout(sys.stderr):
                    kind=request['kind']
                    if kind in ('prepare', 'describe'):
                        if kind == 'prepare':
                            from event_bc import private_game
                            private_game(Path(request['template']),Path(request['game']),bridge=Path(request['bridge']))
                        result=dict(checkpoint_sha256=source_sha,observation_width=1547,actions=63,
                            decision_frames=4,model_transitions=model.num_timesteps,
                            model_updates=model._n_updates,deterministic=not args.sample,
                            bridge_sha256=hashlib.sha256(Path(request['bridge']).read_bytes()).hexdigest())
                    elif kind=='begin_match':
                        if session is not None:
                            audit.extend(session.audit);session.close()
                        session=PausedFactualSession(model,package,episode,learning,deterministic=not args.sample)
                        session.attach(request['pid'],request['seat']);result=dict(attached=True,fresh_memory=True)
                    elif kind=='end_match':
                        if request.get('settle',True):session.settle(request['frame'],request['segment'])
                        audit.extend(session.audit);session.close();session=None
                        result=dict(released=True)
                    elif kind=='attach':
                        session.attach(request['pid'],request['seat']);result=dict(attached=True)
                    elif kind=='frame':
                        result=session.frame(request['frame'],request['segment'])
                    elif kind=='settle':
                        result=session.settle(request['frame'],request['segment'])
                    elif kind=='close':
                        import numpy as np
                        if session is not None:audit.extend(session.audit)
                        np.savez_compressed(args.output/'policy-observations.npz',
                            segments=np.asarray([r[0] for r in audit],np.int64),
                            frames=np.asarray([r[1] for r in audit],np.int64),
                            actions=np.asarray([r[2] for r in audit],np.int64),
                            observations=np.asarray([r[3] for r in audit],np.float32))
                        if session is not None:session.close()
                        session=None
                        if hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()!=source_sha:
                            raise RuntimeError('Frozen source checkpoint changed')
                        result=dict(closed=True,source_unchanged=True)
                    else:raise ValueError('Unsupported policy request')
                print(json.dumps(dict(id=request['id'],ok=True,result=result)),flush=True)
                if kind=='close':break
            except BaseException:
                print(json.dumps(dict(id=request['id'],ok=False,error=traceback.format_exc())),flush=True)
                raise
    finally:
        if session:session.close()


if __name__=='__main__':main()
