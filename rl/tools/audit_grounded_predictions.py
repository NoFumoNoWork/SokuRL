"""Frozen full-history auxiliary prediction versus zero/static baselines.

These trajectories must never be passed to the optimizer. Report errors separately
for changed/unchanged HP and nonempty/empty projectile maps, not a sparse mean only.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from sb3_contrib.common.recurrent.type_aliases import RNNStates

from analyze_pressure_retention import contexts
from soku_rl.rl.grounded_ppo import GroundedPPO
from soku_rl.rl.grounding_targets import build_targets, target_statistics, GROUPS
from soku_rl.rl.danger_contract import FIGHTER_WIDTH
from soku_rl.rl.settlement_labels import sha256


def audit(checkpoint, folders, output):
    if output.exists():raise ValueError('Fresh report required')
    torch.set_num_threads(1)
    model=GroundedPPO.load(checkpoint,device='cpu')
    p=model.policy;p.set_training_mode(False)
    records=[]
    for folder in folders:
        for game, terminal, data, _ in contexts(folder):
            obs=data['obs'].astype(np.float32); starts=data['episode_starts'].astype(np.float32)
            if not starts[0] or starts[1:].any():raise ValueError('One complete causal episode required')
            frames=obs[:,8+2*FIGHTER_WIDTH].astype(np.int64)
            durations=np.diff(np.r_[frames,int(terminal['frame'])])[:,None]
            actions=data['actions'].reshape(-1,1,1)
            batch=build_targets(obs[:,None],actions,starts[:,None],durations)
            z=tuple(torch.zeros(1,1,256) for _ in range(2)); state=RNNStates(z,tuple(v.clone() for v in z))
            predictions=[]
            with torch.no_grad():
                for begin in range(0,len(obs),128):
                    end=min(begin+128,len(obs)); x=torch.from_numpy(obs[begin:end])
                    pi,_,state=p._latents(x,state,torch.from_numpy(starts[begin:end]))
                    hidden=p.state_branch.hidden_norm(p.state_branch.network[:-1](p.state_branch.inputs(x[:,:1481])))
                    pred=p.physical_head(torch.cat((pi,hidden),-1),
                        torch.from_numpy(batch['ground_actions'][begin:end,0]),
                        torch.from_numpy(batch['ground_durations'][begin:end,0]),
                        torch.from_numpy(batch['ground_prefix'][begin:end,0]))
                    predictions.append(pred.numpy())
            pred=np.concatenate(predictions)[:,None]
            target=batch['ground_targets'];valid=batch['ground_valid'].astype(bool)
            stats=target_statistics(obs[:,None],batch)
            groups={}
            for name,section in GROUPS.items():
                error=(pred[...,section]-target[...,section])**2;mask=valid[...,section]
                groups[name]={k:v.tolist() for k,v in stats['groups'][name].items()}
                groups[name]['model_mse']=(np.where(mask,error,0).sum((0,1,3))/np.maximum(mask.sum((0,1,3)),1)).tolist()
                active=(abs(target[...,section]).max(-1)>1e-7)
                for label,selected in (('nonzero',active),('zero',~active)):
                    selected=mask & selected[...,None]
                    groups[name][label]=dict(count=int(selected.sum()),mse=float(error[selected].mean()) if selected.any() else None)
            records.append(dict(source=str(folder),game=game,frames=int(terminal['frame']),decisions=len(obs),groups=groups))
    if not records:raise ValueError('No frozen histories found')
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(dict(status='PASS_MEASUREMENT',checkpoint=str(checkpoint),sha256=sha256(checkpoint),
        training_updates=0,records=records,limitations=[
            'Prediction errors are not counterfactual action values or evidence of improved play.',
            'Actual future command prefix conditions only the training-only predictor.',
            'HP is net change including weather; projectile maps exclude fighter melee.',
            'Terminal/buffer-tail successor targets are omitted, never replaced with reset states.']),indent=2),encoding='utf8')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--context',type=Path,nargs='+',required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();audit(args.checkpoint,args.context,args.output)
