"""Freeze-check explicit BC ->65 migration on existing causal combat histories."""
import argparse
import json
from pathlib import Path
import gymnasium as gym
import numpy as np
import torch
from gymnasium import spaces
from soku_rl.rl.card_checkpoint import initialize_card_ppo,initialize_card_from_ppo
from soku_rl.rl.action_state_history_bc import load_actor
from soku_rl.rl.factual65_policy import CardFactualPPO
from soku_rl.rl.danger_contract import ACTION63_CONTROL_INDEX as CONTROL
from soku_rl.rl.factual_history_ppo import FactualHistoryPPO
from soku_rl.rl.source_training import tree_equal


class SpaceOnly(gym.Env):
    observation_space=spaces.Box(-np.inf,np.inf,(1547,),np.float32)
    action_space=spaces.Discrete(65)


def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--contexts',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--kind',choices=('bc','ppo'),default='bc')
    args=p.parse_args();out=args.output.resolve()
    if out.exists() or not out.is_relative_to(Path('P:/SokuRL').resolve()):
        raise ValueError('Fresh P output required')
    out.mkdir(parents=True);torch.set_num_threads(1)
    settings=dict(n_steps=256,batch_size=256,n_epochs=4,learning_rate=3e-5,gamma=1.,
                  gae_lambda=.99,clip_range=.2,ent_coef=.01,verbose=0)
    initialize=initialize_card_ppo if args.kind=='bc' else initialize_card_from_ppo
    model,receipt=initialize(args.checkpoint,SpaceOnly(),settings,2026111201)
    old=load_actor(args.checkpoint)[0] if args.kind=='bc' else FactualHistoryPPO.load(args.checkpoint,device='cpu').policy
    old.set_training_mode(False);model.policy.set_training_mode(False)
    model.save(out/'initialized.zip');restored=CardFactualPPO.load(out/'initialized.zip',device='cpu')
    restored.policy.set_training_mode(False)
    if any(not torch.equal(v,restored.policy.state_dict()[k]) for k,v in model.policy.state_dict().items()):
        raise RuntimeError('Checkpoint parameter restore differs')
    if not tree_equal(model.policy.optimizer.state_dict(),restored.policy.optimizer.state_dict()):
        raise RuntimeError('Checkpoint optimizer restore differs')
    rows=[]
    for path in sorted(args.contexts.glob('*.npz'))[:4]:
        data=np.load(path);x=torch.from_numpy(data['obs']);y=x.clone();y[:,CONTROL]*=63/65
        starts=torch.as_tensor(data['episode_starts'],dtype=torch.float32)
        z=lambda:tuple(torch.zeros(1,1,256) for _ in range(2))
        with torch.no_grad():
            a,_=old.get_distribution(x,z(),starts)
            b,_=model.policy.get_distribution(y,z(),starts)
            c,_=restored.policy.get_distribution(y,z(),starts)
        a=a.distribution.probs;b=b.distribution.probs;c=c.distribution.probs
        if not torch.equal(b,c):raise RuntimeError('Causal restored probabilities differ')
        conditional=b[:,:63]/b[:,:63].sum(1,keepdim=True)
        rows.append(dict(file=str(path),rows=len(x),original_action_change=float((a.argmax(1)!=conditional.argmax(1)).float().mean()),
                         mean_card_probability=float(b[:,63:].sum(1).mean()),max_card_probability=float(b[:,63:].sum(1).max()),
                         conditional_tv=float((a-conditional).abs().sum(1).mean()/2)))
    if not rows:raise ValueError('No existing causal evaluation traces')
    receipt.update(status='PASS_MIGRATION_AND_RESTORE',histories=rows,ppo_updates=0,
                   limitation='ID residual ablation intentionally changes decisions; this is not native combat validation')
    (out/'report.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt,indent=2))


if __name__=='__main__':main()
