"""Bounded, paired offline loss-strength check; never runs the game or PPO."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from soku_rl.rl.command_supervision import StudentTeacherPPO
from soku_rl.rl.action63_teacher import Action63DAgger
from soku_rl.rl.source_training import critic_state,tree_equal
from soku_rl.rl.takeover_training import ActorBC

ROOT=Path(__file__).resolve().parents[2]


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();out=args.output.resolve()
    if out.exists() or not out.is_relative_to(ROOT/'rl/runs'):
        raise ValueError('Fresh project-local output required')
    torch.set_num_threads(2)
    contexts=json.loads((args.data/'contexts.json').read_text())
    with np.load(args.data/'rows.npz') as data:
        observations=data['observations'].copy();actions=data['actions'].copy()
    if len(contexts)!=len(actions):raise ValueError('Data/context mismatch')
    rows=[dict(action=int(a),context=c) for a,c in zip(actions,contexts,strict=True)]
    guide=object.__new__(Action63DAgger);guide.bc_weighting=dict(attack=10.,reaction=10.)
    weights=guide.bc_sample_weights(rows)
    x=torch.as_tensor(observations);y=torch.as_tensor(actions,dtype=torch.long)
    report=dict(checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        source_sha256={str(path.relative_to(ROOT)):hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (Path(__file__).resolve(),ROOT/'rl/src/soku_rl/rl/takeover_training.py',
                ROOT/'rl/src/soku_rl/rl/action63_teacher.py')},
        data_sha256={n:hashlib.sha256((args.data/n).read_bytes()).hexdigest() for n in ('rows.npz','contexts.json')},
        rows=len(rows),attack_rows=sum(r['action']<44 for r in rows),
        reaction_rows=sum(50<=r['context']['own_action']<200 for r in rows),
        modes={},scope='Four paired offline BC updates; no PPO, no game, no strength claim.')
    initial=None
    for name,sample_weights in [('baseline',None),('weighted10',weights)]:
        m=StudentTeacherPPO.load(args.checkpoint,device='cpu')
        m.policy.set_training_mode(False)
        state=copy.deepcopy(m.policy.state_dict())
        if initial is None:initial=state
        elif not tree_equal(initial,state):raise RuntimeError('Initial model mismatch')
        critic=critic_state(m.policy);adam=copy.deepcopy(m.policy.optimizer.state_dict())
        with torch.no_grad():before=m.policy.get_distribution(x).distribution.probs.clone()
        bc=ActorBC(m,.1,.001);steps=[]
        for _ in range(4):
            step=bc.step(x,y,sample_weights=sample_weights)
            m.policy.set_training_mode(False)
            with torch.no_grad():now=m.policy.get_distribution(x).distribution.probs
            tiny=torch.finfo(now.dtype).tiny
            kl=float((before*(before.clamp_min(tiny).log()-now.clamp_min(tiny).log())).sum(1).mean())
            if not np.isfinite(kl) or kl>.005:raise RuntimeError('Offline fixed-state KL guard failed')
            steps.append(dict(**step,cumulative_kl=kl))
        index=torch.arange(len(y))
        groups={}
        for group,mask in [('all',torch.ones(len(y),dtype=torch.bool)),
                ('attack',y<44),('reaction',torch.tensor([50<=r['context']['own_action']<200 for r in rows]))]:
            if mask.any():groups[group]=dict(rows=int(mask.sum()),
                target_probability_before=float(before[index,y][mask].mean()),
                target_probability_after=float(now[index,y][mask].mean()))
        isolated=tree_equal(critic,critic_state(m.policy)) and tree_equal(adam,m.policy.optimizer.state_dict())
        if not isolated:raise RuntimeError('Critic/Adam changed')
        delta=sum(float((v-m.policy.state_dict()[k]).square().sum()) for k,v in state.items())**.5
        report['modes'][name]=dict(steps=steps,groups=groups,parameter_delta_l2=delta,critic_and_adam_unchanged=isolated)
    report['status']='PASS';out.mkdir(parents=True)
    (out/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
