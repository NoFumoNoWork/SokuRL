"""Isolated1511 Actor BC contract; legacy PPO checkpoints are not rewritten."""
from pathlib import Path
import hashlib
import torch
from torch import nn
from .position_history_encoder import PositionHistoryEncoder
from .recurrent_action63 import Action63RecurrentPPO,causal_actor_distribution

SCHEMA='position_history_actor_bc1511_v1'

class PositionHistoryActor(nn.Module):
    def __init__(self,base):
        super().__init__();self.base=base
        for p in self.base.parameters():p.requires_grad_(False)
        with torch.random.fork_rng(devices=[]):self.history_encoder=PositionHistoryEncoder()
    def set_joint(self,enabled):
        for module in (self.base.lstm_actor,self.base.mlp_extractor.policy_net,self.base.action_net):
            for p in module.parameters():p.requires_grad_(enabled)
    def action_masks(self,obs):return self.base.action_masks(obs[:,:1481])
    def get_distribution(self,obs,state,starts):
        if obs.ndim!=2 or obs.shape[1]!=1511:raise ValueError('Explicit1511 observation required')
        current=obs[:,:1481]
        features=self.base.extract_features(current)+self.history_encoder(obs[:,1481:])
        latent,state=self.base._process_sequence(features,state,starts,self.base.lstm_actor)
        return self.base._distribution(current,self.base.mlp_extractor.forward_actor(latent)),state
    def set_training_mode(self,mode):self.train(mode)

def initialize(source,device='cpu'):
    original=Action63RecurrentPPO.load(source,device='cpu')
    return PositionHistoryActor(original.policy).to(device)

def save_actor(path,actor,source,optimizer,progress):
    source=Path(source)
    payload=dict(schema=SCHEMA,source=str(source),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        actor=actor.state_dict(),optimizer=optimizer.state_dict(),progress=progress)
    temporary=Path(str(path)+'.pending');torch.save(payload,temporary);temporary.replace(path)

def load_actor(path,device='cpu'):
    payload=torch.load(path,map_location='cpu',weights_only=False)
    if payload['schema']!=SCHEMA or hashlib.sha256(Path(payload['source']).read_bytes()).hexdigest()!=payload['source_sha256']:raise ValueError('Explicit BC schema/source identity mismatch')
    actor=initialize(payload['source'],device);actor.load_state_dict(payload['actor'],strict=True)
    actor.set_joint(bool(payload['progress'].get('joint',False)))
    return actor,payload

def optimizer_for(actor,history_lr=.001):
    if not 0 < history_lr < 1:raise ValueError('Finite positive history learning rate below1 required')
    old=[p for module in (actor.base.lstm_actor,actor.base.mlp_extractor.policy_net,actor.base.action_net) for p in module.parameters()]
    return torch.optim.SGD([dict(params=actor.history_encoder.parameters(),lr=history_lr),dict(params=old,lr=.0001)],momentum=0.)

def step(actor,optimizer,episode,start,end,group,device):
    valid=episode['branch_masks'][group][start:end]
    if not valid.any():return None
    actor.set_training_mode(False);state=tuple(torch.zeros(1,1,256,device=device) for _ in range(2))
    if start:
        with torch.no_grad():
            for at in range(0,start,512):
                x=torch.as_tensor(episode['obs'][at:min(start,at+512)],device=device);s=torch.zeros(len(x),device=device);s[0]=int(at==0)
                _,state=causal_actor_distribution(actor,x,state,s)
    actor.set_training_mode(True)
    x=torch.as_tensor(episode['obs'][start:end],device=device);starts=torch.zeros(len(x),device=device);starts[0]=int(start==0)
    targets=torch.as_tensor(episode['acceptable_actions'][start:end][valid],device=device)
    if (targets&~actor.action_masks(x[valid])).any():raise ValueError('Original trusted target is not selectable')
    dist,_=causal_actor_distribution(actor,x,state,starts);lp=dist.distribution.logits[torch.as_tensor(valid,device=device)]
    loss=-torch.logsumexp(lp.masked_fill(~targets,-torch.inf),1).mean()
    if not torch.isfinite(loss):raise RuntimeError('Nonfinite position-history BC loss')
    optimizer.zero_grad(set_to_none=True);loss.backward();norm=torch.nn.utils.clip_grad_norm_([p for p in actor.parameters() if p.requires_grad],.5,error_if_nonfinite=True);optimizer.step()
    return dict(n=int(valid.sum()),nll=float(loss.detach()),gradient_norm=float(norm))
