"""Past positions -> two-layer MLP -> Actor feature residual, outside LSTM.

The current position is excluded from this new branch. Existing current-state
BC weights and current observation paths retain their original semantics.
"""
from pathlib import Path
import hashlib
import numpy as np
import torch
from torch import nn
from .position_history import attach_history
from .position_history_bc import PositionHistoryActor,optimizer_for,step
from .recurrent_action63 import Action63RecurrentPPO

SCHEMA='position_actor_past_residual_bc1506_v1'
OFFSETS=(6,12,24,36,60)

class PastPositionEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.network=nn.Sequential(nn.Linear(25,64),nn.GELU(),nn.Linear(64,128))
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def forward(self,history):
        if history.shape[-1]!=25 or not torch.isfinite(history).all():
            raise ValueError('Finite25dim past-only history required')
        valid=history[...,20:]
        if not ((valid==0)|(valid==1)).all():raise ValueError('Binary past validity required')
        if (history[...,:20].reshape(*history.shape[:-1],5,4)*(1-valid.unsqueeze(-1))).any():
            raise ValueError('Missing past positions must be zero')
        return self.network(history)

def attach_past_history(episode,positions,fighter_width):
    full=attach_history(episode,positions,fighter_width)
    obs=full['obs'];history=obs[:,1481:]
    # Drop all four t=0 coordinates and its validity bit, not just its name.
    return dict(full,obs=np.concatenate((obs[:,:1481],history[:,4:24],history[:,25:30]),1),
                position_history_schema=SCHEMA)

class ActorPositionResidual(PositionHistoryActor):
    def __init__(self,base):
        nn.Module.__init__(self);self.base=base
        for parameter in base.parameters():parameter.requires_grad_(False)
        with torch.random.fork_rng(devices=[]):self.history_encoder=PastPositionEncoder()

    def get_distribution(self,obs,state,starts):
        if obs.ndim!=2 or obs.shape[1]!=1506:raise ValueError('Explicit1506 past-only residual observation required')
        current=obs[:,:1481]
        features=self.base.extract_features(current)
        latent,state=self.base._process_sequence(features,state,starts,self.base.lstm_actor)
        actor_features=self.base.mlp_extractor.forward_actor(latent)
        actor_features=actor_features+self.history_encoder(obs[:,1481:])
        return self.base._distribution(current,actor_features),state

def initialize(source,device='cpu'):
    original=Action63RecurrentPPO.load(source,device='cpu')
    return ActorPositionResidual(original.policy).to(device)

def save_actor(path,actor,source,optimizer,progress):
    source=Path(source)
    payload=dict(schema=SCHEMA,source=str(source),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                 actor=actor.state_dict(),optimizer=optimizer.state_dict(),progress=progress)
    temporary=Path(str(path)+'.pending');torch.save(payload,temporary);temporary.replace(path)

def load_actor(path,device='cpu'):
    payload=torch.load(path,map_location='cpu',weights_only=False)
    if payload['schema']!=SCHEMA or hashlib.sha256(Path(payload['source']).read_bytes()).hexdigest()!=payload['source_sha256']:
        raise ValueError('Explicit1506 past-only Actor residual schema/source required')
    actor=initialize(payload['source'],device);actor.load_state_dict(payload['actor'],strict=True)
    actor.set_joint(bool(payload['progress'].get('joint',False)))
    return actor,payload
