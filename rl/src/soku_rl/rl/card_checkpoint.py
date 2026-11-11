"""Explicit BC1547/63 -> card65 initialization, never an optimizer resume.

Common tensors are copied exactly. Enemy-ID residual inputs are replaced by
their old embedding-table mean, not zero or a different real action ID. This
deliberately changes Actor behavior; the receipt must not claim policy parity.
The recurrent main encoder and Critic remain intact. Two new command heads
start with2% total probability on free decisions and receive PPO gradients.
"""
import hashlib
import math
from copy import deepcopy
from pathlib import Path

import torch

from .action_state_history_bc import load_actor
from .factual65_policy import CardFactualPolicy, CardFactualPPO
from .factual_history_ppo import FactualHistoryPolicy, FactualHistoryPPO


def migrate_bc_actor(actor, target, *, initial_card_mass=.02):
    if not isinstance(target, CardFactualPolicy) or not 0 < initial_card_mass < 1:
        raise ValueError('Explicit card policy and card probability in(0,1) required')
    card_logit=math.log(initial_card_mass/(2*(1-initial_card_mass)))
    if type(actor) is FactualHistoryPolicy:
        source=dict(actor.state_dict())
    else:
        source = dict(actor.base.state_dict())
        source.update({'history_encoder.'+k:v for k,v in actor.history_encoder.state_dict().items()})
    destination = target.state_dict()
    expanded = {'action_net.weight','action_net.bias','state_branch.network.4.weight',
                'state_branch.network.4.bias'}
    missing = {k for k in destination if k.endswith('.missing_enemy_id')}
    if set(source) != set(destination)-missing:
        raise ValueError(f'Unreviewed state schema: {set(source)^ (set(destination)-missing)}')
    copied = []
    for key, value in source.items():
        if key in expanded:
            if value.shape[0] != 63 or destination[key].shape != (65,*value.shape[1:]):
                raise ValueError(f'Unexpected expanded tensor: {key}')
            destination[key].zero_()
            destination[key][:63].copy_(value)
            if key == 'action_net.bias': destination[key][63:] = card_logit
        else:
            if value.shape != destination[key].shape:
                raise ValueError(f'Unexpected common shape: {key}')
            destination[key].copy_(value)
            copied.append(key)
    for key in missing:
        if key.startswith('state_branch.'):
            destination[key].copy_(source['state_branch.action_embedding.weight'].mean(0))
        elif key.startswith('history_encoder.'):
            destination[key].copy_(source['history_encoder.action_embedding.weight'].mean(0))
        elif key.split('.')[0] in ('features_extractor','pi_features_extractor','vf_features_extractor'):
            destination[key].zero_()
        else:
            raise ValueError(f'Unreviewed missing embedding: {key}')
    target.load_state_dict(destination,strict=True)
    if target.optimizer.state:
        raise ValueError('BC migration requires fresh optimizer')
    for key in copied:
        if not torch.equal(target.state_dict()[key].cpu(),source[key].cpu()):
            raise RuntimeError(f'Common parameter migration differs: {key}')
    return dict(schema='bc1547_to_card65_v1',copied_exact_tensors=len(copied),
                expanded_tensors=sorted(expanded),new_card_log_odds=card_logit,
                initial_free_decision_card_probability=initial_card_mass,
                enemy_id_main='retained',enemy_id_residual='old_embedding_mean',
                main_executor_feature='65 code rescaled to old63 units',
                optimizer='fresh Adam, new action/representation experiment',
                actor_parity=False,critic_parameters_exact=True)


def initialize_card_ppo(checkpoint, env, settings, seed, device='cpu'):
    path=Path(checkpoint)
    actor,_=load_actor(path,'cpu')
    model=CardFactualPPO(CardFactualPolicy,env,device=device,seed=seed,**settings)
    receipt=migrate_bc_actor(actor,model.policy)
    receipt.update(source=str(path.resolve()),source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                   seed=seed,settings=settings)
    model.card_initialization=receipt
    if model.num_timesteps or model._n_updates or model.policy.optimizer.state:
        raise RuntimeError('BC initialization unexpectedly contains PPO progress')
    return model,receipt


def migrate_optimizer(source, target):
    """Retain unchanged main/LSTM/Critic Adam states, explicitly reset changed heads.

History/current residual inputs change meaning, and expanded heads cannot have
different Adam ages per row. Reset those parameter states instead of pretending
new rows have thousands of prior optimizer steps. No unknown group fallback.
"""
    source_names={id(p):name for name,p in source.named_parameters()}
    target_named=dict(target.named_parameters())
    source_named=dict(source.named_parameters())
    reset_prefixes=('state_branch.','history_encoder.','action_net.')
    copied=[];reset=[]
    for group in source.optimizer.param_groups:
        for p in group['params']:
            name=source_names[id(p)]
            if name not in target_named:raise ValueError(f'Unmapped optimizer parameter:{name}')
            if name.startswith(reset_prefixes):
                reset.append(name);continue
            q=target_named[name]
            if p.shape!=q.shape:raise ValueError(f'Optimizer shape changed:{name}')
            if p in source.optimizer.state:
                target.optimizer.state[q]={k:v.detach().clone().to(q.device) if torch.is_tensor(v) else deepcopy(v)
                                           for k,v in source.optimizer.state[p].items()}
                copied.append(name)
    new=sorted(set(target_named)-set(source_named))
    return dict(retained_adam_parameters=copied,reset_adam_parameters=reset,new_adam_parameters=new,
                reason='Changed residual inputs and expanded action rows require explicit fresh states; unchanged main/Critic moments retained')


def initialize_card_from_ppo(checkpoint,env,settings,seed,device='cpu'):
    path=Path(checkpoint)
    source=FactualHistoryPPO.load(path,device='cpu')
    if type(source.policy) is not FactualHistoryPolicy or source.action_space.n!=63:
        raise ValueError('Exact1547/63 factual PPO checkpoint required')
    model=CardFactualPPO(CardFactualPolicy,env,device=device,seed=seed,**settings)
    receipt=migrate_bc_actor(source.policy,model.policy)
    receipt['schema']='ppo1547_to_card65_v1'
    receipt['optimizer']=migrate_optimizer(source.policy,model.policy)
    model.num_timesteps=source.num_timesteps;model._n_updates=source._n_updates
    receipt.update(source=str(path.resolve()),source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                   seed=seed,settings=settings,parent_timesteps=source.num_timesteps,parent_updates=source._n_updates,
                   rollout='Fresh BO3 matches, cleared buffers and independent zero LSTM; no midmatch resume')
    model.card_initialization=receipt
    return model,receipt
