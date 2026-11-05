"""Matched1481 control: retain learned BC base tensors, omit only past-position MLP."""
import torch
from .position_actor_residual_bc import load_actor
from .recurrent_action63 import RecurrentAction63Policy,recurrent_policy_kwargs
from .response_window_ppo import ResponsePPO
from .ppo_reference import BoundedReference
from .position_reference_ppo import FixedPositionReference,FIXED_FACTOR

CONTRACT='same_bc1481_no_position_fixedC_narrowStun_v1'

def initialize_control(checkpoint,env,settings,seed):
    actor,payload=load_actor(checkpoint,'cpu')
    model=ResponsePPO(RecurrentAction63Policy,env,device='cpu',seed=seed,
                      policy_kwargs=recurrent_policy_kwargs(),**settings)
    model.policy.load_state_dict(actor.base.state_dict(),strict=True)
    if any(not torch.equal(v,model.policy.state_dict()[k]) for k,v in actor.base.state_dict().items()):
        raise RuntimeError('Control changed common BC weights')
    if hasattr(model.policy,'history_encoder') or model.observation_space.shape!=(1481,):
        raise RuntimeError('History channel was not removed')
    if model.policy.optimizer.state or model.num_timesteps or model._n_updates:
        raise RuntimeError('Fresh matched Adam/counters required')
    model.comparison_contract=CONTRACT
    return model,actor,payload

class NoPositionReference(FixedPositionReference):
    def __init__(self,model,data,config,*,reference=None):
        if type(model) is not ResponsePPO:raise ValueError('Matched original1481 ResponsePPO required')
        # Default SequenceActorBC remains the original1481 implementation.
        BoundedReference.__init__(self,model,data,config,reference=reference,neighbors_enabled=True)
        self.identity.update(student_contract=CONTRACT,student_observation_width=1481,
            fixed_schedule=dict(kind='constant_explicit_config',factor=FIXED_FACTOR,
                review='Only explicit performance review may change strength; never elapsed time or game count'))
        self.expand_window_supervision()
