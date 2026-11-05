"""Explicit identity-output gate migration, preserving original Adam slots."""
from copy import deepcopy
from .source_training import tree_equal

SCHEMA='frozen_source_residual_scalar_gain_v1'

def install_gate(model,radius=.25,reference=None):
    if model.policy_kwargs.get('residual_gate_radius') is not None:raise ValueError('Already gated')
    optimizer=model.policy.optimizer;old=deepcopy(optimizer.state_dict())
    branch=model.policy.state_branch
    branch.enable_connection_gain(radius)
    gate=branch.connection_gain.epsilon
    group=[g for g in optimizer.param_groups if g.get('group_name')=='state_residual_v2']
    if len(group)!=1:raise ValueError('Expected explicit residual optimizer group')
    group[0]['params'].append(gate)
    model.policy_kwargs['residual_gate_radius']=float(radius)
    if reference is not None:
        reference.bc.parameters.append(gate)
        reference.bc.optimizer.param_groups[0]['params'].append(gate)
    # The added parameter has no optimizer state; original parameter IDs/order stay.
    new=deepcopy(optimizer.state_dict());new['param_groups'][1]['params'].pop()
    if not tree_equal(old,new):raise RuntimeError('Original Adam changed during gate migration')
    return dict(schema=SCHEMA,radius=radius,alpha_initial=1.,source_residual_frozen=True,
        new_parameter='state_branch.connection_gain.epsilon',original_Adam_preserved=True,
        reference_uses_same_gate=reference is not None)

def gain(model):
    gate=model.policy.state_branch.connection_gain
    return float(1+gate.radius*gate.epsilon.detach().tanh())
