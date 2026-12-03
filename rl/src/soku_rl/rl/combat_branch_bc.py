"""Separate recorded choices, native Combo followups and causal guard anchors.

This is offline loss stratification over existing facts, never game legality.
Only an execution parent's already observed BLOCK can establish a guard anchor.
"""
from collections import defaultdict
import numpy as np
import torch
from stable_baselines3.common.callbacks import BaseCallback
from sb3_contrib.common.recurrent.type_aliases import RNNStates

from soku_rl.rl.event_choice import choice_episode,objective_group
from soku_rl.rl.recurrent_action63 import SequenceActorBC

GROUPS=('decision','hit_combo','guard_anchor')
SCHEMA='recorded_hit_guard_branch_bc_v1'


def guard_block_frames(shard):
    frames=defaultdict(list)
    for block in shard['blocks']:
        event=block['event']
        if block['outcome']!='BLOCK' or len(event)!=4:
            raise ValueError('Existing native BLOCK receipt required')
        frames[(event[0],event[3],block['attack_instance'])].append(event[1])
    return frames


def label_branch(label,shard,blocks):
    objective_group(label,'native_decisions') # validate original facts/targets
    group='decision'
    if label['group']=='attack':
        fact=label['attack_context'];parent=fact['execution']['parent_root']
        if 'FOLLOWUP' in fact['damage_combo_roles']:group='hit_combo'
        if parent is not None:
            predecessor=shard['attacks'][parent]
            if predecessor['token'][:2]!=fact['token'][:2]:
                raise ValueError('Execution parent has another native owner/segment')
            if any(frame<=label['frame'] for frame in blocks[tuple(predecessor['token'])]):
                group='guard_anchor'
    return group


def branch_episode(original,shard):
    checked=choice_episode(original,'native_decisions')
    groups=np.full(len(original['valid']),'unlabelled',dtype='<U12')
    masks={name:np.zeros(len(groups),bool) for name in GROUPS}
    blocks=guard_block_frames(shard)
    for i in np.flatnonzero(checked['original_valid']):
        group=label_branch(original['contexts'][i],shard,blocks)
        masks[group][i]=True;groups[i]=group
    if not np.array_equal(sum(mask.astype(np.int8) for mask in masks.values()),
                          original['valid'].astype(np.int8)):
        raise ValueError('Original command targets must partition exactly once')
    return dict(original,branch_masks=masks,branch_groups=groups)


class BranchBC:
    """One Actor and one SGD; separately normalized causal sequence updates.

    Each stratum uses the tested SequenceActorBC prefix recomputation. Steps
    are sequential, not represented as a single simultaneous combined loss.
    """
    def __init__(self,model,learning_rate=.001,coefficients=None):
        self.bc=SequenceActorBC(model,coefficient=1,learning_rate=learning_rate)
        self.coefficients={name:1. for name in GROUPS} if coefficients is None else dict(coefficients)
        if set(self.coefficients)!=set(GROUPS) or any(
                not np.isfinite(v) or v<0 for v in self.coefficients.values()):
            raise ValueError('Explicit finite nonnegative branch coefficients required')

    def step(self,episode,start,end,groups=GROUPS):
        results={}
        for group in groups:
            if group not in GROUPS:raise ValueError('Unknown supervised branch')
            valid=episode['branch_masks'][group][start:end]
            if not valid.any() or self.coefficients[group]==0:continue
            targets=episode['acceptable_actions'][start:end].copy();targets[~valid]=False
            starts=np.zeros(end-start,np.float32);starts[0]=int(start==0)
            kwargs=dict(acceptable_actions=targets)
            if start:
                prefix_starts=np.zeros(start,np.float32);prefix_starts[0]=1
                kwargs.update(prefix=episode['obs'][:start],prefix_starts=prefix_starts)
            self.bc.coefficient=self.coefficients[group]
            result=self.bc.step(episode['obs'][start:end],episode['actions'][start:end],
                valid,starts,**kwargs)
            if not result['updated']:raise RuntimeError('Valid supervised branch did not update')
            results[group]=result
        return results


class ActualRecurrentHistory(BaseCallback):
    """Rebuild live LSTM states after PPO/BC updates from actual past inputs."""
    def __init__(self, *, replay_episode_state=None):
        super().__init__()
        self.histories = None
        self.replay_episode_state = replay_episode_state

    def _on_step(self):
        obs=self.locals['obs_tensor'].detach().cpu().numpy()
        if self.histories is None:self.histories=[[] for _ in obs]
        for lane,value in enumerate(obs):
            self.histories[lane].append(value.copy())
            if self.locals['dones'][lane]:self.histories[lane]=[]
        return True

    def _lane_state(self, policy, lane, history, initial):
        if not history:
            return initial
        device = initial.pi[0].device
        x = torch.as_tensor(np.stack(history), device=device)
        if self.replay_episode_state is not None:
            return self.replay_episode_state(policy, x, initial)
        starts = torch.zeros(len(x), device=device)
        starts[0] = 1
        _, _, state = policy._latents(x, initial, starts)
        return state

    def refresh(self,model):
        if self.histories is None:raise ValueError('No actual student history recorded')
        policy=model.policy;policy.set_training_mode(False)
        layers, _, width = policy.lstm_hidden_state_shape
        shape=(layers,len(self.histories),width)
        pi=tuple(torch.zeros(shape,device=model.device) for _ in range(2))
        vf=tuple(torch.zeros(shape,device=model.device) for _ in range(2))
        with torch.no_grad():
            for lane,history in enumerate(self.histories):
                zero=tuple(torch.zeros(layers,1,width,device=model.device) for _ in range(2))
                initial = RNNStates(zero, tuple(z.clone() for z in zero))
                state = self._lane_state(policy, lane, history, initial)
                for target,value in zip(pi,state.pi):target[:,lane:lane+1]=value
                for target,value in zip(vf,state.vf):target[:,lane:lane+1]=value
        model._last_lstm_states=RNNStates(pi,vf)


class FrozenSharedRecurrentHistory(ActualRecurrentHistory):
    """Reuse the exact completed 512-observation blocks of the frozen shared actor."""

    def __init__(self, raw, *, replay_episode_state):
        super().__init__(replay_episode_state=replay_episode_state)
        self.raw = raw
        self.prefix_states = {}

    def _on_step(self):
        result = super()._on_step()
        for slot, done in zip(self.raw.slots, self.locals['dones'], strict=True):
            if done:
                self.prefix_states.pop(slot, None)
        return result

    def _lane_state(self, policy, lane, history, initial):
        # SharedTargetCardPolicy.replay_episode_state evaluates each lane in
        # chunks of 512. Reusing only whole chunks preserves the old tensor
        # shapes and accumulation order for both feature encoding and LSTMs.
        slot = self.raw.slots[lane]
        state = self.prefix_states.get(slot, initial)
        complete = len(history) // 512 * 512
        if complete:
            state = super()._lane_state(policy, lane, history[:complete], state)
            self.prefix_states[slot] = state
            del history[:complete]
        return super()._lane_state(policy, lane, history, state)
