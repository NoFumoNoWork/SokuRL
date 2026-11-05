"""Recorded key-node retention with explicit cross-game retrieval soft targets.

This supervises known nodes only; it never labels ordinary PPO frames as wait.
"""
from pathlib import Path
import numpy as np
import torch
from soku_rl.policy.action63 import ACTIONS
from soku_rl.rl.decision_retrieval import DecisionIndex,neighbor_distribution
from soku_rl.rl.settlement_labels import read_json,sha256


def same_state(a,b):
    if isinstance(a,torch.Tensor):return torch.equal(a,b)
    if isinstance(a,dict):return a.keys()==b.keys() and all(same_state(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):return len(a)==len(b) and all(same_state(x,y) for x,y in zip(a,b))
    return a==b


def retain_nodes(model,data,reference,source,soft,game,factor,*,chunks_per_group=None,require_all=False):
    """After all PPO epochs, update recorded nodes, then collect a fresh rollout."""
    import copy
    from collections import Counter
    from soku_rl.rl.combat_branch_bc import GROUPS
    critic={k:v.clone() for k,v in model.policy.state_dict().items() if k.startswith(('value_net.','lstm_critic.','mlp_extractor.value_net.'))}
    adam=copy.deepcopy(model.policy.optimizer.state_dict());records=[];used=Counter()
    source.coefficients={g:.1*factor for g in GROUPS};soft.coefficient=.05*factor
    for ep in data.episodes(game):
        q=reference.targets(ep)
        for group in GROUPS:
            indices=np.flatnonzero(ep['branch_masks'][group])
            for at in sorted(set((indices//256*256).tolist())):
                if chunks_per_group is not None and used[group]>=chunks_per_group:break
                end=min(at+256,len(ep['obs']))
                hard=source.step(ep,at,end,(group,));valid=(q[at:end].sum(1)>0)&ep['branch_masks'][group][at:end]
                targets=q[at:end].copy();targets[~valid]=0;kwargs=dict(soft_targets=targets)
                if at:
                    prefix_starts=np.zeros(at,np.float32);prefix_starts[0]=1
                    kwargs.update(prefix=ep['obs'][:at],prefix_starts=prefix_starts)
                starts=np.zeros(end-at,np.float32);starts[0]=int(at==0)
                result=soft.step(ep['obs'][at:end],ep['actions'][at:end],valid,starts,**kwargs)
                records.append(dict(group=group,hard=hard,soft=result,phase=ep['phase'],seat=ep['seat'],start=at,end=end))
                used[group]+=1
    if require_all and set(used)!=set(GROUPS):raise ValueError('Retention fixture must cover all strata')
    if any(not torch.equal(v,model.policy.state_dict()[k]) for k,v in critic.items()):raise RuntimeError('Critic-exclusive weights changed')
    if not same_state(adam,model.policy.optimizer.state_dict()):raise RuntimeError('Reference changed PPO Adam state')
    return records


def schedule(native_frames,transition_frames):
    if native_frames<0 or transition_frames<=0:raise ValueError('Explicit finite transition budget')
    return max(0.,1.-native_frames/transition_frames)


def equivalence_loss(logp,targets):
    """24/48F variants share probability mass: either duration is acceptable."""
    groups={}
    for i,name in enumerate(ACTIONS):
        family=name.removesuffix('_24').removesuffix('_48')
        groups.setdefault(family,[]).append(i)
    losses=torch.zeros(len(logp),device=logp.device)
    for ids in groups.values():
        mass=targets[:,ids].sum(1);rows=mass>0
        if rows.any():
            losses[rows]-=mass[rows]*torch.logsumexp(logp[rows][:,ids],dim=1)
    return losses.mean()


class KeyReference:
    def __init__(self,folder,device='cuda'):
        self.folder=Path(folder);self.report=read_json(self.folder/'report.json')
        if self.report['status']!='PASS_OFFLINE_RETRIEVAL_MEASUREMENT' or self.report['sealed_test_used']:
            raise ValueError('Accepted train-only bank required')
        self.bank=dict(np.load(self.folder/'train.npz',allow_pickle=False))
        self.sha256=sha256(self.folder/'train.npz');self.index=DecisionIndex(self.bank,device)
        self.game_ids={g:i for i,g in enumerate(self.report['selected']['train'])};self.cache={}
        self.positions={}

    def targets_at(self,episode,indices):
        """Query only requested recorded nodes; never label ordinary live frames.

        Neighbors must be in-radius and in the same offline supervision stratum.
        The stratum is not supplied to the student or used as online legality.
        """
        name=episode['game_id']
        if name not in self.game_ids:raise ValueError('Reference requires train-only nodes')
        if name not in self.positions:
            rows=np.flatnonzero(self.bank['game']==self.game_ids[name])
            mapping={(int(self.bank['seat'][j]),int(self.bank['frame'][j])):int(j) for j in rows}
            if len(mapping)!=len(rows):raise ValueError('Duplicate bank decision position')
            self.positions[name]=mapping
        indices=np.asarray(indices,dtype=np.int64)
        if indices.ndim!=1 or not len(indices) or len(indices)>64 or len(np.unique(indices))!=len(indices):
            raise ValueError('Explicit1..64 distinct recorded indices required')
        if np.any(indices<0) or np.any(indices>=len(episode['obs'])) or not episode['valid'][indices].all():
            raise ValueError('Requested reference row is not a recorded valid label')
        rows=np.array([self.positions[name][(episode['seat'],episode['phase']+4*int(i))] for i in indices])
        if not np.array_equal(self.bank['targets'][rows],episode['acceptable_actions'][indices]):
            raise ValueError('Reference/source acceptable-action identity changed')
        ids,d=self.index.query(self.bank['keys'][rows],self.bank['gates'][rows],
            excluded_games=np.full(len(rows),self.game_ids[name]),recorded_groups=self.bank['group'][rows])
        valid=(ids>=0)&(d<=self.report['radius'])
        valid &= self.bank['group'][np.maximum(ids,0)]==self.bank['group'][rows,None]
        ids=np.where(valid,ids,-1);d=np.where(valid,d,np.inf)
        q,ok=neighbor_distribution(self.bank,ids,d)
        q=q.astype(np.float32)
        return q,dict(queried=len(rows),supported=int(ok.sum()),neighbors=int(valid.sum()),
            source_rows=rows.tolist(),source_chains=self.bank['chain'][rows].tolist(),
            neighbor_rows=ids.tolist(),neighbor_distances=[[float(v) if np.isfinite(v) else None for v in row] for row in d],
            soft_targets=q.tolist(),stratum='same offline group; not a live decision gate')

    def game(self,name):
        if name in self.cache:return self.cache[name]
        if name not in self.game_ids:raise ValueError('Retention must not train validation/test nodes')
        game=self.game_ids[name];ix=np.flatnonzero(self.bank['game']==game)
        ids,d=self.index.query(self.bank['keys'][ix],self.bank['gates'][ix],excluded_games=np.full(len(ix),game))
        q,ok=neighbor_distribution(self.bank,ids,d)
        ok &= d[:,0]<=self.report['radius']
        result={}
        for i,j in enumerate(ix):
            key=(int(self.bank['seat'][j]),int(self.bank['frame'][j]))
            if key in result:raise ValueError('Duplicate bank decision position')
            result[key]=(q[i].astype(np.float32) if ok[i] else np.zeros(63,np.float32))
        self.cache[name]=result;return result

    def targets(self,episode):
        mapping=self.game(episode['game_id']);target=np.zeros((len(episode['obs']),63),np.float32)
        for i in np.flatnonzero(episode['valid']):
            key=(episode['seat'],episode['phase']+4*int(i))
            if key not in mapping:raise ValueError('Source node absent from bank')
            target[i]=mapping[key]
        return target
