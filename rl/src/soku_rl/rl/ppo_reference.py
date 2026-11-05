"""Bounded recorded-node reference updates after PPO, with joint checkpointing."""
from dataclasses import dataclass,asdict,field
from pathlib import Path
import copy,time
import numpy as np
import torch
from soku_rl.rl.reference_retention import KeyReference,same_state,equivalence_loss
from soku_rl.rl.recurrent_action63 import SequenceActorBC,causal_actor_distribution
from soku_rl.rl.combat_branch_bc import GROUPS
from soku_rl.rl.ppo import parameter_hash
from soku_rl.rl.settlement_labels import read_json,sha256
from soku_rl.rl.source_stream import atomic_json

SCHEMA='bounded_recorded_reference_v2'
PROTECTED='a5396922bac9b19e9ecd6111ae8d016b0573e035875c03029df74c22d4b0abd0'

@dataclass(frozen=True)
class ReferenceConfig:
    bank:str
    bank_sha256:str
    hold_native_frames:int=131072
    decay_native_frames:int=524288
    window:int=128
    max_labels:int=32
    max_labels_per_chain:int=2
    max_source_updates:int=1
    drift_tolerance:float=.001
    learning_rate:float=.001
    seed:int=20261031
    source_weights:dict=field(default_factory=lambda:{g:.1 for g in GROUPS})
    neighbor_weights:dict=field(default_factory=lambda:{g:.05 for g in GROUPS})

    def __post_init__(self):
        if (type(self.hold_native_frames) is not int or self.hold_native_frames<0
            or type(self.decay_native_frames) is not int or self.decay_native_frames<=0
            or type(self.window) is not int or not 1<=self.window<=256
            or type(self.max_labels) is not int or not 1<=self.max_labels<=64
            or type(self.max_labels_per_chain) is not int or self.max_labels_per_chain<1
            or type(self.max_source_updates) is not int or not 1<=self.max_source_updates<=8
            or not np.isfinite(self.drift_tolerance) or self.drift_tolerance<0
            or not np.isfinite(self.learning_rate) or self.learning_rate<=0):
            raise ValueError('Explicit finite reference budget required')
        for weights in (self.source_weights,self.neighbor_weights):
            if set(weights)!=set(GROUPS) or any(not np.isfinite(v) or v<0 for v in weights.values()):
                raise ValueError('Independent finite nonnegative group weights required')
        if not any(self.source_weights.values()):raise ValueError('Recorded-source supervision must be explicit')
        if len(self.bank_sha256)!=64:raise ValueError('Pinned bank SHA256 required')

    def factor(self,frames):
        if frames<0:raise ValueError('Negative reference progress')
        return max(0.,1.-max(0,frames-self.hold_native_frames)/self.decay_native_frames)


class BoundedReference:
    def __init__(self,model,data,config,*,reference=None,neighbors_enabled=True,bc_factory=SequenceActorBC):
        self.model=model;self.data=data;self.config=config
        if type(neighbors_enabled) is not bool:raise ValueError('Explicit neighbor treatment required')
        self.neighbors_enabled=neighbors_enabled
        self.reference=reference or KeyReference(config.bank,device='cpu')
        if self.reference.sha256!=config.bank_sha256 or self.reference.report['checkpoint_sha256']!=PROTECTED:
            raise ValueError('Pinned reference bank/encoder identity mismatch')
        if set(self.reference.game_ids)!=set(data.train):raise ValueError('Reference and source train split differ')
        self.identity=dict(schema=SCHEMA,config=asdict(config),bank_sha256=self.reference.sha256,
            encoder_sha256=PROTECTED,bank_report_sha256=sha256(Path(config.bank)/'report.json'),
            data_identity=getattr(data,'reference_identity',None),neighbors_enabled=neighbors_enabled)
        self.bc=bc_factory(model,learning_rate=config.learning_rate)
        self.cycles=0;self.frames_seen=0;self.labels_seen=0;self.rng=np.random.default_rng(config.seed)
        self.order=list(map(str,self.rng.permutation(sorted(data.train))));self.cache=None;self.pending=None
        self.group_games={}
        b=self.reference.bank
        for group in GROUPS:
            ids=set(map(int,np.unique(b['game'][b['group']==group])))
            games=[g for g in self.order if self.reference.game_ids[g] in ids]
            if not games:raise ValueError('No actual training labels for '+group)
            self.group_games[group]=games

    def freeze_strength(self,factor,origin_frames):
        """Explicit schedule-only fork after strict parent restore; never reset progress."""
        if (self.pending is not None or 'fixed_schedule' in self.identity
                or type(origin_frames) is not int or origin_frames<0
                or not np.isfinite(factor) or not 0<factor<=1
                or factor!=self.config.factor(origin_frames)):
            raise ValueError('Trusted positive source schedule factor required')
        self.identity['fixed_schedule']=dict(kind='constant_at_source',factor=float(factor),origin_frames=origin_frames)

    def expand_window_supervision(self):
        """Retain sampled nodes and add existing true decisions in the same window."""
        if self.pending is not None or 'window_supervision' in self.identity:
            raise ValueError('Explicit one-time coverage fork before preparation required')
        if len(set(self.config.source_weights.values()))!=1 or len(set(self.config.neighbor_weights.values()))!=1:
            raise ValueError('Cross-group window pooling requires equal configured group weights')
        self.identity['window_supervision']='all_recorded_groups_v1'

    def factor(self,frames):
        fixed=self.identity.get('fixed_schedule')
        return fixed['factor'] if fixed is not None else self.config.factor(frames)

    def _sample(self,group):
        cfg=self.config;b=self.reference.bank;games=self.group_games[group]
        game=games[(self.cycles//len(GROUPS))%len(games)];gid=self.reference.game_ids[game]
        rows=np.flatnonzero((b['game']==gid)&(b['group']==group))
        # Select a chain uniformly first, rather than overweighting its repeated nodes.
        chain_keys=sorted(set((int(b['seat'][j]),str(b['chain'][j])) for j in rows))
        seat,chain=chain_keys[int(self.rng.integers(len(chain_keys)))];rows=rows[(b['seat'][rows]==seat)&(b['chain'][rows]==chain)]
        node=int(self.rng.choice(rows));phase=int(b['frame'][node])%4;index=int(b['frame'][node])//4
        key=(game,seat,phase)
        if self.cache is None or self.cache[0]!=key:
            ep=next((ep for ep in self.data.episodes(game) if ep['seat']==seat and ep['phase']==phase),None)
            if ep is None:raise ValueError('Recorded source episode absent')
            self.cache=(key,ep)
        ep=self.cache[1];start=index//cfg.window*cfg.window;end=min(start+cfg.window,len(ep['obs']))
        if index>=len(ep['obs']) or not ep['branch_masks'][group][index]:raise ValueError('Bank/group source alignment changed')
        positions=self.reference.positions.get(game)
        if positions is None:
            positions={(int(b['seat'][j]),int(b['frame'][j])):int(j) for j in np.flatnonzero(b['game']==gid)}
            self.reference.positions[game]=positions
        candidates=np.flatnonzero(ep['branch_masks'][group][start:end])+start
        counts={};selected=[]
        for i in self.rng.permutation(candidates):
            j=positions[(seat,phase+4*int(i))];c=str(b['chain'][j])
            if counts.get(c,0)>=cfg.max_labels_per_chain:continue
            counts[c]=counts.get(c,0)+1;selected.append(int(i))
            if len(selected)==cfg.max_labels:break
        if self.identity.get('window_supervision')=='all_recorded_groups_v1':
            # Preserve the original sample and its RNG consumption exactly. A
            # separate deterministic stream only fills extra existing labels.
            extra=np.flatnonzero(ep['valid'][start:end])+start
            local=np.random.default_rng(np.random.SeedSequence([cfg.seed,self.cycles,0x57494E]))
            for i in local.permutation(extra):
                if len(selected)>=cfg.max_labels:break
                if int(i) in selected:continue
                j=positions[(seat,phase+4*int(i))];c=str(b['chain'][j])
                if counts.get(c,0)>=cfg.max_labels_per_chain:continue
                counts[c]=counts.get(c,0)+1;selected.append(int(i))
        return ep,start,end,np.array(sorted(selected),dtype=np.int64)

    def _probe(self,ep,end,indices):
        p=self.model.policy;p.set_training_mode(False);device=self.model.device
        x=torch.as_tensor(ep['obs'][:end],device=device);starts=torch.zeros(end,device=device);starts[0]=1
        zero=tuple(torch.zeros(1,1,256,device=device) for _ in range(2))
        with torch.no_grad():
            d,_=causal_actor_distribution(p,x,zero,starts);lp=d.distribution.logits[indices]
            target=torch.as_tensor(ep['acceptable_actions'][indices],device=device)
            mass=lp.exp().masked_fill(~target,0).sum(1)
            return dict(source_probability=float(mass.mean()),source_nll=float(-mass.clamp_min(1e-30).log().mean()),
                node_nll=(-mass.clamp_min(1e-30).log()).cpu().tolist(),
                source_modal_accuracy=float(target.gather(1,lp.argmax(1)[:,None]).float().mean()))

    def prepare_cycle(self,frames):
        """Choose recorded nodes before sampling; this does not control the game."""
        self.advance(frames)
        if self.pending is not None:raise RuntimeError('Unconsumed reference preparation')
        if self.factor(frames)==0:return dict(skipped=True,seconds=0.,reason='EXPLICIT_SCHEDULE_COMPLETE')
        t=time.perf_counter();ep,start,end,indices=self._sample(GROUPS[self.cycles%len(GROUPS)])
        if not len(indices):raise ValueError('Empty recorded-node sample')
        q,query=self.reference.targets_at(ep,indices);probe=self._probe(ep,end,indices)
        self.pending=dict(cycle=self.cycles,ep=ep,start=start,end=end,indices=indices,q=q,query=query,probe=probe,
            parameters=[p.detach().clone() for p in self.bc.parameters],seconds=time.perf_counter()-t)
        return dict(group=GROUPS[self.cycles%len(GROUPS)],game=ep['game_id'],labels=len(indices),
            before_ppo=probe,seconds=self.pending['seconds'])

    def cancel_pending(self,reason):
        had=self.pending is not None;self.pending=None
        return dict(updates=0,labels=0,reason=reason,prepared_nodes_discarded=had)

    def update(self,frames):
        self.advance(frames)
        factor=self.factor(frames);group=GROUPS[self.cycles%len(GROUPS)]
        t=time.perf_counter()
        if factor==0:
            self.cycles+=1;self.pending=None
            return dict(group=group,factor=0.,updates=0,labels=0,seconds=time.perf_counter()-t,reason='EXPLICIT_SCHEDULE_COMPLETE')
        prepared=self.pending;self.pending=None
        if prepared is not None:
            if prepared['cycle']!=self.cycles:raise RuntimeError('Reference cycle identity changed')
            ep,start,end,indices=(prepared[k] for k in ('ep','start','end','indices'))
            q,query=prepared['q'],prepared['query']
        else:
            ep,start,end,indices=self._sample(group)
            q,query=self.reference.targets_at(ep,indices)
        self.cycles+=1
        if not len(indices):raise ValueError('Empty recorded-node sample')
        targets=ep['acceptable_actions'][indices];overlap=(q*targets).sum(1)
        valid=np.zeros(end-start,bool);valid[indices-start]=True
        source_targets=ep['acceptable_actions'][start:end].copy();source_targets[~valid]=False
        neighbor=np.zeros((end-start,63),np.float32);neighbor[indices-start]=q
        neighbor_valid=neighbor.sum(1)>0
        prefix=dict(prefix=ep['obs'][:start],prefix_starts=np.r_[1,np.zeros(start-1)].astype(np.float32)) if start else {}
        starts=np.zeros(end-start,np.float32);starts[0]=int(start==0)
        critic={k:v.clone() for k,v in self.model.policy.state_dict().items() if k.startswith(('value_net.','lstm_critic.','mlp_extractor.value_net.'))}
        adam=copy.deepcopy(self.model.policy.optimizer.state_dict());before=self._probe(ep,end,indices)
        preparation=time.perf_counter()-t;rows=[]
        after_ppo=[p.detach().clone() for p in self.bc.parameters]
        pre=prepared['probe'] if prepared is not None else None
        # Full-strength reference attempts to recover PPO-induced mean NLL drift.
        # As it fades, progressively more of that drift is permitted.
        target=(before['source_nll']-factor*max(0.,before['source_nll']-pre['source_nll']-self.config.drift_tolerance)) if pre else None
        self.bc.coefficient=self.config.neighbor_weights[group]*factor
        if self.neighbors_enabled and self.bc.coefficient and neighbor_valid.any():
            rows.append(dict(kind='cross_game_neighbors',**self.bc.step(ep['obs'][start:end],ep['actions'][start:end],neighbor_valid,starts,
                soft_targets=neighbor,**prefix)))
        after=self._probe(ep,end,indices)
        self.bc.coefficient=self.config.source_weights[group]*factor
        limit=self.config.max_source_updates if prepared is not None else 1
        if self.bc.coefficient:
            for at in range(limit):
                if at and after['source_nll']<=target:break
                rows.append(dict(kind='recorded_source',**self.bc.step(ep['obs'][start:end],ep['actions'][start:end],valid,starts,
                    acceptable_actions=source_targets,**prefix)))
                after=self._probe(ep,end,indices)
        if any(not torch.equal(v,self.model.policy.state_dict()[k]) for k,v in critic.items()):raise RuntimeError('Reference changed Critic-exclusive weights')
        if not same_state(adam,self.model.policy.optimizer.state_dict()):raise RuntimeError('Reference changed PPO Adam')
        self.labels_seen+=len(indices)
        delta_metrics=None
        if prepared is not None:
            ppo_sq=ref_sq=dot=0.
            for original,post,p in zip(prepared['parameters'],after_ppo,self.bc.parameters):
                dppo=(post-original).double();dref=(p.detach()-post).double()
                ppo_sq+=float(dppo.square().sum());ref_sq+=float(dref.square().sum());dot+=float((dppo*dref).sum())
            delta_metrics=dict(ppo_actor_delta_l2=ppo_sq**.5,reference_actor_delta_l2=ref_sq**.5,
                delta_cosine=dot/(ppo_sq*ref_sq)**.5 if ppo_sq*ref_sq else None,
                note='Actual Actor/shared-encoder parameter displacements, not gradient norms or a causal strength measure')
        drift=None if pre is None else before['source_nll']-pre['source_nll']
        recovery=None if target is None else dict(target_nll=target,met=after['source_nll']<=target,
            remaining_nll=max(0.,after['source_nll']-target),ppo_nll_delta=drift,
            recovered_nll=before['source_nll']-after['source_nll'],net_nll_delta=after['source_nll']-pre['source_nll'],
            unrecovered_nodes=int((np.array(after['node_nll'])>np.array(pre['node_nll'])+self.config.drift_tolerance).sum()),
            source_update_cap=self.config.max_source_updates)
        return dict(group=group,game=ep['game_id'],seat=ep['seat'],phase=ep['phase'],start=start,end=end,
            labels=len(indices),indices=indices.tolist(),labels_per_group={g:int(ep['branch_masks'][g][indices].sum()) for g in GROUPS},
            window_supervision=self.identity.get('window_supervision','sampled_group_only'),factor=factor,updates=sum(x['updated'] for x in rows),rows=rows,
            query=query,neighbor_no_source_overlap=int(((q.sum(1)>0)&(overlap==0)).sum()),
            neighbor_source_overlap_mean=float(overlap[q.sum(1)>0].mean()) if neighbor_valid.any() else None,
            before_ppo=pre,before=before,after=after,recovery=recovery,parameter_changes=delta_metrics,
            pre_ppo_prepare_seconds=prepared['seconds'] if prepared else 0.,
            prepare_seconds=preparation,seconds=time.perf_counter()-t)

    def advance(self,frames):
        if not isinstance(frames,(int,np.integer)) or frames<self.frames_seen:
            raise ValueError('Reference frame counter moved backwards or is not integral')
        self.frames_seen=int(frames)

    def save(self,folder,stem):
        if self.pending is not None:raise RuntimeError('Consume or explicitly cancel prepared reference nodes before saving')
        folder=Path(folder);model=folder/(stem+'.zip');state=folder/(stem+'-reference.pt')
        payload=dict(schema=SCHEMA,identity=self.identity,optimizer=self.bc.optimizer.state_dict(),updates=self.bc.updates,
            cycles=self.cycles,frames_seen=self.frames_seen,labels_seen=self.labels_seen,rng=self.rng.bit_generator.state,
            order=self.order,parameter_hash=parameter_hash(self.model.policy),num_timesteps=self.model.num_timesteps,
            ppo_updates=self.model._n_updates,model_sha256=sha256(model))
        torch.save(payload,state)
        atomic_json(folder/(stem+'-reference.json'),dict(schema=SCHEMA,identity=self.identity,model_sha256=sha256(model),
            state_sha256=sha256(state),parameter_hash=payload['parameter_hash'],num_timesteps=payload['num_timesteps'],
            ppo_updates=payload['ppo_updates']))

    def restore(self,folder,stem='final'):
        receipt=validate_joint(folder,self.identity,stem)
        state=torch.load(Path(folder)/(stem+'-reference.pt'),map_location='cpu',weights_only=False)
        if (state['identity']!=self.identity or state['parameter_hash']!=parameter_hash(self.model.policy)
            or state['num_timesteps']!=self.model.num_timesteps or state['ppo_updates']!=self.model._n_updates
            or state['order']!=self.order):raise ValueError('Reference/model state identity differs')
        self.bc.optimizer.load_state_dict(state['optimizer']);self.bc.updates=state['updates']
        self.cycles=state['cycles'];self.frames_seen=state['frames_seen'];self.labels_seen=state['labels_seen']
        self.rng.bit_generator.state=state['rng'];return receipt


def validate_joint(folder,identity,stem='final'):
    folder=Path(folder);receipt=read_json(folder/(stem+'-reference.json'))
    if (receipt['schema']!=SCHEMA or receipt['identity']!=identity
        or sha256(folder/(stem+'.zip'))!=receipt['model_sha256']
        or sha256(folder/(stem+'-reference.pt'))!=receipt['state_sha256']):
        raise ValueError('Joint reference checkpoint mismatch')
    return receipt
