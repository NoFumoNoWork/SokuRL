"""Read-only diagnostics over actual PPO buffers; never a loss or teacher."""
from pathlib import Path
import copy,gzip,json
import numpy as np
import torch
from stable_baselines3.common.callbacks import BaseCallback
from sb3_contrib.common.recurrent.type_aliases import RNNStates
from soku_rl.rl.ppo import parameter_hash
from soku_rl.rl.reference_retention import same_state
from soku_rl.rl.source_stream import atomic_json
from soku_rl.rl.policy_context_log import KINDS

def block(name):
    if name.startswith('features_extractor.'):return 'shared_encoder'
    if name.startswith(('lstm_critic.','mlp_extractor.value_net.','value_net.')):return 'critic_only'
    return 'actor_only'

def parameters(model):
    result={k:p.detach().clone() for k,p in model.policy.named_parameters()}
    if any(not torch.isfinite(v).all() for v in result.values()):raise RuntimeError('Nonfinite phase parameters')
    return result

def changes(before,after,reference=None):
    result={}
    for group in ('actor_only','shared_encoder','critic_only'):
        square=other=dot=0.
        for k in before:
            if block(k)!=group:continue
            d=(after[k]-before[k]).double();square+=float(d.square().sum())
            if reference is not None:
                r=reference[k].double();other+=float(r.square().sum());dot+=float((d*r).sum())
        result[group]=dict(delta_l2=square**.5,cosine_to_reference=dot/(square*other)**.5 if square*other else None)
    return result

def optimizer_steps(model):
    groups={g:[] for g in ('actor_only','shared_encoder','critic_only')}
    for name,p in model.policy.named_parameters():
        state=model.policy.optimizer.state.get(p,{})
        if 'step' in state:groups[block(name)].append(float(state['step']))
    return {g:dict(parameters=len(v),min=min(v) if v else 0,max=max(v) if v else 0) for g,v in groups.items()}

def value_change(a,b,target):
    d=b-a
    return dict(mean_delta=float(d.mean()),rms_delta=float(np.sqrt(np.mean(d*d))),
        p95_absolute_delta=float(np.quantile(abs(d),.95)),max_absolute_delta=float(abs(d).max()),
        mse_before_to_old_rollout_return=float(np.mean((a-target)**2)),
        mse_after_to_old_rollout_return=float(np.mean((b-target)**2)))


class TransitionPhaseAudit(BaseCallback):
    def __init__(self,folder,checkpoints=(0,7,15)):
        super().__init__();self.folder=Path(folder);self.folder.mkdir(parents=True,exist_ok=True)
        self.checkpoints=set(checkpoints);self.records=[];self.previous_reference=None

    def _save(self,model,phase):
        if self.cycle not in self.checkpoints:return None
        p=self.folder/f'cycle-{self.cycle:05d}-{phase}.zip';model.save(p)
        return dict(path=p.name,parameter_hash=parameter_hash(model.policy),ppo_updates=model._n_updates,
            timesteps=model.num_timesteps)

    def begin(self,model,cycle,history):
        self.cycle=cycle;self.before=parameters(model);self.captured=None
        self.prefix=[list(h) for h in history.histories] if history.histories is not None else [[],[]]
        self.row=dict(cycle=cycle,models={'before':self._save(model,'before')},adam_before=optimizer_steps(model))

    def _on_step(self):return True

    def _on_rollout_end(self):
        b=self.model.rollout_buffer
        if not b.full:raise RuntimeError('Phase audit needs a full actual buffer')
        self.captured={name:getattr(b,name).copy() for name in ('observations','episode_starts','values','returns')}
        v=self._values(self.model);err=float(abs(v-self.captured['values']).max())
        if err>3e-5:raise RuntimeError('Actual recurrent prefix/value reconstruction mismatch: '+str(err))
        self.row['pre_value_reconstruction_max_error']=err

    def _values(self,model):
        p=model.policy;p.set_training_mode(False);out=[]
        with torch.no_grad():
            for lane in (0,1):
                prefix=np.asarray(self.prefix[lane],np.float32).reshape(-1,1481)
                current=self.captured['observations'][:,lane]
                x=torch.as_tensor(np.concatenate((prefix,current)),device=model.device)
                s=np.concatenate((np.r_[1,np.zeros(len(prefix)-1)] if len(prefix) else np.zeros(0),self.captured['episode_starts'][:,lane]))
                starts=torch.as_tensor(s,dtype=torch.float32,device=model.device)
                zero=lambda:tuple(torch.zeros(1,1,256,device=model.device) for _ in range(2))
                _,vf,_=p._latents(x,RNNStates(zero(),zero()),starts)
                out.append(p.value_net(vf).flatten()[len(prefix):].cpu().numpy())
        result=np.stack(out,axis=1)
        if not np.isfinite(result).all():raise RuntimeError('Nonfinite phase value prediction')
        return result

    def after_ppo(self,model):
        if self.captured is None:return
        self.post=parameters(model);self.post_values=self._values(model)
        dppo={k:self.post[k]-self.before[k] for k in self.before}
        self.row.update(ppo_adam_parameter_change=changes(self.before,self.post,self.previous_reference),
            value_change_ppo=value_change(self.captured['values'],self.post_values,self.captured['returns']),
            adam_after_ppo=optimizer_steps(model))
        self.row['models']['after-ppo']=self._save(model,'after-ppo')
        self.adam=copy.deepcopy(model.policy.optimizer.state_dict());self.dppo=dppo

    def after_reference(self,model,history):
        if self.captured is None:return
        after=parameters(model);values=self._values(model)
        if not same_state(self.adam,model.policy.optimizer.state_dict()):raise RuntimeError('Reference phase changed PPO Adam')
        self.row.update(reference_sgd_parameter_change=changes(self.post,after,self.dppo),
            value_change_reference=value_change(self.post_values,values,self.captured['returns']),
            adam_after_reference=optimizer_steps(model))
        self.previous_reference={k:after[k]-self.post[k] for k in after}
        if self.row['reference_sgd_parameter_change']['critic_only']['delta_l2']!=0:
            raise RuntimeError('Reference phase changed Critic-exclusive parameters')
        self.row['models']['after-reference']=self._save(model,'after-reference')
        if self.cycle in self.checkpoints:self.row['rebuilt_lstm_max_error']=self.check_memory(model,history)
        self.records.append(self.row);atomic_json(self.folder/'records.json',self.records)

    @staticmethod
    def check_memory(model,history):
        p=model.policy;p.set_training_mode(False);error=0.
        with torch.no_grad():
            for lane,h in enumerate(history.histories):
                zero=lambda:tuple(torch.zeros(1,1,256,device=model.device) for _ in range(2))
                state=RNNStates(zero(),zero())
                for at in range(0,len(h),128):
                    x=torch.as_tensor(np.stack(h[at:at+128]),device=model.device)
                    starts=torch.zeros(len(x),device=model.device);starts[0]=int(at==0)
                    _,_,state=p._latents(x,state,starts)
                for got,want in zip((*state.pi,*state.vf),(*model._last_lstm_states.pi,*model._last_lstm_states.vf)):
                    error=max(error,float((got-want[:,lane:lane+1]).abs().max()))
        if error>3e-5:raise RuntimeError('Rebuilt actual rollout LSTM mismatch: '+str(error))
        return error


class FrozenContextWriter:
    """Copy already returned evaluation inputs/events; no labels or native reads."""
    def __init__(self,prefix,model):
        self.prefix=Path(prefix);self.prefix.parent.mkdir(parents=True,exist_ok=True)
        self.rows=[];self.hash=parameter_hash(model.policy)
        self.events=gzip.open(str(self.prefix)+'.jsonl.gz','xt',encoding='utf8')

    def append(self,obs,actions,starts,dones,info):
        index=len(self.rows);self.rows.append((obs[0].copy(),int(actions[0]),bool(starts[0]),bool(dones[0])))
        record=dict(step=index,lane=0,frame_after=info['frame'],learner_seat=info['learner_seat'],segment=info['segment'],
            events=[e for frame in info['decision_frame_infos'] for e in frame['native_combat_events'] if e['kind'] in KINDS])
        self.events.write(json.dumps(record)+'\n')

    def close(self,terminal):
        self.events.close()
        if not self.rows:return
        np.savez_compressed(str(self.prefix)+'.npz',obs=np.stack([r[0] for r in self.rows]),
            actions=np.array([r[1] for r in self.rows]),episode_starts=np.array([r[2] for r in self.rows]),
            dones=np.array([r[3] for r in self.rows]))
        atomic_json(Path(str(self.prefix)+'.json'),dict(schema='frozen_native_context_v1',terminal=terminal,
            complete=terminal is not None,parameter_hash=self.hash,policy_updates=0,
            note='Existing pre-action observations and returned public events, never expert supervision labels.'))
