"""Opt-in conservative native-response eligibility for recurrent PPO Actor loss.

Recent three real decisions are response CANDIDATES, not uniquely proved causes.
All chronological observations/GAE/value targets remain intact. No native reader.
"""
from collections import deque,Counter,namedtuple
from copy import deepcopy
import numpy as np
import torch
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.utils import explained_variance
from sb3_contrib.common.recurrent.type_aliases import RecurrentRolloutBufferSamples
from .recurrent_action63 import Action63RecurrentPPO,RecurrentDurationBuffer
from soku_rl.policy.action63 import HAS_ATTACK

SCHEMA='response_window_actor_eligibility_v1'
NARROW_SCHEMA='stun_only_three_decision_actor_mask_v1'
Samples=namedtuple('ResponseSamples',RecurrentRolloutBufferSamples._fields+('actor_keep',))
IndexedSamples=namedtuple('IndexedResponseSamples',Samples._fields+('rollout_indices',))

class ResponseBuffer(RecurrentDurationBuffer):
    def reset(self):
        super().reset();self.actor_keep=np.zeros((self.buffer_size,self.n_envs),np.float32);self.credit_ready=False;self.credit_flat=None
    def get(self,batch_size=None):
        if not self.credit_ready:raise RuntimeError('Response eligibility callback missing')
        if self.credit_flat is None:self.credit_flat=self.swap_and_flatten(self.actor_keep)
        yield from super().get(batch_size)
    def _get_samples(self,batch_inds,env_change,env=None):
        sample=super()._get_samples(batch_inds,env_change,env)
        sample=Samples(*sample,self.pad_and_flatten(self.credit_flat[batch_inds]))
        if getattr(self, 'include_rollout_indices', False):
            # Match the recurrent sampler's exact lane-major ordering and padding.
            return IndexedSamples(*sample, self.pad_and_flatten(batch_inds).long())
        return sample

class ResponseWindow:
    def __init__(self,lookback=3):
        if lookback!=3:raise ValueError('This pilot fixes lookback3')
        self.serial=0;self.recent={};self.items={};self.closed=set();self.responses=Counter()
    def begin(self,lane,segment,frame,action,reaction):
        self.serial+=1;ident=self.serial;key=(lane,segment)
        self.items[ident]=dict(key=key,frame=frame,action=action,attack=bool(HAS_ATTACK[action]),reaction=reaction,reasons=set())
        self.recent.setdefault(key,deque(maxlen=3)).append(ident);return ident
    def observe(self,key,seat,events,done=False):
        for event in events:
            reason=None
            if event.get('kind')=='ACTION_TRANSITION' and event.get('attacker_seat')==seat and event.get('accepted') is True and event.get('native_input_scope') and event.get('lineage')=='DIRECT':reason='NATIVE_INPUT_RESPONSE'
            elif event.get('defender_seat')==seat and event.get('hit_or_block')=='BLOCK':reason='BLOCK_RESPONSE'
            elif event.get('defender_seat')==seat and event.get('hit_or_block')=='HIT':reason='NEW_HIT_RISK'
            if reason:
                self.responses[reason]+=1
                for ident in self.recent.get(key,()):
                    d=self.items[ident]
                    if reason!='NEW_HIT_RISK' or not d['reaction']:d['reasons'].add(reason)
        if done:self.closed.add(key)
    def classify(self,ident,new):
        if not new:return False,'FORCED_CONTINUATION'
        d=self.items[ident]
        if not d['attack']:return True,'NON_ATTACK_DECISION'
        if d['reasons']:return True,'RESPONSE_CANDIDATE'
        if d['key'] not in self.closed and ident in self.recent.get(d['key'],()):return True,'PENDING_TAIL_RETAINED'
        return False,'ATTACK_WITHOUT_OBSERVED_RESPONSE_WINDOW'

class NarrowStunWindow(ResponseWindow):
    """Keep genuine commitments; screen only observed damage/guard choices.

    Native responses protect recent3 genuine choices, including forced input
    program continuation frames. No extra exemption near recovery boundaries.
    Incomplete rollout/episode tails are not declared disproven contributions.
    """
    def observe(self,key,seat,events,done=False):
        for event in events:
            reason=None
            if event.get('kind')=='ACTION_TRANSITION' and event.get('attacker_seat')==seat and event.get('accepted') is True and event.get('native_input_scope') and event.get('lineage')=='DIRECT':reason='NATIVE_INPUT_RESPONSE'
            elif event.get('defender_seat')==seat and event.get('hit_or_block')=='HIT' and event.get('counter_hit_first') is True:reason='INCOMING_NATIVE_CH'
            if reason:
                self.responses[reason]+=1
                for ident in self.recent.get(key,()):self.items[ident]['reasons'].add(reason)
        if done:self.closed.add(key)
    def classify(self,ident,new):
        if not new:return False,'FORCED_CONTINUATION'
        d=self.items[ident]
        if not d['attack']:return True,'NON_ATTACK_DECISION'
        if not d['reaction']:return True,'OUTSIDE_DAMAGE_GUARD_STATE'
        if d['reasons']:return True,'STUN_WITH_ACTION_OR_CH_RESPONSE'
        if ident in self.recent.get(d['key'],()):return True,'INCOMPLETE_THREE_DECISION_TAIL'
        return False,'STUN_ATTACK_NO_ACTION_OR_CH_IN_THREE_DECISIONS'

class ResponseCallback(BaseCallback):
    def __init__(self,view,audit_folder=None,narrow_stun=False,*,apply_response_filter=True):
        super().__init__();self.window=NarrowStunWindow() if narrow_stun else ResponseWindow();self.rows=[];self.summaries=[];self.last=[];self.view=view
        self.audit_folder=audit_folder
        self.apply_response_filter=apply_response_filter
        from .intent_commands import control_state
        original_start=view._start_decision;original_observe=view._observe_native
        def start(actions):
            states=[control_state(view.current[i],view.venv.reset_infos[i]['segment']) for i in range(view.num_envs)]
            forced=[c.attack_busy for c in view.controllers];original_start(actions);self.last=[]
            for lane,s in enumerate(states):
                reaction=(50<=s['action']<=166) if narrow_stun else (50<=s['action']<200)
                ident=None if forced[lane] else self.window.begin(lane,s['segment'],s['frame'],int(actions[lane]),reaction)
                self.last.append((ident,not forced[lane]))
        def observe(observations,rewards,dones,infos):
            for lane,info in enumerate(infos):self.window.observe((lane,info['segment']),info['learner_seat'],info['native_combat_events'],bool(dones[lane]))
            return original_observe(observations,rewards,dones,infos)
        view._start_decision=start;view._observe_native=observe
    def _on_rollout_start(self):self.rows=[]
    def _on_step(self):self.rows.append(list(self.last));return True
    def _on_rollout_end(self):
        buffer=self.model.rollout_buffer
        if not buffer.full or len(self.rows)!=buffer.buffer_size:raise RuntimeError('Incomplete response mask rollout')
        reasons=Counter();keep_rows=np.zeros((buffer.buffer_size,buffer.n_envs),np.float32);classes={}
        for step,row in enumerate(self.rows):
            for lane,(ident,new) in enumerate(row):
                keep,reason=self.window.classify(ident,new);keep_rows[step,lane]=keep;reasons[reason]+=1
                classes.setdefault(reason,[]).append(float(buffer.advantages[step,lane]))
        actor_rows = keep_rows if self.apply_response_filter else np.array(
            [[new for _, new in row] for row in self.rows], dtype=np.float32)
        if isinstance(buffer,ResponseBuffer):
            buffer.actor_keep[:]=actor_rows;buffer.credit_ready=True
        self.diagnostic_keep=keep_rows
        statistics={k:dict(n=len(v),mean=float(np.mean(v)),std=float(np.std(v)),positive_fraction=float(np.mean(np.asarray(v)>0)),absolute_sum=float(np.abs(v).sum())) for k,v in classes.items()}
        self.summaries.append(dict(counts=dict(reasons),actor_samples=int(actor_rows.sum()) if isinstance(buffer,ResponseBuffer) else int(keep_rows.sum()),critic_samples=buffer.buffer_size*buffer.n_envs,responses=dict(self.window.responses),filter_applied=isinstance(buffer,ResponseBuffer) and self.apply_response_filter,raw_advantages_by_class=statistics))
        if self.audit_folder is not None:
            self.audit_folder.mkdir(exist_ok=True)
            trace_cut = getattr(buffer, 'actor_trace_cut', None)
            np.savez_compressed(self.audit_folder/f'rollout-{len(self.summaries):03d}.npz',
                observations=buffer.observations,actions=buffer.actions,old_log_prob=buffer.log_probs,
                values=buffer.values,advantages=buffer.advantages,returns=buffer.returns,
                rewards=buffer.rewards,bootstrap_values=buffer.bootstrap_values,
                actor_rewards=getattr(buffer,'actor_rewards',buffer.rewards),
                actor_local_credit=getattr(buffer,'actor_local_credit',np.zeros_like(buffer.rewards,dtype=bool)),
                actor_trace_cut=np.zeros_like(buffer.rewards,dtype=bool) if trace_cut is None else trace_cut,
                bootstrap_dones=buffer.bootstrap_dones,gamma=buffer.gamma,gae_lambda=buffer.gae_lambda,
                critic_gae_lambda=getattr(buffer,'critic_gae_lambda',buffer.gae_lambda),
                actor_keep=actor_rows,diagnostic_class=np.asarray([
                    [self.window.classify(ident,new)[1] for ident,new in row] for row in self.rows]),
                episode_starts=buffer.episode_starts,hidden_states_pi=buffer.hidden_states_pi,
                cell_states_pi=buffer.cell_states_pi,hidden_states_vf=buffer.hidden_states_vf,
                cell_states_vf=buffer.cell_states_vf,durations=buffer.durations,diagnostic_keep=keep_rows)

class ResponsePPO(Action63RecurrentPPO):
    def _setup_model(self):
        super()._setup_model();shape=(self.n_steps,1,self.n_envs,256)
        self.rollout_buffer=ResponseBuffer(self.n_steps,self.observation_space,self.action_space,shape,self.device,gamma=self.gamma,gae_lambda=self.gae_lambda,n_envs=self.n_envs)
    def train(self):
        # Same local SB3 recurrent PPO objective, with separate Actor and value masks.
        self.policy.set_training_mode(True);self._update_learning_rate(self.policy.optimizer)
        churn = getattr(self, "teacher_churn_batch", None)
        churn_losses = []
        if churn is not None:
            churn.begin(self.policy)
        clip=self.clip_range(self._current_progress_remaining);clip_vf=self.clip_range_vf(self._current_progress_remaining) if self.clip_range_vf is not None else None
        entropies=[];policies=[];values_log=[];fractions=[];kls=[];losses=[];keep_training=True
        opponent_audit=getattr(self,'opponent_gradient_audit',None)
        phase_reference_loss = getattr(self, 'corner_reference_loss', None)
        for epoch in range(self.n_epochs):
            for data in self.rollout_buffer.get(self.batch_size):
                actions=data.actions.long().flatten();valid=data.mask>1e-8;actor=valid&(data.actor_keep>0.5)
                if phase_reference_loss is None:
                    values,logp,entropy=self.policy.evaluate_actions(data.observations,actions,data.lstm_states,data.episode_starts)
                else:
                    values, dist = self.policy.evaluate_actor_critic(data.observations, data.lstm_states, data.episode_starts)
                    logp, entropy = dist.log_prob(actions), dist.entropy()
                values=values.flatten();adv=data.advantages
                if self.normalize_advantage and int(actor.sum()) > 1:
                    selected = adv[actor]
                    if getattr(self, "preserve_advantage_sign", False):
                        # Use the same units without turning negative credit into positive credit.
                        adv = adv / selected.square().mean().sqrt().clamp_min(1e-8)
                    else:
                        adv = (adv - selected.mean()) / (selected.std() + 1e-8)
                ratio=torch.exp(logp-data.old_log_prob)
                credit_probe=getattr(self,'credit_assignment_audit',None)
                if credit_probe is not None:
                    credit_probe.record_minibatch(epoch,actions,actor,data.advantages,adv,ratio,
                                                  data.old_log_prob,data.old_values,clip)
                if actor.any():
                    policy=-torch.minimum(adv*ratio,adv*torch.clamp(ratio,1-clip,1+clip))[actor].mean()
                    ent=-entropy[actor].mean() if entropy is not None else logp[actor].mean()
                    fraction=((ratio-1).abs()>clip).float()[actor].mean()
                    with torch.no_grad():kl=((torch.exp(logp-data.old_log_prob)-1)-(logp-data.old_log_prob))[actor].mean().item()
                else:policy=values.sum()*0;ent=policy;fraction=policy.detach();kl=0.
                prediction=values if clip_vf is None else data.old_values+torch.clamp(values-data.old_values,-clip_vf,clip_vf)
                value=((data.returns-prediction)**2)[valid].mean();loss=policy+self.ent_coef*ent+self.vf_coef*value
                # Default-off extension: real-observation PPO ratios and returns
                # above are untouched. Auxiliary future targets are loss-only.
                auxiliary = getattr(self, 'representation_loss', None)
                if auxiliary is not None:
                    loss = loss + auxiliary(data, actor_objective=policy+self.ent_coef*ent)
                if churn is not None:
                    penalty = churn.loss(self.policy)
                    if penalty is not None:
                        amount = penalty.detach().item()
                        if not np.isfinite(amount):
                            raise RuntimeError("Nonfinite teacher churn loss")
                        churn_losses.append(amount)
                        if amount > 0:
                            loss = loss + churn.config.coefficient * penalty
                policies.append(policy.item());entropies.append(ent.item());values_log.append(value.item());fractions.append(fraction.item());kls.append(kl);losses.append(loss.item())
                if not torch.isfinite(loss):raise RuntimeError('Nonfinite filtered PPO loss')
                if self.target_kl is not None and kl>1.5*self.target_kl:keep_training=False;break
                if phase_reference_loss is not None:
                    loss = loss + phase_reference_loss(data, dist.distribution, actor)
                    if not torch.isfinite(loss):
                        raise RuntimeError('Nonfinite phase-reference PPO loss')
                    losses[-1] = loss.item()
                audited=opponent_audit is not None and epoch==0
                if audited:
                    opponent_audit.capture(data, actor, valid, adv, ratio, clip, entropy, logp, prediction)
                self.policy.optimizer.zero_grad()
                loss.backward()
                if audited:
                    opponent_audit.before_step()
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(),self.max_grad_norm)
                self.policy.optimizer.step()
                if audited:
                    opponent_audit.after_step()
            self._n_updates+=1
            if not keep_training:break
        for key,items in [('entropy_loss',entropies),('policy_gradient_loss',policies),('value_loss',values_log),('clip_fraction',fractions),('approx_kl',kls),('loss',losses)]:self.logger.record('train/'+key,float(np.mean(items)))
        old_values = self.rollout_buffer.values.flatten().astype(np.float64)
        targets = self.rollout_buffer.returns.flatten().astype(np.float64)
        ev = float("nan") if np.ptp(targets) == 0 else explained_variance(old_values, targets)
        self.logger.record('train/explained_variance', ev)
        self.logger.record('train/n_updates',self._n_updates);self.logger.record('train/clip_range',clip)
        self.logger.record('train/actor_eligible_fraction',float(self.rollout_buffer.actor_keep.mean()))
        if churn is not None:
            self.teacher_churn_report = churn.audit(self.policy)
            self.teacher_churn_report["mean_minibatch_penalty"] = float(np.mean(churn_losses)) if churn_losses else 0.
            for key in ("protected", "violations", "max_log_mass_drop", "mean_minibatch_penalty"):
                if key in self.teacher_churn_report:
                    self.logger.record("train/teacher_churn_" + key, self.teacher_churn_report[key])

