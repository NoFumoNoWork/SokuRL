"""Explicit1506 deployment of the learned past-position Actor BC adapter.

Only existing decoded position fields are reused. The Actor gets native-frame
history; the Critic and spatial encoder continue to see the original1481 inputs.
"""
from collections import deque
import numpy as np
import torch
from gymnasium import spaces
from stable_baselines3.common.vec_env import VecEnvWrapper
from sb3_contrib import RecurrentPPO
from sb3_contrib.common.recurrent.policies import RecurrentActorCriticPolicy
from .recurrent_action63 import RecurrentAction63Policy,RecurrentDurationBuffer,recurrent_policy_kwargs
from .position_actor_residual_bc import PastPositionEncoder,load_actor
from .position_history import encode_history
from .danger_tokens import DangerTokenFeatures,DangerLayout
from .danger_contract import FIGHTER_WIDTH
from .state_residual import NormalizedCurrentStateBranch
from soku_rl.env.observation.shared_native import decode_shared,SCHEMA

CONTRACT='past_position_actor_residual_ppo1506_v1'

class CurrentFeatures1506(DangerTokenFeatures):
    input_width = 1506

    def __init__(self,observation_space,**kwargs):
        if observation_space.shape!=(self.input_width,):raise ValueError('History observation width differs')
        super().__init__(spaces.Box(-np.inf,np.inf,(1481,),np.float32),**kwargs)
    def forward(self,obs):return super().forward(obs[:,:1481])

class PositionResidualPolicy(RecurrentActorCriticPolicy):
    input_width = 1506
    features_type = CurrentFeatures1506
    history_encoder_type = PastPositionEncoder

    def __init__(self,observation_space,action_space,lr_schedule,**kwargs):
        super().__init__(observation_space,action_space,lr_schedule,**kwargs)
        if (observation_space.shape!=(self.input_width,) or action_space.n!=63
                or not self.share_features_extractor or self.shared_lstm
                or self.lstm_critic is None or self.lstm_actor.hidden_size!=256
                or self.lstm_actor.num_layers!=1 or self.features_dim!=128
                or self.optimizer_class is not torch.optim.Adam
                or type(self.features_extractor) is not self.features_type
                or self.features_extractor.layout!=DangerLayout(0,combat_state=True,current_only=True)):
            raise ValueError('Explicit1506/63/current spatial features/separate LSTM256 required')
        with torch.random.fork_rng(devices=[]):
            self.state_branch=NormalizedCurrentStateBranch(self.features_extractor.context_scale)
            self.history_encoder=self.history_encoder_type()
        branch=list(self.state_branch.parameters());ids={id(p) for p in branch}
        self.optimizer=self.optimizer_class([
            dict(params=[p for p in self.parameters() if id(p) not in ids],group_name='main'),
            dict(params=branch,group_name='state_residual_v2',eps=1e-8),
        ],lr=lr_schedule(1),**self.optimizer_kwargs)
    def action_masks(self,obs):return RecurrentAction63Policy.action_masks(self,obs[:,:1481])
    def _distribution(self,obs,latent):return RecurrentAction63Policy._distribution(self,obs[:,:1481],latent)
    def _latents(self,obs,states,starts):
        pi,vf,following=RecurrentAction63Policy._latents(self,obs,states,starts)
        return pi+self.history_encoder(obs[:,1481:]),vf,following
    def get_distribution(self,obs,state,starts):
        features=self.extract_features(obs)
        latent,state=self._process_sequence(features,state,starts,self.lstm_actor)
        pi=self.mlp_extractor.forward_actor(latent)+self.history_encoder(obs[:,1481:])
        return self._distribution(obs,pi),state
    forward=RecurrentAction63Policy.forward
    evaluate_actions=RecurrentAction63Policy.evaluate_actions
    _get_action_dist_from_latent=RecurrentAction63Policy._get_action_dist_from_latent

def policy_kwargs():
    kwargs=recurrent_policy_kwargs();kwargs['features_extractor_class']=CurrentFeatures1506
    return kwargs

class PositionResidualPPO(RecurrentPPO):
    def _setup_model(self):
        super()._setup_model()
        if type(self.policy) is not PositionResidualPolicy or self.gamma!=1:
            raise ValueError('Explicit position-residual PPO policy and gamma1 required')
        self.rollout_buffer=RecurrentDurationBuffer(self.n_steps,self.observation_space,
            self.action_space,(self.n_steps,1,self.n_envs,256),self.device,
            gamma=self.gamma,gae_lambda=self.gae_lambda,n_envs=self.n_envs)

def initialize_from_bc(checkpoint,env,settings,seed):
    actor,payload=load_actor(checkpoint,'cpu')
    model=PositionResidualPPO(PositionResidualPolicy,env,device='cpu',seed=seed,
                              policy_kwargs=policy_kwargs(),**settings)
    state=dict(actor.base.state_dict())
    state.update({'history_encoder.'+k:v for k,v in actor.history_encoder.state_dict().items()})
    model.policy.load_state_dict(state,strict=True)
    if model.policy.optimizer.state or model.num_timesteps or model._n_updates:
        raise RuntimeError('BC migration requires fresh Adam and empty PPO counters')
    model.position_history_contract=CONTRACT
    return model,actor,payload

class PositionRing:
    def __init__(self):self.rows=deque(maxlen=61);self.frame=None
    def clear(self):self.rows.clear();self.frame=None
    def add(self,frame,positions):
        p=np.asarray(positions,np.float32)
        if type(frame) is not int or frame<0 or p.shape!=(4,) or not np.isfinite(p).all():
            raise ValueError('Integer native frame and finite four-position vector required')
        if frame==self.frame:
            if not np.array_equal(self.rows[-1],p):raise ValueError('Conflicting positions at same native frame')
            return
        if self.frame is not None and frame!=self.frame+1:raise ValueError('Missing native position frame; no interpolation')
        self.rows.append(p.copy());self.frame=frame
    def vector(self):
        if not self.rows:raise ValueError('No position history')
        full=encode_history(np.stack(self.rows),np.asarray([len(self.rows)-1],np.int64))[0]
        return np.concatenate((full[4:24],full[25:30]))

class PositionHistoryView(VecEnvWrapper):
    """Append exact per-frame positions via the existing command observer hook."""
    input_width = 1506
    ring_type = PositionRing

    def __init__(self,venv):
        if venv.observation_space.shape!=(1481,) or venv.frame_observer is not None:
            raise ValueError('Unmodified1481 command view with free RL observer required')
        super().__init__(venv,observation_space=spaces.Box(-np.inf,np.inf,(self.input_width,),np.float32))
        self.rings=[self.ring_type() for _ in range(self.num_envs)]
        self.terminals={};venv.frame_observer=self._frame
        self.position_samples=0
    @staticmethod
    def native_record(native):
        return [p[k] for p in native.players for k in ('x','y')]

    @staticmethod
    def observation_record(row):
        return row[[8,9,8+FIGHTER_WIDTH,9+FIGHTER_WIDTH]]

    def _frame(self,lane,previous,following,done,info):
        native=decode_shared(following,schema=SCHEMA)
        p=self.native_record(native)
        self.rings[lane].add(int(native.world['frame']),p);self.position_samples+=1
        if done:
            self.terminals[lane]=(self.rings[lane].frame,self.rings[lane].vector())
            self.rings[lane].clear()
    def _append(self,obs,dones=None,infos=None):
        values=[]
        for lane,row in enumerate(obs):
            frame=int(row[8+2*FIGHTER_WIDTH]);p=self.observation_record(row)
            if dones is not None and dones[lane]:
                terminal,extra=self.terminals.pop(lane)
                target=infos[lane]['terminal_observation']
                if int(target[8+2*FIGHTER_WIDTH])!=terminal:raise ValueError('Terminal history alignment mismatch')
                self.check_terminal(target,extra)
                infos[lane]['terminal_observation']=np.concatenate((target,extra))
                if frame==terminal:
                    values.append(np.concatenate((row,extra)));continue
            self.rings[lane].add(frame,p)
            values.append(np.concatenate((row,self.rings[lane].vector())))
        return np.stack(values)
    def check_terminal(self,row,extra):
        pass
    def reset(self):
        for ring in self.rings:ring.clear()
        self.terminals.clear()
        return self._append(self.venv.reset())
    def step_wait(self):
        obs,rewards,dones,infos=self.venv.step_wait()
        return self._append(obs,dones,infos),rewards,dones,infos
