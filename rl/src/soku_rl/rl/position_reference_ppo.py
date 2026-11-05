"""Learned1506 Actor history + fixed recorded C + narrow stun Actor eligibility."""
from pathlib import Path
import numpy as np
import torch
from .position_residual_ppo import PositionResidualPPO,PositionResidualPolicy,policy_kwargs
from .position_actor_residual_bc import load_actor,attach_past_history
from .response_window_ppo import ResponseBuffer,ResponsePPO
from .recurrent_action63 import SequenceActorBC
from .ppo_reference import BoundedReference
from .position_history import SCHEMA as HISTORY_SCHEMA
from .danger_contract import FIGHTER_WIDTH
from .settlement_labels import read_json,sha256,check_file

CONTRACT='position1506_fixedC_narrowStun_ppo_v1'
FIXED_FACTOR=.91094970703125

class PositionCombinedPPO(PositionResidualPPO):
    def _setup_model(self):
        super()._setup_model()
        self.rollout_buffer=ResponseBuffer(self.n_steps,self.observation_space,self.action_space,
            (self.n_steps,1,self.n_envs,256),self.device,gamma=self.gamma,
            gae_lambda=self.gae_lambda,n_envs=self.n_envs)
    # Use the already-tested narrow Actor mask loss; value/GAE/chronology stay full.
    train=ResponsePPO.train

def initialize_combined(checkpoint,env,settings,seed):
    actor,payload=load_actor(checkpoint,'cpu')
    model=PositionCombinedPPO(PositionResidualPolicy,env,device='cpu',seed=seed,
                              policy_kwargs=policy_kwargs(),**settings)
    state=dict(actor.base.state_dict())
    state.update({'history_encoder.'+k:v for k,v in actor.history_encoder.state_dict().items()})
    model.policy.load_state_dict(state,strict=True)
    assert not model.policy.optimizer.state and not model.num_timesteps and not model._n_updates
    model.position_history_contract=CONTRACT
    return model,actor,payload

class PositionActorBC(SequenceActorBC):
    def __init__(self,model,coefficient=.1,learning_rate=.001):
        if not isinstance(model,PositionCombinedPPO):raise ValueError('Explicit combined1506 model required')
        p=model.policy
        super().__init__(model,coefficient,learning_rate,observation_width=1506,
            actor_modules=(p.features_extractor,p.lstm_actor,p.mlp_extractor.policy_net,
                           p.action_net,p.state_branch,p.history_encoder))

class PositionData:
    """Preserve original training labels and exact per-native-frame sidecars."""
    def __init__(self,data,folder):
        self.base=data;self.folder=Path(folder)
        report=read_json(self.folder/'report.json')
        if report['status']!='PASS_POSITION_HISTORY_PREPARATION':raise ValueError('Position sidecars not admitted')
        self.cases={v['game_id']:v for v in report['games']}
        self.train=list(data.train);self.validation=list(data.validation)
        if set(self.cases)!=set(self.train+self.validation):raise ValueError('Exact train/validation positions required; no sealed set')
        self.reference_identity=dict(getattr(data,'reference_identity',{}),
            position_manifest_sha256=sha256(self.folder/'report.json'),position_input_schema=HISTORY_SCHEMA,
            student_observation_width=1506)
    def episodes(self,game):
        if game not in self.cases:raise ValueError('Unadmitted game; no inferred history')
        c=self.cases[game];path=self.folder/c['sidecar'];check_file(path,c['sha256'])
        with np.load(path) as source:positions=source['positions']
        for episode in self.base.episodes(game):yield attach_past_history(episode,positions,FIGHTER_WIDTH)

class FixedPositionReference(BoundedReference):
    def __init__(self,model,data,config,*,reference=None):
        super().__init__(model,data,config,reference=reference,neighbors_enabled=True,bc_factory=PositionActorBC)
        self.identity.update(student_contract=CONTRACT,student_observation_width=1506,
            fixed_schedule=dict(kind='constant_explicit_config',factor=FIXED_FACTOR,
                review='Only explicit performance review may change strength; never elapsed time or game count'))
        self.expand_window_supervision()
    def _critic_probe(self,prepared):
        if prepared is None:raise ValueError('Prepare real reference nodes before PPO')
        p=self.model.policy;p.set_training_mode(False)
        x=torch.as_tensor(prepared['ep']['obs'][:prepared['end']],device=self.model.device)
        state=tuple(torch.zeros(1,1,256,device=self.model.device) for _ in range(2))
        starts=x.new_zeros(len(x));starts[0]=1
        with torch.no_grad():return p.predict_values(x,state,starts).flatten()[prepared['indices']].cpu().numpy()
    def update(self,frames):
        prepared=self.pending;before=self._critic_probe(prepared)
        result=super().update(frames);after=self._critic_probe(prepared)
        result['critic_prediction_change']=dict(labels=len(before),rms=float(np.mean((after-before)**2)**.5),
            max_abs=float(np.max(np.abs(after-before))),note='Shared encoder may change predictions; Critic-exclusive tensors and PPO Adam checked unchanged')
        if result['factor']!=FIXED_FACTOR:raise RuntimeError('Reference unexpectedly decayed')
        return result
