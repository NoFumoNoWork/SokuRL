"""Actor-only current-state bypass; unchanged observation, Critic and masks."""
import torch
from torch import nn
from soku_rl.rl.action63 import Action63Policy,CONTROL_INDEX
from soku_rl.rl.danger_tokens import NUMERIC,FIGHTER_WIDTH,DangerLayout
from soku_rl.rl.combat_context import STATE_NAMES

STATE_NUMERIC=('x','y','xspeed','yspeed','hp','rei','rmax','rei_stop','hitstop',
    'timestop','rate','combo','dam','limit','air')
CONTRACT=dict(schema='actor_current_state_residual_v1',input_width=240,
    numeric=list(STATE_NUMERIC),player_action_embedding=[2048,16],character_embedding=[20,4],
    hidden=[128,64],output=63,initial_output='zero',critic='unchanged',mask='after_logit_sum')
NORMALIZED_CONTRACT=dict(CONTRACT,schema='actor_current_state_residual_v2',
    hidden_output_norm=dict(kind='LayerNorm',width=64,eps=1e-5),
    ppo_optimizer=dict(kind='Adam',main='unchanged',residual_eps=1e-8,learning_rate='unchanged'))


class CurrentStateBranch(nn.Module):
    def __init__(self,scale):
        super().__init__()
        self.register_buffer('scale',scale.detach().clone(),persistent=False)
        self.register_buffer('numeric_indices',torch.tensor([NUMERIC.index(n) for n in STATE_NUMERIC]),persistent=False)
        self.action_embedding=nn.Embedding(2048,16)
        self.character_embedding=nn.Embedding(20,4)
        self.network=nn.Sequential(nn.Linear(240,128),nn.GELU(),nn.Linear(128,64),nn.GELU(),nn.Linear(64,63))
        nn.init.zeros_(self.network[-1].weight);nn.init.zeros_(self.network[-1].bias)

    def inputs(self,obs):
        context=obs[:,:len(self.scale)]
        if not torch.isfinite(context).all():raise ValueError('Finite state branch input required')
        normalized=context/self.scale
        raw=context[:,8:8+2*FIGHTER_WIDTH].reshape(-1,2,FIGHTER_WIDTH)
        fighters=normalized[:,8:8+2*FIGHTER_WIDTH].reshape(-1,2,FIGHTER_WIDTH)
        char=raw[:,:,len(NUMERIC)];action=raw[:,:,len(NUMERIC)+1]
        for values,limit in ((char,20),(action,2048)):
            if not ((values==values.round())&(values>=0)&(values<limit)).all():
                raise ValueError('Unmapped/noninteger state branch category; no fallback')
        encoded=torch.cat((fighters[:,:,self.numeric_indices],fighters[:,:,len(NUMERIC)+2:len(NUMERIC)+4],
            fighters[:,:,len(NUMERIC)+4:len(NUMERIC)+4+64],
            self.character_embedding(char.long()),self.action_embedding(action.long())),dim=-1).flatten(1)
        # Relative geometry uses existing normalized x/y/vx/vy, never a new read.
        relative=fighters[:,1,:4]-fighters[:,0,:4]
        return torch.cat((encoded,normalized[:,:8],normalized[:,CONTROL_INDEX:CONTROL_INDEX+4],
            normalized[:,-len(STATE_NAMES):],relative),dim=1)

    def forward(self,obs):return self.network(self.inputs(obs))


class StateResidualAction63Policy(Action63Policy):
    def actor_auxiliary_modules(self):return (self.state_branch,)

    def _build(self,lr_schedule):
        super()._build(lr_schedule)
        layout=DangerLayout(special_slots=0,combat_state=True,current_only=True)
        if self.features_extractor.layout!=layout:raise ValueError('Current-only state residual contract required')
        # Do not perturb initialization/sampling RNG of the original main path.
        with torch.random.fork_rng(devices=[]):
            self.state_branch=CurrentStateBranch(self.features_extractor.context_scale)
        # The parent constructed an empty-state optimizer before this new branch.
        self.optimizer=self.optimizer_class(self.parameters(),lr=lr_schedule(1),**self.optimizer_kwargs)

    def _distribution(self,obs,latent):
        logits=self.action_net(latent)+self.state_branch(obs)
        return self.action_dist.proba_distribution(action_logits=logits.masked_fill(~self.action_masks(obs),float('-inf')))


class ResidualConnectionGain(nn.Module):
    def __init__(self,radius):
        super().__init__()
        if not 0<float(radius)<1:raise ValueError('Gate radius must be between zero and one')
        self.radius=float(radius);self.epsilon=nn.Parameter(torch.zeros(()))
    def forward(self,x):return (1+self.radius*torch.tanh(self.epsilon))*x


class NormalizedCurrentStateBranch(CurrentStateBranch):
    def __init__(self,scale,gate_radius=None):
        super().__init__(scale)
        self.hidden_norm=nn.LayerNorm(64,eps=1e-5)
        if gate_radius is not None:self.enable_connection_gain(gate_radius)

    def enable_connection_gain(self,radius):
        if hasattr(self,'connection_gain'):raise ValueError('Gate already installed')
        for p in self.parameters():p.requires_grad_(False)
        self.connection_gain=ResidualConnectionGain(radius).to(self.scale.device)

    def forward(self,obs):
        hidden=self.network[:-1](self.inputs(obs))
        result=self.network[-1](self.hidden_norm(hidden))
        return self.connection_gain(result) if hasattr(self,'connection_gain') else result


class NormalizedStateResidualAction63Policy(StateResidualAction63Policy):
    """Separate v2 contract; v1 models keep their original class and optimizer."""
    def _build(self,lr_schedule):
        super()._build(lr_schedule)
        if self.optimizer_class is not torch.optim.Adam:
            raise ValueError('Normalized residual v2 requires explicit Adam optimizer')
        with torch.random.fork_rng(devices=[]):
            self.state_branch=NormalizedCurrentStateBranch(self.features_extractor.context_scale)
        branch=list(self.state_branch.parameters())
        branch_ids={id(p) for p in branch}
        main=[p for p in self.parameters() if id(p) not in branch_ids]
        self.optimizer=self.optimizer_class([
            dict(params=main,group_name='main'),
            dict(params=branch,group_name='state_residual_v2',eps=1e-8),
        ],lr=lr_schedule(1),**self.optimizer_kwargs)
