from types import SimpleNamespace
import numpy as np
import torch
from gymnasium import spaces
from soku_rl.rl.card_checkpoint import migrate_bc_actor
from soku_rl.rl.card_checkpoint import initialize_card_from_ppo
from soku_rl.rl.factual65_policy import CardFactualPolicy
from soku_rl.rl.recurrent_action63 import RecurrentAction63Policy, recurrent_policy_kwargs
from soku_rl.rl.action_state_history_bc import FactualHistoryEncoder
from soku_rl.rl.danger_contract import ACTION63_CONTROL_INDEX as CONTROL
from test_grounded_ppo import observations


def test_exact_common_weights_main_features_and_critic_after_bc_migration():
    torch.set_num_threads(1)
    old=RecurrentAction63Policy(spaces.Box(-np.inf,np.inf,(1481,),np.float32),
        spaces.Discrete(63),lambda _:3e-5,**recurrent_policy_kwargs())
    actor=SimpleNamespace(base=old,history_encoder=FactualHistoryEncoder())
    new=CardFactualPolicy(spaces.Box(-np.inf,np.inf,(1547,),np.float32),
        spaces.Discrete(65),lambda _:3e-5)
    receipt=migrate_bc_actor(actor,new)
    assert receipt['critic_parameters_exact'] and not receipt['actor_parity']
    assert torch.equal(old.action_net.weight,new.action_net.weight[:63])
    assert torch.allclose(new.action_net.bias[63:],torch.full((2,),np.log(.02/(2*.98))))
    assert (new.state_branch.network[-1].weight[63:]==0).all()
    old.set_training_mode(False);new.set_training_mode(False)
    x=torch.from_numpy(observations(4));y=x.clone()
    x[:,CONTROL]=torch.tensor([0,1,22,63])/63
    y[:,CONTROL]=torch.tensor([0,1,22,63])/65
    with torch.no_grad():
        a=old.extract_features(x[:,:1481]);b=new.extract_features(y)
    torch.testing.assert_close(a,b,rtol=1e-6,atol=1e-6)
    for name, value in old.lstm_critic.state_dict().items():
        assert torch.equal(value,new.lstm_critic.state_dict()[name])
    assert not new.optimizer.state
    free=y.clone();free[:,CONTROL]=0
    with torch.no_grad():
        logits=new._distribution(free,torch.randn(4,128)).distribution.probs
    torch.testing.assert_close(logits[:,63:].sum(1),torch.full((4,),.02),atol=1e-6,rtol=1e-6)


def test_ppo_migration_keeps_unchanged_adam_and_restores(tmp_path):
    from test_grounded_ppo import parent
    from audit_card_initialization import SpaceOnly
    from soku_rl.rl.source_training import tree_equal
    from soku_rl.rl.factual65_policy import CardFactualPPO
    source=parent(tmp_path)
    # parent helper returns model and filename in the existing suite.
    if isinstance(source,tuple):source=source[0]
    path=tmp_path/'parent.zip';source.save(path)
    target,receipt=initialize_card_from_ppo(path,SpaceOnly(),dict(n_steps=8,batch_size=8,
        n_epochs=1,learning_rate=3e-5,gamma=1.),27)
    assert receipt['optimizer']['retained_adam_parameters']
    old=dict(source.policy.named_parameters());new=dict(target.policy.named_parameters())
    for name in receipt['optimizer']['retained_adam_parameters']:
        assert tree_equal(source.policy.optimizer.state[old[name]],target.policy.optimizer.state[new[name]])
    assert not any(new[name] in target.policy.optimizer.state for name in receipt['optimizer']['reset_adam_parameters'])
    assert (source.num_timesteps,source._n_updates)==(target.num_timesteps,target._n_updates)
    target.save(tmp_path/'new.zip');restored=CardFactualPPO.load(tmp_path/'new.zip',device='cpu')
    assert tree_equal(target.policy.optimizer.state_dict(),restored.policy.optimizer.state_dict())
