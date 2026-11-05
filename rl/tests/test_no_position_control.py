import copy
from pathlib import Path
import numpy as np
import torch
from stable_baselines3.common.vec_env import DummyVecEnv
from test_position_residual_ppo import Observations
from test_position_reference_ppo import inputs,SOURCE
from test_response_window_ppo import fill
from test_bounded_ppo_reference import fixture
from soku_rl.rl.no_position_control import initialize_control,NoPositionReference
from soku_rl.rl.position_reference_ppo import initialize_combined,FIXED_FACTOR
from soku_rl.rl.source_training import tree_equal
from soku_rl.rl.ppo import parameter_hash
from train_position_combined import verify_joint

SETTINGS=dict(learning_rate=3e-5,n_steps=4,batch_size=4,n_epochs=1,gamma=1.,gae_lambda=.99,ent_coef=.01)

def test_no_history_removes_only_branch_and_preserves_all_common_weights():
    torch.set_num_threads(1)
    env=DummyVecEnv([lambda:Observations(inputs()[:,:1481]),lambda:Observations(inputs()[:,:1481])])
    control,actor,_=initialize_control(SOURCE,env,SETTINGS,17)
    history_env=DummyVecEnv([lambda:Observations(inputs()),lambda:Observations(inputs())])
    history,_,_=initialize_combined(SOURCE,history_env,SETTINGS,17)
    for k,v in control.policy.state_dict().items():assert torch.equal(v,history.policy.state_dict()[k]),k
    assert not hasattr(control.policy,'history_encoder')
    assert not control.policy.optimizer.state and control.observation_space.shape==(1481,)
    control.policy.set_training_mode(False);actor.base.set_training_mode(False);history.policy.set_training_mode(False)
    x=torch.tensor(inputs());s=torch.zeros(len(x));s[0]=1;zero=lambda:tuple(torch.zeros(1,1,256) for _ in range(2))
    with torch.no_grad():
        a=actor.base.get_distribution(x[:,:1481],zero(),s)[0].distribution.probs.clone()
        b=control.policy.get_distribution(x[:,:1481],zero(),s)[0].distribution.probs
        assert torch.equal(a,b)
        assert torch.equal(control.policy.predict_values(x[:,:1481],zero(),s),history.policy.predict_values(x,zero(),s))
    env.close();history_env.close()

def test_control_fixed_reference_and_ppo_mask_joint_restore(tmp_path):
    torch.set_num_threads(1)
    env=DummyVecEnv([lambda:Observations(inputs()[:,:1481]),lambda:Observations(inputs()[:,:1481])])
    m,_,_=initialize_control(SOURCE,env,SETTINGS,17);fill(m,1);m.train()
    _,data,cfg,_=fixture(tmp_path,m)
    ref=NoPositionReference(m,data,cfg)
    before=copy.deepcopy(m.policy.state_dict());adam=copy.deepcopy(m.policy.optimizer.state_dict())
    for n in range(3):
        ref.prepare_cycle(n);result=ref.update(n+1)
        assert result['factor']==FIXED_FACTOR and result['updates']>0
    for k,v in before.items():
        if k.startswith(('value_net.','lstm_critic.','mlp_extractor.value_net.')):assert torch.equal(v,m.policy.state_dict()[k])
    assert tree_equal(adam,m.policy.optimizer.state_dict())
    assert all(ref.factor(t)==FIXED_FACTOR for t in (0,100,10**12))
    m.save(tmp_path/'final.zip');ref.save(tmp_path,'final');restored=verify_joint(m,ref,tmp_path)
    assert parameter_hash(m.policy)==parameter_hash(restored.policy)
    assert tree_equal(m.policy.optimizer.state_dict(),restored.policy.optimizer.state_dict())
    env.close()
