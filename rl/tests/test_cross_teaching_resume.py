import json
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from soku_rl.rl.ppo import parameter_hash
from soku_rl.rl.takeover_training import ActorBC,save_bundle
from train_cross_teaching import restore_training


class ToyCommands(gym.Env):
    observation_space=gym.spaces.Box(-1,1,(3,),np.float32)
    action_space=gym.spaces.Discrete(155)

    def reset(self,*,seed=None,options=None):
        super().reset(seed=seed)
        return np.zeros(3,np.float32),{}

    def step(self,action):
        return np.zeros(3,np.float32),0.,False,False,{}


def test_boundary_resume_restores_actor_optimizers_rng_and_counts(tmp_path):
    env=DummyVecEnv([ToyCommands,ToyCommands])
    try:
        model=PPO('MlpPolicy',env,n_steps=2,batch_size=4,seed=3,device='cpu')
        bc=ActorBC(model,.1,.001)
        bc.step(torch.zeros((4,3)),torch.tensor([0,1,2,3]))
        state=dict(mode='alternating',next_cycle=6,student_games_target=100,
            student_games_completed=27,student_episodes=[{'number':i+1} for i in range(27)],
            native_frames=[49106,49106])
        identity=dict(schema='test',offsets=(0,4))
        save_bundle(tmp_path/'saved',model,bc,state,identity)
        expected=parameter_hash(model.policy)
        expected_rng=torch.get_rng_state().clone()
        args=SimpleNamespace(mode='alternating',student_games=100,cycles=100,
                             bc_coef=.1,bc_learning_rate=.001)
        loaded,supervisor,restored=restore_training(tmp_path/'saved/manifest.json',env,'cpu',identity,args)
        assert parameter_hash(loaded.policy)==expected
        assert torch.equal(torch.get_rng_state(),expected_rng)
        assert supervisor.updates==bc.updates
        assert supervisor.optimizer.state_dict()==bc.optimizer.state_dict()
        assert restored==state
        assert loaded._last_obs is None
        args.student_games=200
        with pytest.raises(ValueError,match='accounting mismatch'):
            restore_training(tmp_path/'saved/manifest.json',env,'cpu',identity,args)
        args.student_games=None
        args.additional_student_games=100
        extended,extended_bc,extension=restore_training(tmp_path/'saved/manifest.json',env,'cpu',identity,args)
        assert args.student_games==127
        assert extension['budget_extension']==dict(previous_target=100,completed=27,additional=100,target=127)
        assert parameter_hash(extended.policy)==expected
        assert extended_bc.updates==bc.updates
        assert extension['student_games_completed']==27
        args.additional_student_games=None
        args.student_games=100
        with pytest.raises(ValueError,match='identity/contract mismatch'):
            restore_training(tmp_path/'saved/manifest.json',env,'cpu',{'schema':'wrong'},args)
        completed=dict(state,student_games_completed=100,
                       student_episodes=[{'number':i+1} for i in range(100)])
        save_bundle(tmp_path/'completed',model,bc,completed,identity)
        with pytest.raises(ValueError,match='already completed'):
            restore_training(tmp_path/'completed/manifest.json',env,'cpu',identity,args)
        args.student_games=None;args.additional_student_games=100
        final,final_bc,extension=restore_training(tmp_path/'completed/manifest.json',env,'cpu',identity,args)
        assert args.student_games==200
        assert parameter_hash(final.policy)==expected
        assert final_bc.updates==bc.updates
        assert extension['student_games_completed']==100
    finally:
        env.close()
