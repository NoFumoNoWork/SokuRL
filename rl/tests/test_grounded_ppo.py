from copy import deepcopy

import gymnasium as gym
import numpy as np
import torch
from gymnasium import spaces
from sb3_contrib.common.recurrent.type_aliases import RNNStates
from stable_baselines3.common.logger import configure

from soku_rl.rl.danger_contract import FIGHTER_WIDTH, NUMERIC
from soku_rl.rl.factual_history_ppo import FactualHistoryPPO, FactualHistoryPolicy
from soku_rl.rl.grounded_ppo import GroundedPPO
from soku_rl.rl.grounded_ppo import GroundedBuffer
from soku_rl.rl.grounding_targets import build_targets
from soku_rl.rl.position_residual_ppo import policy_kwargs
from soku_rl.rl.factual_history_ppo import CurrentFeatures1547
from soku_rl.rl.source_training import tree_equal


class ContractEnv(gym.Env):
    observation_space = spaces.Box(-np.inf, np.inf, (1547,), dtype=np.float32)
    action_space = spaces.Discrete(63)


def observations(n):
    x = np.zeros((n, 1547), np.float32)
    for offset in (8, 8+FIGHTER_WIDTH):
        x[:, offset+NUMERIC.index('hp')] = 10000
        x[:, offset+NUMERIC.index('rei')] = 1000
        x[:, offset+NUMERIC.index('rmax')] = 1000
        x[:, offset+len(NUMERIC)] = 1
    x[:, 8] = np.arange(n)*3 + 400
    x[:, 8+FIGHTER_WIDTH] = 700
    x[:, -6] = 1
    x[:, 1481] = x[:, 8]
    x[:, 1486] = 700
    return x


def parent(tmp_path):
    torch.set_num_threads(1)
    kwargs = policy_kwargs()
    kwargs['features_extractor_class'] = CurrentFeatures1547
    m = FactualHistoryPPO(FactualHistoryPolicy, ContractEnv(), policy_kwargs=kwargs,
                         n_steps=8, batch_size=8, n_epochs=1, gamma=1., seed=27, device='cpu')
    # Populate every old Adam state, so tests do not merely restore empty Adam.
    m.policy.optimizer.zero_grad()
    sum(p.square().sum() for p in m.policy.parameters()).backward()
    m.policy.optimizer.step()
    m.num_timesteps = 123
    m._n_updates = 7
    file = tmp_path/'parent.zip'
    m.save(file)
    return m, file


def test_conversion_exact_actor_critic_adam_and_new_head_restore(tmp_path):
    old, file = parent(tmp_path)
    new = GroundedPPO.from_factual(file)
    import json
    from train_grounded_ppo import effective_settings
    assert json.loads(json.dumps(effective_settings(new)))['actions'] == 63
    for name, value in old.policy.state_dict().items():
        assert torch.equal(value, new.policy.state_dict()[name])
    a, b = old.policy.optimizer.state_dict(), new.policy.optimizer.state_dict()
    assert tree_equal(a['state'], b['state'])
    assert tree_equal(a['param_groups'], b['param_groups'][:-1])
    assert (new.num_timesteps,new._n_updates) == (123,7)
    x = torch.from_numpy(observations(8))
    starts = torch.tensor([1.,0,0,0,0,0,0,0])
    zero = tuple(torch.zeros(1,1,256) for _ in range(2))
    old.policy.set_training_mode(False); new.policy.set_training_mode(False)
    with torch.no_grad():
        da, _ = old.policy.get_distribution(x,zero,starts)
        db, _ = new.policy.get_distribution(x,zero,starts)
        assert torch.equal(da.distribution.probs,db.distribution.probs)
        assert torch.equal(old.policy.predict_values(x,zero,starts), new.policy.predict_values(x,zero,starts))
    path=tmp_path/'grounded.zip'; new.save(path)
    restored=GroundedPPO.load(path,device='cpu')
    assert tree_equal(new.policy.state_dict(),restored.policy.state_dict())
    assert tree_equal(new.policy.optimizer.state_dict(),restored.policy.optimizer.state_dict())


def test_real_recurrent_minibatch_updates_shared_encoder_without_future_inference(tmp_path):
    _, file=parent(tmp_path)
    model=GroundedPPO.from_factual(file)
    model.set_logger(configure(str(tmp_path/'scalars'),['csv']))
    b=model.rollout_buffer
    x=observations(8)
    x[3:,8+NUMERIC.index('hp')]=9400
    x[2:,329:345]=1
    b.observations[:,0]=x
    b.actions[:,0,0]=0
    b.episode_starts[:,0]=[1,0,0,0,1,0,0,0]
    b.durations[:]=4
    b.actor_keep[:]=1;b.credit_ready=True
    b.returns[:,0]=np.linspace(-.5,.8,8)
    b.advantages[:,0]=np.linspace(-.2,.4,8)
    b.values[:]=0
    b.full=True;b.pos=8
    z=tuple(torch.zeros(1,1,256) for _ in range(2))
    model.policy.set_training_mode(False)
    with torch.no_grad():
        _,lp,_=model.policy.evaluate_actions(torch.from_numpy(x),torch.zeros(8,dtype=torch.long),RNNStates(z,z),torch.from_numpy(b.episode_starts[:,0]))
    b.log_probs[:,0]=lp.numpy()
    old=deepcopy(model.policy.state_dict())
    model.train()
    metrics=model.grounding_last
    assert metrics['minibatches'] and metrics['auxiliary_grad']>0
    assert np.isfinite(list(v for k,v in metrics.items() if isinstance(v,(float,int)))).all()
    assert metrics['scale']*metrics['auxiliary_grad'] <= .25*metrics['ppo_grad']+1e-6
    assert any(not torch.equal(old[k],v) for k,v in model.policy.state_dict().items() if k.startswith('features_extractor.'))
    assert any(not torch.equal(old[k],v) for k,v in model.policy.state_dict().items() if k.startswith('physical_head.'))
    assert model.policy._physical_latent is None
    path=tmp_path/'updated.zip'; model.save(path)
    other=GroundedPPO.load(path,device='cpu')
    assert tree_equal(model.policy.optimizer.state_dict(),other.policy.optimizer.state_dict())


def test_auxiliary_targets_follow_recurrent_padding_and_two_lane_shuffle():
    b=GroundedBuffer(6,ContractEnv.observation_space,ContractEnv.action_space,
                     (6,1,2,256),'cpu',gamma=1.,gae_lambda=.99,n_envs=2)
    b.observations[:]=observations(12).reshape(6,2,1547)
    b.episode_starts[:]=[[1,1],[0,0],[0,1],[0,0],[1,0],[0,0]]
    b.durations[:]=4;b.actor_keep[:]=1;b.credit_ready=True;b.full=True;b.pos=6
    b.grounding=build_targets(b.observations,b.actions,b.episode_starts,b.durations)
    expected={float(b.observations[t,l,8]):(b.grounding['ground_targets'][t,l].copy(),b.grounding['ground_valid'][t,l].copy())
              for t in range(6) for l in range(2)}
    seen=[]
    for data in b.get(5):
        for i in range(len(data.mask)):
            if not data.mask[i]:
                assert not data.ground_valid[i].any()
                continue
            key=float(data.observations[i,8]);seen.append(key)
            np.testing.assert_array_equal(data.ground_targets[i].numpy(),expected[key][0])
            np.testing.assert_array_equal(data.ground_valid[i].numpy(),expected[key][1])
    assert sorted(seen)==sorted(expected)
