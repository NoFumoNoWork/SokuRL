"""BC->PPO initialization preserves policy and discards all old optimizers."""
import numpy as np
import pytest
import torch

from test_recurrent_action63 import model, obs, states
from finetune_event_choice import initialize_ppo, terminal_row, validate_pilot_budget
from soku_rl.rl.recurrent_action63 import SequenceActorBC
from soku_rl.rl.ppo import parameter_hash
from soku_rl.policy.action63 import INDEX
from soku_rl.rl.frame_decisions import NativeDurationCallback


def test_fifty_game_pilot_is_bounded():
    validate_pilot_budget(50,256)
    for games,rollouts in [(0,256),(51,256),(50,0),(50,257)]:
        with pytest.raises(ValueError):validate_pilot_budget(games,rollouts)


def test_strict_bc_transfer_preserves_distribution_and_lstm_but_resets_ppo():
    source=model()
    x=np.stack([obs(),obs()])
    bc=SequenceActorBC(source,coefficient=1,learning_rate=.001)
    bc.step(x,np.full(2,INDEX['5A']),np.ones(2,bool),np.array([1,0],np.float32))
    source.num_timesteps=99;source._n_updates=7
    settings=dict(learning_rate=3e-5,n_steps=4,batch_size=4,n_epochs=1,
                  gamma=1.,gae_lambda=.99,clip_range=.2,ent_coef=.01)
    target=initialize_ppo(source,source.get_env(),settings,99)
    source_hash=parameter_hash(source.policy)
    assert parameter_hash(source.policy)==parameter_hash(target.policy)
    assert not target.policy.optimizer.state
    assert target.num_timesteps==target._n_updates==0
    a,h=source.predict(x,episode_start=np.ones(2,bool),deterministic=True)
    b,hh=target.predict(x,episode_start=np.ones(2,bool),deterministic=True)
    np.testing.assert_array_equal(a,b)
    for first,second in zip(h,hh):np.testing.assert_array_equal(first,second)
    with torch.no_grad():
        left,_=source.policy.get_distribution(torch.as_tensor(x),states(2).pi,torch.ones(2))
        right,_=target.policy.get_distribution(torch.as_tensor(x),states(2).pi,torch.ones(2))
        torch.testing.assert_close(left.distribution.probs,right.distribution.probs,atol=0,rtol=0)
    before=parameter_hash(target.policy)
    # Real recurrent PPO, distinct from the BC optimizer above.
    target.learn(8,callback=NativeDurationCallback())
    assert target._n_updates>0 and parameter_hash(target.policy)!=before
    assert parameter_hash(source.policy)==source_hash
    assert target.policy.optimizer.state


def test_no_nonrecurrent_fallback_and_terminal_native_facts_are_preserved():
    with pytest.raises(ValueError):initialize_ppo(object(),None,{},1)
    info=dict(frame=7200,hp=[5000,6000],outcome='time_limit',learner_seat=1,
        episode=dict(r=-1,l=7200),training_context=dict(world_seed=7,opponent_seed=9),
        combat_metrics=dict(damage_dealt=4000),source_truncated=True)
    row=terminal_row(info)
    assert row['outcome']=='time_limit' and row['source_truncated']
    assert row['world_seed']==7 and row['opponent_seed']==9
    assert row['hp']==[5000,6000] and row['metrics']==info['combat_metrics']
    with pytest.raises(KeyError):terminal_row(dict(info,training_context={}))


def test_evaluation_pairs_world_seed_seats_and_resets_memory_without_updates(tmp_path,monkeypatch):
    from contextlib import contextmanager
    from types import SimpleNamespace
    import finetune_event_choice as tool
    raw=SimpleNamespace(player=0,auto_reset=True,rng=None)
    submitted=[]
    class View:
        def seed(self,seed):self.seed_value=seed
        def reset(self):
            submitted.append((self.seed_value,raw.player))
            return np.stack([obs()])
        def step(self,actions):
            info=dict(frame=4,hp=[10000,10000],outcome='time_limit',learner_seat=raw.player,
                episode=dict(r=0,l=4),training_context=dict(world_seed=self.seed_value,opponent_seed=99),
                combat_metrics={},source_truncated=True)
            return np.stack([obs()]),np.zeros(1),np.ones(1,bool),[info]
    @contextmanager
    def fake(*args):yield raw,View(),None
    monkeypatch.setattr(tool,'native_view',fake)
    m=model();before=parameter_hash(m.policy)
    rows=tool.evaluate(m,dict(episode=dict(max_frames=4)),tmp_path,'before',[11,12],None)
    assert submitted==[(11,0),(11,1),(12,0),(12,1)]
    assert len(rows)==4 and not raw.auto_reset
    assert m.num_timesteps==m._n_updates==0
    assert parameter_hash(m.policy)==before


def test_stochastic_evaluation_has_explicit_per_game_sampling_seed_and_mode(tmp_path,monkeypatch):
    from contextlib import contextmanager
    from types import SimpleNamespace
    import json
    import finetune_event_choice as tool
    raw=SimpleNamespace(player=0,auto_reset=True,rng=None);calls=[]
    class View:
        def seed(self,seed):self.seed_value=seed
        def reset(self):return np.stack([obs()])
        def step(self,actions):
            info=dict(frame=4,hp=[10000,10000],outcome='time_limit',learner_seat=raw.player,
                episode=dict(r=0,l=4),training_context=dict(world_seed=self.seed_value,opponent_seed=99),
                combat_metrics={},source_truncated=True)
            return np.stack([obs()]),np.zeros(1),np.ones(1,bool),[info]
    @contextmanager
    def fake(*args):yield raw,View(),None
    monkeypatch.setattr(tool,'native_view',fake)
    m=model();original=m.predict
    def predict(*args,**kwargs):
        calls.append((kwargs['deterministic'],torch.initial_seed(),kwargs['state'],kwargs['episode_start'].copy()))
        return original(*args,**kwargs)
    monkeypatch.setattr(m,'predict',predict)
    before=parameter_hash(m.policy)
    first=tool.evaluate(m,dict(episode=dict(max_frames=4)),tmp_path,'sample1',[11,12],None,deterministic=False,sampling_seed=57)
    second=tool.evaluate(m,dict(episode=dict(max_frames=4)),tmp_path,'sample2',[11,12],None,deterministic=False,sampling_seed=57)
    assert [r['actions'] for r in first]==[r['actions'] for r in second]
    assert [r['action_sampling_seed'] for r in first]==[(57^seed^(seat*0x9E3779B9))&0x7FFFFFFF for seed in [11,12] for seat in [0,1]]
    assert all(not d and memory is None and starts.all() for d,_,memory,starts in calls)
    receipt=json.loads((tmp_path/'sample1.json').read_text());assert receipt['deterministic'] is False and receipt['sampling_seed']==57
    assert parameter_hash(m.policy)==before and m._n_updates==m.num_timesteps==0
    with pytest.raises(ValueError):tool.evaluate(m,{},tmp_path,'bad',[11],None,deterministic='False')
