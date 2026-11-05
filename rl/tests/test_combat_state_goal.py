"""RL feature/goal contract tests; no native reads, hook or game launch."""
import gymnasium as gym
import numpy as np
import pytest
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from soku_rl.env.reward import CombatReward, CombatRewardConfig
from soku_rl.rl.combat_context import STATE_NAMES, combat_state_features
from soku_rl.rl.combat_migration import migrate_combat_student
from soku_rl.rl.danger_tokens import DangerBuilder, DangerLayout, DangerTokenFeatures
from soku_rl.rl.source_training import validate_training_rows
from soku_rl.rl.storage import PackedObservation
from test_danger_tokens import native
from test_reward_v2 import hit, step
from test_source_training import sample, guide


def reward():
    return CombatReward(CombatRewardConfig(combo_beta=0,counter_coefficient=0,passive_b=0,
        damage_goal_milestone=.2,damage_goal_win=.4))


def test_explicit_features_include_both_seats_and_executor_without_false_combo_claim():
    n=native();p,q=n.players
    p.update(act=400,combo=3);q.update(act=70,hitstop=6,y=25)
    x=dict(zip(STATE_NAMES,combat_state_features(n.players,(.3,.1,.1,1))))
    assert len(x)==22
    assert x['own_attack_action_hint']==x['own_dealing_combo_hint']==1
    assert x['enemy_damage_reaction_hint']==x['enemy_receiving_combo_hint']==1
    assert x['enemy_hitstop_active']==x['enemy_airborne']==1
    assert x['input_program_active']==x['input_program_has_remaining_keys']==1
    q.update(act=0,hitstop=0,y=0)
    x=dict(zip(STATE_NAMES,combat_state_features(n.players,(0,0,0,0))))
    assert x['own_combo_counter_present']==1 and x['own_dealing_combo_hint']==0
    assert x['input_program_active']==0
    p.update(act=158);q.update(act=197)
    x=dict(zip(STATE_NAMES,combat_state_features(n.players,(0,0,0,0))))
    assert x['own_guard_action']==x['enemy_tech_action']==1
    assert x['own_damage_reaction_hint']==0


def test_new_layout_preserves_all_old_values_and_has_no_cross_reset_memory():
    old=DangerLayout(64);new=DangerLayout(64,combat_state=True)
    n=native();n.players[0].update(act=400,combo=2);n.players[1].update(act=70)
    public=np.zeros(1832,np.float32);control=(.1,.2,.3,1)
    a=DangerBuilder(old).build(public,n,segment=1,control=control)
    b=DangerBuilder(new).build(public,n,segment=1,control=control)
    assert a.shape==(3539,) and b.shape==(3561,)
    np.testing.assert_array_equal(a[:old.context_width],b[:old.context_width])
    np.testing.assert_array_equal(a[old.context_width:],b[new.context_width:])
    builder=DangerBuilder(new);builder.reset()
    fresh=builder.build(public,native(),segment=2,control=(0,0,0,0))
    assert not fresh[old.context_width:new.context_width].any()


@pytest.mark.parametrize('attacker',[0,1])
def test_symmetric_milestone_once_and_goal_terminal_full_reward(attacker):
    r=reward();r.reset(step(0));hp=[10000,10000];defender=1-attacker
    def contact(f,before,after):
        e=hit(f,before,after);e.update(attacker_seat=attacker,defender_seat=defender)
        hp[defender]=after
        return r.step(step(f,tuple(hp),(e,)))
    values,parts=contact(1,10000,8000)
    assert values[attacker]==pytest.approx(.7)  # 2000 damage + 5000 milestone
    assert values[defender]==pytest.approx(-.2) and not r.ended
    assert r.goal_outcome is None
    values,_=r.step(step(2,tuple(hp)))
    assert values==(0.,0.)
    values,parts=contact(3,8000,6000)
    assert values[attacker]==pytest.approx(1.2)
    assert values[defender]==pytest.approx(-1.2)
    assert r.goal_outcome==('p1_win' if attacker==0 else 'p2_win') and r.ended
    assert r.totals[attacker]['milestone_count']==1
    with pytest.raises(RuntimeError):r.step(step(4,tuple(hp)))
    r.reset(step(0));assert not any(r.milestones) and r.goal_outcome is None


def test_overshoot_awards_both_once_without_mutating_native_state():
    r=reward();r.reset(step(0));s=step(1,(10000,5500),(hit(1,10000,5500),))
    values,_=r.step(s,truncated=True)
    assert values==pytest.approx((1.95,-1.45))
    assert s.outcome.value=='ongoing' and not s.terminated
    assert r.goal_outcome=='p1_win'


def test_same_frame_trade_is_draw_without_contact_order_bias():
    for reverse in (False,True):
        r=reward();r.reset(step(0))
        a=hit(1,10000,6000);b=hit(1,10000,6000)
        b.update(attacker_seat=1,defender_seat=0)
        events=[b,a] if reverse else [a,b]
        for i,e in enumerate(events):e['order']=i+1
        values,_=r.step(step(1,(6000,6000),events))
        assert r.goal_outcome=='double_ko' and values==(.5,.5)


def test_goal_is_based_on_reset_hp_and_not_a_hardcoded_10000():
    r=reward();r.reset(step(0,(9000,5000)))
    values,_=r.step(step(1,(9000,4000),(hit(1,5000,4000),)))
    assert values==pytest.approx((.6,-.1)) and not r.ended
    r.step(step(2,(9000,3000),(hit(2,4000,3000),)))
    assert r.goal_outcome=='p1_win'


def test_milestone_telemetry_is_separate_and_reward_accounting_balances():
    from soku_rl.rl.reward_batches import RewardBatch
    r=reward();r.reset(step(0))
    values,parts=r.step(step(1,(10000,8000),(hit(1,10000,8000),)))
    for seat in (0,1):
        batch=RewardBatch(10000.,0);batch.add(parts[seat],values[seat])
        row=batch.row(0,1,True)
        assert row['schema']==2 and row['reward_residual']==pytest.approx(0)
        assert row['hp']['milestone']==(5000 if seat==0 else 0)
        assert row['hp']['terminal']==0


def test_goal_episode_ends_before_native_ko_and_partial_reset_is_per_instance():
    from soku_rl.env import EpisodeConfig, TwoPlayerVectorEnv
    from soku_rl.env.encoding import AGENTS
    from soku_rl.env.match import LEGACY_MATCH
    from soku_rl.env.observation.animation import AnimationObservation, frame_width
    from soku_rl.pomg import Outcome, TimeStep
    from test_env_timing import RecordingBackend, VISIBILITY

    class Backend(RecordingBackend):
        def _state(self,slot):
            f=self.frames[slot]
            # Each lane's other side wins, deliberately on different frames.
            defender=1-slot;before=10000-max(0,f-1)*(4000 if slot==0 else 2000)
            after=10000-f*(4000 if slot==0 else 2000)
            hp=[10000,10000];hp[defender]=after
            events=[]
            if f:
                e=hit(f,before,after);e.update(attacker_seat=slot,defender_seat=defender)
                events=[e]
            obs=AnimationObservation(f,(0.,)*frame_width(16))
            return TimeStep(f,(obs,obs),(0.,0.),Outcome.ONGOING,
                dict(segment=1,hp=tuple(hp),native_combat_events=events))

    config=EpisodeConfig(7200,8,1,0,'animation',VISIBILITY,LEGACY_MATCH,
        combat_reward=dict(combo_beta=0,counter_coefficient=0,passive_b=0,
                           damage_goal_milestone=.2,damage_goal_win=.4))
    backend=Backend();env=TwoPlayerVectorEnv(backend,2,config)
    try:
        env.reset({0:1,1:2})
        actions=dict.fromkeys(AGENTS,256)
        result=env.step({0:actions,1:actions})
        assert all(result[2][0].values()) and not any(result[2][1].values())
        assert not any(result[3][0].values())
        info=result[4][0][AGENTS[0]]
        assert info['outcome']=='p1_win' and info['hp']==(10000,6000)
        assert info['training_damage_goal']['native_outcome']=='ongoing'
        assert info['training_damage_goal']['milestone_bonus']==(5000.,0.)
        assert info['training_damage_goal']['milestone_count']==(1,0)
        assert info['training_damage_goal']['terminal_reward']==(10000.,-10000.)
        assert env.episodes[0].ended and not env.episodes[1].ended
        env.reset({0:3})
        assert env.episodes[0].reward.milestones==[False,False]
        assert env.episodes[1].reward.milestones==[False,True]
        result=env.step({1:actions})
        assert result[4][1][AGENTS[1]]['outcome']=='p2_win'
        assert all(result[2][1].values()) and backend.frames[0]==0
    finally:env.close()


@pytest.mark.parametrize('settings',[
    dict(damage_goal_win=.4),dict(damage_goal_milestone=.2),
    dict(damage_goal_milestone=.4,damage_goal_win=.2),
    dict(damage_goal_milestone=0,damage_goal_win=.4),
    dict(damage_goal_milestone=.2,damage_goal_win=1.1),
    dict(damage_goal_bonus_fraction=float('nan')),
])
def test_invalid_goals_fail_closed(settings):
    with pytest.raises(ValueError):CombatRewardConfig(**settings)


class FeatureEnv(gym.Env):
    action_space=gym.spaces.Discrete(620)
    def __init__(self,new=False):
        self.layout=DangerLayout(64,combat_state=new)
        self.observation_space=gym.spaces.Box(-np.inf,np.inf,(self.layout.width,),np.float32)
    def reset(self,*,seed=None,options=None):
        return DangerBuilder(self.layout).build(np.zeros(1832,np.float32),native(),segment=1,control=(0,0,0,0)),{}
    def step(self,action):
        return self.reset()[0],0.,False,False,{}


def test_explicit_checkpoint_expansion_distribution_equivalence_gradients_and_restore(tmp_path):
    torch.set_num_threads(1)
    old=DummyVecEnv([FeatureEnv]);new=DummyVecEnv([lambda:FeatureEnv(True)])
    try:
        source=PPO('MlpPolicy',old,n_steps=4,batch_size=4,seed=7,
            device='cpu',
            policy_kwargs=dict(features_extractor_class=DangerTokenFeatures,
                features_extractor_kwargs=dict(special_slots=64),net_arch=[8]))
        target=migrate_combat_student(source,new)
        source.policy.set_training_mode(False);target.policy.set_training_mode(False)
        with torch.no_grad():
            a=source.policy.get_distribution(torch.from_numpy(old.reset())).distribution.probs
            b=target.policy.get_distribution(torch.from_numpy(new.reset())).distribution.probs
        torch.testing.assert_close(a,b,rtol=1e-5,atol=1e-7)
        assert not target.policy.optimizer.state
        target.save(tmp_path/'new.zip');restored=PPO.load(tmp_path/'new.zip',env=new,device='cpu')
        assert restored.observation_space.shape==(3561,)
        with pytest.raises(ValueError):PPO.load(tmp_path/'new.zip',env=old)
        x=torch.from_numpy(new.reset());at=DangerLayout(64).context_width
        x[:,at:at+22]=1
        loss=-target.policy.get_distribution(x).log_prob(torch.tensor([120])).mean()
        target.policy.optimizer.zero_grad();loss.backward()
        assert target.policy.features_extractor.context[0].weight.grad[:,at:].abs().sum()>0
        with pytest.raises(ValueError):migrate_combat_student(target,new)
    finally:old.close();new.close()


def test_teacher_source_validation_and_restore_are_explicitly_width_bound():
    g=guide(observation_width=3561);row=sample()
    row['observation']=PackedObservation.pack(np.zeros(3561,np.float32))
    assert validate_training_rows([row],g.compiler,observation_width=3561)['rows']==1
    with pytest.raises(ValueError):validate_training_rows([row],g.compiler)
    state=g.save_state()
    with pytest.raises(ValueError,match='width'):guide().restore_state(state)
    g.restore_state(state)
