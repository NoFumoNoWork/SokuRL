"""Synthetic quota-tail safety and the user-selected reward configuration."""
from pathlib import Path
import json

import pytest
import torch
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import DummyVecEnv

from soku_rl.env.reward import CombatReward, CombatRewardConfig
from soku_rl.pomg import Outcome
from soku_rl.rl.command_supervision import StudentTeacherPPO
from soku_rl.rl.frame_decisions import DurationRolloutBuffer
from soku_rl.rl.ppo import parameter_hash
from soku_rl.rl.takeover_training import ActorBC
from train_source_dagger import StudentAuditCallback, discard_quota_tail
from test_source_training import Env, guide, sample
from test_reward_v2 import step, hit


class TerminalEnv(Env):
    def step(self, action):
        x, reward, _, _, info=super().step(action)
        done=self.frame==8
        if done:
            info.update(episode=dict(r=reward,l=8),frame=8,hp=[0,10000],outcome='p2_win',
                        learner_seat=0,training_context={},combat_metrics={},combat_reward_summary={})
        return x,reward,done,False,info


def test_simultaneous_terminal_quota_discards_partial_without_ppo_or_bc(tmp_path):
    torch.set_num_threads(1)
    env=DummyVecEnv([TerminalEnv,TerminalEnv]);g=guide()
    try:
        model=StudentTeacherPPO('MlpPolicy',env,n_steps=4,batch_size=4,n_epochs=2,
            gamma=1,seed=7,device='cpu',policy_kwargs=dict(net_arch=[8]),
            rollout_buffer_class=DurationRolloutBuffer)
        model.set_logger(configure(str(tmp_path),[]))
        bc=ActorBC(model,.1,.001);model.command_supervision=g,bc
        callback=StudentAuditCallback(tmp_path,limit=1)
        g.begin_cycle(model);original=parameter_hash(model.policy)
        model.learn(8,callback=callback,reset_num_timesteps=False)
        assert len(callback.episodes)==2  # Both simultaneous results must be retained, not hidden.
        assert model.num_timesteps==4 and not model.rollout_buffer.full
        g.samples.append(sample())
        tail=discard_quota_tail(g,model,0)
        assert tail['decisions']==4 and tail['discarded_teacher_labels']==1
        assert tail['ppo_updates']==tail['bc_updates']==0
        assert model._n_updates==bc.updates==0 and parameter_hash(model.policy)==original
        assert not g.samples and g.active_cycle is None and model.rollout_buffer.pos==0
        state=g.save_state();other=guide();other.restore_state(state)
        assert other.completed_rollouts==0 and not other.actors
        lines=[json.loads(line) for line in (tmp_path/'student-episodes.jsonl').read_text().splitlines()]
        assert len(lines)==2 and all(x['actor_source']=='student' for x in lines)
    finally:env.close()


def test_quota_tail_does_not_discard_an_updated_policy(tmp_path):
    env=DummyVecEnv([Env]);g=guide()
    try:
        model=StudentTeacherPPO('MlpPolicy',env,n_steps=4,batch_size=4,
                              policy_kwargs=dict(net_arch=[8]),device='cpu')
        g.begin_cycle(model)
        with torch.no_grad():next(model.policy.parameters()).add_(.01)
        with pytest.raises(RuntimeError,match='changed policy'):
            discard_quota_tail(g,model,0)
    finally:env.close()


def test_win_damage_only_reward_has_no_combo_counter_or_passive_bonus():
    reward=CombatReward(CombatRewardConfig(combo_beta=0,counter_coefficient=0,passive_b=0,
                                         technical_cap=0,unknown_combo_policy='no_bonus'))
    reward.reset(step(0))
    e=hit(1,10000,9000);e.update(counter_hit_first=True,independent_input_segment=True)
    values,parts=reward.step(step(1,(10000,9000),(e,)))
    assert values==pytest.approx((.1,-.1))
    for p in parts:assert p['combo']==p['counter']==p['passive']==0
    values,_=reward.step(step(2,(10000,9000),outcome=Outcome.P1_WIN))
    assert values==(1.,-1.)


def test_win_damage_idle_is_not_penalized_but_existing_timeout_rule_is_retained():
    reward=CombatReward(CombatRewardConfig(combo_beta=0,counter_coefficient=0,passive_b=0,
                                         technical_cap=0,unknown_combo_policy='no_bonus'))
    reward.reset(step(0))
    for f in range(1,244):
        values,_=reward.step(step(f,qualified_passive=(True,True)))
        assert values==(0.,0.)
    values,_=reward.step(step(244),truncated=True)
    assert values==(-1.,-1.)
