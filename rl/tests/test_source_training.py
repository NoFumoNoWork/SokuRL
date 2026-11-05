"""Synthetic training plumbing only; native evidence comes from bounded runs."""
import copy
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
import torch
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import DummyVecEnv

from soku_rl.rl.command_supervision import StudentTeacherPPO
from soku_rl.rl.frame_decisions import DurationRolloutBuffer
from soku_rl.rl.source_training import TrainingSourceDAgger, validate_training_rows, tree_equal, actor_hash
from soku_rl.rl.storage import PackedObservation
from soku_rl.rl.takeover_training import ActorBC, save_bundle, restore_bundle
from train_source_dagger import StudentAuditCallback
from test_source_dataset import fixture
from test_teacher_continuous import teacher


def guide(**kwargs):
    actor = teacher()
    return TrainingSourceDAgger(actor.package,
        dict(script='01_marisa_main.ai', instruction_limit=200000),
        actor.interface, seed=17, batch_size=4, max_bc_steps=1, max_kl=.1, **kwargs)


def sample(lane=0, frame=116):
    _, y, contexts, _ = fixture()
    context = contexts[0]
    context.update(lane=lane, frame=frame)
    context['teacher_source_calls'][0]['frame'] = frame
    return dict(observation=PackedObservation.pack(np.zeros(3539, np.float32)),
                action=int(y[0]), context=context)


@pytest.mark.parametrize('change', ['teacher', 'future', 'recipe', 'nan', 'duplicate', 'unknown'])
def test_bad_training_rows_never_fall_back(change):
    g = guide()
    row = sample()
    rows = [row]
    if change == 'teacher': row['context']['actor_source'] = 'teacher'
    if change == 'future': row['context']['teacher_source_calls'][0]['frame'] += 4
    if change == 'recipe': row['context']['teacher_source_calls'][0]['arguments'] = [5]
    if change == 'nan':
        x = row['observation'].unpack(); x[0] = np.nan
        row['observation'] = PackedObservation.pack(x)
    if change == 'duplicate': rows.append(copy.deepcopy(row))
    if change == 'unknown': row['context']['reason'] = 'UNKNOWN'
    with pytest.raises(ValueError): validate_training_rows(rows, g.compiler)


def test_no_label_cycle_is_blocked_not_neutral_training():
    with pytest.raises(RuntimeError, match='BLOCKED'):
        validate_training_rows([], guide().compiler)


def test_node_source_program_validation_preserves_disagreement():
    g = guide(); row = sample()
    row['context'].update(reason='EXACT_SOURCE_PROGRAM_DELAY_ZERO', teacher_action=120,
        teacher_node=dict(node='aaa', source='@community/01_marisa_main.ai', line=1929,
            frame=116, candidates=['WAIT4_THEN_3A_OR_5A', '5C'], recommendation='5C',
            input_context=dict(hold_b=0, hold_c=0, requested=[0]*10,
                facing=1, is_dir_front=True, front=3, down_front=2)))
    target, _ = __import__('soku_rl.rl.node_commands', fromlist=['command_for_branch']).command_for_branch(
        row['context']['teacher_node'], '5C', g.compiler)
    row['action'] = target; row['context']['teacher_action'] = target
    assert validate_training_rows([row], g.compiler)['nodes'] == 1
    row['context']['teacher_node']['line'] += 1
    with pytest.raises(ValueError): validate_training_rows([row], g.compiler)


class Env(gym.Env):
    observation_space = gym.spaces.Box(-1, 1, (3539,), np.float32)
    action_space = gym.spaces.Discrete(620)
    def reset(self, *, seed=None, options=None):
        self.frame = 0
        return np.zeros(3539, np.float32), {}
    def step(self, action):
        self.frame += 4
        x = np.zeros(3539, np.float32); x[0] = self.frame/100
        return x, float(action % 7), False, False, dict(
            actor_source='student', decision_action=int(action), decision_native_frames=4)


class SyntheticCallback(StudentAuditCallback):
    def __init__(self, out, supervisor):
        super().__init__(out); self.supervisor = supervisor
    def _on_step(self):
        for lane in range(self.model.n_envs):
            row = sample(lane, int(self.model.num_timesteps)*4)
            self.supervisor.samples.append(row)
            if len(self.supervisor.probes) < 4:
                self.supervisor.probes.append(row['observation'])
        return super()._on_step()


def test_two_ppo_bc_cycles_fresh_rollout_and_bundle_restore(tmp_path):
    torch.set_num_threads(1)
    env = DummyVecEnv([Env, Env]); g = guide()
    try:
        model = StudentTeacherPPO('MlpPolicy', env, n_steps=4, batch_size=4, n_epochs=2,
            gamma=1, learning_rate=.001, seed=7, device='cpu',
            policy_kwargs=dict(net_arch=[8]), rollout_buffer_class=DurationRolloutBuffer)
        model.set_logger(configure(str(tmp_path), []))
        bc = ActorBC(model, .1, .001); model.command_supervision = g, bc
        callback = SyntheticCallback(tmp_path, g)
        for cycle in range(2):
            g.begin_cycle(model)
            model.learn(8, callback=callback, reset_num_timesteps=False)
            audit = g.cycle_audits[-1]
            assert audit['ppo_actor_changed'] and audit['ppo_critic_changed'] and audit['bc_actor_changed']
            assert audit['bc_critic_exclusive_unchanged'] and audit['bc_ppo_optimizer_unchanged']
            assert callback.rollout_audit['policy_hash'] == audit['policy_before_ppo']
        assert g.cycle_audits[1]['policy_before_ppo'] == g.cycle_audits[0]['policy_after_bc']
        assert model.num_timesteps == 16 and model._n_updates == 4 and bc.updates == 2
        assert not g.samples and len(g.replay) == 16
        manifest = save_bundle(tmp_path/'bundle', model, bc, dict(guide=g.save_state()), dict(test=1))
        loader = lambda path, env, device: StudentTeacherPPO.load(path, env=env, device=device,
            rollout_buffer_class=DurationRolloutBuffer, force_reset=True)
        restored, other_bc, state = restore_bundle(manifest, env, 'cpu', dict(test=1), .1, .001,
                                                  model_loader=loader)
        other = guide(); other.restore_state(state['guide'])
        assert len(other.replay) == 16 and other.completed_rollouts == 2
        assert not other.actors and not other.samples and other.active_cycle is None
        assert tree_equal(model.policy.state_dict(), restored.policy.state_dict())
        assert tree_equal(model.policy.optimizer.state_dict(), restored.policy.optimizer.state_dict())
        assert other_bc.updates == bc.updates
        assert tree_equal(g.rng.bit_generator.state, other.rng.bit_generator.state)
    finally:
        env.close()


def test_cycle_order_and_partial_checkpoint_rejected():
    g = guide()
    fake = SimpleNamespace(num_timesteps=0, _n_updates=0, n_steps=4, n_envs=2,
                           rollout_buffer=SimpleNamespace(full=False))
    with pytest.raises(RuntimeError, match='complete fresh'): g.finish_rollout(fake, None, {})
    g.active_cycle = dict(timesteps=0, updates=0)
    with pytest.raises(RuntimeError, match='completed phase'): g.save_state()


def test_critic_only_change_cannot_be_reported_as_actor_update():
    env = DummyVecEnv([Env])
    try:
        model = StudentTeacherPPO('MlpPolicy', env, n_steps=4, batch_size=4,
            policy_kwargs=dict(net_arch=[8]), device='cpu')
        before = actor_hash(model.policy)
        with torch.no_grad():
            next(model.policy.value_net.parameters()).add_(1.)
        assert actor_hash(model.policy) == before
        with torch.no_grad():
            next(model.policy.action_net.parameters()).add_(1.)
        assert actor_hash(model.policy) != before
    finally:
        env.close()
