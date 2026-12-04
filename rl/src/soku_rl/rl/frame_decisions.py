"""Student-only decision repeat with independent native frame counts per lane.

Teachers must stay below/outside this wrapper and reconcile EVERY native frame.
Do not attach a teacher querying once per repeat interval to this view.
"""
import numpy as np
from stable_baselines3.common.vec_env import VecEnvWrapper
from soku_rl.rl.compact_shared import CompactLayout
from gymnasium import spaces
from stable_baselines3.common.callbacks import BaseCallback
from soku_rl.rl.buffers import PackedRolloutBuffer


class FrameDecisionView(VecEnvWrapper):
    def __init__(self, venv, frames=4, compact_slots=None):
        if type(frames) is not int or frames < 1:
            raise ValueError('positive native frame decision interval required')
        self.frames = frames
        self.layout = CompactLayout(compact_slots) if compact_slots is not None else None
        observation_space = (spaces.Box(-np.inf, np.inf, (self.layout.width,), np.float32)
                             if self.layout else venv.observation_space)
        super().__init__(venv, observation_space=observation_space)
        self.pending_actions = None
        self.last_durations = np.zeros(venv.num_envs, np.int64)
        self.native_frames = np.zeros(venv.num_envs, np.int64)

    def _encode(self, observations):
        return self.layout.pack(observations) if self.layout else observations

    def reset(self):
        if self.pending_actions is not None:
            raise RuntimeError('cannot reset a pending repeated decision')
        self.last_durations[:] = 0
        return self._encode(self.venv.reset())

    def step_async(self, actions):
        if self.pending_actions is not None:
            raise RuntimeError('pending repeated decision')
        self.pending_actions = np.array(actions, copy=True)

    def _start_decision(self, actions):
        pass

    def _native_actions(self, actions):
        return actions

    def _observe_native(self, observations, rewards, dones, infos):
        pass

    def _terminal_observation(self, observation, lane):
        return self._encode(observation)

    def step_wait(self):
        if self.pending_actions is None:
            raise RuntimeError('step_async required')
        actions = self.pending_actions
        self.pending_actions = None
        self._start_decision(actions)
        total = np.zeros(self.num_envs, np.float64)
        per_frame = [[] for _ in range(self.num_envs)]
        per_frame_rewards = [[] for _ in range(self.num_envs)]
        done = np.zeros(self.num_envs, bool)
        self.active_lanes = tuple(range(self.num_envs))
        step_active = getattr(self.venv, 'step_active', None)
        for duration in range(1, self.frames + 1):
            primitive = self._native_actions(actions)
            if step_active is not None:
                obs, reward, ended, infos = step_active(
                    primitive, self.active_lanes, last=duration == self.frames)
            elif len(self.active_lanes) == self.num_envs:
                obs, reward, ended, infos = self.venv.step(primitive)
            else:
                obs, reward, ended, infos = self._step_remaining(primitive, obs)
            self._observe_native(obs, reward, ended, infos)
            for lane in self.active_lanes:
                total[lane] += reward[lane]
                per_frame[lane].append(infos[lane])
                per_frame_rewards[lane].append(float(reward[lane]))
            if ended.any():
                done |= ended
                self.active_lanes = tuple(i for i in self.active_lanes if not done[i])
                if not self.active_lanes:
                    break
        self.last_durations[:] = [len(rows) for rows in per_frame]
        self.native_frames += self.last_durations
        output = []
        for lane, rows in enumerate(per_frame):
            info = dict(rows[-1])
            if self.layout and 'terminal_observation' in info:
                info['terminal_observation'] = self._terminal_observation(info['terminal_observation'], lane)
            info.update(decision_native_frames=len(rows),
                decision_frame_infos=rows, decision_frame_rewards=per_frame_rewards[lane],
                actor_source='student', decision_action=int(actions[lane]))
            output.append(info)
        return self._encode(obs), total.astype(np.float32), done, output

    def _step_remaining(self, actions, previous):
        """Gym's in-process vector adapter exposes individual environments."""
        from stable_baselines3.common.vec_env import DummyVecEnv
        if not isinstance(self.venv, DummyVecEnv):
            raise TypeError('Independent decision repeats require step_active for this vector environment')
        obs = previous.copy()
        rewards = np.zeros(self.num_envs, np.float32)
        dones = np.zeros(self.num_envs, bool)
        infos = [{} for _ in range(self.num_envs)]
        for i in self.active_lanes:
            env = self.venv.envs[i]
            row, rewards[i], term, trunc, info = env.step(actions[i])
            dones[i] = term or trunc
            infos[i] = dict(info, **{'TimeLimit.truncated': trunc and not term})
            if dones[i]:
                infos[i]['terminal_observation'] = row.copy()
                row, self.venv.reset_infos[i] = env.reset()
            obs[i] = row
        return obs, rewards, dones, infos


def duration_advantages(rewards, values, episode_starts, durations, last_values,
                        dones, gamma, gae_lambda, *, trace_cut=None,
                        lambda_per_decision=False):
    """Per-native-frame discount/trace decay for variable-duration decisions.

    Rewards must already be discounted *within* each decision for gamma != 1.
    FrameDecisionView sums rewards, so its supported PPO integration is gamma=1.
    """
    if (rewards.shape != values.shape or rewards.shape != episode_starts.shape
            or rewards.shape != durations.shape or np.any(durations < 1)):
        raise ValueError('aligned decision durations required')
    advantages = np.zeros_like(rewards)
    if trace_cut is not None and trace_cut.shape != rewards.shape:
        raise ValueError("Actor trace cuts must align with rewards")
    carry = np.zeros(rewards.shape[1], dtype=rewards.dtype)
    for step in reversed(range(len(rewards))):
        live = 1. - (dones if step == len(rewards)-1 else episode_starts[step+1])
        following = last_values if step == len(rewards)-1 else values[step+1]
        discount = gamma ** durations[step]
        delta = rewards[step] + discount * following * live - values[step]
        trace_live = live if trace_cut is None else live * ~trace_cut[step]
        trace_decay = gamma ** durations[step] * (gae_lambda if lambda_per_decision
                                                  else gae_lambda ** durations[step])
        carry = delta + trace_decay * trace_live * carry
        advantages[step] = carry
    return advantages, advantages + values


class DurationRolloutBuffer(PackedRolloutBuffer):
    """Record real durations, including early terminal boundaries, for GAE."""
    def reset(self):
        super().reset()
        self.durations = np.zeros((self.buffer_size, self.n_envs), np.int64)
        self.pending_durations = None

    def add(self, *args, **kwargs):
        if self.pending_durations is None:
            raise RuntimeError('duration callback required; refusing assumed 4F samples')
        durations = np.asarray(self.pending_durations)
        if (durations.shape != (self.n_envs,) or durations.dtype.kind not in 'iu'
                or np.any(durations < 1)):
            raise ValueError('invalid native durations')
        self.durations[self.pos] = durations
        super().add(*args, **kwargs)
        self.pending_durations = None

    def compute_returns_and_advantage(self, last_values, dones):
        if self.gamma != 1:
            raise ValueError('undiscounted intra-decision rewards require gamma=1')
        self.bootstrap_values = last_values.detach().cpu().numpy().flatten().copy()
        self.bootstrap_dones = np.asarray(dones, dtype=bool).copy()
        self.advantages, self.returns = duration_advantages(self.rewards, self.values,
            self.episode_starts, self.durations, self.bootstrap_values,
            self.bootstrap_dones, self.gamma, self.gae_lambda,
            lambda_per_decision=getattr(self, 'gae_per_decision', False))
        critic_lambda = getattr(self, 'critic_gae_lambda', None)
        if critic_lambda is not None and critic_lambda != self.gae_lambda:
            _, self.returns = duration_advantages(self.rewards, self.values,
                self.episode_starts, self.durations, self.bootstrap_values,
                self.bootstrap_dones, self.gamma, critic_lambda,
                lambda_per_decision=getattr(self, 'gae_per_decision', False))


class NativeDurationCallback(BaseCallback):
    def _on_step(self):
        self.model.rollout_buffer.pending_durations = np.asarray(
            [info['decision_native_frames'] for info in self.locals['infos']], np.int64)
        return True


def migrate_student(source, env, device='cpu', slots=64):
    """Explicit new input/4F contract, identical weights, fresh optimizer state."""
    import copy
    from stable_baselines3 import PPO
    from soku_rl.rl.compact_shared import CompactSharedFeatures
    from soku_rl.rl.shared_native_features import SharedNativeFeatures
    if (type(source) is not PPO or source.gamma != 1
            or not isinstance(source.policy.features_extractor, SharedNativeFeatures)
            or source.action_space != env.action_space):
        raise ValueError('migration requires shared-native categorical PPO/gamma1')
    kwargs = copy.deepcopy(source.policy_kwargs)
    kwargs['features_extractor_class'] = CompactSharedFeatures
    kwargs['features_extractor_kwargs'] = dict(kwargs.get('features_extractor_kwargs', {}), slots=slots)
    target = PPO(type(source.policy), env, device=device, policy_kwargs=kwargs,
        learning_rate=source.learning_rate, n_steps=source.n_steps, batch_size=source.batch_size,
        n_epochs=source.n_epochs, gamma=source.gamma, gae_lambda=source.gae_lambda,
        clip_range=source.clip_range, clip_range_vf=source.clip_range_vf,
        normalize_advantage=source.normalize_advantage, ent_coef=source.ent_coef,
        vf_coef=source.vf_coef, max_grad_norm=source.max_grad_norm,
        target_kl=source.target_kl, seed=source.seed, verbose=source.verbose,
        rollout_buffer_class=DurationRolloutBuffer)
    target.policy.load_state_dict(source.policy.state_dict(), strict=True)
    target.num_timesteps = 0
    return target
