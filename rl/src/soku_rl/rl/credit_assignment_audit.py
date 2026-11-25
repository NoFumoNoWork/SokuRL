"""Opt-in PPO credit trace from existing decision infos and native events.

This records provenance and the realized PPO surrogate. It does not infer that
an observed action caused a later event, or change native reading or rewards.
"""

import gzip
import hashlib
import json
import os

import numpy as np
import torch

from soku_rl.policy.action65 import INDEX
from .frame_decisions import duration_advantages
from .target_card_view import PREPARE_CHOICES

TARGET_PRIMARY = (INDEX['236B'], INDEX['623B'], INDEX['5move'])


def _sample_key(action, log_probability, advantage, value):
    return (int(action), float(np.float32(log_probability)),
            float(np.float32(advantage)), float(np.float32(value)))


def _sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _json_value(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f'Credit audit cannot serialize {type(value).__name__}')


class CreditAssignmentAudit:
    """Keep one bounded rollout in memory, then save it before PPO updates."""

    def __init__(self, output):
        self.output = output / 'credit-assignment'
        self.rollout_rows = []
        self.optimizer_rows = []
        self.capture = None
        self.batch = 0
        self.sample_index = {}

    def start_rollout(self):
        self.rollout_rows = []

    def record_step(self, buffer, slots, actions, infos):
        step = int(buffer.pos)
        if len(slots) != len(actions) or len(actions) != len(infos):
            raise RuntimeError('Credit audit lane count mismatch')
        for lane, (slot, action, info) in enumerate(zip(slots, actions, infos, strict=True)):
            frames = info['decision_frame_infos']
            if len(frames) != int(info['decision_native_frames']):
                raise RuntimeError('Credit audit decision duration mismatch')
            selected = []
            for frame_info, frame_reward in zip(frames, info['decision_frame_rewards'], strict=True):
                frame = frame_info.get('frame')
                if frame is None:
                    raise RuntimeError('Credit audit requires the existing native frame field')
                events = frame_info.get('native_combat_events')
                if events is None:
                    raise RuntimeError('Credit audit requires the existing combat event stream')
                parts = frame_info.get('bo3_reward')
                if parts is None:
                    raise RuntimeError('Credit audit requires existing BO3 reward parts')
                if events or abs(float(frame_reward)) > 1e-10:
                    selected.append(dict(frame=int(frame), reward=float(frame_reward),
                                         reward_parts=parts, events=events))
            self.rollout_rows.append(dict(step=step, lane=lane, slot=int(slot),
                action=int(action), primary=int(action)//PREPARE_CHOICES,
                learner_seat=int(info['learner_seat']),
                episode_id=info.get('episode_id'),
                first_frame=int(frames[0]['frame']), last_frame=int(frames[-1]['frame']),
                duration=len(frames), frame_rewards=[float(x) for x in info['decision_frame_rewards']],
                selected_frames=selected))

    def before_update(self, buffer, transitions):
        if not buffer.full:
            raise RuntimeError('Credit audit requires a completed PPO rollout')
        shape = (buffer.buffer_size, buffer.n_envs)
        if len(self.rollout_rows) != int(np.prod(shape)):
            raise RuntimeError('Credit audit lost decision rows')
        for expected, row in enumerate(self.rollout_rows):
            step, lane = divmod(expected, buffer.n_envs)
            if ((row['step'], row['lane']) != (step, lane)
                    or row['action'] != int(buffer.actions[step, lane, 0])
                    or row['duration'] != int(buffer.durations[step, lane])
                    or not np.isclose(sum(row['frame_rewards']), buffer.rewards[step, lane],
                                      rtol=0, atol=1e-5)):
                raise RuntimeError(f'Credit audit lost on-policy alignment at {step}/{lane}')
        current, _ = duration_advantages(buffer.rewards, buffer.values,
            buffer.episode_starts, buffer.durations, buffer.bootstrap_values,
            buffer.bootstrap_dones, buffer.gamma, buffer.gae_lambda,
            lambda_per_decision=buffer.gae_per_decision)
        if not np.allclose(current, buffer.advantages, rtol=0, atol=1e-6):
            raise RuntimeError('Credit audit cannot reproduce current Actor Advantage')
        self.sample_index = {}
        for step in range(buffer.buffer_size):
            for lane in range(buffer.n_envs):
                action = int(buffer.actions[step, lane, 0])
                if action//PREPARE_CHOICES not in TARGET_PRIMARY or not buffer.actor_keep[step, lane]:
                    continue
                key = _sample_key(action, buffer.log_probs[step, lane],
                                  buffer.advantages[step, lane], buffer.values[step, lane])
                if key in self.sample_index:
                    raise RuntimeError('Credit audit optimizer sample identity is ambiguous')
                self.sample_index[key] = (step, lane)
        old, _ = duration_advantages(buffer.rewards, buffer.values,
            buffer.episode_starts, buffer.durations, buffer.bootstrap_values,
            buffer.bootstrap_dones, buffer.gamma, buffer.gae_lambda,
            lambda_per_decision=False)
        self.output.mkdir(parents=True, exist_ok=True)
        stem = f'rollout-{int(transitions):09d}'
        data_path = self.output / f'{stem}.npz'
        rows_path = self.output / f'{stem}.jsonl.gz'
        if data_path.exists() or rows_path.exists():
            raise RuntimeError('Credit audit refuses to overwrite a captured rollout')
        temporary = data_path.with_name(data_path.name + '.tmp')
        with temporary.open('wb') as stream:
            np.savez_compressed(stream, actions=buffer.actions, rewards=buffer.rewards,
                values=buffer.values, advantages=buffer.advantages,
                old_frame_advantages=old, returns=buffer.returns,
                log_probs=buffer.log_probs, durations=buffer.durations,
                episode_starts=buffer.episode_starts, actor_keep=buffer.actor_keep,
                bootstrap_values=buffer.bootstrap_values,
                bootstrap_dones=buffer.bootstrap_dones, gamma=buffer.gamma,
                gae_lambda=buffer.gae_lambda, gae_per_decision=buffer.gae_per_decision)
        os.replace(temporary, data_path)
        temporary = rows_path.with_name(rows_path.name + '.tmp')
        with gzip.open(temporary, 'wt', encoding='utf-8') as stream:
            for row in self.rollout_rows:
                stream.write(json.dumps(row, ensure_ascii=False, default=_json_value) + '\n')
        os.replace(temporary, rows_path)
        self.optimizer_rows = []
        self.batch = 0
        self.capture = dict(transitions=int(transitions), decisions=len(self.rollout_rows),
            requested_623b=sum(row['primary'] == INDEX['623B'] for row in self.rollout_rows),
            data=str(data_path), data_sha256=_sha(data_path),
            decisions_file=str(rows_path), decisions_sha256=_sha(rows_path))
        return dict(self.capture)

    def record_minibatch(self, epoch, actions, actor, raw_advantage,
                         normalized_advantage, ratio, old_log_probability, old_value, clip):
        if self.capture is None:
            raise RuntimeError('Credit audit optimizer has no captured rollout')
        self.batch += 1
        primary = actions // PREPARE_CHOICES
        chosen = actor & ((primary == TARGET_PRIMARY[0]) | (primary == TARGET_PRIMARY[1])
                          | (primary == TARGET_PRIMARY[2]))
        if not bool(chosen.any()):
            return
        clipped = ((normalized_advantage > 0) & (ratio > 1 + clip)
                   | (normalized_advantage < 0) & (ratio < 1 - clip))
        for action, raw, norm, likelihood, old, value, inactive in zip(
                actions[chosen].detach().cpu().tolist(),
                raw_advantage[chosen].detach().cpu().tolist(),
                normalized_advantage[chosen].detach().cpu().tolist(),
                ratio[chosen].detach().cpu().tolist(),
                old_log_probability[chosen].detach().cpu().tolist(),
                old_value[chosen].detach().cpu().tolist(),
                clipped[chosen].detach().cpu().tolist(), strict=True):
            key = _sample_key(action, old, raw, value)
            if key not in self.sample_index:
                raise RuntimeError('Credit audit cannot map optimizer sample to its PPO decision')
            step, lane = self.sample_index[key]
            self.optimizer_rows.append(dict(epoch=int(epoch), batch=self.batch,
                step=step, lane=lane, action=int(action), primary=int(action)//PREPARE_CHOICES,
                raw_advantage=float(raw), normalized_advantage=float(norm),
                ratio=float(likelihood), old_probability=float(np.exp(old)),
                surrogate_clipped=bool(inactive),
                logprob_gradient_coefficient=(0. if inactive else float(norm*likelihood))))

    def after_update(self):
        if self.capture is None:
            raise RuntimeError('Credit audit optimizer summary missing capture')
        path = self.output / f"rollout-{self.capture['transitions']:09d}-ppo.json"
        if path.exists():
            raise RuntimeError('Credit audit refuses to overwrite optimizer rows')
        path.write_text(json.dumps(dict(self.capture, rows=self.optimizer_rows),
                                   indent=2, ensure_ascii=False), encoding='utf-8')
        result = dict(self.capture, optimizer=str(path), optimizer_sha256=_sha(path),
                      optimizer_target_rows=len(self.optimizer_rows),
                      optimizer_623b_rows=sum(row['primary'] == INDEX['623B']
                                              for row in self.optimizer_rows))
        self.capture = None
        return result
