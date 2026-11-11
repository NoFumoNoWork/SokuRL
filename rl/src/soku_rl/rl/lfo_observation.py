"""Opt-in offline learning-from-observation preparation, with no native I/O.

Teacher payloads contain exactly schema/observations/frames/episode_starts.
The packed1541 schema removes executor fields299:303 and327:329 from the
existing1547 observation; native action IDs and factual histories stay intact.
It is observational state, not a claim of pixel-only or human-visible data.
Unknown fields are rejected, not silently discarded. Numeric arrays cannot
prove their provenance: producers must use the reviewed existing observation
layout, never encode keys/intents/logits inside observational fields.

Self traces alone supply executed command labels to fit TemporalInverse.
Future observations are permitted only in its OFFLINE temporal window. Inferred
labels may be accepted, ambiguous, rejected or incomplete; no teacher-action,
nearest-action or class-zero fallback exists. student_batch exposes past/current
observations and accepted pseudo-labels, never the future inverse window.
Original truth is accepted only by audit_original_truth, never a training API.
No L2, old grounding loss, checkpoint loading or training launcher is provided.
"""
from collections.abc import Mapping
import hashlib

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .danger_contract import FIGHTER_WIDTH, NUMERIC


SCHEMA = 'lfo_observations1541_v1'
SELF_SCHEMA = 'lfo_self_executed_commands_v1'
WIDTH = 1541
MAX_ROWS = 4096
MAX_ACTIONS = 65
INDICES = np.r_[0:299, 303:327, 329:1547]
INCOMPLETE, REJECTED, AMBIGUOUS, ACCEPTED = range(4)
FIELDS = {'schema', 'observations', 'frames', 'episode_starts'}


def _keys(payload, keys):
    if not isinstance(payload, Mapping) or set(payload) != keys:
        raise ValueError('Exact field allowlist required; actions/keys/intents/logits/audit data forbidden here')


def _array(value, shape, name):
    array = np.asarray(value)
    if array.shape != shape or array.dtype.kind not in 'biuf' or not np.isfinite(array).all():
        raise ValueError(f'{name}: finite numeric {shape} required')
    return array


def _flags(value, length, name):
    array = _array(value, (length,), name)
    if not np.isin(array, (0, 1)).all():
        raise ValueError(f'{name}: binary flags required')
    return array.astype(bool)


def _trajectory(payload, width, schema):
    _keys(payload, FIELDS)
    if payload['schema'] != schema:
        raise ValueError('Observation schema mismatch')
    raw = np.asarray(payload['observations'])
    if raw.ndim != 2 or not 1 <= len(raw) <= MAX_ROWS:
        raise ValueError(f'One to {MAX_ROWS} chronological rows required; split whole episodes upstream')
    obs = _array(raw, (len(raw), width), 'observations')
    if (np.abs(obs) > np.finfo(np.float32).max).any():
        raise ValueError('Observations exceed float32 range')
    starts = _flags(payload['episode_starts'], len(obs), 'episode_starts')
    frames = _array(payload['frames'], (len(obs),), 'frames')
    if (not starts[0] or (frames < 0).any() or (frames > 2**31-1).any()
            or (frames != np.floor(frames)).any()):
        raise ValueError('Explicit initial episode start and nonnegative integer frames required')
    frames = frames.astype(np.int64)
    if ((np.diff(frames) <= 0) & ~starts[1:]).any():
        raise ValueError('Frames must strictly increase within each episode')
    return dict(schema=schema, observations=obs.astype(np.float32, copy=True),
                frames=frames.copy(), episode_starts=starts.copy())


def project_observations(payload):
    """Export raw1547 state with controller fields physically removed, not masked.

Input schema is factual1547_v1 with the same four-field allowlist. Call this
upstream of the teacher dataset boundary; teacher learners accept packed1541 only.
"""
    data = _trajectory(payload, 1547, 'factual1547_v1')
    data.update(schema=SCHEMA, observations=data['observations'][:, INDICES].copy())
    return data


def observation_payload(payload):
    """Validate/copy the only teacher dataset format accepted by this module."""
    return _trajectory(payload, WIDTH, SCHEMA)


def _fingerprint(data):
    digest = hashlib.sha256(SCHEMA.encode())
    for key in ('observations', 'frames', 'episode_starts'):
        array = np.ascontiguousarray(data[key])
        digest.update(str(array.shape).encode() + array.tobytes())
    return digest.hexdigest()


def _scale():
    scales = np.ones(1547, np.float32)
    scales[:8] = [1, 1, 256, 256, 7200, 256, 256, 7200]
    for seat in (0, 1):
        at = 8 + seat * FIGHTER_WIDTH
        scales[at:at+len(NUMERIC)] = [1280,1280,20,20,10000,5000,5000,120,60,60,
                                    100,20,10000,100,1,1,1,1,2,64]
        scales[at+len(NUMERIC):at+len(NUMERIC)+4] = [19,2048,256,7200]
    scales[292:299] = [7200,7200,20,20,1000,20,20]
    scales[303:307] = [1024,128,128,128]
    scales[1481:1541] = np.tile([1280,1280,2048,256,7200]*2, 6)
    return scales[INDICES]


def temporal_windows(payload, *, past=2, future=3):
    """Return [T,past+future+1,1541] states, presence and actual frame offsets.

Left padding is zero with presence=0. All future successors must exist in the
same episode; a terminal/reset observation is never substituted. Tails remain
in the output with complete=0. No terminal successor is assumed available.
"""
    if type(past) is not int or type(future) is not int or not 0 <= past <= 16 or not 0 <= future <= 16:
        raise ValueError('Window bounds must be integers in0..16')
    data = observation_payload(payload)
    obs, frames = data['observations'], data['frames']
    episodes = np.cumsum(data['episode_starts'])
    t, width = len(obs), past+future+1
    values = np.zeros((t, width, WIDTH), np.float32)
    present = np.zeros((t, width), np.float32)
    relative = np.zeros((t, width), np.float32)
    for column, offset in enumerate(range(-past, future+1)):
        current = np.arange(max(0, -offset), min(t, t-offset))
        successor = current+offset
        keep = episodes[current] == episodes[successor]
        current, successor = current[keep], successor[keep]
        values[current, column] = obs[successor]
        present[current, column] = 1
        relative[current, column] = frames[successor]-frames[current]
    return dict(observations=values, present=present, relative_frames=relative,
                complete=present[:, past:].all(1), fingerprint=_fingerprint(data))


def _features(windows):
    obs = windows['observations'] / _scale()
    return torch.from_numpy(np.concatenate((obs.reshape(len(obs), -1), windows['present'],
        windows['relative_frames']/60.), axis=1).astype(np.float32))


class TemporalInverse(nn.Module):
    """Small CPU inverse model; fitting labels must be self-executed commands."""
    def __init__(self, *, actions=63, past=2, future=3, hidden=64):
        super().__init__()
        if (type(actions) is not int or not 2 <= actions <= MAX_ACTIONS or type(hidden) is not int
                or not 1 <= hidden <= 256 or type(past) is not int or not 0 <= past <= 16
                or type(future) is not int or not 1 <= future <= 16):
            raise ValueError('Bounded action/window/hidden dimensions required')
        self.actions, self.past, self.future = actions, past, future
        self.network = nn.Sequential(nn.Linear((past+future+1)*(WIDTH+2), hidden), nn.Tanh(),
                                     nn.Linear(hidden, actions))
        self.register_buffer('supported_actions', torch.zeros(actions, dtype=torch.bool))
        self.register_buffer('fitted', torch.tensor(False))

    def forward(self, features):
        return self.network(features)


def _commands(commands, length, actions):
    values = _array(commands, (length,), 'commands')
    if ((values != np.floor(values)).any() or (values < -1).any() or (values >= actions).any()):
        raise ValueError('Commands require integer action IDs or explicit -1 unknown')
    return values.astype(np.int64)


def fit_inverse(model, self_data, *, steps=80, learning_rate=.01):
    """Bounded full-batch synthetic/offline prototype fit, never teacher labels.

Self payload: schema=lfo_self_executed_commands_v1, trajectory=packed payload,
executed_commands[T], command_valid[T]. Command at t produced transition t->t+1;
native animation IDs are not command labels. Unsupported commands remain rejected
at inference. Split complete episodes upstream for calibration/held-out checking.
"""
    _keys(self_data, {'schema', 'trajectory', 'executed_commands', 'command_valid'})
    if self_data['schema'] != SELF_SCHEMA:
        raise ValueError('Only explicit self-executed training traces accepted')
    if type(steps) is not int or not 1 <= steps <= 200 or not 0 < learning_rate <= .1:
        raise ValueError('Prototype requires1..200 steps and learning rate in(0,.1]')
    windows = temporal_windows(self_data['trajectory'], past=model.past, future=model.future)
    commands = _commands(self_data['executed_commands'], len(windows['complete']), model.actions)
    valid = _flags(self_data['command_valid'], len(commands), 'command_valid')
    if ((commands < 0) & valid).any():
        raise ValueError('Unknown self commands cannot be valid')
    valid &= windows['complete']
    if not valid.any():
        raise ValueError('No complete self-labelled temporal windows')
    model.cpu().train()
    x, y = _features(windows)[valid], torch.from_numpy(commands[valid])
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=0.)
    initial = float(F.cross_entropy(model(x), y).detach())
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(x), y)
        if not torch.isfinite(loss):
            raise ValueError('Nonfinite inverse loss')
        loss.backward()
        optimizer.step()
    model.supported_actions.zero_()
    model.supported_actions[y.unique()] = True
    model.fitted.fill_(True)
    model.eval()
    with torch.no_grad():
        final = float(F.cross_entropy(model(x), y))
    return dict(initial_loss=initial, final_loss=final, steps=steps, self_windows=int(valid.sum()),
                source_fingerprint=windows['fingerprint'], l2_coefficient=0.)


def select_labels(probabilities, complete, supported, *, confidence=.8, margin=.2):
    """Calibratable abstention: reject low confidence/unsupported; retain ties.

Ambiguous candidates are diagnostic only. Only ACCEPTED labels enter imitation.
Confidence is not an OOD detector or proof of correctness on teacher trajectories.
"""
    p = np.asarray(probabilities)
    if p.ndim != 2 or not 2 <= p.shape[1] <= MAX_ACTIONS:
        raise ValueError('Action probability matrix required')
    p = _array(p, p.shape, 'probabilities')
    if (p < 0).any() or not np.allclose(p.sum(1), 1, atol=1e-6, rtol=0):
        raise ValueError('Normalized nonnegative probabilities required')
    if not .5 <= confidence <= 1 or not 0 < margin <= 1:
        raise ValueError('Confidence in[.5,1], positive margin required')
    complete = _flags(complete, len(p), 'complete')
    supported = _flags(supported, p.shape[1], 'supported')
    order = np.argsort(p, axis=1)
    best = order[:, -1]
    top = p[np.arange(len(p)), best]
    gap = top-p[np.arange(len(p)), order[:, -2]]
    status = np.full(len(p), INCOMPLETE, np.int8)
    status[complete] = REJECTED
    eligible = complete & supported[best] & (top >= confidence)
    status[eligible & (gap < margin)] = AMBIGUOUS
    status[eligible & (gap >= margin)] = ACCEPTED
    candidates = (top[:, None]-p < margin) & supported[None, :] & complete[:, None]
    labels = np.where(status == ACCEPTED, best, -1).astype(np.int64)
    return dict(labels=labels, status=status, accepted=status == ACCEPTED,
                confidence=top.astype(np.float32), margin=gap.astype(np.float32), candidates=candidates)


def infer_actions(model, teacher_observations, *, confidence=.8, margin=.2):
    """Offline-only inference. No teacher commands/truth or fallback argument."""
    if not bool(model.fitted):
        raise ValueError('Inverse model must first fit self-executed traces')
    windows = temporal_windows(teacher_observations, past=model.past, future=model.future)
    model.cpu().eval()
    with torch.no_grad():
        probabilities = model(_features(windows)).softmax(-1).numpy()
    labels = select_labels(probabilities, windows['complete'], model.supported_actions.numpy(),
                           confidence=confidence, margin=margin)
    labels['fingerprint'] = windows['fingerprint']
    labels['action_count'] = model.actions
    return labels


def _inferred_action_count(inferred):
    actions = inferred.get('action_count', 63)
    if type(actions) is not int or not 2 <= actions <= MAX_ACTIONS:
        raise ValueError('Invalid inverse action count')
    return actions


def student_batch(teacher_observations, inferred, *, past=2):
    """Only a causal prefix, with separate pseudo-label/mask supervision.

Feed features to the student; labels and accepted are loss-only. This packed
prototype format is not a drop-in1547 pretrained-policy input adapter.
"""
    windows = temporal_windows(teacher_observations, past=past, future=0)
    if windows['fingerprint'] != inferred['fingerprint']:
        raise ValueError('Pseudo-labels belong to a different observation trajectory')
    labels = _commands(inferred['labels'], len(windows['complete']), _inferred_action_count(inferred))
    accepted = _flags(inferred['accepted'], len(labels), 'accepted')
    if not np.array_equal(accepted, labels >= 0):
        raise ValueError('Rejected/ambiguous labels must remain -1 with no fallback')
    return dict(features=_features(windows), labels=torch.from_numpy(labels),
                accepted=torch.from_numpy(accepted))


def imitation_loss(logits, batch):
    """Accepted pseudo-label cross entropy only; raises on an empty selection."""
    mask = batch['accepted']
    if not mask.any():
        raise ValueError('No accepted pseudo-labels; do not silently train a fallback')
    return F.cross_entropy(logits[mask], batch['labels'][mask])


def audit_original_truth(inferred, *, true_commands):
    """Post-hoc audit ONLY; returns counts, never labels or a training dataset."""
    actions = _inferred_action_count(inferred)
    labels = _commands(inferred['labels'], len(inferred['labels']), actions)
    truth = _commands(true_commands, len(labels), actions)
    accepted = _flags(inferred['accepted'], len(labels), 'accepted')
    known = truth >= 0
    scored = accepted & known
    return dict(rows=len(labels), accepted=int(accepted.sum()), audited=int(scored.sum()),
                correct=int((labels[scored] == truth[scored]).sum()),
                accuracy=float((labels[scored] == truth[scored]).mean()) if scored.any() else None)
