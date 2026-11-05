"""Six exact-frame factual histories, independently versioned Actor BC.

The extra66 values are six (own/enemy x,y,act,act_block,animation frame)
records and six presence bits. They never contain proposed policy commands.
"""
from pathlib import Path
import hashlib
import numpy as np
import torch
from torch import nn
from .danger_contract import NUMERIC, FIGHTER_WIDTH
from .recurrent_action63 import Action63RecurrentPPO, causal_actor_distribution

SCHEMA = 'factual_action_history_actor_bc1547_v1'
OFFSETS = (0, 6, 12, 24, 36, 60)
BASE_WIDTH, HISTORY_WIDTH, WIDTH = 1481, 66, 1547
FIELDS = ('x', 'y', 'act', 'act_block', 'frame')
SOURCE_SHA = 'c15b01fc31c2b4f14e0070e030771228b09de6c473f0f78b1cf52da85643f47d'
FIELD_INDICES = (0, 1, len(NUMERIC)+1, len(NUMERIC)+2, len(NUMERIC)+3)


def observed_records(obs):
    x = np.asarray(obs)
    if x.ndim != 2 or x.shape[1] != BASE_WIDTH or not np.isfinite(x).all():
        raise ValueError('Finite original1481 observations required')
    return np.stack([x[:, 8+s*FIGHTER_WIDTH+np.asarray(FIELD_INDICES)]
                     for s in (0, 1)], axis=1).reshape(len(x), 10)


def reconstruct_records(planes, frames):
    result = np.empty((2, frames, 10), np.float32)
    seen = set()
    for phase, seat, obs in planes:
        if (phase, seat) in seen or phase not in range(4) or seat not in (0, 1):
            raise ValueError('Duplicate or invalid phase/seat')
        if len(obs) != len(range(phase, frames, 4)):
            raise ValueError('Missing exact native frames')
        if not np.array_equal(obs[:, 8+2*FIGHTER_WIDTH], np.arange(phase, frames, 4)):
            raise ValueError('Native frame alignment differs')
        result[seat, phase::4] = observed_records(obs)
        seen.add((phase, seat))
    if len(seen) != 8 or not np.isfinite(result).all():
        raise ValueError('All eight phase/seat planes required')
    if not (np.array_equal(result[0, :, :5], result[1, :, 5:]) and
            np.array_equal(result[0, :, 5:], result[1, :, :5])):
        raise ValueError('Seat-relative factual histories disagree')
    validate_records(result)
    return result


def validate_records(records):
    x = np.asarray(records)
    if x.shape[-1] != 10 or not np.isfinite(x).all():
        raise ValueError('Finite factual10 records required')
    for i in (2, 3, 4, 7, 8, 9):
        if np.any(x[..., i] != np.rint(x[..., i])) or np.any(x[..., i] < 0):
            raise ValueError('Nonnegative integer native action/stage required')
    if np.any(x[..., [2, 7]] >= 2048):
        raise ValueError('Native action outside existing embedding vocabulary')


def encode_records(records, frames):
    p, f = np.asarray(records), np.asarray(frames)
    validate_records(p)
    if p.ndim != 2 or f.ndim != 1 or f.dtype.kind not in 'iu':
        raise ValueError('Single uninterrupted bout and integer query frames required')
    if np.any(f < 0) or np.any(f >= len(p)):
        raise ValueError('Out-of-bout query')
    indices = f[:, None] - np.asarray(OFFSETS)
    present = indices >= 0
    values = np.zeros((len(f), 6, 10), np.float32)
    values[present] = p[indices[present]]
    return np.concatenate((values.reshape(len(f), 60), present.astype(np.float32)), axis=1)


def attach_records(ep, records):
    x, seat, phase = ep['obs'], ep['seat'], ep['phase']
    frames = phase + 4*np.arange(len(x), dtype=np.int64)
    if records.ndim != 3 or records.shape[0] != 2 or records.shape[2] != 10:
        raise ValueError('Both-seat factual records required')
    if (seat not in (0, 1) or phase not in range(4) or
            len(x) != len(range(phase, records.shape[1], 4)) or
            not np.array_equal(x[:, 8+2*FIGHTER_WIDTH], frames) or
            not np.array_equal(observed_records(x), records[seat, frames])):
        raise ValueError('Wrong seat, current state or exact native frame')
    return dict(ep, obs=np.concatenate((x, encode_records(records[seat], frames)), axis=1),
                factual_history_schema=SCHEMA)


class FactualHistoryEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.action_embedding = nn.Embedding(2048, 16)
        # Per time:4 coordinates+32 action embeddings+4 stages+1 validity.
        self.network = nn.Sequential(nn.Linear(246, 64), nn.GELU(), nn.Linear(64, 128))
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def forward(self, history):
        if history.ndim != 2 or history.shape[1] != HISTORY_WIDTH or not torch.isfinite(history).all():
            raise ValueError('Finite factual66 history required')
        v = history[:, 60:]
        h = history[:, :60].reshape(-1, 6, 2, 5)
        if not (((v == 0) | (v == 1)).all() and (v[:, 0] == 1).all()):
            raise ValueError('Binary validity and present0F required')
        if (h*(1-v[:, :, None, None])).any():
            raise ValueError('Missing history must be zero')
        categories = h[..., 2:]
        if not ((categories == categories.round()) & (categories >= 0)).all():
            raise ValueError('Integer factual action/stages required')
        ids = h[..., 2]
        if not (ids < 2048).all():
            raise ValueError('Out-of-range action ID')
        coords = h[..., :2].reshape(-1, 6, 4)/1280.
        emb = self.action_embedding(ids.long()).reshape(-1, 6, 32)
        stage = h[..., 3:]/h.new_tensor([256., 7200.])
        features = torch.cat((coords, emb, stage.reshape(-1, 6, 4)), axis=-1)*v[:, :, None]
        return self.network(torch.cat((features, v[:, :, None]), axis=-1).flatten(1))


class FactualHistoryActor(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        for p in base.parameters():
            p.requires_grad_(False)
        for module in (base.lstm_actor, base.mlp_extractor.policy_net, base.action_net, base.state_branch):
            for p in module.parameters():
                p.requires_grad_(True)
        with torch.random.fork_rng(devices=[]):
            self.history_encoder = FactualHistoryEncoder()

    def action_masks(self, obs):
        return self.base.action_masks(obs[:, :BASE_WIDTH])

    def get_distribution(self, obs, state, starts):
        if obs.ndim != 2 or obs.shape[1] != WIDTH:
            raise ValueError('Explicit1547 BC contract required')
        current = obs[:, :BASE_WIDTH]
        features = self.base.extract_features(current)
        latent, state = self.base._process_sequence(features, state, starts, self.base.lstm_actor)
        actor = self.base.mlp_extractor.forward_actor(latent)
        return self.base._distribution(current, actor+self.history_encoder(obs[:, BASE_WIDTH:])), state

    def set_training_mode(self, mode):
        self.train(mode)


def initialize(source, device='cpu'):
    if hashlib.sha256(Path(source).read_bytes()).hexdigest() != SOURCE_SHA:
        raise ValueError('Explicit verified BC1600 source required')
    return FactualHistoryActor(Action63RecurrentPPO.load(source, device='cpu').policy).to(device)


def parameter_groups(actor):
    main = [p for m in (actor.base.lstm_actor, actor.base.mlp_extractor.policy_net,
                       actor.base.action_net) for p in m.parameters()]
    return dict(actor=main, history=list(actor.history_encoder.parameters()),
                state=list(actor.base.state_branch.parameters()))


def optimizer_for(actor):
    groups = parameter_groups(actor)
    ids = [id(p) for group in groups.values() for p in group]
    if len(ids) != len(set(ids)) or set(ids) != {id(p) for p in actor.parameters() if p.requires_grad}:
        raise RuntimeError('Trainable parameter partition mismatch')
    return torch.optim.Adam([dict(params=ps, lr=.0005 if name == 'state' else .001,
                                  group_name=name) for name, ps in groups.items()], eps=1e-8)


def distribution_at(actor, ep, start, end, device):
    actor.set_training_mode(False)
    state = tuple(torch.zeros(1, 1, 256, device=device) for _ in range(2))
    if not 0 <= start < end <= len(ep['obs']):
        raise ValueError('Invalid contiguous window')
    with torch.no_grad():
        for at in range(0, start, 512):
            x = torch.as_tensor(ep['obs'][at:min(start, at+512)], device=device)
            s = x.new_zeros(len(x)); s[0] = int(at == 0)
            _, state = causal_actor_distribution(actor, x, state, s)
    x = torch.as_tensor(ep['obs'][start:end], device=device)
    s = x.new_zeros(len(x)); s[0] = int(start == 0)
    return x, state, s


def step(actor, optimizer, ep, start, end, indices, device):
    ids = np.asarray(indices, dtype=np.int64)
    if not len(ids):
        return None
    if len(set(ids.tolist())) != len(ids) or np.any(ids < start) or np.any(ids >= end) or not ep['valid'][ids].all():
        raise ValueError('Unique valid real target indices within window required')
    x, state, starts = distribution_at(actor, ep, start, end, device)
    actor.set_training_mode(True)
    targets = torch.as_tensor(ep['acceptable_actions'][ids], device=device)
    local = torch.as_tensor(ids-start, device=device)
    if (targets & ~actor.action_masks(x[local])).any():
        raise ValueError('Trusted target outside character vocabulary')
    dist, _ = causal_actor_distribution(actor, x, state, starts)
    lp = dist.distribution.logits[local]
    loss = -torch.logsumexp(lp.masked_fill(~targets, -torch.inf), 1).mean()
    if not torch.isfinite(loss):
        raise RuntimeError('Nonfinite factual-history loss')
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    norms = {}
    for name, ps in parameter_groups(actor).items():
        norms[name] = float(torch.nn.utils.clip_grad_norm_(ps, .5, error_if_nonfinite=True))
    optimizer.step()
    wrong = ~targets[torch.arange(len(ids), device=device), lp.argmax(1)]
    return dict(labels=len(ids), nll=float(loss.detach()), gradient_norms=norms,
                incorrect_indices=ids[wrong.detach().cpu().numpy()].tolist())


def save_actor(path, actor, source, optimizer, progress):
    payload = dict(schema=SCHEMA, source=str(source), source_sha256=SOURCE_SHA,
                   actor=actor.state_dict(), optimizer=optimizer.state_dict(), progress=progress)
    path = Path(path); temp = Path(str(path)+'.pending')
    torch.save(payload, temp); temp.replace(path)


def load_actor(path, device='cpu'):
    payload = torch.load(path, map_location='cpu', weights_only=False)
    if payload['schema'] != SCHEMA or payload['source_sha256'] != SOURCE_SHA:
        raise ValueError('Explicit1547 factual-history checkpoint required')
    actor = initialize(payload['source'], device)
    actor.load_state_dict(payload['actor'], strict=True)
    return actor, payload
