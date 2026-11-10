"""Opt-in BC observation augmentation, not new engine legality or action labels."""
from collections import Counter
import copy
import numpy as np
from .action_state_history_bc import WIDTH, observed_records
from .danger_contract import FIGHTER_WIDTH, ACTION63_CONTROL_INDEX

SCHEMA = 'bc_attempt_jitter_label_context_max2_v3'
SHIFTS = np.arange(-2, 3, dtype=np.int64)
# Existing policy-visible fields only: no additional native interpretation.
CONTEXT = [8+i for i in (4, 5, 6, 7, 8, 9)] + [8+FIGHTER_WIDTH+i for i in (4, 5, 6, 7, 8, 9)] + [ACTION63_CONTROL_INDEX]
SPIRIT = [8+5,8+FIGHTER_WIDTH+5]
EXACT_CONTEXT = [i for i in CONTEXT if i not in SPIRIT]


def proposal_probabilities(strength, two_frame_scale=.25):
    if not np.isfinite(strength) or not 0<=strength<=1 or not np.isfinite(two_frame_scale) or not 0<=two_frame_scale<=1:raise ValueError('Bounded strength/scale required')
    s=float(strength)
    two=two_frame_scale*s
    return np.array([s*two/2,s*(1-two)/2,1-s,s*(1-two)/2,s*two/2])


def timeline(episodes):
    if len(episodes) != 8 or len({e['game_id'] for e in episodes}) != 1:
        raise ValueError('One complete game, both seats and four phases required')
    by = {(e['seat'], e['phase']): e for e in episodes}
    if set(by) != {(s, p) for s in (0, 1) for p in range(4)}:
        raise ValueError('Missing/duplicate phase or seat')
    frames = sum(len(by[0, p]['obs']) for p in range(4))
    x = np.empty((2, frames, WIDTH), np.float32)
    known = {}
    for (seat, phase), ep in by.items():
        obs = ep['obs']
        if obs.shape != (len(range(phase, frames, 4)), WIDTH) or not np.isfinite(obs).all():
            raise ValueError('Incomplete exact-frame1547 timeline')
        x[seat, phase::4] = obs
        for i in np.flatnonzero(ep['valid']):
            known[seat, phase+4*int(i)] = set(np.flatnonzero(ep['acceptable_actions'][i]))
    return x, known


def candidates(episodes, *, max_shift=2, spatial_limit=10., spirit_tolerance=10.):
    """Conservative augmentation eligibility; every original label is retained.

    Equality constraints are not claims of engine cancel/input-buffer legality.
    Zero is the explicit original-sample option, never a replacement label.
    """
    if type(max_shift) is not int or not 0 <= max_shift <= 2 or not np.isfinite(spatial_limit) or spatial_limit < 0 or not np.isfinite(spirit_tolerance) or spirit_tolerance<0:
        raise ValueError('Jitter must be within2F and spatial bound finite/nonnegative')
    x, known = timeline(episodes)
    frames = x.shape[1]
    allowed = np.zeros((2, frames, 5), bool)
    allowed[:, :, 2] = True
    stats = Counter(labels=len(known), observations=2*frames)
    for seat in (0, 1):
        rec = observed_records(x[seat, :, :1481])
        for j, delta in enumerate(SHIFTS):
            if delta == 0 or abs(delta) > max_shift:
                continue
            t=np.arange(max(0,-int(delta)), min(frames,frames-int(delta)))
            ok=np.ones(len(t),bool)
            for offset in range(1,abs(int(delta))+1):
                q=t+int(np.sign(delta))*offset
                ok &= np.all(rec[q][:,[2,3,7,8]]==rec[t][:,[2,3,7,8]],axis=1)
                ok &= np.all(x[seat,q][:,EXACT_CONTEXT]==x[seat,t][:,EXACT_CONTEXT],axis=1)
                ok &= np.max(np.abs(x[seat,q][:,SPIRIT]-x[seat,t][:,SPIRIT]),axis=1)<=spirit_tolerance
                ok &= np.all((rec[q][:,[1,6]]>0)==(rec[t][:,[1,6]]>0),axis=1)
                ok &= np.sign(rec[q,5]-rec[q,0])==np.sign(rec[t,5]-rec[t,0])
                ok &= np.max(np.abs(rec[q][:,[0,1,5,6]]-rec[t][:,[0,1,5,6]]),axis=1)<=spatial_limit
            allowed[seat,t,j]=ok
            stats['context_or_boundary_ineligible:'+str(int(delta))]+=int(frames-ok.sum())
    # Labels stay fixed; do not cross a different known target at labeled steps.
    for (seat,t),targets in known.items():
        for j,delta in enumerate(SHIFTS):
            if delta==0 or not allowed[seat,t,j]:continue
            a,b=sorted((t,t+int(delta)))
            if any(not targets.intersection(known[seat,f]) for f in range(a,b+1) if (seat,f) in known):
                allowed[seat,t,j]=False;stats['conflicting_original_label']+=1
    # Context-only observations carry no action target. Their real neighboring
    # states may change: bounds and sequence monotonicity are sufficient here.
    labelled=np.zeros((2,frames),bool)
    for s,t in known:labelled[s,t]=True
    for j,delta in enumerate(SHIFTS):
        if delta==0 or abs(delta)>max_shift:continue
        t=np.arange(max(0,-int(delta)),min(frames,frames-int(delta)))
        for s in (0,1):allowed[s,t[~labelled[s,t]],j]=True
    for j,delta in enumerate(SHIFTS):
        if delta:stats['eligible_shift:'+str(int(delta))]=int(allowed[:,:,j].sum())
    stats['labels_with_neighbor'] = int(sum(allowed[s, t].sum() > 1 for s, t in known))
    stats['observation_steps_with_neighbor']=int((allowed.sum(2)>1).sum())
    return allowed, dict(stats)


def augment(episodes, rng, *, allowed=None, max_shift=2, spatial_limit=10., strength=0., two_frame_scale=.25):
    """Propose independently at every observation, then accept or keep original.

    Apply once to the whole game before splitting update windows, so recurrent
    burn-in and update windows see the same augmented chronological sequence.
    """
    if not isinstance(rng, np.random.Generator):
        raise TypeError('Explicit checkpointable numpy Generator required')
    x, known = timeline(episodes)
    if allowed is None:
        allowed, _ = candidates(episodes, max_shift=max_shift, spatial_limit=spatial_limit)
    if allowed.dtype != bool or allowed.shape != (2, x.shape[1], 5) or not allowed[:, :, 2].all():
        raise ValueError('Invalid eligibility sidecar; original option must exist')
    if type(max_shift) is not int or not 0 <= max_shift <= 2:
        raise ValueError('Jitter must be within2F')
    if not np.isfinite(strength) or not 0<=strength<=1:
        raise ValueError('Attempt strength must be within[0,1]')
    if not np.isfinite(two_frame_scale) or not 0<=two_frame_scale<=1:raise ValueError('Bounded two-frame scale required')
    output = []
    for ep in episodes:
        s, p = ep['seat'], ep['phase']
        original_frames = p+4*np.arange(len(ep['obs']), dtype=np.int64)
        actual_frames = original_frames.copy()
        draws=rng.random((len(original_frames),3))
        attempted=draws[:,0]<strength
        proposals=np.where(draws[:,1]<.5,-1,1)*np.where(draws[:,2]<two_frame_scale*strength,2,1)
        proposed=np.where(attempted,proposals,0).astype(np.int64)
        accepted=np.zeros(len(original_frames),bool);rejected=np.zeros(len(original_frames),np.uint8)
        for i,t in enumerate(original_frames):
            if not attempted[i]:continue
            delta=int(proposed[i]);q=int(t)+delta
            # Never renormalize to allowed offsets or retry a rejected proposal.
            if abs(delta)>max_shift or not 0<=q<x.shape[1]:rejected[i]=1
            elif not allowed[s,t,delta+2]:rejected[i]=2
            elif i and q<=actual_frames[i-1]:rejected[i]=3
            else:actual_frames[i]=q;accepted[i]=True
        if np.any(np.diff(actual_frames) <= 0):
            raise ValueError('Observation order must be strictly increasing')
        updated = dict(ep, obs=x[s, actual_frames].copy(),
                       label_frames=original_frames, observation_frames=actual_frames,
                       observation_jitter_schema=SCHEMA,jitter_strength=float(strength),
                       jitter_attempted=attempted,jitter_proposed_shifts=proposed,
                       jitter_accepted=accepted,jitter_rejection=rejected)
        output.append(updated)
    return output


class AttemptSchedule:
    """Only augmentation strength ramps with consumed successful-update labels."""
    def __init__(self, ramp_labels, maximum=.8):
        if type(ramp_labels) is not int or ramp_labels<=0 or not np.isfinite(maximum) or not 0<=maximum<=1:
            raise ValueError('Positive label budget and bounded maximum required')
        self.ramp_labels,self.maximum,self.consumed_labels=ramp_labels,float(maximum),0

    @property
    def strength(self):return self.maximum*min(self.consumed_labels/self.ramp_labels,1.)

    def after_update(self, labels):
        if type(labels) is not int or labels<=0:raise ValueError('Actual positive successful-update label count required')
        self.consumed_labels+=labels

    def state_dict(self):return dict(ramp_labels=self.ramp_labels,maximum=self.maximum,consumed_labels=self.consumed_labels)

    def load_state_dict(self,state):
        if state['ramp_labels']!=self.ramp_labels or state['maximum']!=self.maximum or type(state['consumed_labels']) is not int or state['consumed_labels']<0:
            raise ValueError('Augmentation schedule contract changed')
        self.consumed_labels=state['consumed_labels']


class JitterData:
    """Optional adapter after factual/defense overlays; validation is untouched."""
    def __init__(self, base, train_games, rng, *, schedule):
        self.wrapped, self.train_games, self.rng = base, frozenset(train_games), rng
        self.schedule=schedule

    def __getattr__(self, name):
        return getattr(self.wrapped, name)

    def episodes(self, game):
        if game not in self.train_games:
            yield from self.wrapped.episodes(game)
        else:
            yield from augment(list(self.wrapped.episodes(game)), self.rng,strength=self.schedule.strength)

    def balanced_step(self,actor,optimizer,episode,start,end,weights,normalizer,device):
        from .first_stage_bc import balanced_step
        needed=('jitter_strength','jitter_attempted','jitter_accepted','jitter_rejection','label_frames','observation_frames')
        if any(k not in episode for k in needed):raise ValueError('Augmented training episode required')
        result=balanced_step(actor,optimizer,episode,start,end,weights,normalizer,device)
        if result is not None:
            self.schedule.after_update(int(result['labels']))
            window=slice(start,end);delta=episode['observation_frames'][window]-episode['label_frames'][window]
            attempted=episode['jitter_attempted'][window];accepted=episode['jitter_accepted'][window]
            valid=episode['valid'][window];n=end-start
            result['observation_jitter']=dict(
                sampled_strength=episode['jitter_strength'],
                schedule_strength_after_update=self.schedule.strength,
                consumed_labels=self.schedule.consumed_labels,ramp_label_budget=self.schedule.ramp_labels,
                observations=n,attempts=int(attempted.sum()),accepted=int(accepted.sum()),
                actual_replacement_rate=float(accepted.mean()),absolute_shift_volume=int(np.abs(delta).sum()),
                mean_absolute_shift=float(np.abs(delta).mean()),
                supervised_observations=int(valid.sum()),supervised_accepted=int(accepted[valid].sum()))
        return result

    def state_dict(self):
        return dict(schema=SCHEMA,train_games=sorted(self.train_games),schedule=self.schedule.state_dict(),rng=copy.deepcopy(self.rng.bit_generator.state))

    def load_state_dict(self,state):
        if state['schema']!=SCHEMA or state['train_games']!=sorted(self.train_games):raise ValueError('Jitter data contract changed')
        self.schedule.load_state_dict(state['schedule']);self.rng.bit_generator.state=copy.deepcopy(state['rng'])
