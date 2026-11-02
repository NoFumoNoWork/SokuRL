"""Exact-frame position history, independent of network/native capture."""
import numpy as np
OFFSETS=(0,6,12,24,36,60)
WIDTH=30
SCHEMA='position_history_exact_native30_v1'

def encode_history(positions,frames,*,scale=1280.):
    """positions[F,4] are ownxy/enemyxy in one uninterrupted native bout.

    Leading absent history is zero padded with an explicit validity bit. There
    is no interpolation, nearest-frame rounding or crossing a bout boundary.
    """
    p=np.asarray(positions);f=np.asarray(frames)
    if p.ndim!=2 or p.shape[1]!=4 or not np.isfinite(p).all():raise ValueError('Finite contiguous[F,4] positions required')
    if f.ndim!=1 or f.dtype.kind not in 'iu' or np.any(f<0) or np.any(f>=len(p)):raise ValueError('Exact in-bout integer query frames required')
    if not np.isfinite(scale) or scale<=0:raise ValueError('Positive scale required')
    indices=f[:,None]-np.asarray(OFFSETS)[None,:];valid=indices>=0
    values=np.zeros((len(f),len(OFFSETS),4),np.float32)
    values[valid]=p[indices[valid]]/scale
    return np.concatenate((values.reshape(len(f),24),valid.astype(np.float32)),1)

def positions_from_planes(planes,frames,fighter_width):
    """Reconstruct only four existing scalars from all4phases/bothseats."""
    result=np.empty((2,frames,4),np.float32);seen=set()
    for phase,seat,obs in planes:
        if (phase,seat) in seen or phase not in range(4) or seat not in (0,1):raise ValueError('Duplicate/invalid phase or seat')
        seen.add((phase,seat));expected=len(range(phase,frames,4))
        if obs.shape!=(expected,1481):raise ValueError('Exact phase frame coverage required')
        result[seat,phase::4]=obs[:,[8,9,8+fighter_width,9+fighter_width]]
    if len(seen)!=8 or not np.isfinite(result).all():raise ValueError('All8position planes required')
    if not np.array_equal(result[0,:,:2],result[1,:,2:]) or not np.array_equal(result[1,:,:2],result[0,:,2:]):raise ValueError('Seat-relative player positions disagree')
    return result

def attach_history(episode,positions,fighter_width):
    """Append history without changing labels, sequence order or phase alignment."""
    obs=np.asarray(episode['obs']);seat=episode['seat'];phase=episode['phase']
    if obs.ndim!=2 or obs.shape[1]!=1481 or seat not in (0,1) or phase not in range(4):raise ValueError('Original phase/seat1481 observation required')
    p=np.asarray(positions)
    if p.ndim!=3 or p.shape[0]!=2 or p.shape[2]!=4:raise ValueError('Both-seat position sidecar required')
    frames=phase+4*np.arange(len(obs),dtype=np.int64)
    if len(frames)!=len(range(phase,p.shape[1],4)):raise ValueError('Position history and episode lengths differ')
    if not np.array_equal(obs[:,8+2*fighter_width],frames):raise ValueError('Original native frame alignment differs')
    if not np.array_equal(obs[:,[8,9,8+fighter_width,9+fighter_width]],p[seat,frames]):raise ValueError('Wrong position source or seat')
    return dict(episode,obs=np.concatenate((obs,encode_history(p[seat],frames)),axis=1),position_history_schema=SCHEMA)
