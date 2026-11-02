import numpy as np
import pytest
from soku_rl.rl.position_history import encode_history,positions_from_planes,OFFSETS

def test_attach_preserves_labels_and_catches_wrong_seat():
 from soku_rl.rl.position_history import attach_history
 fw=150;p=np.arange(2*67*4,dtype=np.float32).reshape(2,67,4);frames=np.arange(2,67,4);obs=np.zeros((len(frames),1481),np.float32)
 obs[:,[8,9,8+fw,9+fw]]=p[1,frames];obs[:,8+2*fw]=frames
 valid=np.ones(len(frames),bool);targets=np.zeros((len(frames),63),bool);targets[:,0]=True
 ep=dict(obs=obs,seat=1,phase=2,valid=valid,acceptable_actions=targets)
 out=attach_history(ep,p,fw)
 assert out['obs'].shape==(len(frames),1511) and np.array_equal(out['obs'][:,:1481],obs)
 assert out['valid'] is valid and out['acceptable_actions'] is targets
 with pytest.raises(ValueError):attach_history(dict(ep,seat=0),p,fw)

def test_prepared_encoder_identity_and_trainability():
 import torch
 from soku_rl.rl.position_history_encoder import PositionHistoryEncoder
 torch.set_num_threads(1);m=PositionHistoryEncoder();h=torch.tensor(encode_history(np.arange(400,dtype=np.float32).reshape(100,4),np.array([0,60])))
 original=torch.randn(2,128);assert torch.equal(original+m(h),original)
 optimizer=torch.optim.SGD(m.parameters(),lr=.01);loss=((original+m(h))-torch.ones_like(original)).square().mean();optimizer.zero_grad();loss.backward();optimizer.step()
 assert not torch.equal(original+m(h),original)
 bad=h.clone();bad[0,4]=1
 with pytest.raises(ValueError):m(bad)

def test_exact_offsets_no_future_and_explicit_padding():
 p=np.arange(400,dtype=np.float32).reshape(100,4)
 x=encode_history(p,np.array([0,6,60]),scale=1)
 assert np.array_equal(x[2,:24].reshape(6,4),p[60-np.array(OFFSETS)])
 assert np.array_equal(x[0,24:],np.array([1,0,0,0,0,0])) and not x[0,4:24].any()
 q=p.copy();q[61:]=99999
 assert np.array_equal(encode_history(q,np.array([60])),encode_history(p,np.array([60])))
 # New bout is a new array; history must not leak from prior positions.
 assert not encode_history(p[50:],np.array([0]))[0,24:][1:].any()
 with pytest.raises(ValueError):encode_history(p,np.array([6.5]))
 with pytest.raises(ValueError):encode_history(p,np.array([100]))

def test_interleaved_planes_exact_frames_and_seats():
 frames=67;fw=150;native=np.arange(frames*4,dtype=np.float32).reshape(frames,4);planes=[]
 for phase in range(4):
  for seat in (0,1):
   obs=np.zeros((len(range(phase,frames,4)),1481),np.float32)
   obs[:,[8,9,8+fw,9+fw]]=native[phase::4][:,[0,1,2,3] if seat==0 else [2,3,0,1]]
   planes.append((phase,seat,obs))
 p=positions_from_planes(iter(planes),frames,fw)
 assert np.array_equal(p[0],native)
 assert np.array_equal(encode_history(p[0],np.array([62]),scale=1)[0,:24].reshape(6,4),native[62-np.array(OFFSETS)])
 with pytest.raises(ValueError):positions_from_planes(iter(planes[:-1]),frames,fw)
