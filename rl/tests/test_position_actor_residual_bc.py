from pathlib import Path
import numpy as np
import torch
import pytest
from soku_rl.rl.position_actor_residual_bc import (
    initialize,optimizer_for,step,save_actor,load_actor,attach_past_history,PastPositionEncoder)
from soku_rl.rl.position_history_bc import load_actor as load_old
from soku_rl.rl.recurrent_action63 import causal_actor_distribution
from soku_rl.rl.danger_contract import FIGHTER_WIDTH
from soku_rl.rl.source_training import tree_equal

ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'rl/runs/protected-checkpoints/cp_bc_hitguard_20261029_a5396922/model.zip'

def test_past_only_alignment_and_no_current_duplication():
    frames=65;positions=np.arange(2*frames*4,dtype=np.float32).reshape(2,frames,4)
    obs=np.zeros((len(range(0,frames,4)),1481),np.float32)
    indices=np.arange(0,frames,4)
    obs[:,8+2*FIGHTER_WIDTH]=indices
    obs[:,[8,9,8+FIGHTER_WIDTH,9+FIGHTER_WIDTH]]=positions[0,indices]
    ep=dict(obs=obs,seat=0,phase=0,labels=np.arange(len(obs)))
    result=attach_past_history(ep,positions,FIGHTER_WIDTH)
    assert result['obs'].shape==(len(obs),1506)
    assert result['labels'] is ep['labels']
    np.testing.assert_array_equal(result['obs'][:,:1481],obs)
    np.testing.assert_array_equal(result['obs'][0,1481:],0)
    np.testing.assert_array_equal(result['obs'][-1,1481:1501],positions[0,[58,52,40,28,4]].reshape(-1)/1280.)
    np.testing.assert_array_equal(result['obs'][-1,1501:],1)
    assert not np.array_equal(result['obs'][-1,1481:1485],positions[0,64]/1280.)

def test_past_encoder_input_validation():
    encoder=PastPositionEncoder()
    with pytest.raises(ValueError):encoder(torch.zeros(1,30))
    x=torch.zeros(1,25);x[0,0]=1
    with pytest.raises(ValueError):encoder(x)
    x.zero_();x[0,20]=.5
    with pytest.raises(ValueError):encoder(x)

@pytest.mark.parametrize('device',['cpu','cuda'])
def test_residual_identity_bypass_gradients_and_restore(device,tmp_path):
    if device=='cuda' and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    torch.set_num_threads(1)
    actor=initialize(SOURCE,device);actor.set_training_mode(False)
    raw=np.load(ROOT/'rl/runs/c-fixed-reference100-20261101/to100/after-context/game-000.npz')['obs'][:16]
    x=torch.tensor(np.concatenate((raw,np.zeros((len(raw),25),np.float32)),1),device=device)
    starts=torch.zeros(len(x),device=device);starts[0]=1
    zero=lambda:tuple(torch.zeros(1,1,256,device=device) for _ in range(2))
    with torch.no_grad():
        old,old_state=causal_actor_distribution(actor.base,x[:,:1481],zero(),starts)
        new,new_state=causal_actor_distribution(actor,x,zero(),starts)
    assert torch.equal(old.distribution.probs,new.distribution.probs)
    assert all(torch.equal(a,b) for a,b in zip(old_state,new_state))
    original={k:v.clone() for k,v in actor.base.state_dict().items()}
    opt=optimizer_for(actor,.003)
    targets=np.zeros((len(x),63),bool);targets[np.arange(len(x)),old.distribution.probs.argmax(1).cpu().numpy()]=True
    ep=dict(obs=x.cpu().numpy(),acceptable_actions=targets,branch_masks={'decision':np.ones(len(x),bool)})
    step(actor,opt,ep,0,8,'decision',device)
    assert all(torch.equal(v,actor.base.state_dict()[k]) for k,v in original.items())
    assert actor.history_encoder.network[-1].weight.abs().sum()>0
    actor.set_training_mode(False)
    with torch.no_grad():
        _,after_state=causal_actor_distribution(actor,x,zero(),starts)
    assert all(torch.equal(a,b) for a,b in zip(old_state,after_state))
    actor.set_joint(True);step(actor,opt,ep,8,16,'decision',device)
    assert all(torch.equal(v,actor.base.state_dict()[k]) for k,v in original.items()
               if not k.startswith(('lstm_actor.','action_net.','mlp_extractor.policy_net.')))
    save_actor(tmp_path/'model.pt',actor,SOURCE,opt,dict(joint=True))
    restored,payload=load_actor(tmp_path/'model.pt',device)
    restored_opt=optimizer_for(restored,.003);restored_opt.load_state_dict(payload['optimizer'])
    assert tree_equal(opt.state_dict(),restored_opt.state_dict())
    assert all(torch.equal(v,restored.state_dict()[k]) for k,v in actor.state_dict().items())
    with pytest.raises(ValueError):load_old(tmp_path/'model.pt')
