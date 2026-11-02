from pathlib import Path
import numpy as np
import torch
import pytest
from soku_rl.rl.position_history_bc import initialize,optimizer_for,step,save_actor,load_actor
from soku_rl.rl.recurrent_action63 import causal_actor_distribution
from soku_rl.rl.source_training import tree_equal
R=Path(__file__).resolve().parents[2]
SOURCE=R/'rl/runs/protected-checkpoints/cp_bc_hitguard_20261029_a5396922/model.zip'

def test_full_warmup_then_joint_early_stopping():
 from train_position_history_bc import validation_patience
 bad=0
 for _ in range(7):
  bad=validation_patience(0,bad,False,True)
  assert bad==0
 assert validation_patience(1,0,False,True)==1
 assert validation_patience(1,1,False,True)==2
 assert validation_patience(1,1,True,True)==0
 assert validation_patience(0,1,False,False)==2

def test_explicit_history_learning_rate():
 actor=initialize(SOURCE)
 optimizer=optimizer_for(actor,.003)
 assert [g['lr'] for g in optimizer.param_groups]==[.003,.0001]
 with pytest.raises(ValueError):optimizer_for(actor,float('nan'))

def test_no_early_stopping_selects_actual_best():
 from train_position_history_bc import validation_gate
 bad=0
 for value in (1.1,1.2,1.3,1.4):
  improved,bad,stop=validation_gate(1,bad,value,1.,True,True)
  assert not improved and not stop
 assert validation_gate(1,bad,.9999,1.,True,True)==(True,0,False)
 assert validation_gate(1,1,1.2,1.,True,False)==(False,2,True)

@pytest.mark.parametrize('device',['cpu','cuda'])
def test_identity_frozen_blocks_gradient_and_checkpoint(tmp_path,device):
 if device=='cuda' and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
 torch.set_num_threads(1)
 actor=initialize(SOURCE,device);actor.set_training_mode(False)
 raw=np.load(R/'rl/runs/c-fixed-reference100-20261101/to100/after-context/game-000.npz')['obs'][:16]
 x=torch.tensor(np.concatenate((raw,np.zeros((len(raw),30),np.float32)),1),device=device);s=torch.zeros(len(x),device=device);s[0]=1;zero=lambda:tuple(torch.zeros(1,1,256,device=device) for _ in range(2))
 with torch.no_grad():
  original=causal_actor_distribution(actor.base,x[:,:1481],zero(),s)[0].distribution.probs
  output=causal_actor_distribution(actor,x,zero(),s)[0].distribution.probs
 assert torch.equal(original,output)
 frozen={k:v.clone() for k,v in actor.base.state_dict().items()};optimizer=optimizer_for(actor,.003)
 targets=np.zeros((len(x),63),bool);targets[np.arange(len(x)),original.argmax(1).cpu().numpy()]=True
 ep=dict(obs=x.cpu().numpy(),acceptable_actions=targets,branch_masks={'decision':np.ones(len(x),bool)})
 step(actor,optimizer,ep,0,8,'decision',device)
 assert all(torch.equal(v,actor.base.state_dict()[k]) for k,v in frozen.items())
 assert actor.history_encoder.network[-1].weight.abs().sum()>0
 actor.set_joint(True);step(actor,optimizer,ep,8,16,'decision',device)
 assert all(torch.equal(v,actor.base.state_dict()[k]) for k,v in frozen.items() if not k.startswith(('lstm_actor.','action_net.','mlp_extractor.policy_net.')))
 save_actor(tmp_path/'model.pt',actor,SOURCE,optimizer,dict(joint=True))
 other,payload=load_actor(tmp_path/'model.pt',device);opt=optimizer_for(other);opt.load_state_dict(payload['optimizer'])
 assert tree_equal(optimizer.state_dict(),opt.state_dict())
 assert all(torch.equal(v,other.state_dict()[k]) for k,v in actor.state_dict().items())
