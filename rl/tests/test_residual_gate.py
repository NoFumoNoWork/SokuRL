import copy
from pathlib import Path
import numpy as np
import torch
from soku_rl.rl.recurrent_action63 import Action63RecurrentPPO
from soku_rl.rl.residual_gate import install_gate,gain
from soku_rl.rl.source_training import tree_equal
from soku_rl.rl.recurrent_action63 import SequenceActorBC

R=Path(__file__).resolve().parents[2]
SOURCE=R/'rl/runs/c-fixed-reference100-20261101/to100/final.zip'

def test_reference_sgd_parameter_append_and_restore(tmp_path):
 from types import SimpleNamespace
 for source in [SOURCE,R/'rl/runs/c-reference-to300-20261031/to050/final.zip']:
  m=Action63RecurrentPPO.load(source,device='cpu');bc=SequenceActorBC(m)
  payload=torch.load(source.parent/'final-reference.pt',weights_only=False,map_location='cpu')
  bc.optimizer.load_state_dict(payload['optimizer']);ref=SimpleNamespace(bc=bc)
  install_gate(m,reference=ref);state=copy.deepcopy(bc.optimizer.state_dict());m.save(tmp_path/'joint.zip')
  restored=Action63RecurrentPPO.load(tmp_path/'joint.zip',device='cpu');other=SequenceActorBC(restored);other.optimizer.load_state_dict(state)
  assert tree_equal(state,other.optimizer.state_dict())
  assert id(other.parameters[-1])==id(restored.policy.state_branch.connection_gain.epsilon)

def test_gate_identity_optimizer_freeze_and_restore(tmp_path):
 torch.set_num_threads(1);m=Action63RecurrentPPO.load(SOURCE,device='cpu');m.policy.set_training_mode(False)
 x=torch.tensor(np.load(R/'rl/runs/c-fixed-reference100-20261101/to100/after-context/game-000.npz')['obs'][:16])
 state=tuple(torch.zeros(1,1,256) for _ in range(2));starts=torch.zeros(16);starts[0]=1
 with torch.no_grad():before=m.policy.get_distribution(x,state,starts)[0].distribution.probs.clone()
 original={k:v.clone() for k,v in m.policy.state_dict().items()};install_gate(m)
 with torch.no_grad():after=m.policy.get_distribution(x,state,starts)[0].distribution.probs
 assert torch.equal(before,after) and gain(m)==1
 assert all(not p.requires_grad for k,p in m.policy.state_branch.named_parameters() if not k.startswith('connection_gain.'))
 old_adam=copy.deepcopy(m.policy.optimizer.state_dict());m.save(tmp_path/'initial.zip');restored=Action63RecurrentPPO.load(tmp_path/'initial.zip',device='cpu')
 assert tree_equal(old_adam,restored.policy.optimizer.state_dict())
 assert all(torch.equal(v,restored.policy.state_dict()[k]) for k,v in original.items())
 assert gain(restored)==1
 target=m.policy.state_branch.network[-1].weight.clone()
 loss=m.policy.state_branch(x).square().mean();m.policy.optimizer.zero_grad();loss.backward();m.policy.optimizer.step()
 assert torch.equal(target,m.policy.state_branch.network[-1].weight)
 assert gain(m)!=1 and .75<gain(m)<1.25
 m.save(tmp_path/'updated.zip');r=Action63RecurrentPPO.load(tmp_path/'updated.zip',device='cpu')
 assert tree_equal(m.policy.optimizer.state_dict(),r.policy.optimizer.state_dict()) and gain(m)==gain(r)
