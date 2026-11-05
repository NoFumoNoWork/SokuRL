import copy
import numpy as np
import pytest
import torch
from soku_rl.rl.reference_retention import equivalence_loss,schedule
from soku_rl.rl.recurrent_action63 import SequenceActorBC
from soku_rl.policy.action63 import INDEX
from test_recurrent_action63 import model,obs


def test_schedule_is_explicit_smooth_and_bounded():
    assert [schedule(n,100) for n in (0,25,100,200)]==[1,.75,0,0]
    with pytest.raises(ValueError):schedule(0,0)


def test_charge_equivalence_does_not_force_both_durations():
    a,b=INDEX['hold2B_24'],INDEX['hold2B_48']
    p=torch.zeros(1,63);p[0,a]=.9;p[0,b]=.1
    q=torch.zeros(1,63);q[0,a]=q[0,b]=.5
    assert equivalence_loss(p.log(),q).item()==pytest.approx(0,abs=1e-6)
    p[0,a],p[0,b]=p[0,b].clone(),p[0,a].clone()
    assert equivalence_loss(p.log(),q).item()==pytest.approx(0,abs=1e-6)


def test_soft_reference_updates_actor_and_preserves_critic_and_ppo_optimizer():
    m=model();bc=SequenceActorBC(m,coefficient=.1,learning_rate=.01)
    before=copy.deepcopy(m.policy.state_dict());adam=copy.deepcopy(m.policy.optimizer.state_dict())
    x=np.stack([obs()]*4);q=np.zeros((4,63),np.float32);q[:,INDEX['6A']]=1
    result=bc.step(x,np.full(4,-1,np.int64),np.ones(4,bool),np.array([1,0,0,0],np.float32),soft_targets=q)
    assert result['updated']
    assert any(not torch.equal(v,m.policy.state_dict()[k]) for k,v in before.items() if k.startswith('action_net'))
    for k,v in before.items():
        if k.startswith(('value_net.','lstm_critic.','mlp_extractor.value_net.')):assert torch.equal(v,m.policy.state_dict()[k])
    assert m.policy.optimizer.state_dict()==adam
    with pytest.raises(ValueError,match='normalized'):
        bc.step(x,np.full(4,-1,np.int64),np.ones(4,bool),np.array([1,0,0,0],np.float32),soft_targets=q*2)


def test_formal_retention_visits_all_groups_without_consuming_ppo_buffer():
    from types import SimpleNamespace
    from soku_rl.rl.reference_retention import retain_nodes
    from soku_rl.rl.combat_branch_bc import BranchBC,GROUPS
    m=model();x=np.stack([obs()]*3);actions=np.array([INDEX['5A'],INDEX['6A'],INDEX['2A']])
    targets=np.zeros((3,63),bool);targets[np.arange(3),actions]=True
    masks={g:np.arange(3)==i for i,g in enumerate(GROUPS)}
    ep=dict(obs=x,actions=actions,valid=np.ones(3,bool),acceptable_actions=targets,
        branch_masks=masks,phase=0,seat=0)
    data=SimpleNamespace(episodes=lambda game:iter([ep]));ref=SimpleNamespace(targets=lambda episode:targets.astype(np.float32))
    before=(m.rollout_buffer.pos,m.rollout_buffer.full,m.num_timesteps,m._n_updates)
    rows=retain_nodes(m,data,ref,BranchBC(m),SequenceActorBC(m), 'known-node-fixture',1,require_all=True)
    assert len(rows)==3 and {r['group'] for r in rows}==set(GROUPS)
    assert before==(m.rollout_buffer.pos,m.rollout_buffer.full,m.num_timesteps,m._n_updates)
