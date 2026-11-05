import copy
import numpy as np
import torch
from pathlib import Path
from stable_baselines3.common.logger import configure
from sb3_contrib.common.recurrent.type_aliases import RNNStates
from soku_rl.rl.response_window_ppo import ResponseWindow,ResponsePPO
from soku_rl.rl.response_window_ppo import ResponseCallback
from soku_rl.rl.response_window_ppo import NarrowStunWindow
from soku_rl.rl.recurrent_action63 import Action63RecurrentPPO
from soku_rl.policy.action63 import INDEX

ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'rl/runs/ppo50-executor-20261031/final.zip'

def test_narrow_stun_only_maturity_and_no_recovery_exemption():
 w=NarrowStunWindow();a=w.begin(0,1,0,INDEX['5A'],True)
 # Ordinary hits and passive recovery transitions do not protect this choice.
 w.observe((0,1),0,[dict(defender_seat=0,hit_or_block='HIT',counter_hit_first=False),dict(kind='ACTION_TRANSITION',attacker_seat=0,accepted=True,lineage='DIRECT',native_input_scope=None)])
 for f in [4,8,12]:w.begin(0,1,f,INDEX['5A'],False)
 assert w.classify(a,True)==(False,'STUN_ATTACK_NO_ACTION_OR_CH_IN_THREE_DECISIONS')
 b=w.begin(0,1,16,INDEX['5A'],False)
 for f in [20,24,28]:w.begin(0,1,f,INDEX['5A'],True)
 assert w.classify(b,True)[0] # Real free-state commitment, even without feedback.
 w.observe((0,1),0,[],True)
 assert w.classify(w.serial,True)[0] # Incomplete end tail, not fake negative evidence.
 assert w.classify(None,False)==(False,'FORCED_CONTINUATION')

def test_narrow_action_and_ch_protect_all_three_candidates_after_later_choices():
 for event in [dict(kind='ACTION_TRANSITION',attacker_seat=0,accepted=True,lineage='DIRECT',native_input_scope=2),dict(defender_seat=0,hit_or_block='HIT',counter_hit_first=True)]:
  w=NarrowStunWindow();ids=[w.begin(0,1,f,INDEX['5A'],True) for f in [0,4,8]]
  w.observe((0,1),0,[event])
  for f in [12,16,20,24]:w.begin(0,1,f,INDEX['5A'],True)
  w.observe((0,1),0,[],True)
  assert all(w.classify(i,True)[0] for i in ids)
  j=w.begin(0,2,0,INDEX['5A'],True)
  assert not w.items[j]['reasons']

def test_stock_control_is_diagnostic_only_and_saves_unmodified_rollout(tmp_path):
 from types import SimpleNamespace
 torch.set_num_threads(1)
 m=Action63RecurrentPPO.load(SOURCE,device='cpu',n_steps=4,batch_size=4,n_epochs=1);fill(m)
 cb=ResponseCallback(SimpleNamespace(_start_decision=lambda a:None,_observe_native=lambda *a:None),audit_folder=tmp_path)
 cb.model=m;cb.rows=[]
 for t in range(4):
  cb.rows.append([(cb.window.begin(e,1,t*4,INDEX['5A'],True),True) for e in range(2)])
 cb.window.closed.update([(0,1),(1,1)])
 original=m.rollout_buffer.advantages.copy();cb._on_rollout_end()
 assert cb.summaries[0]['filter_applied'] is False and cb.summaries[0]['actor_samples']==0
 assert not hasattr(m.rollout_buffer,'actor_keep')
 assert np.array_equal(original,m.rollout_buffer.advantages)
 z=np.load(tmp_path/'rollout-001.npz');assert np.array_equal(z['advantages'],original)

def test_response_window_maturity_pending_forced_and_reset():
 w=ResponseWindow();ids=[w.begin(0,1,f,INDEX['5A'],True) for f in (0,4,8,12)]
 assert w.classify(ids[0],True)==(False,'ATTACK_WITHOUT_OBSERVED_RESPONSE_WINDOW')
 assert w.classify(ids[-1],True)==(True,'PENDING_TAIL_RETAINED')
 w.observe((0,1),0,[dict(kind='ACTION_TRANSITION',attacker_seat=0,accepted=True,native_input_scope=2,lineage='DIRECT')],True)
 assert not w.classify(ids[0],True)[0] and all(w.classify(i,True)[1]=='RESPONSE_CANDIDATE' for i in ids[1:])
 assert w.classify(None,False)==(False,'FORCED_CONTINUATION')
 new=w.begin(0,2,0,INDEX['5A'],True);assert not w.items[new]['reasons']

def test_received_hit_does_not_reward_already_locked_attack_but_keeps_new_risk():
 w=ResponseWindow();a=w.begin(0,1,0,INDEX['5A'],False);b=w.begin(0,1,4,INDEX['5A'],True)
 w.observe((0,1),0,[dict(defender_seat=0,hit_or_block='HIT')],True)
 assert w.classify(a,True)[0] and not w.classify(b,True)[0]

def fill(model,keep=None):
 model.n_epochs=1;model.batch_size=4;model._current_progress_remaining=1.;model.set_logger(configure(None,[]));b=model.rollout_buffer
 obs=np.load(ROOT/'rl/runs/reference-window-recovered-20261101/B/after-context/game-000.npz')['obs'][:8].reshape(4,2,1481)
 shape=(1,2,256);zero=lambda:tuple(torch.zeros(shape) for _ in range(2));state=RNNStates(zero(),zero())
 for i in range(4):
  starts=np.full(2,i==0,dtype=np.float32)
  with torch.no_grad():actions,values,logp,new=model.policy(torch.as_tensor(obs[i]),state,torch.as_tensor(starts),deterministic=True)
  b.pending_durations=np.array([4,4]);b.add(obs[i],actions.numpy().reshape(2,1),np.array([.1,-.2]),starts,values,logp,lstm_states=state);state=new
 b.compute_returns_and_advantage(torch.zeros(2),np.zeros(2,bool))
 if keep is not None:b.actor_keep[:]=keep;b.credit_ready=True
 return model

def test_all_eligible_matches_local_sb3_update_and_masked_actor_keeps_critic(tmp_path):
 torch.set_num_threads(1)
 base=Action63RecurrentPPO.load(SOURCE,device='cpu',n_steps=4,batch_size=4,n_epochs=1)
 filtered=ResponsePPO.load(SOURCE,device='cpu',n_steps=4,batch_size=4,n_epochs=1)
 fill(base);fill(filtered,1)
 np.random.seed(17);base.train();np.random.seed(17);filtered.train()
 for k,v in base.policy.state_dict().items():assert torch.allclose(v,filtered.policy.state_dict()[k],atol=1e-7,rtol=1e-6),k
 masked=ResponsePPO.load(SOURCE,device='cpu',n_steps=4,batch_size=4,n_epochs=1);fill(masked,0)
 before={k:v.clone() for k,v in masked.policy.state_dict().items()};np.random.seed(17);masked.train()
 for k,v in before.items():
  if k.startswith(('action_net.','state_branch.','lstm_actor.','mlp_extractor.policy_net.')):assert torch.equal(v,masked.policy.state_dict()[k]),k
 assert not torch.equal(before['value_net.weight'],masked.policy.state_dict()['value_net.weight'])
 assert np.array_equal(masked.rollout_buffer.durations,np.full((4,2),4))

def test_recurrent_padding_preserves_response_mask_order():
 torch.set_num_threads(1);m=ResponsePPO.load(SOURCE,device='cpu',n_steps=4,batch_size=4,n_epochs=1);fill(m,1)
 b=m.rollout_buffer
 for t in range(4):
  for e in range(2):b.observations[t,e,0]=2*t+e;b.actor_keep[t,e]=(2*t+e)%2
 np.random.seed(3)
 for sample in b.get(3):
  valid=sample.mask>0;assert torch.equal(sample.actor_keep[valid].long(),sample.observations[valid,0].long()%2)
