from types import SimpleNamespace
import pytest
from soku_rl.env.encoding import AGENTS,encode_action
from verify_attack_input_sufficiency import Counterfactuals

def test_existing_restore_shape_and_frame0_reset_are_distinct(monkeypatch,tmp_path):
 import verify_attack_input_sufficiency as module
 monkeypatch.setattr(module,'state_hash',lambda x:x)
 class Learning:
  frame=0;anchor=None;saves=0
  def reset(self,seeds):self.frame=0;return {0:{AGENTS[0]:0}},{}
  def save_branch(self,slot):self.anchor=self.frame;self.saves+=1;return dict(frame=self.frame)
  def restore_branch(self,slot):self.frame=self.anchor;return {AGENTS[0]:self.frame},{}
 learning=Learning();bench=Counterfactuals(learning,tmp_path);case=dict(lane=0,seat=0,world_seed=1,case_id=0,hashes=list(range(11)))
 def step(c,f,keep=None):
  assert learning.frame==f;learning.frame+=1;return learning.frame,[],False
 monkeypatch.setattr(bench,'step',step)
 assert bench.position(case,0)['frame']==0 and learning.saves==0
 bench.trial(case,0,2,None,verify_full=True);bench.position(case,3);bench.trial(case,3,4,None,verify_full=True);bench.position(case,5);assert learning.anchor==5

def test_counterfactual_expands_buffered_prefix_and_removes_later_irrelevant_choice(tmp_path):
 import verify_attack_input_sufficiency as module
 keys=(0,0,1,0,0,0,0,0);commands=[[module.NEUTRAL,module.NEUTRAL] for _ in range(10)];commands[0][0]=commands[8][0]=encode_action(keys)
 event=dict(kind='ACTION_TRANSITION',attacker_seat=0,accepted=True,native_input_scope=3,lineage='DIRECT',action_after=300,attack_instance=4,frame=10)
 case=dict(lane=0,seat=0,segment=1,case_id=0,commands=commands,events=[event])
 ledger=SimpleNamespace(decisions={str(i):dict(decision_id=str(i),lane=0,segment=1,frame=f) for i,f in enumerate([0,8])},frames=[dict(lane=0,segment=1,decision_id=str(i),input_frame=f,keys=keys) for i,f in enumerate([0,8])])
 class Fake(Counterfactuals):
  def position(self,c,start):return dict(frame=start)
  def trial(self,c,start,end,keep,verify_full=False,drop_attack_buttons=False):
   works=not drop_attack_buttons and (start>0 or keep is None or 0 in keep)
   return dict(events=[event] if works else [],ended_early=False)
 result=Fake(None,tmp_path).verify_case(case,ledger);assert result['verified']==1;row=result['results'][0];assert row['decision_frames']==[0] and row['anchor_frame']==0;assert len(row['attempts'])==2


def test_direction_cannot_borrow_attack_buffer_and_claim_complete_source(tmp_path):
 import verify_attack_input_sufficiency as module
 attack=(0,0,1,0,0,0,0,0);direction=(1,0,0,0,0,0,0,0)
 commands=[[module.NEUTRAL,module.NEUTRAL] for _ in range(10)]
 commands[0][0]=encode_action(attack);commands[8][0]=encode_action(direction)
 event=dict(kind='ACTION_TRANSITION',attacker_seat=0,accepted=True,native_input_scope=3,lineage='DIRECT',action_after=300,attack_instance=4,frame=10)
 case=dict(lane=0,seat=0,segment=1,case_id=0,commands=commands,events=[event])
 ledger=SimpleNamespace(decisions={str(i):dict(decision_id=str(i),lane=0,segment=1,frame=f) for i,f in enumerate([0,8])},frames=[dict(lane=0,segment=1,decision_id=str(i),input_frame=f,keys=k) for i,(f,k) in enumerate([(0,attack),(8,direction)])])
 class Fake(Counterfactuals):
  def position(self,c,start):return dict(frame=start)
  def trial(self,c,start,end,keep,verify_full=False,drop_attack_buttons=False):
   has_attack=start>0 or (not drop_attack_buttons and (keep is None or 0 in keep))
   has_direction=keep is None or 8 in keep
   return dict(events=[event] if has_attack and has_direction else [],ended_early=False)
 row=Fake(None,tmp_path).verify_case(case,ledger)['results'][0]
 assert row['decision_frames']==[0,8] and row['no_attack_buttons'] is False
 assert row['attempts'][0]['no_attack_buttons_succeeds'] is True


def test_abc_deletion_preserves_axes_d_cards_and_opponent(monkeypatch,tmp_path):
 import verify_attack_input_sufficiency as module
 own=(-1,1,1,1,1,1,1,1);opponent=(1,-1,0,1,0,1,0,0)
 seen=[]
 def submit(learning,commands):
  seen.append(commands)
  return ({0:{AGENTS[0]:'observed'}},None,{0:dict.fromkeys(AGENTS,False)},
          {0:dict.fromkeys(AGENTS,False)},{0:{AGENTS[0]:dict(native_combat_events=[])}})
 monkeypatch.setattr(module,'step_native_commands',submit)
 monkeypatch.setattr(module,'state_hash',lambda observation:observation)
 case=dict(lane=0,seat=0,commands=[[encode_action(own),encode_action(opponent)]])
 Counterfactuals(None,tmp_path).step(case,0,drop_attack_buttons=True)
 assert seen==[{0:{AGENTS[0]:encode_action((-1,1,0,0,0,1,1,1)),AGENTS[1]:encode_action(opponent)}}]
 assert case['commands'][0][0]==encode_action(own)
