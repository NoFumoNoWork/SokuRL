import pytest
from soku_rl.rl.student_input_receipts import StudentDecisionLedger

def test_forced_cells_keep_original_decision_and_policy_probability():
 l=StudentDecisionLedger();a,new=l.begin(0,1,10,15,False,observation=[1]);l.last_choices=[(a,new)];l.policy_evidence([15],[-2.],[.3],'hash',0);l.submit(0,1,10,[0]*8,True)
 same,new=l.begin(0,1,14,48,True);assert same==a and not new;l.last_choices=[(same,new)];l.policy_evidence([48],[0.],[.4],'hash',1);assert len(l.decisions)==1 and l.decisions[a]['log_prob']==-2.
 assert l.decisions[a]['frame']==10 and len(l.policy_rows)==2

def test_episode_lane_isolation_and_new_real_same_action_decisions():
 l=StudentDecisionLedger();a,_=l.begin(0,1,0,5,False);b,_=l.begin(1,1,0,5,False);c,_=l.begin(0,1,4,5,False);d,_=l.begin(0,2,0,5,False);assert len({a,b,c,d})==4
 with pytest.raises(ValueError):l.begin(1,2,0,48,True)

def test_only_existing_matched_feedback_binds_roots_and_conflicts_fail():
 l=StudentDecisionLedger();a,_=l.begin(0,1,0,5,False);b,_=l.begin(0,1,4,5,False)
 row=dict(closed_by='PROGRAM_END',acceptance=[dict(status='UNKNOWN',root=3)])
 l.feedback(a,row);assert not l.bindings
 row['acceptance'][0]['status']='MATCHED';l.feedback(a,row);assert l.bindings[(0,1,3)]==a
 with pytest.raises(ValueError):l.feedback(b,row)

def test_nonprogram_neutral_has_no_invented_source_and_duplicate_input_fails():
 l=StudentDecisionLedger();a,_=l.begin(0,1,0,5,False);assert l.submit(0,1,0,[0]*8,False)['decision_id'] is None
 l.submit(0,1,1,[0]*8,True)
 with pytest.raises(ValueError):l.submit(0,1,1,[0]*8,True)

def test_wrong_policy_action_is_rejected():
 l=StudentDecisionLedger();a,n=l.begin(0,1,0,5,False);l.last_choices=[(a,n)]
 with pytest.raises(ValueError):l.policy_evidence([6],[-1],[0],'hash',0)

def test_callback_records_actual_ppo_probability_value_and_initial_memory():
 import torch
 import numpy as np
 from types import SimpleNamespace
 from sb3_contrib.common.recurrent.type_aliases import RNNStates
 from soku_rl.rl.student_input_receipts import StudentReceiptCallback
 l=StudentDecisionLedger();identity,new=l.begin(0,1,0,5,False);l.last_choices=[(identity,new)];l.last_observations=[[3.]]
 state=RNNStates((torch.zeros(1,1,2),torch.ones(1,1,2)),(torch.zeros(1,1,2),torch.ones(1,1,2)))
 cb=StudentReceiptCallback(l);cb.model=SimpleNamespace(policy=torch.nn.Linear(1,1),_last_lstm_states=state,_last_episode_starts=np.ones(1,bool),num_timesteps=1)
 cb._on_rollout_start();cb.locals=dict(actions=np.array([5]),log_probs=torch.tensor([-.7]),values=torch.tensor([[.2]]));assert cb._on_step()
 assert l.decisions[identity]['log_prob']==pytest.approx(-.7);assert l.policy_rows[0]['observation']==[3.];assert len(l.rollout_starts)==1

@pytest.mark.parametrize('owner',[True,False])
def test_buffered_release_segment_association_is_not_nearest_decision(tmp_path,owner):
 import gzip,json
 from soku_rl.rl.student_input_receipts import export_student_action_segments
 decision=dict(decision_id='d',lane=0,segment=1,frame=0,action=5,log_prob=-1.,acceptance=[])
 (tmp_path/'decisions.json').write_text(json.dumps([decision]));(tmp_path/'policy-steps.json').write_text('[]')
 event=dict(kind='ACTION_TRANSITION',attacker_seat=0,accepted=True,native_input_scope=4,lineage='DIRECT',action_after=300,attack_instance=7,frame=3)
 frame=dict(lane=0,segment=1,learner_seat=0,input_frame=2,decision_id='d' if owner else None,events=[event])
 with gzip.open(tmp_path/'frames.jsonl.gz','wt') as f:f.write(json.dumps(frame)+'\n')
 result=export_student_action_segments(tmp_path)
 assert result['associated']==int(owner)
 if owner:assert result['rows'][0]['evidence']!='EXISTING_EXECUTOR_MATCHED'
 else:assert len(result['gaps'])==1


def test_retired_repeated_input_keeps_whole_group_without_picking_last(tmp_path):
 import gzip,json
 from soku_rl.rl.student_input_receipts import export_student_action_segments
 decisions=[dict(decision_id=str(i),lane=0,segment=1,frame=f,action=5,log_prob=-1.,acceptance=[]) for i,f in enumerate([0,8,16])]
 (tmp_path/'decisions.json').write_text(json.dumps(decisions));(tmp_path/'policy-steps.json').write_text(json.dumps([dict(lane=0,new_decision=True,decision_id=d['decision_id']) for d in decisions]))
 rows=[dict(lane=0,segment=1,learner_seat=0,input_frame=d['frame'],decision_id=d['decision_id'],keys=[0,0,1,0,0,0,0,0],submitted_equals_sample=True,events=[]) for d in decisions]
 rows.append(dict(lane=0,segment=1,learner_seat=0,input_frame=22,decision_id=None,keys=[0]*8,submitted_equals_sample=True,events=[dict(kind='ACTION_TRANSITION',attacker_seat=0,accepted=True,native_input_scope=4,lineage='DIRECT',action_after=300,attack_instance=7,frame=23)]))
 with gzip.open(tmp_path/'frames.jsonl.gz','wt') as f:
  for row in rows:f.write(json.dumps(row)+'\n')
 result=export_student_action_segments(tmp_path);assert result['associated']==0 and not result['gaps'];assert result['brush_group_associations'][0]['decision_frames']==[0,8,16]
