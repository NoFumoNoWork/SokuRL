import json
import pytest
from diagnose_bc2100_ppo import feedback


def fixture(tmp_path,rows,reward=-1.04):
    (tmp_path/'command-feedback.jsonl').write_text(''.join(json.dumps(dict(lane=0,feedback=x))+'\n' for x in rows))
    (tmp_path/'report.json').write_text(json.dumps(dict(training_games=[dict(
        reward_parts=dict(damage_dealt=600,damage_taken=1000,terminal=-10000),episode=dict(r=reward))])))
    return tmp_path


def row(status='PENDING',checks=None):
    return dict(segment=2,start_frame=10,attempt_id=1,command='5A',status=status,
        reason='TEST',submitted_frames=2,closed_by='PROGRAM_END',acceptance_checks=checks or [],rejection_proven=False)


def test_feedback_updates_are_one_attempt_not_many(tmp_path):
    p=fixture(tmp_path,[row(),row('MATCHED_EXISTING_ACCEPTANCE_CHECK',[dict(status='MATCHED',root=8)])])
    result,starts,roots=feedback(p)
    assert result['attack_commands']['attack_attempts']==1
    assert result['attack_commands']['any_matched_check']==1
    assert result['reward']['all_episode_returns_match_hp_terminal']
    assert roots[(0,2,8)]=={(0,2,10,1)}


def test_unmatched_or_mismatched_is_not_proven_rejection(tmp_path):
    p=fixture(tmp_path,[row('OTHER_OR_UNRESOLVED_NATIVE_ACCEPTANCE',[dict(status='MISMATCH',reason='NORMAL_ATTACK_NOT_REQUESTED_SKILL')])])
    result,_,_=feedback(p)
    assert result['attack_commands']['any_mismatch_check']==1
    assert result['attack_commands']['proven_rejections']==0


def test_reward_accounting_does_not_hide_missing_reward(tmp_path):
    p=fixture(tmp_path,[row()],reward=-1.0)
    with pytest.raises(ValueError,match='return differs'):feedback(p)
