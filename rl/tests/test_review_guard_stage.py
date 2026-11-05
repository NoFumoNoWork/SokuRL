import pytest
from review_guard_stage import paired,native_metric,completed_stage_kind


def test_review_keeps_pure_and_guard_objectives_explicit():
    assert completed_stage_kind(dict(status='PASS_BOUNDED_BC_TO_PPO',teacher_bc=False))=='pure'
    assert completed_stage_kind(dict(status='PASS_BOUNDED_GUARD_ANCHORED_PPO'))=='guard'
    assert completed_stage_kind(dict(status='PASS_BOUNDED_REFERENCE_PPO',teacher_bc=True,reference_retention={'schema':'bounded'}))=='reference'
    for receipt in [dict(status='TRAINING'),dict(status='PASS_BOUNDED_BC_TO_PPO',teacher_bc=True)]:
        with pytest.raises(ValueError):completed_stage_kind(receipt)


def games(damage,seed=7):
    return dict(games=[dict(seed=seed,seat=seat,frame=100,outcome='p2_win',
        reward_parts=dict(damage_dealt=damage,hits=2)) for seat in (0,1)])


def test_review_preserves_pairing_and_does_not_treat_seat_one_loss_as_win():
    before,after=games(10),games(13)
    result=paired(before,after)
    assert result['pairs']==2 and result['mean_delta']==3
    assert native_metric(before)['wins']==1
    assert native_metric(after)['damage']==13


def test_zero_damage_and_single_seed_uncertainty_are_not_hidden():
    result=native_metric(games(0))
    assert result['zero_damage']==2 and result['damage']==0
    assert paired(games(0),games(0))['cluster_bootstrap_95']==[0,0]
