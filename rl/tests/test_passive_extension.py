import pytest
from queue_passive_extension import extension_stages,validate_completed_parent


def completed():
    return dict(status='PASS_TRAINING',dll_restored=True,cumulative_completed=4700,
        cumulative_budget=4700,parent_games=4600,additional_games=[{}]*100,
        final_sha256='testfixture',cycles=[dict(transitions=1,updates=1)])


def test_three_cycles_extend4700_to5900_without_resetting_budget():
    plan=extension_stages()
    assert [s['target'] for s in plan]==[5000,5100,5400,5500,5800,5900]
    assert [s['games'] for s in plan]==[300,100]*3
    assert [s['kind'] for s in plan]==['passive','god']*3
    assert sum(s['games'] for s in plan)==1200


def test_only_complete4700_parent_is_accepted():
    validate_completed_parent(completed())


@pytest.mark.parametrize('key,value',[('status','TRAINING'),('dll_restored',False),
    ('cumulative_completed',4351),('cumulative_budget',5900),('parent_games',4601),
    ('additional_games',[{}]*99),('final_sha256',None),('cycles',[])])
def test_incomplete_or_different_model_is_not_used(key,value):
    row=completed();row[key]=value
    with pytest.raises(ValueError):validate_completed_parent(row)
