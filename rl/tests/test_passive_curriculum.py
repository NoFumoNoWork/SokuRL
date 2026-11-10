import pytest
from train_passive_curriculum import stages,FixedStarts
from test_style_training import Raw
from soku_rl.rl.style_opponents import style_package


def test_exact300_100_cycle_budgets_and_order():
    plan=stages(3)
    assert [s['target'] for s in plan]==[3800,3900,4200,4300,4600,4700]
    assert [s['games'] for s in plan]==[300,100]*3
    assert [s['kind'] for s in plan]==['passive','god']*3
    assert sum(s['games'] for s in plan)==1200
    assert stages(1)[-1]['target']==3900
    with pytest.raises(ValueError):stages(4)


def test_all_four_passive_lanes_are_independent_and_swap_seats():
    raw=Raw()
    raw.opponents=[type('SeedPolicy',(),{'policy':type('P',(),{'package':style_package()})()})()]
    starts=FixedStarts(raw,'passive')
    starts.reset({i:10+i for i in range(4)})
    initial=list(raw.actors.values())
    starts.reset({i:20+i for i in range(4)})
    assert len(raw.opponents)==1 and raw.opponents[0].name=='passive:evasive_keepaway'
    assert [r[2] for r in raw.records[:4]]==[0,1,0,1]
    assert [r[2] for r in raw.records[4:]]==[1,0,1,0]
    assert all(old is not raw.actors[i] for i,old in enumerate(initial))
