import importlib.util
from pathlib import Path
import numpy as np

spec=importlib.util.spec_from_file_location('pressure_retention',Path(__file__).parents[1]/'tools/analyze_pressure_retention.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


def game(seed,seat,outcome,hp):
    return dict(world_seed=seed,opponent_seed=seed+1,seat=seat,outcome=outcome,hp=hp,
                frame=7200,episode={'r':0},reward_parts={'damage_dealt':12000,'damage_taken':9000})


def test_timeout_lead_is_not_win_and_damage_is_not_capped():
    result=module.summary([game(1,0,'time_limit',[900,200]),game(2,1,'p2_win',[0,300])])
    assert (result['wins'],result['timeouts'],result['losses'],result['timeout_leads'])==(1,1,0,1)
    assert result['mean_dealt']==12000 and result['mean_net_hp']==500


def test_pairing_requires_opponent_seed_and_seat():
    old=[game(1,0,'time_limit',[100,200]),game(1,1,'time_limit',[100,200])]
    new=[game(1,0,'time_limit',[300,200]),game(1,1,'time_limit',[100,600])]
    wrong=game(1,0,'p1_win',[10000,0]);wrong['opponent_seed']=999
    result=module.paired(old,new+[wrong])
    assert len(result['pairs'])==2 and result['mean_net_hp_change']==300
    assert result['seed_cluster_bootstrap95']==[300,300]


def test_forced_executor_continuations_do_not_become_neutral_decisions():
    x=np.zeros((3,1547),np.float32)
    attack=module.INDEX['5A']
    x[1,module.ACTION63_CONTROL_INDEX]=(attack+1)/63
    x[2,8+module.FIGHTER_WIDTH]=200
    g=module.groups(x)
    assert g['forced'].tolist()==[False,True,False]
    assert g['near'].tolist()==[True,False,False]
    assert g['middle'].tolist()==[False,False,True]
