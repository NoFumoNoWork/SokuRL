from god_decision_intervals import family,intervals,audit


def test_release_not_attack_and_interval_units():
    assert family(dict(choice=0,command='RELEASE'))=='release'
    assert family(dict(choice=1,command='236B'))=='attack'
    result=intervals([0,0,4,12])
    assert result['onsets']==3 and result['mean_frames']==6
    assert result['mean_policy4F_steps']==1.5


def test_hold_run_collapse_not_attack_deduplication():
    records=[]
    for frame in range(3):
        records.append(dict(frame=frame,proposal_consumed=[True,True],source_intents=[[
            dict(entry_id=frame*2,helper='key_resetEX',source='@original/01_marisa_main.ai',line=51,choice=None),
            dict(entry_id=frame*2+1,helper='key_on',source='@original/01_marisa_main.ai',line=2379,choice=1,command='6move'),
        ],[]]))
    stats,_=audit(records)
    assert stats[0]['main_scan']['onsets']==3
    assert stats[0]['operation_onset']['onsets']==3
    assert stats[0]['repeated_direction_collapsed']['onsets']==1
