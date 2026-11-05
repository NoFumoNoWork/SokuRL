from measure_received_combos import summarize


def contact(frame,combo,count,root,before,after):
    return dict(lane=0,episode=1,event=dict(kind='HIT_RESOLUTION',hit_or_block='HIT',
        hp_before=before,hp_after=after,native_combo_id=combo,combo_count_after=count,
        independent_action_instance=root,frame=frame,source_action=800))


def test_hits_are_not_independent_moves_and_damage_reconciles():
    events=[contact(1,1,1,4,10000,9900),contact(2,1,2,4,9900,9800),
            contact(30,2,1,5,9800,9700),contact(35,2,2,6,9700,9500)]
    r=summarize(events,[dict(damage_taken=500)])
    assert r['damage_reconciled'] and r['hit_count_bins']=={'2':2}
    assert r['independent_action_bins']=={'1':1,'2':1}
    assert r['independent_action_damage']=={'1':200,'2':300}


def test_unknown_root_is_not_fabricated_from_two_hits():
    r=summarize([contact(1,1,1,4,10000,9900),contact(3,1,2,None,9900,9800)],
                [dict(damage_taken=200)])
    assert r['independent_action_bins']=={'UNKNOWN':1}
