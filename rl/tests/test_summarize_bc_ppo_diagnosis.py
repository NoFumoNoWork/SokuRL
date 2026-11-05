from summarize_bc_ppo_diagnosis import paired_summary


def test_paired_deltas_require_same_world_and_seat_and_keep_zero_values():
    rows=[]
    for seed in (11,22):
        for seat in (0,1):
            rows.extend([dict(seed=seed,seat=seat,phase='bc',damage=2),
                         dict(seed=seed,seat=seat,phase='ppo',damage=0)])
    result=paired_summary(rows,'damage')
    assert result['pairs']==4
    assert result['mean_delta']==-2
    assert result['cluster_bootstrap_95']==[-2,-2]
    assert result['world_seed_clusters']==2


def test_missing_measurement_is_not_imputed_as_success_or_zero():
    rows=[dict(seed=1,seat=0,phase='bc',damage=None),dict(seed=1,seat=0,phase='ppo',damage=0)]
    assert paired_summary(rows,'damage')['pairs']==0
