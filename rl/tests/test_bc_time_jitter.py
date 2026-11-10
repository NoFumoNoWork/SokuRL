import copy
import json
import numpy as np
import pytest
from soku_rl.rl.bc_time_jitter import candidates, augment, JitterData, timeline, AttemptSchedule, proposal_probabilities
from soku_rl.rl.danger_contract import FIGHTER_WIDTH, ACTION63_CONTROL_INDEX


def episodes(frames=24):
    result=[]
    for seat in (0, 1):
        for phase in range(4):
            ts=np.arange(phase,frames,4);x=np.zeros((len(ts),1547),np.float32)
            x[:,0]=ts; x[:,1481]=ts+1000
            x[:,8]=200; x[:,8+FIGHTER_WIDTH]=400
            targets=np.zeros((len(ts),63),bool);targets[:,5]=True
            result.append(dict(game_id='one',seat=seat,phase=phase,obs=x,
                acceptable_actions=targets,valid=targets.any(1),actions=np.full(len(ts),5),
                contexts=[dict(frame=int(t),source='original') for t in ts]))
    return result


def test_full_observation_labels_order_and_rng_resume():
    e=episodes();original=copy.deepcopy(e);a,stats=candidates(e)
    assert stats['labels_with_neighbor']==48
    assert json.loads(json.dumps(stats)) == stats
    rng=np.random.default_rng(8);saved=copy.deepcopy(rng.bit_generator.state)
    first=augment(e,rng,allowed=a,strength=.5);other=np.random.default_rng();other.bit_generator.state=saved
    second=augment(e,other,allowed=a,strength=.5);assert any(np.any(x['label_frames']!=x['observation_frames']) for x in first)
    for before,now,repeat,untouched in zip(e,first,second,original):
        assert np.array_equal(now['obs'],repeat['obs'])
        assert np.all(np.abs(now['observation_frames']-now['label_frames'])<=2)
        assert np.all(np.diff(now['observation_frames'])>0)
        assert np.array_equal(now['obs'][:,0],now['observation_frames'])
        assert np.array_equal(now['obs'][:,1481],now['observation_frames']+1000)
        assert now['contexts']==before['contexts']
        assert np.array_equal(now['acceptable_actions'],before['acceptable_actions'])
        assert np.array_equal(before['obs'],untouched['obs'])


@pytest.mark.parametrize('field', [29,30,8+FIGHTER_WIDTH+21,8+4,8+8,ACTION63_CONTROL_INDEX])
def test_never_cross_existing_state_boundaries(field):
    e=episodes();x=next(x for x in e if x['seat']==0 and x['phase']==2);x['obs'][1,field]=10
    allowed,_=candidates(e)
    assert not allowed[0,4,4]  # F4 -> F6 crosses the changed real frame.
    assert allowed[0,4,2]


def test_conflicting_labels_and_bout_boundaries():
    e=episodes();ep=next(x for x in e if x['seat']==0 and x['phase']==1)
    ep['acceptable_actions'][1]=False;ep['acceptable_actions'][1,6]=True
    a,_=candidates(e)
    assert not a[0,4,3] and not a[0,4,4]
    assert not a[0,0,:2].any() and not a[0,23,3:].any()


def test_zero_mode_and_validation_adapter():
    e=episodes();a,_=candidates(e,max_shift=0)
    for x,y in zip(e,augment(e,np.random.default_rng(1),allowed=a,max_shift=0)):
        assert np.array_equal(x['obs'],y['obs'])
    class Base:
        def episodes(self,game):yield from e
    b=JitterData(Base(),['train'],np.random.default_rng(1),schedule=AttemptSchedule(48))
    assert all(x is y for x,y in zip(e,b.episodes('validation')))


def test_missing_phase_and_out_of_range_rejected():
    with pytest.raises(ValueError):candidates(episodes()[:-1])
    with pytest.raises(ValueError):candidates(episodes(),max_shift=3)
    with pytest.raises(ValueError):augment(episodes(),np.random.default_rng(),max_shift=3)


def test_attempt_first_rejection_does_not_redraw_valid_offset():
    e=episodes();x,_=timeline(e);allowed=np.zeros((2,x.shape[1],5),bool)
    allowed[:,:,2]=True;allowed[:,:,3]=True # Only+1 would be allowed.
    out=augment(e,np.random.default_rng(4),allowed=allowed,strength=1,two_frame_scale=1)
    for ep,jit in zip(e,out):
        assert jit['jitter_attempted'].all()
        assert (np.abs(jit['jitter_proposed_shifts'])==2).all()
        assert not jit['jitter_accepted'].any()
        assert (jit['jitter_rejection']!=0).all()
        assert np.array_equal(ep['obs'],jit['obs'])


def test_unlabelled_observations_also_attempt_and_replace():
    e=episodes()
    for ep in e:ep['valid'][:]=False;ep['acceptable_actions'][:]=False
    out=augment(e,np.random.default_rng(17),strength=1)
    assert all(ep['jitter_attempted'].all() for ep in out)
    assert sum(int(ep['jitter_accepted'].sum()) for ep in out)>0
    assert all(not ep['valid'].any() for ep in out)


def test_strength_controls_expected_count_and_displacement_separately():
    for s in (0,.1,.25,.5,1):
        p=proposal_probabilities(s)
        assert p.sum()==pytest.approx(1)
        assert 1-p[2]==pytest.approx(s)
        assert float(np.dot(p,np.abs(np.arange(-2,3))))==pytest.approx(s+.25*s*s)


def test_curriculum_and_rng_checkpoint_restore_validation_no_advance():
    e=episodes()
    class Base:
        def episodes(self,game):yield from e
    schedule=AttemptSchedule(100,maximum=.5)
    assert schedule.strength==0
    schedule.after_update(50);assert schedule.strength==.25
    schedule.after_update(50);assert schedule.strength==.5
    schedule.after_update(50);assert schedule.strength==.5
    data=JitterData(Base(),['train'],np.random.default_rng(18),schedule=schedule)
    saved=data.state_dict();list(data.episodes('validation'));assert saved==data.state_dict()
    first=list(data.episodes('train'));data.load_state_dict(saved);second=list(data.episodes('train'))
    assert all(np.array_equal(a['observation_frames'],b['observation_frames']) for a,b in zip(first,second))
    assert data.schedule.consumed_labels==150 # Iterating data is not training.
    with pytest.raises(ValueError):schedule.after_update(0)


def test_unlabelled_context_can_cross_action_change_but_label_cannot():
    e=episodes()
    for ep in e:ep['valid'][:]=False;ep['acceptable_actions'][:]=False
    changed=next(ep for ep in e if ep['seat']==0 and ep['phase']==2)
    changed['obs'][1,29]=350
    a,_=candidates(e);assert a[0,4,4]
    source=next(ep for ep in e if ep['seat']==0 and ep['phase']==0)
    source['valid'][1]=True;source['acceptable_actions'][1,5]=True
    a,_=candidates(e);assert not a[0,4,4]


def test_small_spirit_change_is_not_a_hard_boundary_but_hp_still_is():
    e=episodes();changed=next(ep for ep in e if ep['seat']==0 and ep['phase']==2)
    changed['obs'][1,13]=2
    a,_=candidates(e);assert a[0,4,4]
    changed['obs'][1,13]=11
    a,_=candidates(e);assert not a[0,4,4]
    changed['obs'][1,13]=0;changed['obs'][1,12]=1
    a,_=candidates(e);assert not a[0,4,4]


def test_training_telemetry_reports_actual_jitter_and_only_success_advances(monkeypatch):
    import soku_rl.rl.first_stage_bc as training
    e=episodes()
    class Base:
        def episodes(self,game):yield from e
    schedule=AttemptSchedule(100,maximum=.8);schedule.after_update(50)
    data=JitterData(Base(),['train'],np.random.default_rng(1),schedule=schedule)
    ep=next(data.episodes('train'))
    monkeypatch.setattr(training,'balanced_step',lambda *a,**kw:None)
    assert data.balanced_step(None,None,ep,0,4,{},1,'cpu') is None
    assert schedule.consumed_labels==50
    monkeypatch.setattr(training,'balanced_step',lambda *a,**kw:dict(labels=4))
    result=data.balanced_step(None,None,ep,0,4,{},1,'cpu');m=result['observation_jitter']
    assert schedule.consumed_labels==54
    assert m['sampled_strength']==.4 and m['schedule_strength_after_update']==pytest.approx(.432)
    assert m['mean_absolute_shift']==pytest.approx(np.abs(ep['observation_frames'][:4]-ep['label_frames'][:4]).mean())
    assert m['accepted']==int(ep['jitter_accepted'][:4].sum())
    with pytest.raises(ValueError):data.balanced_step(None,None,e[0],0,4,{},1,'cpu')
